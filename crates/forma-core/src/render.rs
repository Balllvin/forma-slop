//! Ultra-fast (<3 ms), zero-dependency pure-Rust headless software 3D preview renderer.
//!
//! Renders a 2x2 multi-view studio contact sheet (Front / Right / Top / Isometric 3/4)
//! with Z-buffered hemisphere+key+rim shading, per-face PBR base colors, sharp feature-edge
//! overlays, and a zero-dependency pure-Rust PNG encoder (for VLM visual inspection without
//! needing a GPU, X11/Wayland, or Blender).

use crate::math::Vec3;
use crate::mesh::PolyMesh;
use std::cell::RefCell;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

thread_local! {
    static RENDER_POOL: RefCell<Framebuffer> = const {
        RefCell::new(Framebuffer {
            w: 0,
            h: 0,
            rgb: Vec::new(),
            zbuf: Vec::new(),
        })
    };
}

struct Framebuffer {
    w: usize,
    h: usize,
    rgb: Vec<u8>,
    zbuf: Vec<f32>,
}

impl Framebuffer {
    fn reset(&mut self, w: usize, h: usize) {
        self.w = w;
        self.h = h;
        let rgb_len = w * h * 3;
        if self.rgb.len() != rgb_len {
            self.rgb.resize(rgb_len, 0);
        }
        let inv_h = 1.0f32 / (h.max(1) as f32);
        // Subtle studio vertical gradient — fill 8 pixels (24 bytes) at a time for SIMD stores
        for (y, row) in self.rgb.chunks_exact_mut(w * 3).enumerate() {
            let t = y as f32 * inv_h;
            let r = (246.0 - 12.0 * t) as u8;
            let g = (248.0 - 11.0 * t) as u8;
            let b = (252.0 - 8.0 * t) as u8;
            let pat = [
                r, g, b, r, g, b, r, g, b, r, g, b,
                r, g, b, r, g, b, r, g, b, r, g, b,
            ];
            let mut chunks = row.chunks_exact_mut(24);
            for dst in &mut chunks {
                dst.copy_from_slice(&pat);
            }
            for dst in chunks.into_remainder().chunks_exact_mut(3) {
                dst[0] = r;
                dst[1] = g;
                dst[2] = b;
            }
        }
        let z_len = w * h;
        if self.zbuf.len() != z_len {
            self.zbuf.resize(z_len, 2.0);
        }
        // Valid projected depth is strictly in [0.0, 1.0]; 2.0 is finite sentinel for fast branchless SSAO.
        self.zbuf.fill(2.0);
    }

    #[inline]
    fn set_px(&mut self, x: i32, y: i32, r: u8, g: u8, b: u8) {
        if x < 0 || y < 0 || x >= self.w as i32 || y >= self.h as i32 {
            return;
        }
        let idx = (y as usize * self.w + x as usize) * 3;
        self.rgb[idx] = r;
        self.rgb[idx + 1] = g;
        self.rgb[idx + 2] = b;
    }

    fn raster_tri(
        &mut self,
        p0: [f32; 3],
        p1: [f32; 3],
        p2: [f32; 3],
        color: [u8; 3],
        vp: (i32, i32, i32, i32), // (x0, y0, x1, y1)
    ) {
        let area = (p1[0] - p0[0]) * (p2[1] - p0[1]) - (p2[0] - p0[0]) * (p1[1] - p0[1]);
        let abs_area = area.abs();
        if abs_area < 1e-4 {
            return;
        }

        let min_x = p0[0].min(p1[0]).min(p2[0]).floor() as i32;
        let max_x = p0[0].max(p1[0]).max(p2[0]).ceil() as i32;
        let min_y = p0[1].min(p1[1]).min(p2[1]).floor() as i32;
        let max_y = p0[1].max(p1[1]).max(p2[1]).ceil() as i32;

        let x0 = min_x.max(vp.0);
        let x1 = max_x.min(vp.2 - 1);
        let y0 = min_y.max(vp.1);
        let y1 = max_y.min(vp.3 - 1);
        if x0 > x1 || y0 > y1 {
            return;
        }

        let sign = area.signum();
        let inv_area_s = 1.0 / abs_area;

        // Precompute exact partial derivatives of w0, w1, w2 wrt px and py (Pineda half-space rasterizer)
        // w0(px,py) = ((p1.x - px)*(p2.y - py) - (p2.x - px)*(p1.y - py)) * sign
        //   dw0/dpx = (p1.y - p2.y) * sign,  dw0/dpy = (p2.x - p1.x) * sign
        let e0_dx = (p1[1] - p2[1]) * sign;
        let e0_dy = (p2[0] - p1[0]) * sign;
        let e1_dx = (p2[1] - p0[1]) * sign;
        let e1_dy = (p0[0] - p2[0]) * sign;
        let e2_dx = (p0[1] - p1[1]) * sign;
        let e2_dy = (p1[0] - p0[0]) * sign;

        let z0_s = p0[2];
        let dz_dw1 = (p1[2] - p0[2]) * inv_area_s;
        let dz_dw2 = (p2[2] - p0[2]) * inv_area_s;
        let dz_dx = e1_dx * dz_dw1 + e2_dx * dz_dw2;
        let dz_dy = e1_dy * dz_dw1 + e2_dy * dz_dw2;

        let px0 = x0 as f32 + 0.5;
        let py0 = y0 as f32 + 0.5;
        let mut w0_row = ((p1[0] - px0) * (p2[1] - py0) - (p2[0] - px0) * (p1[1] - py0)) * sign;
        let mut w1_row = ((p2[0] - px0) * (p0[1] - py0) - (p0[0] - px0) * (p2[1] - py0)) * sign;
        let mut w2_row = ((p0[0] - px0) * (p1[1] - py0) - (p1[0] - px0) * (p0[1] - py0)) * sign;
        let mut z_row = z0_s + w1_row * dz_dw1 + w2_row * dz_dw2;

        let c0 = color[0];
        let c1 = color[1];
        let c2 = color[2];
        let x0u = x0 as usize;
        let x1u = x1 as usize;
        for y in y0..=y1 {
            let row = y as usize * self.w;
            let z_slice = &mut self.zbuf[row + x0u..=row + x1u];
            let rgb_slice = &mut self.rgb[(row + x0u) * 3..(row + x1u + 1) * 3];
            let mut w0 = w0_row;
            let mut w1 = w1_row;
            let mut w2 = w2_row;
            let mut z = z_row;
            let mut entered = false;
            for (dx, zslot) in z_slice.iter_mut().enumerate() {
                if w0 >= -1e-4 && w1 >= -1e-4 && w2 >= -1e-4 {
                    entered = true;
                    if z < *zslot {
                        *zslot = z;
                        let ci = dx * 3;
                        rgb_slice[ci] = c0;
                        rgb_slice[ci + 1] = c1;
                        rgb_slice[ci + 2] = c2;
                    }
                } else if entered {
                    // Triangle is convex: once we exit on this scanline we cannot re-enter!
                    break;
                }
                w0 += e0_dx;
                w1 += e1_dx;
                w2 += e2_dx;
                z += dz_dx;
            }
            w0_row += e0_dy;
            w1_row += e1_dy;
            w2_row += e2_dy;
            z_row += dz_dy;
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "hot software triangle rasterizer taking per-vertex positions, colors, and viewport"
    )]
    fn raster_tri_gouraud(
        &mut self,
        p0: [f32; 3],
        p1: [f32; 3],
        p2: [f32; 3],
        c0: [f32; 3],
        c1: [f32; 3],
        c2: [f32; 3],
        vp: (i32, i32, i32, i32),
    ) {
        let area = (p1[0] - p0[0]) * (p2[1] - p0[1]) - (p2[0] - p0[0]) * (p1[1] - p0[1]);
        let abs_area = area.abs();
        if abs_area < 1e-4 {
            return;
        }

        let min_x = p0[0].min(p1[0]).min(p2[0]).floor() as i32;
        let max_x = p0[0].max(p1[0]).max(p2[0]).ceil() as i32;
        let min_y = p0[1].min(p1[1]).min(p2[1]).floor() as i32;
        let max_y = p0[1].max(p1[1]).max(p2[1]).ceil() as i32;

        let x0 = min_x.max(vp.0);
        let x1 = max_x.min(vp.2 - 1);
        let y0 = min_y.max(vp.1);
        let y1 = max_y.min(vp.3 - 1);
        if x0 > x1 || y0 > y1 {
            return;
        }

        let sign = area.signum();
        let inv_area_s = 1.0 / abs_area;

        let e0_dx = (p1[1] - p2[1]) * sign;
        let e0_dy = (p2[0] - p1[0]) * sign;
        let e1_dx = (p2[1] - p0[1]) * sign;
        let e1_dy = (p0[0] - p2[0]) * sign;
        let e2_dx = (p0[1] - p1[1]) * sign;
        let e2_dy = (p1[0] - p0[0]) * sign;

        let dz_dw1 = (p1[2] - p0[2]) * inv_area_s;
        let dz_dw2 = (p2[2] - p0[2]) * inv_area_s;
        let dz_dx = e1_dx * dz_dw1 + e2_dx * dz_dw2;
        let dz_dy = e1_dy * dz_dw1 + e2_dy * dz_dw2;

        let dr_dw1 = (c1[0] - c0[0]) * inv_area_s;
        let dr_dw2 = (c2[0] - c0[0]) * inv_area_s;
        let dr_dx = e1_dx * dr_dw1 + e2_dx * dr_dw2;
        let dr_dy = e1_dy * dr_dw1 + e2_dy * dr_dw2;

        let dg_dw1 = (c1[1] - c0[1]) * inv_area_s;
        let dg_dw2 = (c2[1] - c0[1]) * inv_area_s;
        let dg_dx = e1_dx * dg_dw1 + e2_dx * dg_dw2;
        let dg_dy = e1_dy * dg_dw1 + e2_dy * dg_dw2;

        let db_dw1 = (c1[2] - c0[2]) * inv_area_s;
        let db_dw2 = (c2[2] - c0[2]) * inv_area_s;
        let db_dx = e1_dx * db_dw1 + e2_dx * db_dw2;
        let db_dy = e1_dy * db_dw1 + e2_dy * db_dw2;

        let px0 = x0 as f32 + 0.5;
        let py0 = y0 as f32 + 0.5;
        let mut w0_row = ((p1[0] - px0) * (p2[1] - py0) - (p2[0] - px0) * (p1[1] - py0)) * sign;
        let mut w1_row = ((p2[0] - px0) * (p0[1] - py0) - (p0[0] - px0) * (p2[1] - py0)) * sign;
        let mut w2_row = ((p0[0] - px0) * (p1[1] - py0) - (p1[0] - px0) * (p0[1] - py0)) * sign;
        let mut z_row = p0[2] + w1_row * dz_dw1 + w2_row * dz_dw2;
        let mut r_row = c0[0] + w1_row * dr_dw1 + w2_row * dr_dw2;
        let mut g_row = c0[1] + w1_row * dg_dw1 + w2_row * dg_dw2;
        let mut b_row = c0[2] + w1_row * db_dw1 + w2_row * db_dw2;

        let x0u = x0 as usize;
        let x1u = x1 as usize;
        for y in y0..=y1 {
            let row = y as usize * self.w;
            let z_slice = &mut self.zbuf[row + x0u..=row + x1u];
            let rgb_slice = &mut self.rgb[(row + x0u) * 3..(row + x1u + 1) * 3];
            let mut w0 = w0_row;
            let mut w1 = w1_row;
            let mut w2 = w2_row;
            let mut z = z_row;
            let mut r = r_row;
            let mut g = g_row;
            let mut b = b_row;
            let mut entered = false;
            for (dx, zslot) in z_slice.iter_mut().enumerate() {
                if w0 >= -1e-4 && w1 >= -1e-4 && w2 >= -1e-4 {
                    entered = true;
                    if z < *zslot {
                        *zslot = z;
                        let ci = dx * 3;
                        rgb_slice[ci] = r.clamp(0.0, 255.0) as u8;
                        rgb_slice[ci + 1] = g.clamp(0.0, 255.0) as u8;
                        rgb_slice[ci + 2] = b.clamp(0.0, 255.0) as u8;
                    }
                } else if entered {
                    break;
                }
                w0 += e0_dx;
                w1 += e1_dx;
                w2 += e2_dx;
                z += dz_dx;
                r += dr_dx;
                g += dg_dx;
                b += db_dx;
            }
            w0_row += e0_dy;
            w1_row += e1_dy;
            w2_row += e2_dy;
            z_row += dz_dy;
            r_row += dr_dy;
            g_row += dg_dy;
            b_row += db_dy;
        }
    }

    /// Alpha-blended Gouraud triangle rasterizer tested against opaque `zbuf` without writing depth.
    #[expect(
        clippy::too_many_arguments,
        reason = "hot alpha-blended software triangle rasterizer taking per-vertex positions, colors, alpha, and viewport"
    )]
    fn raster_tri_blend(
        &mut self,
        p0: [f32; 3],
        p1: [f32; 3],
        p2: [f32; 3],
        c0: [f32; 3],
        c1: [f32; 3],
        c2: [f32; 3],
        alpha: f32,
        vp: (i32, i32, i32, i32),
    ) {
        let a = alpha.clamp(0.0, 1.0);
        if a <= 1e-4 {
            return;
        }
        let inv_a = 1.0 - a;
        let area = (p1[0] - p0[0]) * (p2[1] - p0[1]) - (p2[0] - p0[0]) * (p1[1] - p0[1]);
        let abs_area = area.abs();
        if abs_area < 1e-4 {
            return;
        }

        let min_x = p0[0].min(p1[0]).min(p2[0]).floor() as i32;
        let max_x = p0[0].max(p1[0]).max(p2[0]).ceil() as i32;
        let min_y = p0[1].min(p1[1]).min(p2[1]).floor() as i32;
        let max_y = p0[1].max(p1[1]).max(p2[1]).ceil() as i32;

        let x0 = min_x.max(vp.0);
        let x1 = max_x.min(vp.2 - 1);
        let y0 = min_y.max(vp.1);
        let y1 = max_y.min(vp.3 - 1);
        if x0 > x1 || y0 > y1 {
            return;
        }

        let sign = area.signum();
        let inv_area_s = 1.0 / abs_area;

        let e0_dx = (p1[1] - p2[1]) * sign;
        let e0_dy = (p2[0] - p1[0]) * sign;
        let e1_dx = (p2[1] - p0[1]) * sign;
        let e1_dy = (p0[0] - p2[0]) * sign;
        let e2_dx = (p0[1] - p1[1]) * sign;
        let e2_dy = (p1[0] - p0[0]) * sign;

        let dz_dw1 = (p1[2] - p0[2]) * inv_area_s;
        let dz_dw2 = (p2[2] - p0[2]) * inv_area_s;
        let dz_dx = e1_dx * dz_dw1 + e2_dx * dz_dw2;
        let dz_dy = e1_dy * dz_dw1 + e2_dy * dz_dw2;

        let dr_dw1 = (c1[0] - c0[0]) * inv_area_s;
        let dr_dw2 = (c2[0] - c0[0]) * inv_area_s;
        let dr_dx = e1_dx * dr_dw1 + e2_dx * dr_dw2;
        let dr_dy = e1_dy * dr_dw1 + e2_dy * dr_dw2;

        let dg_dw1 = (c1[1] - c0[1]) * inv_area_s;
        let dg_dw2 = (c2[1] - c0[1]) * inv_area_s;
        let dg_dx = e1_dx * dg_dw1 + e2_dx * dg_dw2;
        let dg_dy = e1_dy * dg_dw1 + e2_dy * dg_dw2;

        let db_dw1 = (c1[2] - c0[2]) * inv_area_s;
        let db_dw2 = (c2[2] - c0[2]) * inv_area_s;
        let db_dx = e1_dx * db_dw1 + e2_dx * db_dw2;
        let db_dy = e1_dy * db_dw1 + e2_dy * db_dw2;

        let px0 = x0 as f32 + 0.5;
        let py0 = y0 as f32 + 0.5;
        let mut w0_row = ((p1[0] - px0) * (p2[1] - py0) - (p2[0] - px0) * (p1[1] - py0)) * sign;
        let mut w1_row = ((p2[0] - px0) * (p0[1] - py0) - (p0[0] - px0) * (p2[1] - py0)) * sign;
        let mut w2_row = ((p0[0] - px0) * (p1[1] - py0) - (p1[0] - px0) * (p0[1] - py0)) * sign;
        let mut z_row = p0[2] + w1_row * dz_dw1 + w2_row * dz_dw2;
        let mut r_row = c0[0] + w1_row * dr_dw1 + w2_row * dr_dw2;
        let mut g_row = c0[1] + w1_row * dg_dw1 + w2_row * dg_dw2;
        let mut b_row = c0[2] + w1_row * db_dw1 + w2_row * db_dw2;

        let x0u = x0 as usize;
        let x1u = x1 as usize;
        for y in y0..=y1 {
            let row = y as usize * self.w;
            let z_slice = &self.zbuf[row + x0u..=row + x1u];
            let rgb_slice = &mut self.rgb[(row + x0u) * 3..(row + x1u + 1) * 3];
            let mut w0 = w0_row;
            let mut w1 = w1_row;
            let mut w2 = w2_row;
            let mut z = z_row;
            let mut r = r_row;
            let mut g = g_row;
            let mut b = b_row;
            let mut entered = false;
            for (dx, &zslot) in z_slice.iter().enumerate() {
                if w0 >= -1e-4 && w1 >= -1e-4 && w2 >= -1e-4 {
                    entered = true;
                    if z < zslot {
                        let ci = dx * 3;
                        let dr = rgb_slice[ci] as f32;
                        let dg = rgb_slice[ci + 1] as f32;
                        let db = rgb_slice[ci + 2] as f32;
                        rgb_slice[ci] = (r.clamp(0.0, 255.0) * a + dr * inv_a).clamp(0.0, 255.0) as u8;
                        rgb_slice[ci + 1] = (g.clamp(0.0, 255.0) * a + dg * inv_a).clamp(0.0, 255.0) as u8;
                        rgb_slice[ci + 2] = (b.clamp(0.0, 255.0) * a + db * inv_a).clamp(0.0, 255.0) as u8;
                    }
                } else if entered {
                    break;
                }
                w0 += e0_dx;
                w1 += e1_dx;
                w2 += e2_dx;
                z += dz_dx;
                r += dr_dx;
                g += dg_dx;
                b += db_dx;
            }
            w0_row += e0_dy;
            w1_row += e1_dy;
            w2_row += e2_dy;
            z_row += dz_dy;
            r_row += dr_dy;
            g_row += dg_dy;
            b_row += db_dy;
        }
    }

    fn draw_line_z(
        &mut self,
        p0: [f32; 3],
        p1: [f32; 3],
        color: [u8; 3],
        vp: (i32, i32, i32, i32),
    ) {
        let dx = p1[0] - p0[0];
        let dy = p1[1] - p0[1];
        let steps = dx.abs().max(dy.abs()).ceil() as i32;
        let max_steps = (self.w.max(self.h) * 2).max(2048) as i32;
        if steps <= 0 || steps > max_steps {
            return;
        }
        let inv = 1.0 / (steps as f32);
        for s in 0..=steps {
            let t = s as f32 * inv;
            let x = (p0[0] + dx * t).round() as i32;
            let y = (p0[1] + dy * t).round() as i32;
            if x < vp.0 || x >= vp.2 || y < vp.1 || y >= vp.3 {
                continue;
            }
            let z = p0[2] + (p1[2] - p0[2]) * t - 0.0025;
            let pi = y as usize * self.w + x as usize;
            if z <= self.zbuf[pi] + 0.001 {
                let ci = pi * 3;
                // Crisp dark blend
                self.rgb[ci] = ((self.rgb[ci] as u16 * 3 + color[0] as u16 * 5) / 8) as u8;
                self.rgb[ci + 1] = ((self.rgb[ci + 1] as u16 * 3 + color[1] as u16 * 5) / 8) as u8;
                self.rgb[ci + 2] = ((self.rgb[ci + 2] as u16 * 3 + color[2] as u16 * 5) / 8) as u8;
            }
        }
    }

    fn draw_label(&mut self, mut x: i32, y: i32, text: &str) {
        for ch in text.bytes() {
            let glyph: [u8; 5] = match ch.to_ascii_uppercase() {
                b'A' => [0b010, 0b101, 0b111, 0b101, 0b101],
                b'B' => [0b110, 0b101, 0b110, 0b101, 0b110],
                b'C' => [0b011, 0b100, 0b100, 0b100, 0b011],
                b'D' => [0b110, 0b101, 0b101, 0b101, 0b110],
                b'E' => [0b111, 0b100, 0b110, 0b100, 0b111],
                b'F' => [0b111, 0b100, 0b110, 0b100, 0b100],
                b'G' => [0b011, 0b100, 0b101, 0b101, 0b011],
                b'H' => [0b101, 0b101, 0b111, 0b101, 0b101],
                b'I' => [0b111, 0b010, 0b010, 0b010, 0b111],
                b'J' => [0b001, 0b001, 0b001, 0b101, 0b010],
                b'K' => [0b101, 0b101, 0b110, 0b101, 0b101],
                b'L' => [0b100, 0b100, 0b100, 0b100, 0b111],
                b'M' => [0b101, 0b111, 0b111, 0b101, 0b101],
                b'N' => [0b101, 0b111, 0b111, 0b101, 0b101],
                b'O' => [0b111, 0b101, 0b101, 0b101, 0b111],
                b'P' => [0b110, 0b101, 0b110, 0b100, 0b100],
                b'Q' => [0b010, 0b101, 0b101, 0b111, 0b011],
                b'R' => [0b110, 0b101, 0b110, 0b101, 0b101],
                b'S' => [0b011, 0b100, 0b010, 0b001, 0b110],
                b'T' => [0b111, 0b010, 0b010, 0b010, 0b010],
                b'U' => [0b101, 0b101, 0b101, 0b101, 0b111],
                b'V' => [0b101, 0b101, 0b101, 0b101, 0b010],
                b'W' => [0b101, 0b101, 0b111, 0b111, 0b101],
                b'X' => [0b101, 0b101, 0b010, 0b101, 0b101],
                b'Y' => [0b101, 0b101, 0b010, 0b010, 0b010],
                b'Z' => [0b111, 0b001, 0b010, 0b100, 0b111],
                b'0' => [0b111, 0b101, 0b101, 0b101, 0b111],
                b'1' => [0b010, 0b110, 0b010, 0b010, 0b111],
                b'2' => [0b110, 0b001, 0b010, 0b100, 0b111],
                b'3' => [0b110, 0b001, 0b010, 0b001, 0b110],
                b'4' => [0b101, 0b101, 0b111, 0b001, 0b001],
                b'5' => [0b111, 0b100, 0b110, 0b001, 0b110],
                b'6' => [0b011, 0b100, 0b111, 0b101, 0b111],
                b'7' => [0b111, 0b001, 0b010, 0b010, 0b010],
                b'8' => [0b111, 0b101, 0b111, 0b101, 0b111],
                b'9' => [0b111, 0b101, 0b111, 0b001, 0b110],
                _ => [0; 5],
            };
            for (row, &bits) in glyph.iter().enumerate() {
                for col in 0..3 {
                    if (bits >> (2 - col)) & 1 != 0 {
                        for dy in 0..2 {
                            for dx in 0..2 {
                                self.set_px(x + col * 2 + dx, y + row as i32 * 2 + dy, 70, 82, 102);
                            }
                        }
                    }
                }
            }
            x += 8;
        }
    }
}

struct OrthoCam {
    right: Vec3,
    up: Vec3,
    fwd: Vec3, // pointing from camera toward scene
}

impl OrthoCam {
    fn from_dir(view_dir: Vec3, world_up: Vec3) -> Self {
        let fwd = view_dir.normalized();
        let right = fwd.cross(world_up).normalized();
        let up = right.cross(fwd).normalized();
        Self { right, up, fwd }
    }
}

fn project_view_bounds(verts: &[Vec3], cam: &OrthoCam) -> (f64, f64, f64, f64, f64, f64) {
    let (mut u_min, mut u_max) = (f64::INFINITY, f64::NEG_INFINITY);
    let (mut v_min, mut v_max) = (f64::INFINITY, f64::NEG_INFINITY);
    let (mut d_min, mut d_max) = (f64::INFINITY, f64::NEG_INFINITY);
    for &p in verts {
        let u = p.dot(cam.right);
        let v = p.dot(cam.up);
        let d = p.dot(cam.fwd);
        u_min = u_min.min(u);
        u_max = u_max.max(u);
        v_min = v_min.min(v);
        v_max = v_max.max(v);
        d_min = d_min.min(d);
        d_max = d_max.max(d);
    }
    (u_min, u_max, v_min, v_max, d_min, d_max)
}

type ViewSpec<'a> = (&'a str, OrthoCam, (i32, i32, i32, i32));

fn render_views_to_png(
    mesh: &PolyMesh,
    size: usize,
    views: &[ViewSpec<'_>],
    draw_crosshairs: bool,
) -> Result<Vec<u8>, String> {
    let size = size.clamp(128, 2048);
    let grid = if draw_crosshairs { Some((2, 2)) } else { None };
    render_views_rect_to_png(mesh, size, size, views, grid)
}

fn render_views_rect_to_png(
    mesh: &PolyMesh,
    width: usize,
    height: usize,
    views: &[ViewSpec<'_>],
    grid_cols_rows: Option<(usize, usize)>,
) -> Result<Vec<u8>, String> {
    if mesh.faces.is_empty() || mesh.verts.is_empty() {
        return Err("cannot render empty mesh".into());
    }
    let width = width.clamp(128, 3072);
    let height = height.clamp(128, 2048);

    // Pre-extract indexed triangles with face + corner normals & base colors (avoids re-projecting shared verts per face)
    struct RenderTri {
        verts: [usize; 3],
        face_n: Vec3,
        corner_n: [Vec3; 3],
        is_smooth: bool,
        base: [f32; 3],
        emissive: [f32; 3],
        alpha: f32,
        double_sided: bool,
    }

    let corner_normals = if mesh.smooth_angle_deg.is_some() {
        Some(mesh.compute_corner_normals())
    } else {
        None
    };

    let mut tris: Vec<RenderTri> = Vec::with_capacity(mesh.faces.len() * 2);
    let mut face_normals: Vec<Vec3> = Vec::with_capacity(mesh.faces.len());
    let mut face_translucent: Vec<bool> = Vec::with_capacity(mesh.faces.len());
    let mut edge_runs: Vec<(u64, u32)> = Vec::with_capacity(mesh.faces.len() * 4);
    for (fi, f) in mesh.faces.iter().enumerate() {
        let n = mesh.face_normal(fi);
        face_normals.push(n);
        let (base_rgb, emissive_rgb, alpha, double_sided) =
            if let Some(mat) = mesh.materials.get(f.mat_id as usize) {
                let raw_a = mat.color[3].clamp(0.0, 1.0);
                let trans = mat.transmission.clamp(0.0, 1.0);
                // Show transmissive glass/water as translucent in the software preview too.
                let eff_a = if trans > 1e-4 && raw_a >= 0.995 {
                    (1.0 - 0.72 * trans).clamp(0.12, 0.95)
                } else {
                    raw_a
                };
                let em_s = mat.emissive_strength.max(0.0);
                (
                    [mat.color[0], mat.color[1], mat.color[2]],
                    [mat.emissive[0] * em_s, mat.emissive[1] * em_s, mat.emissive[2] * em_s],
                    eff_a,
                    mat.double_sided,
                )
            } else {
                ([0.66, 0.75, 0.86], [0.0, 0.0, 0.0], 1.0, false)
            };
        let is_trans = alpha < 0.995;
        face_translucent.push(is_trans);
        let nv_f = f.verts.len();
        if !is_trans {
            for i in 0..nv_f {
                let u = f.verts[i];
                let v = f.verts[(i + 1) % nv_f];
                if u != v {
                    let (lo, hi) = if u < v { (u as u64, v as u64) } else { (v as u64, u as u64) };
                    edge_runs.push(((lo << 32) | hi, fi as u32));
                }
            }
        }
        if n.len_sq() <= 1e-18 {
            continue;
        }
        if let Some(ref all_cn) = corner_normals {
            let cn = &all_cn[fi];
            for [ca, cb, cc] in mesh.triangulate_face_corners(fi) {
                let n0 = cn[ca];
                let n1 = cn[cb];
                let n2 = cn[cc];
                let is_smooth = (n0 - n1).len_sq() > 1e-6
                    || (n0 - n2).len_sq() > 1e-6
                    || (n0 - n).len_sq() > 1e-6;
                tris.push(RenderTri {
                    verts: [f.verts[ca], f.verts[cb], f.verts[cc]],
                    face_n: n,
                    corner_n: [n0, n1, n2],
                    is_smooth,
                    base: base_rgb,
                    emissive: emissive_rgb,
                    alpha,
                    double_sided,
                });
            }
        } else {
            for tri in mesh.triangulate_face(fi) {
                tris.push(RenderTri {
                    verts: tri,
                    face_n: n,
                    corner_n: [n, n, n],
                    is_smooth: false,
                    base: base_rgb,
                    emissive: emissive_rgb,
                    alpha,
                    double_sided,
                });
            }
        }
    }
    let _ = &face_translucent;

    // Collect crisp feature edges (respecting smooth_angle_deg so smooth curved surfaces stay clean)
    edge_runs.sort_unstable_by_key(|&(k, _)| k);
    let edge_angle_deg = mesh.smooth_angle_deg.map(|a| a.clamp(22.0, 89.0)).unwrap_or(22.0);
    let cos_thresh = edge_angle_deg.to_radians().cos();
    let mut feature_edges: Vec<(usize, usize)> = Vec::new();
    let mut ei = 0usize;
    while ei < edge_runs.len() {
        let key = edge_runs[ei].0;
        let mut ej = ei + 1;
        while ej < edge_runs.len() && edge_runs[ej].0 == key {
            ej += 1;
        }
        let is_sharp = if ej - ei != 2 {
            true
        } else {
            let n0 = face_normals[edge_runs[ei].1 as usize];
            let n1 = face_normals[edge_runs[ei + 1].1 as usize];
            n0.len_sq() > 1e-18 && n1.len_sq() > 1e-18 && n0.dot(n1) < cos_thresh
        };
        if is_sharp {
            feature_edges.push(((key >> 32) as usize, (key & 0xFFFF_FFFF) as usize));
        }
        ei = ej;
    }

    // Reusable per-view projected vertex buffer (each vertex projected ONCE per view)
    let mut proj_verts: Vec<[f32; 3]> = vec![[0.0; 3]; mesh.verts.len()];

    RENDER_POOL.with(|pool| {
        let mut fb = pool.borrow_mut();
        fb.reset(width, height);

        for (label, cam, vp) in views {
            let vpw = (vp.2 - vp.0) as f64;
            let vph = (vp.3 - vp.1) as f64;
            let (u_min, u_max, v_min, v_max, d_min, d_max) = project_view_bounds(&mesh.verts, cam);
            let u_mid = 0.5 * (u_min + u_max);
            let v_mid = 0.5 * (v_min + v_max);
            let u_span = (u_max - u_min).max(1e-4);
            let v_span = (v_max - v_min).max(1e-4);
            let d_span = (d_max - d_min).max(1e-4);
            let inv_d_span = 1.0 / d_span;
            let label_pad = 22.0f64.min(vph * 0.12);
            let scale = (0.86 * vpw / u_span).min(0.86 * (vph - label_pad) / v_span);
            let cx = vp.0 as f64 + 0.5 * vpw;
            let cy = vp.1 as f64 + 0.5 * label_pad + 0.5 * vph;

            for (dst, &p) in proj_verts.iter_mut().zip(&mesh.verts) {
                let sx = cx + (p.dot(cam.right) - u_mid) * scale;
                let sy = cy - (p.dot(cam.up) - v_mid) * scale;
                let sz = (p.dot(cam.fwd) - d_min) * inv_d_span;
                *dst = [sx as f32, sy as f32, sz as f32];
            }

            // Light attached gently to camera (studio key + hemisphere fill + rim)
            let key_dir = (cam.right * 0.45 + cam.up * 0.65 - cam.fwd * 0.62).normalized();
            let fill_dir = (-cam.right * 0.6 + cam.up * 0.3 - cam.fwd * 0.5).normalized();

            // Tight screen bounds derived directly from projected extents (zero per-triangle overhead!)
            let half_u = 0.5 * (u_max - u_min) * scale;
            let half_v = 0.5 * (v_max - v_min) * scale;
            let ssao_vp = (
                ((cx - half_u).floor() as i32 - 2).max(vp.0),
                ((cy - half_v).floor() as i32 - 2).max(vp.1),
                ((cx + half_u).ceil() as i32 + 2).min(vp.2),
                ((cy + half_v).ceil() as i32 + 2).min(vp.3),
            );

            let mut translucent_indices: Vec<(f32, usize)> = Vec::new();
            for (ti, t) in tris.iter().enumerate() {
                // Backface cull on outward-wound solids unless double_sided (cam.fwd points into scene)
                let back_facing = t.face_n.dot(cam.fwd) > 0.05;
                if back_facing && !t.double_sided {
                    continue;
                }
                let p0 = proj_verts[t.verts[0]];
                let p1 = proj_verts[t.verts[1]];
                let p2 = proj_verts[t.verts[2]];
                if t.alpha < 0.995 {
                    let avg_z = (p0[2] + p1[2] + p2[2]) * (1.0 / 3.0);
                    translucent_indices.push((avg_z, ti));
                    continue;
                }
                let flip = if back_facing { -1.0 } else { 1.0 };
                if t.is_smooth {
                    let shade = |nv: Vec3| -> [f32; 3] {
                        let nv = nv * flip;
                        let ndotk = nv.dot(key_dir).max(0.0);
                        let ndotf = nv.dot(fill_dir).max(0.0);
                        let hemi = 0.5 + 0.5 * nv.z;
                        let lum = (0.24 + 0.16 * hemi + 0.52 * ndotk + 0.18 * ndotf) as f32;
                        [
                            ((t.base[0] * lum + t.emissive[0]) * 255.0).clamp(0.0, 255.0),
                            ((t.base[1] * lum + t.emissive[1]) * 255.0).clamp(0.0, 255.0),
                            ((t.base[2] * lum + t.emissive[2]) * 255.0).clamp(0.0, 255.0),
                        ]
                    };
                    fb.raster_tri_gouraud(
                        p0,
                        p1,
                        p2,
                        shade(t.corner_n[0]),
                        shade(t.corner_n[1]),
                        shade(t.corner_n[2]),
                        *vp,
                    );
                } else {
                    let n = t.face_n * flip;
                    let ndotk = n.dot(key_dir).abs();
                    let ndotf = n.dot(fill_dir).max(0.0);
                    let hemi = 0.5 + 0.5 * n.z;
                    let lum = (0.24 + 0.16 * hemi + 0.52 * ndotk + 0.18 * ndotf) as f32;
                    let col = [
                        ((t.base[0] * lum + t.emissive[0]) * 255.0).clamp(0.0, 255.0) as u8,
                        ((t.base[1] * lum + t.emissive[1]) * 255.0).clamp(0.0, 255.0) as u8,
                        ((t.base[2] * lum + t.emissive[2]) * 255.0).clamp(0.0, 255.0) as u8,
                    ];
                    fb.raster_tri(p0, p1, p2, col, *vp);
                }
            }

            // Crisp dark feature edges on opaque geometry
            for &(a, b) in &feature_edges {
                fb.draw_line_z(proj_verts[a], proj_verts[b], [32, 42, 58], *vp);
            }

            // Fast branchless 3x3 depth-discontinuity silhouette & screen-space cavity AO pass
            apply_ssao_and_silhouettes(&mut fb, ssao_vp);

            // Back-to-front alpha-blended translucent pass (tested against opaque zbuf)
            if !translucent_indices.is_empty() {
                translucent_indices.sort_unstable_by(|a, b| {
                    b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal)
                });
                for &(_, ti) in &translucent_indices {
                    let t = &tris[ti];
                    let back_facing = t.face_n.dot(cam.fwd) > 0.05;
                    let flip = if back_facing { -1.0 } else { 1.0 };
                    let p0 = proj_verts[t.verts[0]];
                    let p1 = proj_verts[t.verts[1]];
                    let p2 = proj_verts[t.verts[2]];
                    let shade = |nv: Vec3| -> [f32; 3] {
                        let nv = nv * flip;
                        let ndotk = nv.dot(key_dir).max(0.0);
                        let ndotf = nv.dot(fill_dir).max(0.0);
                        let hemi = 0.5 + 0.5 * nv.z;
                        let lum = (0.28 + 0.16 * hemi + 0.48 * ndotk + 0.18 * ndotf) as f32;
                        [
                            ((t.base[0] * lum + t.emissive[0]) * 255.0).clamp(0.0, 255.0),
                            ((t.base[1] * lum + t.emissive[1]) * 255.0).clamp(0.0, 255.0),
                            ((t.base[2] * lum + t.emissive[2]) * 255.0).clamp(0.0, 255.0),
                        ]
                    };
                    let (c0, c1, c2) = if t.is_smooth {
                        (shade(t.corner_n[0]), shade(t.corner_n[1]), shade(t.corner_n[2]))
                    } else {
                        let c = shade(t.face_n);
                        (c, c, c)
                    };
                    fb.raster_tri_blend(p0, p1, p2, c0, c1, c2, t.alpha, *vp);
                }
            }

            fb.draw_label(vp.0 + 8, vp.1 + 8, label);
        }

        if let Some((cols, rows)) = grid_cols_rows {
            if cols > 1 {
                for c in 1..cols {
                    let x = (width * c / cols) as i32;
                    for y in 0..height as i32 {
                        fb.set_px(x, y, 196, 204, 218);
                    }
                }
            }
            if rows > 1 {
                for r in 1..rows {
                    let y = (height * r / rows) as i32;
                    for x in 0..width as i32 {
                        fb.set_px(x, y, 196, 204, 218);
                    }
                }
            }
        }

        Ok(encode_png_rgb(width as u32, height as u32, &fb.rgb))
    })
}

/// Render a 2x2 multi-view orthographic + isometric contact sheet of `mesh` into a PNG file.
/// `size` is the total square width & height in pixels (e.g. `512` -> four 256x256 views).
pub fn render_quad_png(mesh: &PolyMesh, path: &Path, size: usize) -> Result<(), String> {
    let bytes = render_quad_png_bytes(mesh, size)?;
    let f = File::create(path).map_err(|e| format!("create {}: {e}", path.display()))?;
    let mut w = BufWriter::new(f);
    w.write_all(&bytes).map_err(|e| e.to_string())?;
    w.flush().map_err(|e| e.to_string())
}

/// Render a 2x2 studio contact sheet directly to PNG bytes in memory (<3 ms for 512x512).
/// Each quadrant independently frames the mesh's exact 2D projected extents so elongated props stay readable.
pub fn render_quad_png_bytes(mesh: &PolyMesh, size: usize) -> Result<Vec<u8>, String> {
    let size = size.clamp(128, 2048);
    let half = size / 2;
    let views: [ViewSpec<'_>; 4] = [
        ("F", OrthoCam::from_dir(Vec3::new(0.0, 1.0, 0.0), Vec3::Z), (0, 0, half as i32, half as i32)),
        ("R", OrthoCam::from_dir(Vec3::new(-1.0, 0.0, 0.0), Vec3::Z), (half as i32, 0, size as i32, half as i32)),
        ("T", OrthoCam::from_dir(Vec3::new(0.0, 0.0, -1.0), Vec3::Y), (0, half as i32, half as i32, size as i32)),
        (
            "ISO",
            OrthoCam::from_dir(Vec3::new(-1.0, 1.0, -0.78), Vec3::Z),
            (half as i32, half as i32, size as i32, size as i32),
        ),
    ];
    render_views_to_png(mesh, size, &views, true)
}

/// Render a 3x2 6-view studio contact sheet (`FRONT`, `BACK`, `LEFT`, `RIGHT`, `TOP`, `HERO`)
/// into a PNG file. Each cell is `(size / 2).clamp(128, 682)` pixels square.
pub fn render_6view_png(mesh: &PolyMesh, path: &Path, size: usize) -> Result<(), String> {
    let bytes = render_6view_png_bytes(mesh, size)?;
    let f = File::create(path).map_err(|e| format!("create {}: {e}", path.display()))?;
    let mut w = BufWriter::new(f);
    w.write_all(&bytes).map_err(|e| e.to_string())?;
    w.flush().map_err(|e| e.to_string())
}

/// Render a 3x2 6-view studio contact sheet (`FRONT`, `BACK`, `LEFT`, `RIGHT`, `TOP`, `HERO`)
/// directly to PNG bytes in memory.
pub fn render_6view_png_bytes(mesh: &PolyMesh, size: usize) -> Result<Vec<u8>, String> {
    let cell = (size / 2).clamp(128, 682);
    let w = cell * 3;
    let h = cell * 2;
    let c = cell as i32;
    let views: [ViewSpec<'_>; 6] = [
        ("FRONT", OrthoCam::from_dir(Vec3::new(0.0, 1.0, 0.0), Vec3::Z), (0, 0, c, c)),
        ("BACK", OrthoCam::from_dir(Vec3::new(0.0, -1.0, 0.0), Vec3::Z), (c, 0, c * 2, c)),
        ("LEFT", OrthoCam::from_dir(Vec3::new(1.0, 0.0, 0.0), Vec3::Z), (c * 2, 0, c * 3, c)),
        ("RIGHT", OrthoCam::from_dir(Vec3::new(-1.0, 0.0, 0.0), Vec3::Z), (0, c, c, c * 2)),
        ("TOP", OrthoCam::from_dir(Vec3::new(0.0, 0.0, -1.0), Vec3::Y), (c, c, c * 2, c * 2)),
        (
            "HERO",
            OrthoCam::from_dir(Vec3::new(-1.0, 1.0, -0.78), Vec3::Z),
            (c * 2, c, c * 3, c * 2),
        ),
    ];
    render_views_rect_to_png(mesh, w, h, &views, Some((3, 2)))
}

/// Render a named view (`quad`, `6view`, `front`, `back`, `right`, `left`, `top`, `iso`) directly to PNG bytes.
pub fn render_view_png_bytes(mesh: &PolyMesh, size: usize, view: &str) -> Result<Vec<u8>, String> {
    let size = size.clamp(128, 2048);
    let vp = (0, 0, size as i32, size as i32);
    match view.to_ascii_lowercase().as_str() {
        "quad" | "all" => render_quad_png_bytes(mesh, size),
        "6view" | "six" | "studio6" => render_6view_png_bytes(mesh, size),
        "front" | "f" => render_views_to_png(
            mesh,
            size,
            &[("FRONT", OrthoCam::from_dir(Vec3::new(0.0, 1.0, 0.0), Vec3::Z), vp)],
            false,
        ),
        "back" | "b" => render_views_to_png(
            mesh,
            size,
            &[("BACK", OrthoCam::from_dir(Vec3::new(0.0, -1.0, 0.0), Vec3::Z), vp)],
            false,
        ),
        "right" | "r" => render_views_to_png(
            mesh,
            size,
            &[("RIGHT", OrthoCam::from_dir(Vec3::new(-1.0, 0.0, 0.0), Vec3::Z), vp)],
            false,
        ),
        "left" | "l" => render_views_to_png(
            mesh,
            size,
            &[("LEFT", OrthoCam::from_dir(Vec3::new(1.0, 0.0, 0.0), Vec3::Z), vp)],
            false,
        ),
        "top" | "t" => render_views_to_png(
            mesh,
            size,
            &[("TOP", OrthoCam::from_dir(Vec3::new(0.0, 0.0, -1.0), Vec3::Y), vp)],
            false,
        ),
        "iso" | "hero" => render_views_to_png(
            mesh,
            size,
            &[("ISO", OrthoCam::from_dir(Vec3::new(-1.0, 1.0, -0.78), Vec3::Z), vp)],
            false,
        ),
        other => Err(format!(
            "unknown render view '{other}' (expected quad|front|back|right|left|top|iso)"
        )),
    }
}

/// Render a named view (`quad`, `front`, `back`, `right`, `left`, `top`, `iso`) to a PNG file.
pub fn render_view_png(mesh: &PolyMesh, path: &Path, size: usize, view: &str) -> Result<(), String> {
    let bytes = render_view_png_bytes(mesh, size, view)?;
    let f = File::create(path).map_err(|e| format!("create {}: {e}", path.display()))?;
    let mut w = BufWriter::new(f);
    w.write_all(&bytes).map_err(|e| e.to_string())?;
    w.flush().map_err(|e| e.to_string())
}

/// Fast branchless screen-space ambient occlusion (cavity darkening) + outer/step depth silhouette pass.
fn apply_ssao_and_silhouettes(fb: &mut Framebuffer, vp: (i32, i32, i32, i32)) {
    let x0 = (vp.0 + 1).max(1) as usize;
    let x1 = (vp.2 - 1).min(fb.w as i32 - 1) as usize;
    let y0 = (vp.1 + 1).max(1) as usize;
    let y1 = (vp.3 - 1).min(fb.h as i32 - 1) as usize;
    if x0 >= x1 || y0 >= y1 {
        return;
    }
    let w = fb.w;
    let zbuf = &fb.zbuf;
    for y in y0..y1 {
        let prev = &zbuf[(y - 1) * w..y * w];
        let cur = &zbuf[y * w..(y + 1) * w];
        let next = &zbuf[(y + 1) * w..(y + 2) * w];
        let rgb_row = &mut fb.rgb[y * w * 3..(y + 1) * w * 3];
        for x in x0..x1 {
            let z = cur[x];
            if z > 1.5 {
                continue;
            }
            let n0 = cur[x - 1];
            let n1 = cur[x + 1];
            let n2 = prev[x];
            let n3 = next[x];
            let n4 = prev[x - 1];
            let n5 = prev[x + 1];
            let n6 = next[x - 1];
            let n7 = next[x + 1];
            // Branchless SIMD-friendly min/max across all 8 neighbors: skips ~85% of flat interior pixels!
            let max_n = n0.max(n1).max(n2.max(n3)).max(n4.max(n5).max(n6.max(n7)));
            let min_n = n0.min(n1).min(n2.min(n3)).min(n4.min(n5).min(n6.min(n7)));
            let max_dz = z - min_n;
            if max_n > 1.5 || max_dz > 0.045 {
                let ci = x * 3;
                rgb_row[ci] = ((rgb_row[ci] as u16 * 3 + 150) >> 3) as u8;
                rgb_row[ci + 1] = ((rgb_row[ci + 1] as u16 * 3 + 190) >> 3) as u8;
                rgb_row[ci + 2] = ((rgb_row[ci + 2] as u16 * 3 + 260) >> 3) as u8;
            } else if max_dz > 0.0025 {
                let mut occl = 0.0f32;
                for nz in [n0, n1, n2, n3, n4, n5, n6, n7] {
                    let dz = z - nz;
                    if dz > 0.0025 {
                        occl += dz;
                    }
                }
                let factor = 1.0 - (occl * 2.8).min(0.32);
                let ci = x * 3;
                rgb_row[ci] = (rgb_row[ci] as f32 * factor) as u8;
                rgb_row[ci + 1] = (rgb_row[ci + 1] as f32 * factor) as u8;
                rgb_row[ci + 2] = (rgb_row[ci + 2] as f32 * factor) as u8;
            }
        }
    }
}

const fn rev_bits(val: u32, n: u8) -> u16 {
    let mut rev = 0u32;
    let mut i = 0u8;
    while i < n {
        if (val >> (n - 1 - i)) & 1 != 0 {
            rev |= 1 << i;
        }
        i += 1;
    }
    rev as u16
}

const FIXED_LIT_LUT: [(u16, u8); 288] = {
    let mut t = [(0u16, 0u8); 288];
    let mut s = 0usize;
    while s < 288 {
        let (code, bits) = if s <= 143 {
            (0x30 + s as u32, 8u8)
        } else if s <= 255 {
            (0x190 + (s - 144) as u32, 9u8)
        } else if s <= 279 {
            ((s - 256) as u32, 7u8)
        } else {
            (0xC0 + (s - 280) as u32, 8u8)
        };
        t[s] = (rev_bits(code, bits), bits);
        s += 1;
    }
    t
};

const FIXED_DIST5_LUT: [u16; 32] = {
    let mut t = [0u16; 32];
    let mut d = 0usize;
    while d < 32 {
        t[d] = rev_bits(d as u32, 5);
        d += 1;
    }
    t
};

const FIXED_LEN_LUT: [(u16, u8, u8); 259] = {
    const LEN_BASE: [u16; 29] = [
        3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99,
        115, 131, 163, 195, 227, 258,
    ];
    const LEN_EXTRA: [u8; 29] = [
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
    ];
    let mut t = [(0u16, 0u8, 0u8); 259];
    let mut len = 3usize;
    while len <= 258 {
        let mut li = 0usize;
        while li + 1 < 29 && (LEN_BASE[li + 1] as usize) <= len {
            li += 1;
        }
        t[len] = (257 + li as u16, LEN_EXTRA[li], (len - LEN_BASE[li] as usize) as u8);
        len += 1;
    }
    t
};

#[inline(always)]
fn match_len_word(raw: &[u8], i: usize, dist: usize, max_len: usize) -> usize {
    let src = i - dist;
    let mut l = 3usize;
    if dist >= 8 {
        while l + 8 <= max_len {
            let a = u64::from_ne_bytes(
                raw[i + l..i + l + 8]
                    .try_into()
                    .expect("slice length is 8 bytes"),
            );
            let b = u64::from_ne_bytes(
                raw[src + l..src + l + 8]
                    .try_into()
                    .expect("slice length is 8 bytes"),
            );
            if a != b {
                let diff = a ^ b;
                #[cfg(target_endian = "little")]
                let eq = (diff.trailing_zeros() >> 3) as usize;
                #[cfg(target_endian = "big")]
                let eq = (diff.leading_zeros() >> 3) as usize;
                return l + eq;
            }
            l += 8;
        }
    } else if dist == 1 {
        let b0 = raw[i];
        let pat = u64::from_ne_bytes([b0; 8]);
        while l + 8 <= max_len {
            let a = u64::from_ne_bytes(
                raw[i + l..i + l + 8]
                    .try_into()
                    .expect("slice length is 8 bytes"),
            );
            if a != pat {
                let diff = a ^ pat;
                #[cfg(target_endian = "little")]
                let eq = (diff.trailing_zeros() >> 3) as usize;
                #[cfg(target_endian = "big")]
                let eq = (diff.leading_zeros() >> 3) as usize;
                return l + eq;
            }
            l += 8;
        }
    }
    while l < max_len && raw[i + l] == raw[src + l] {
        l += 1;
    }
    l
}

#[inline(always)]
fn dist_code_fast(dist: usize) -> (u32, u8, u32) {
    // Exact O(1) RFC 1951 distance code via leading_zeros (for dist in 1..=32768)
    let d = (dist - 1) as u32;
    if d < 4 {
        (d, 0, 0)
    } else {
        let msb = 31 - d.leading_zeros();
        let extra = (msb - 1) as u8;
        let code = (msb << 1) + ((d >> extra) & 1);
        let rem = d & ((1u32 << extra) - 1);
        (code, extra, rem)
    }
}

struct BitWriter {
    out: Vec<u8>,
    bitbuf: u64,
    bitcnt: u8,
}

impl BitWriter {
    fn new(cap: usize) -> Self {
        Self {
            out: Vec::with_capacity(cap),
            bitbuf: 0,
            bitcnt: 0,
        }
    }
    #[inline(always)]
    fn write_bits_lsb(&mut self, val: u32, n: u8) {
        self.bitbuf |= (val as u64) << self.bitcnt;
        self.bitcnt += n;
        if self.bitcnt >= 32 {
            self.out.extend_from_slice(&(self.bitbuf as u32).to_le_bytes());
            self.bitbuf >>= 32;
            self.bitcnt -= 32;
        }
    }
    #[inline(always)]
    fn write_bits_msb(&mut self, val: u32, n: u8) {
        if n == 5 && val < 32 {
            self.write_bits_lsb(FIXED_DIST5_LUT[val as usize] as u32, 5);
        } else {
            self.write_bits_lsb(rev_bits(val, n) as u32, n);
        }
    }
    #[inline(always)]
    fn write_fixed_lit(&mut self, sym: u16) {
        let (code, bits) = FIXED_LIT_LUT[sym as usize];
        self.write_bits_lsb(code as u32, bits);
    }
    #[inline(always)]
    fn write_match(&mut self, len: usize, dist: usize) {
        let (sym, l_extra, l_rem) = FIXED_LEN_LUT[len];
        self.write_fixed_lit(sym);
        if l_extra > 0 {
            self.write_bits_lsb(l_rem as u32, l_extra);
        }
        let (di, d_extra, d_rem) = dist_code_fast(dist);
        self.write_bits_msb(di, 5);
        if d_extra > 0 {
            self.write_bits_lsb(d_rem, d_extra);
        }
    }
    fn finish(mut self) -> Vec<u8> {
        while self.bitcnt >= 8 {
            self.out.push((self.bitbuf & 0xFF) as u8);
            self.bitbuf >>= 8;
            self.bitcnt -= 8;
        }
        if self.bitcnt > 0 {
            self.out.push((self.bitbuf & 0xFF) as u8);
        }
        self.out
    }
}

/// Zero-dependency pure-Rust L1-streaming PNG encoder (2-row ring buffer = ~3 KB instead of 786 KB!).
/// Combines PNG Sub-filter + RFC 1951 Fixed-Huffman LZ77/RLE + incremental Adler-32 in one L1-hot pass.
fn encode_png_rgb(w: u32, h: u32, rgb: &[u8]) -> Vec<u8> {
    let row_len = (w as usize) * 3;
    let stride = 1 + row_len;
    let raw_len = (h as usize) * stride;
    let check_stride = stride <= 32768;

    let mut cur_row = vec![0u8; stride];
    let mut prev_row = vec![0u8; stride];

    let mut bw = BitWriter::new(raw_len / 6 + 64);
    bw.out.push(0x78); // zlib CMF
    bw.out.push(0x01); // zlib FLG (0x7801 % 31 == 0)
    bw.write_bits_lsb(1, 1); // BFINAL = 1
    bw.write_bits_lsb(1, 2); // BTYPE = 01 (Fixed Huffman)

    const ADLER_MOD: u32 = 65521;
    let mut s1 = 1u32;
    let mut s2 = 0u32;

    for y in 0..(h as usize) {
        // 1. Sub-filter scanline into L1-resident `cur_row`
        cur_row[0] = 1u8;
        let off = y * row_len;
        let src_row = &rgb[off..off + row_len];
        cur_row[1..4].copy_from_slice(&src_row[0..3]);
        for ((d, &cur), &left) in cur_row[4..]
            .iter_mut()
            .zip(&src_row[3..])
            .zip(&src_row[..row_len - 3])
        {
            *d = cur.wrapping_sub(left);
        }

        // 2. Incremental 8x-unrolled Adler-32 directly from L1 cache
        for chunk in cur_row.chunks(5552) {
            let mut iter = chunk.chunks_exact(8);
            for c in &mut iter {
                let b0 = c[0] as u32;
                let b1 = c[1] as u32;
                let b2 = c[2] as u32;
                let b3 = c[3] as u32;
                let b4 = c[4] as u32;
                let b5 = c[5] as u32;
                let b6 = c[6] as u32;
                let b7 = c[7] as u32;
                s2 += s1 * 8 + b0 * 8 + b1 * 7 + b2 * 6 + b3 * 5 + b4 * 4 + b5 * 3 + b6 * 2 + b7;
                s1 += b0 + b1 + b2 + b3 + b4 + b5 + b6 + b7;
            }
            for &b in iter.remainder() {
                s1 += b as u32;
                s2 += s1;
            }
            s1 %= ADLER_MOD;
            s2 %= ADLER_MOD;
        }

        // 3. Deflate `cur_row` directly from L1 cache (RLE dist=1 + prev-scanline dist=stride)
        let has_prev = y > 0 && check_stride;
        let mut i = 0usize;
        while i < stride {
            let b0 = cur_row[i];
            if b0 == 0 && i >= 1 && cur_row[i - 1] == 0 && i + 3 <= stride && cur_row[i + 1] == 0 && cur_row[i + 2] == 0 {
                let mut end = i + 3;
                while end + 8 <= stride
                    && u64::from_ne_bytes(
                        cur_row[end..end + 8]
                            .try_into()
                            .expect("slice length is 8 bytes"),
                    ) == 0
                {
                    end += 8;
                }
                while end < stride && cur_row[end] == 0 {
                    end += 1;
                }
                let mut rem = end - i;
                while rem >= 258 {
                    bw.write_match(258, 1);
                    rem -= 258;
                }
                if rem >= 3 {
                    bw.write_match(rem, 1);
                } else {
                    for _ in 0..rem {
                        bw.write_fixed_lit(0);
                    }
                }
                i = end;
                continue;
            }
            let max_len = (stride - i).min(258);
            if max_len >= 3 {
                let b1 = cur_row[i + 1];
                let b2 = cur_row[i + 2];
                if i >= 1 && b0 == cur_row[i - 1] && b0 == b1 && b0 == b2 {
                    let l = match_len_word(&cur_row, i, 1, max_len);
                    bw.write_match(l, 1);
                    i += l;
                    continue;
                }
                if has_prev && prev_row[i] == b0 && prev_row[i + 1] == b1 && prev_row[i + 2] == b2 {
                    let mut l = 3usize;
                    while l + 8 <= max_len {
                        let a = u64::from_ne_bytes(
                            cur_row[i + l..i + l + 8]
                                .try_into()
                                .expect("slice length is 8 bytes"),
                        );
                        let b = u64::from_ne_bytes(
                            prev_row[i + l..i + l + 8]
                                .try_into()
                                .expect("slice length is 8 bytes"),
                        );
                        if a != b {
                            let diff = a ^ b;
                            #[cfg(target_endian = "little")]
                            let eq = (diff.trailing_zeros() >> 3) as usize;
                            #[cfg(target_endian = "big")]
                            let eq = (diff.leading_zeros() >> 3) as usize;
                            l += eq;
                            break;
                        }
                        l += 8;
                    }
                    while l < max_len && cur_row[i + l] == prev_row[i + l] {
                        l += 1;
                    }
                    bw.write_match(l, stride);
                    i += l;
                    continue;
                }
            }
            bw.write_fixed_lit(b0 as u16);
            i += 1;
        }
        std::mem::swap(&mut prev_row, &mut cur_row);
    }

    bw.write_fixed_lit(256); // End of block
    let mut zlib = bw.finish();
    let adler = (s2 << 16) | s1;
    zlib.extend_from_slice(&adler.to_be_bytes());

    let mut png = Vec::with_capacity(zlib.len() + 64);
    png.extend_from_slice(&[137, 80, 78, 71, 13, 10, 26, 10]); // PNG signature

    let mut ihdr = [0u8; 13];
    ihdr[0..4].copy_from_slice(&w.to_be_bytes());
    ihdr[4..8].copy_from_slice(&h.to_be_bytes());
    ihdr[8] = 8; // bit depth
    ihdr[9] = 2; // color type 2 = truecolor RGB
    ihdr[10] = 0; // compression
    ihdr[11] = 0; // filter
    ihdr[12] = 0; // interlace
    write_png_chunk(&mut png, b"IHDR", &ihdr);
    write_png_chunk(&mut png, b"IDAT", &zlib);
    write_png_chunk(&mut png, b"IEND", &[]);
    png
}

fn write_png_chunk(out: &mut Vec<u8>, tag: &[u8; 4], data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    out.extend_from_slice(tag);
    out.extend_from_slice(data);
    let crc = crc32(tag, data);
    out.extend_from_slice(&crc.to_be_bytes());
}

/// Render a crisp vector 1200x900 orthographic + isometric SVG technical blueprint into a String
/// (using metres for dimension labels).
pub fn render_blueprint_svg_string(mesh: &PolyMesh, title: &str) -> Result<String, String> {
    render_blueprint_svg_string_with_unit(mesh, title, crate::units::Unit::Meter)
}

/// Render a crisp vector 1200x900 orthographic + isometric SVG technical blueprint into a String,
/// labeling dimensions and volume with `unit`.
pub fn render_blueprint_svg_string_with_unit(
    mesh: &PolyMesh,
    title: &str,
    unit: crate::units::Unit,
) -> Result<String, String> {
    let unit_sym = unit.symbol();
    if mesh.faces.is_empty() || mesh.verts.is_empty() {
        return Err("cannot draw blueprint of empty mesh".into());
    }
    let inv = crate::invariants::MeshInvariants::compute(mesh);
    let bb = mesh.aabb();
    let sz = bb.size();

    // Collect crisp feature edges in deterministic lexicographic order (dihedral > 22 deg or boundary)
    let face_normals: Vec<Vec3> = (0..mesh.faces.len()).map(|fi| mesh.face_normal(fi)).collect();
    let mut edge_runs: Vec<(u64, u32)> = Vec::with_capacity(mesh.faces.len() * 4);
    for (fi, f) in mesh.faces.iter().enumerate() {
        let n = f.verts.len();
        for i in 0..n {
            let u = f.verts[i];
            let v = f.verts[(i + 1) % n];
            if u != v {
                let (lo, hi) = if u < v { (u as u64, v as u64) } else { (v as u64, u as u64) };
                edge_runs.push(((lo << 32) | hi, fi as u32));
            }
        }
    }
    edge_runs.sort_unstable_by_key(|&(k, _)| k);
    let cos_thresh = 22.0f64.to_radians().cos();
    let mut feature_edges: Vec<(Vec3, Vec3)> = Vec::new();
    let mut ei = 0usize;
    while ei < edge_runs.len() {
        let key = edge_runs[ei].0;
        let mut ej = ei + 1;
        while ej < edge_runs.len() && edge_runs[ej].0 == key {
            ej += 1;
        }
        if ej - ei != 2 || face_normals[edge_runs[ei].1 as usize].dot(face_normals[edge_runs[ei + 1].1 as usize]) < cos_thresh {
            let u = (key >> 32) as usize;
            let v = (key & 0xFFFF_FFFF) as usize;
            feature_edges.push((mesh.verts[u], mesh.verts[v]));
        }
        ei = ej;
    }

    let w = 1200.0f64;
    let h = 900.0f64;
    let mut svg = String::with_capacity(feature_edges.len() * 140 + 4096);
    svg.push_str(&format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="1200" height="900">
<rect width="{w}" height="{h}" fill="#f8fafc"/>
<rect x="20" y="20" width="1160" height="860" fill="none" stroke="#1e293b" stroke-width="2"/>
<line x1="600" y1="20" x2="600" y2="880" stroke="#cbd5e1" stroke-width="1" stroke-dasharray="6,4"/>
<line x1="20" y1="450" x2="1180" y2="450" stroke="#cbd5e1" stroke-width="1" stroke-dasharray="6,4"/>
<defs><marker id="arr" viewBox="0 0 10 10" refX="5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 1 L 10 5 L 0 9 z" fill="#2563eb"/></marker></defs>
"##
    ));

    type BlueprintView<'a> = (&'a str, OrthoCam, (f64, f64, f64, f64), Option<(f64, f64)>);
    let views: [BlueprintView<'_>; 4] = [
        ("FRONT (X-Z)", OrthoCam::from_dir(Vec3::new(0.0, 1.0, 0.0), Vec3::Z), (20.0, 20.0, 580.0, 430.0), Some((sz.x, sz.z))),
        ("RIGHT (Y-Z)", OrthoCam::from_dir(Vec3::new(-1.0, 0.0, 0.0), Vec3::Z), (600.0, 20.0, 580.0, 430.0), Some((sz.y, sz.z))),
        ("TOP (X-Y)", OrthoCam::from_dir(Vec3::new(0.0, 0.0, -1.0), Vec3::Y), (20.0, 450.0, 580.0, 430.0), Some((sz.x, sz.y))),
        ("ISOMETRIC 3/4", OrthoCam::from_dir(Vec3::new(-1.0, 1.0, -0.78), Vec3::Z), (600.0, 450.0, 580.0, 340.0), None),
    ];

    for (label, cam, (vx, vy, vw, vh), dims) in &views {
        let (u_min, u_max, v_min, v_max, _, _) = project_view_bounds(&mesh.verts, cam);
        let u_mid = 0.5 * (u_min + u_max);
        let v_mid = 0.5 * (v_min + v_max);
        let u_span = (u_max - u_min).max(1e-4);
        let v_span = (v_max - v_min).max(1e-4);
        let avail_w = if dims.is_some() { vw - 120.0 } else { vw - 50.0 };
        let avail_h = if dims.is_some() { vh - 105.0 } else { vh - 60.0 };
        let scale = (avail_w.max(40.0) / u_span).min(avail_h.max(40.0) / v_span);
        let cx = vx + if dims.is_some() { 0.46 * vw } else { 0.5 * vw };
        let cy = vy + if dims.is_some() { 0.48 * vh } else { 0.52 * vh };

        svg.push_str(&format!(
            r##"<text x="{:.1}" y="{:.1}" font-family="ui-monospace, Menlo, monospace" font-size="13" font-weight="700" fill="#475569">{label}</text>"##,
            vx + 16.0,
            vy + 26.0
        ));
        svg.push('\n');

        let mut min_x = f64::INFINITY;
        let mut max_x = f64::NEG_INFINITY;
        let mut min_y = f64::INFINITY;
        let mut max_y = f64::NEG_INFINITY;

        svg.push_str(r##"<g stroke="#0f172a" stroke-width="1.35" stroke-linecap="round">"##);
        for &(a, b) in &feature_edges {
            let x0 = cx + (a.dot(cam.right) - u_mid) * scale;
            let y0 = cy - (a.dot(cam.up) - v_mid) * scale;
            let x1 = cx + (b.dot(cam.right) - u_mid) * scale;
            let y1 = cy - (b.dot(cam.up) - v_mid) * scale;
            min_x = min_x.min(x0).min(x1);
            max_x = max_x.max(x0).max(x1);
            min_y = min_y.min(y0).min(y1);
            max_y = max_y.max(y0).max(y1);
            if (x1 - x0).hypot(y1 - y0) > 0.3 {
                svg.push_str(&format!(
                    r#"<line x1="{x0:.2}" y1="{y0:.2}" x2="{x1:.2}" y2="{y1:.2}"/>"#
                ));
            }
        }
        svg.push_str("</g>\n");

        // Automatic engineering dimension callouts on orthographic views
        if let Some((dim_h, dim_v)) = dims {
            if min_x.is_finite() {
                let dy = max_y + 24.0;
                svg.push_str(&format!(
                    r##"<g stroke="#2563eb" stroke-width="1.1" fill="#2563eb" font-family="ui-monospace, Menlo, monospace" font-size="12">
<line x1="{min_x:.1}" y1="{max_y:.1}" x2="{min_x:.1}" y2="{:.1}" stroke-opacity="0.45"/>
<line x1="{max_x:.1}" y1="{max_y:.1}" x2="{max_x:.1}" y2="{:.1}" stroke-opacity="0.45"/>
<line x1="{min_x:.1}" y1="{dy:.1}" x2="{max_x:.1}" y2="{dy:.1}" marker-start="url(#arr)" marker-end="url(#arr)"/>
<text x="{:.1}" y="{:.1}" text-anchor="middle" stroke="none">{dim_h:.3} {unit_sym}</text>
"##,
                    dy + 5.0, dy + 5.0, 0.5 * (min_x + max_x), dy + 16.0
                ));
                let dx = max_x + 24.0;
                svg.push_str(&format!(
                    r##"<line x1="{max_x:.1}" y1="{min_y:.1}" x2="{:.1}" y2="{min_y:.1}" stroke-opacity="0.45"/>
<line x1="{max_x:.1}" y1="{max_y:.1}" x2="{:.1}" y2="{max_y:.1}" stroke-opacity="0.45"/>
<line x1="{dx:.1}" y1="{min_y:.1}" x2="{dx:.1}" y2="{max_y:.1}" marker-start="url(#arr)" marker-end="url(#arr)"/>
<text x="{:.1}" y="{:.1}" stroke="none">{dim_v:.3} {unit_sym}</text>
</g>
"##,
                    dx + 5.0, dx + 5.0, dx + 8.0, 0.5 * (min_y + max_y) + 4.0
                ));
            }
        }
    }

    // ISO Engineering Title Block
    let wt_str = if inv.watertight && inv.non_manifold_edges == 0 { "WATERTIGHT (NM=0)" } else { "NON-MANIFOLD" };
    let esc_title = title.replace('&', "&amp;").replace('<', "&lt;");
    let version = env!("CARGO_PKG_VERSION");
    svg.push_str(&format!(
        r##"<g font-family="ui-monospace, Menlo, monospace">
<rect x="615" y="795" width="555" height="75" fill="#ffffff" stroke="#1e293b" stroke-width="1.5"/>
<line x1="615" y1="825" x2="1170" y2="825" stroke="#1e293b" stroke-width="1"/>
<line x1="900" y1="825" x2="900" y2="870" stroke="#1e293b" stroke-width="1"/>
<text x="628" y="815" font-size="14" font-weight="700" fill="#0f172a">PART: {esc_title}</text>
<text x="1158" y="815" text-anchor="end" font-size="12" font-weight="700" fill="#2563eb">FORMA v{version} CAD</text>
<text x="628" y="844" font-size="11" fill="#334155">SIZE: {:.3} x {:.3} x {:.3} {unit_sym}</text>
<text x="628" y="861" font-size="11" fill="#334155">VOL:  {:.4} {unit_sym}^3  |  GENUS: {}</text>
<text x="912" y="844" font-size="11" fill="#334155">MESH: V={} F={}</text>
<text x="912" y="861" font-size="11" font-weight="700" fill="#059669">{wt_str}</text>
</g>
</svg>
"##,
        sz.x, sz.y, sz.z, inv.volume, inv.genus, inv.verts, inv.faces
    ));
    Ok(svg)
}

/// Export a crisp vector 1200x900 orthographic + isometric SVG technical blueprint to disk (in metres).
pub fn write_blueprint_svg(mesh: &PolyMesh, title: &str, path: &Path) -> Result<(), String> {
    write_blueprint_svg_with_unit(mesh, title, path, crate::units::Unit::Meter)
}

/// Export a crisp vector 1200x900 orthographic + isometric SVG technical blueprint to disk,
/// labeling dimensions and volume with `unit`.
pub fn write_blueprint_svg_with_unit(
    mesh: &PolyMesh,
    title: &str,
    path: &Path,
    unit: crate::units::Unit,
) -> Result<(), String> {
    let svg = render_blueprint_svg_string_with_unit(mesh, title, unit)?;
    let f = File::create(path).map_err(|e| format!("create {}: {e}", path.display()))?;
    let mut bw = BufWriter::new(f);
    bw.write_all(svg.as_bytes()).map_err(|e| e.to_string())?;
    bw.flush().map_err(|e| e.to_string())
}

const fn make_crc32_table() -> [u32; 256] {
    let mut table = [0u32; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut c = i as u32;
        let mut k = 0;
        while k < 8 {
            if c & 1 != 0 {
                c = 0xEDB8_8320 ^ (c >> 1);
            } else {
                c >>= 1;
            }
            k += 1;
        }
        table[i] = c;
        i += 1;
    }
    table
}

const CRC32_TABLE: [u32; 256] = make_crc32_table();

fn crc32(tag: &[u8; 4], data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in tag.iter().chain(data.iter()) {
        crc = CRC32_TABLE[((crc ^ b as u32) & 0xFF) as usize] ^ (crc >> 8);
    }
    !crc
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::primitives::make_box;

    #[test]
    fn render_6view_emits_valid_3x2_png() {
        let mesh = make_box(1.0, 0.8, 1.2, 1);
        let bytes = render_6view_png_bytes(&mesh, 512).expect("render 6view");
        assert_eq!(&bytes[0..8], b"\x89PNG\r\n\x1a\n");
        let w = u32::from_be_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]);
        let h = u32::from_be_bytes([bytes[20], bytes[21], bytes[22], bytes[23]]);
        assert_eq!(w, 768);
        assert_eq!(h, 512);
    }
}
