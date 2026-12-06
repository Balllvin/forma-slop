//! Canonical `FCMESH v1` binary mesh exporter for game-engine asset pipelines.
//!
//! Exports an evaluated `Scene` (merging all visible non-`socket_*` parts and instances,
//! extracting `socket_*` parts as named socket anchors excluded from triangles, generating
//! QEM Link-Condition LOD tiers, and optional sparse vertex/normal morph deltas) into a
//! deterministic, zero-dependency little-endian binary format (`FCMESH\0\x01`).

use crate::invariants::MeshInvariants;
use crate::math::Vec3;
use crate::mesh::{Material, PolyMesh};
use crate::ops::decimate_mesh;
use crate::scene::Scene;
use serde::Serialize;
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

/// 8-byte file magic for canonical `FCMESH v1`.
pub const FCMESH_MAGIC: [u8; 8] = *b"FCMESH\0\x01";

/// Exact packed vertex stride in bytes (`12 + 12 + 8 + 4 + 2 + 2 + 4 + 4 = 48`).
pub const FCMESH_VERTEX_BYTES: usize = 48;

/// Header flag bit 0: file contains at least one morph target.
pub const FCMESH_FLAG_HAS_MORPHS: u32 = 1 << 0;
/// Header flag bit 1: file contains at least one socket anchor.
pub const FCMESH_FLAG_HAS_SOCKETS: u32 = 1 << 1;
/// Header flag bit 2: all exported geometry passed strict watertight manifold checks (`WT=ok NM=0 B=0`).
pub const FCMESH_FLAG_STRICT_MANIFOLD_OK: u32 = 1 << 2;

/// Prefix identifying scene parts/instances that act as named socket anchors rather than rendered geometry.
pub const SOCKET_PREFIX: &str = "socket_";

/// Export options controlling LOD ratios and optional morph targets.
#[derive(Debug, Clone)]
pub struct FcMeshExportOptions<'a> {
    /// Target triangle ratios per LOD tier (ordered LOD0=MaxCartoon, LOD1=Medium, LOD2=PotatoLow).
    /// Values `>= 0.9999` keep the original mesh without decimation.
    pub lod_ratios: Vec<f32>,
    /// Optional morph targets `(name, morphed_visual_mesh)` whose vertex topology matches LOD0's source mesh.
    pub morphs: Vec<(String, &'a PolyMesh)>,
}

impl Default for FcMeshExportOptions<'_> {
    fn default() -> Self {
        Self {
            lod_ratios: vec![1.0],
            morphs: Vec::new(),
        }
    }
}

/// Summary statistics for a single exported LOD tier.
#[derive(Debug, Clone, Serialize)]
pub struct FcLodStats {
    pub ratio: f32,
    pub verts: u32,
    pub tris: u32,
}

/// Machine-readable summary returned alongside exported `FCMESH v1` bytes.
#[derive(Debug, Clone, Serialize)]
pub struct FcMeshExportStats {
    pub bytes: usize,
    pub materials: u16,
    pub sockets: u16,
    pub morphs: u16,
    pub strict_manifold_ok: bool,
    pub bounds_min: [f32; 3],
    pub bounds_max: [f32; 3],
    pub lods: Vec<FcLodStats>,
}

/// Material record stored in `FCMESH v1`.
#[derive(Debug, Clone, PartialEq)]
pub struct FcMaterial {
    pub name: String,
    pub base_color: [f32; 4],
    pub roughness: f32,
    pub metallic: f32,
    pub emissive: [f32; 3],
    pub emissive_strength: f32,
}

/// Single 48-byte packed vertex in `FCMESH v1`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FcVertex {
    pub pos: [f32; 3],
    pub normal: [f32; 3],
    pub uv: [f32; 2],
    pub color: [u8; 4],
    pub mat_id: u16,
    pub flags: u16,
    pub bone_indices: [u8; 4],
    pub bone_weights: [u8; 4],
}

/// Packed LOD level in `FCMESH v1`.
#[derive(Debug, Clone, PartialEq)]
pub struct FcLod {
    pub ratio: f32,
    pub vertices: Vec<FcVertex>,
    pub indices: Vec<u32>,
}

/// Named socket anchor extracted from a `socket_*` scene part or instance.
#[derive(Debug, Clone, PartialEq)]
pub struct FcSocket {
    pub name: String,
    pub pos: [f32; 3],
    pub rot_xyzw: [f32; 4],
    pub scale: [f32; 3],
}

/// Sparse vertex/normal morph delta referencing a LOD0 vertex index.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FcMorphDelta {
    pub vertex_index: u32,
    pub dpos: [f32; 3],
    pub dnormal: [f32; 3],
}

/// Named morph target stored in `FCMESH v1`.
#[derive(Debug, Clone, PartialEq)]
pub struct FcMorph {
    pub name: String,
    pub deltas: Vec<FcMorphDelta>,
}

/// Complete decoded `FCMESH v1` document.
#[derive(Debug, Clone, PartialEq)]
pub struct FcMeshDocument {
    pub flags: u32,
    pub bounds_min: [f32; 3],
    pub bounds_max: [f32; 3],
    pub materials: Vec<FcMaterial>,
    pub lods: Vec<FcLod>,
    pub sockets: Vec<FcSocket>,
    pub morphs: Vec<FcMorph>,
}

/// Convert Z-up Forma coordinates to Y-up meters (`[x, z, -y]`).
#[inline]
fn to_yup_f32(p: Vec3) -> [f32; 3] {
    [p.x as f32, p.z as f32, (-p.y) as f32]
}

#[inline]
fn triplanar_uv(p: Vec3, n: Vec3) -> [f32; 2] {
    let ax = n.x.abs();
    let ay = n.y.abs();
    let az = n.z.abs();
    if az >= ax && az >= ay {
        [p.x as f32, p.y as f32]
    } else if ax >= ay {
        [p.y as f32, p.z as f32]
    } else {
        [p.x as f32, p.z as f32]
    }
}

#[inline]
fn normalize_f32_unit(n: [f32; 3], fallback: [f32; 3]) -> [f32; 3] {
    for cand in [n, fallback] {
        if cand[0].is_finite() && cand[1].is_finite() && cand[2].is_finite() {
            let l2 = (cand[0] as f64) * (cand[0] as f64)
                + (cand[1] as f64) * (cand[1] as f64)
                + (cand[2] as f64) * (cand[2] as f64);
            if l2 > 1e-12 {
                let inv = 1.0 / l2.sqrt();
                return [
                    (cand[0] as f64 * inv) as f32,
                    (cand[1] as f64 * inv) as f32,
                    (cand[2] as f64 * inv) as f32,
                ];
            }
        }
    }
    [0.0, 1.0, 0.0]
}

#[inline]
fn rgba_f32_to_u8(c: [f32; 4]) -> [u8; 4] {
    [
        (c[0].clamp(0.0, 1.0) * 255.0).round() as u8,
        (c[1].clamp(0.0, 1.0) * 255.0).round() as u8,
        (c[2].clamp(0.0, 1.0) * 255.0).round() as u8,
        (c[3].clamp(0.0, 1.0) * 255.0).round() as u8,
    ]
}

/// Separate a `Scene` into its merged visible non-`socket_*` mesh, extracted `socket_*` anchors,
/// and strict watertight manifold status.
pub fn extract_scene_for_fcmesh(scene: &Scene) -> Result<(PolyMesh, Vec<FcSocket>, bool), String> {
    let scale = scene.unit.meters_per_unit();
    let mut merged: Option<PolyMesh> = None;
    let mut sockets: Vec<FcSocket> = Vec::new();
    let mut parts_all_strict = true;

    for node in scene.placed_nodes() {
        if let Some(stripped) = node.name.strip_prefix(SOCKET_PREFIX) {
            if stripped.is_empty() {
                return Err("socket part name must have a non-empty suffix after 'socket_'".into());
            }
            let world = node.world_mesh();
            let aabb = world.aabb();
            let center = if aabb.is_valid() {
                aabb.center() * scale
            } else {
                Vec3::ZERO
            };
            sockets.push(FcSocket {
                name: stripped.to_string(),
                pos: to_yup_f32(center),
                rot_xyzw: [0.0, 0.0, 0.0, 1.0],
                scale: [1.0, 1.0, 1.0],
            });
            continue;
        }

        let world = node.world_mesh();
        if let Ok(inv) = scene.get_invariants(node.name) {
            if !(inv.watertight
                && inv.non_manifold_edges == 0
                && inv.non_manifold_verts == 0
                && inv.boundary_edges == 0
                && inv.nan_verts == 0)
            {
                parts_all_strict = false;
            }
        }
        match &mut merged {
            None => merged = Some(world.into_owned()),
            Some(acc) => acc.append_mesh(world.as_ref()),
        }
    }

    let mesh = merged.ok_or_else(|| "scene has no visible non-socket geometry to export".to_string())?;
    if mesh.faces.is_empty() || mesh.verts.is_empty() {
        return Err("cannot export empty mesh to FCMESH".into());
    }

    let inv = MeshInvariants::compute(&mesh);
    let strict_ok = parts_all_strict
        && inv.watertight
        && inv.non_manifold_edges == 0
        && inv.non_manifold_verts == 0
        && inv.boundary_edges == 0
        && inv.nan_verts == 0;

    sockets.sort_by(|a, b| a.name.cmp(&b.name));
    Ok((mesh, sockets, strict_ok))
}

struct PackedLodWithSources {
    lod: FcLod,
    bounds_min: [f32; 3],
    bounds_max: [f32; 3],
    /// Source `(vert_idx, face_idx, corner_idx)` for each packed vertex (used for LOD0 morph deltas).
    sources: Vec<(usize, usize, usize)>,
}

fn pack_fcmesh_lod(mesh: &PolyMesh, ratio: f32, scale: f64) -> Result<PackedLodWithSources, String> {
    let pos_quant = 1e6 / scale.clamp(1e-12, 1.0);
    let has_mats = !mesh.materials.is_empty();
    let num_mats = if has_mats { mesh.materials.len() } else { 1 };
    let default_mat = Material::default();
    let corner_normals = mesh.compute_corner_normals();

    type WeldKey = ([i64; 3], [i64; 3], [u32; 2], u16);
    let mut cache: HashMap<WeldKey, u32> = HashMap::new();
    let mut vertices: Vec<FcVertex> = Vec::new();
    let mut indices: Vec<u32> = Vec::new();
    let mut sources: Vec<(usize, usize, usize)> = Vec::new();
    let mut bmin = [f32::INFINITY; 3];
    let mut bmax = [f32::NEG_INFINITY; 3];

    for (fi, f) in mesh.faces.iter().enumerate() {
        let raw_n = mesh.face_normal(fi);
        let mat_idx = if has_mats {
            (f.mat_id as usize).min(num_mats - 1)
        } else {
            0
        };
        let mat_id_u16 = u16::try_from(mat_idx)
            .map_err(|_| format!("material index {mat_idx} exceeds u16::MAX"))?;
        let mat = if has_mats {
            &mesh.materials[mat_idx]
        } else {
            &default_mat
        };
        let vert_color = rgba_f32_to_u8(mat.color);
        let has_face_uvs = f.uvs.len() == f.verts.len();
        let cn = &corner_normals[fi];

        for [ca, cb, cc] in mesh.triangulate_face_corners(fi) {
            let va = mesh.verts[f.verts[ca]];
            let vb = mesh.verts[f.verts[cb]];
            let vc = mesh.verts[f.verts[cc]];
            let tri_n = (vb - va).cross(vc - va).normalized();
            let fallback_n = if tri_n.len_sq() > 1e-18 {
                to_yup_f32(tri_n)
            } else {
                to_yup_f32(raw_n)
            };
            let proj_n = if raw_n.len_sq() > 1e-18 {
                raw_n
            } else if tri_n.len_sq() > 1e-18 {
                tri_n
            } else {
                cn[ca]
            };

            let mut tri_idx = [0u32; 3];
            for (slot, ci) in [ca, cb, cc].into_iter().enumerate() {
                let vi = f.verts[ci];
                let v = mesh.verts[vi] * scale;
                let p = to_yup_f32(v);
                let n = normalize_f32_unit(to_yup_f32(cn[ci]), fallback_n);
                let uv = if has_face_uvs {
                    let u = f.uvs[ci];
                    [
                        if u[0].is_finite() { u[0] } else { 0.0 },
                        if u[1].is_finite() { u[1] } else { 0.0 },
                    ]
                } else {
                    triplanar_uv(v, proj_n)
                };
                let uv_bits = |x: f32| -> u32 { if x == 0.0 { 0 } else { x.to_bits() } };
                let key: WeldKey = (
                    [
                        (p[0] as f64 * pos_quant).round() as i64,
                        (p[1] as f64 * pos_quant).round() as i64,
                        (p[2] as f64 * pos_quant).round() as i64,
                    ],
                    [
                        (n[0] as f64 * 1e4).round() as i64,
                        (n[1] as f64 * 1e4).round() as i64,
                        (n[2] as f64 * 1e4).round() as i64,
                    ],
                    [uv_bits(uv[0]), uv_bits(uv[1])],
                    mat_id_u16,
                );
                let idx = *cache.entry(key).or_insert_with(|| {
                    let id = vertices.len() as u32;
                    for k in 0..3 {
                        bmin[k] = bmin[k].min(p[k]);
                        bmax[k] = bmax[k].max(p[k]);
                    }
                    vertices.push(FcVertex {
                        pos: p,
                        normal: n,
                        uv,
                        color: vert_color,
                        mat_id: mat_id_u16,
                        flags: 0,
                        bone_indices: [0, 0, 0, 0],
                        bone_weights: [255, 0, 0, 0],
                    });
                    sources.push((vi, fi, ci));
                    id
                });
                tri_idx[slot] = idx;
            }
            if tri_idx[0] != tri_idx[1] && tri_idx[1] != tri_idx[2] && tri_idx[2] != tri_idx[0] {
                indices.extend_from_slice(&tri_idx);
            }
        }
    }

    if vertices.is_empty() || indices.is_empty() {
        return Err("cannot pack empty triangle list into FCMESH LOD".into());
    }

    Ok(PackedLodWithSources {
        lod: FcLod {
            ratio,
            vertices,
            indices,
        },
        bounds_min: bmin,
        bounds_max: bmax,
        sources,
    })
}

fn build_morph_deltas(
    name: String,
    base_mesh: &PolyMesh,
    morph_mesh: &PolyMesh,
    lod0: &PackedLodWithSources,
    scale: f64,
) -> Result<FcMorph, String> {
    if morph_mesh.verts.len() != base_mesh.verts.len() {
        return Err(format!(
            "morph '{name}' vertex count ({}) does not match base mesh vertex count ({})",
            morph_mesh.verts.len(),
            base_mesh.verts.len()
        ));
    }
    let same_faces = morph_mesh.faces.len() == base_mesh.faces.len()
        && morph_mesh
            .faces
            .iter()
            .zip(&base_mesh.faces)
            .all(|(a, b)| a.verts.len() == b.verts.len());
    let morph_cn = if same_faces {
        Some(morph_mesh.compute_corner_normals())
    } else {
        None
    };

    let mut deltas = Vec::new();
    for (v_idx, (&(vi, fi, ci), base_v)) in lod0.sources.iter().zip(&lod0.lod.vertices).enumerate() {
        let mp = to_yup_f32(morph_mesh.verts[vi] * scale);
        let dpos = [
            mp[0] - base_v.pos[0],
            mp[1] - base_v.pos[1],
            mp[2] - base_v.pos[2],
        ];
        let dnormal = if let Some(ref cn) = morph_cn {
            let mn = normalize_f32_unit(to_yup_f32(cn[fi][ci]), base_v.normal);
            [
                mn[0] - base_v.normal[0],
                mn[1] - base_v.normal[1],
                mn[2] - base_v.normal[2],
            ]
        } else {
            [0.0, 0.0, 0.0]
        };
        let dp_sq = dpos[0] * dpos[0] + dpos[1] * dpos[1] + dpos[2] * dpos[2];
        let dn_sq = dnormal[0] * dnormal[0] + dnormal[1] * dnormal[1] + dnormal[2] * dnormal[2];
        if dp_sq > 1e-12 || dn_sq > 1e-10 {
            deltas.push(FcMorphDelta {
                vertex_index: v_idx as u32,
                dpos,
                dnormal,
            });
        }
    }

    Ok(FcMorph { name, deltas })
}

/// Build an in-memory `FcMeshDocument` from a `Scene` and export options.
pub fn build_scene_fcmesh(
    scene: &Scene,
    opts: &FcMeshExportOptions<'_>,
) -> Result<FcMeshDocument, String> {
    let (base_mesh, sockets, strict_ok) = extract_scene_for_fcmesh(scene)?;
    let ratios: Vec<f32> = if opts.lod_ratios.is_empty() {
        vec![1.0]
    } else {
        opts.lod_ratios.clone()
    };
    if ratios.len() > u8::MAX as usize {
        return Err(format!("too many LOD ratios ({} > 255)", ratios.len()));
    }
    for &r in &ratios {
        if !r.is_finite() || r <= 0.0 || r > 1.0 {
            return Err(format!("invalid LOD ratio {r}: expected value in (0.0, 1.0]"));
        }
    }

    let scale = scene.unit.meters_per_unit();
    let materials: Vec<FcMaterial> = if base_mesh.materials.is_empty() {
        let d = Material::default();
        vec![FcMaterial {
            name: d.name,
            base_color: d.color,
            roughness: d.roughness,
            metallic: d.metallic,
            emissive: d.emissive,
            emissive_strength: d.emissive_strength,
        }]
    } else {
        base_mesh
            .materials
            .iter()
            .map(|m| FcMaterial {
                name: m.name.clone(),
                base_color: [
                    m.color[0].clamp(0.0, 1.0),
                    m.color[1].clamp(0.0, 1.0),
                    m.color[2].clamp(0.0, 1.0),
                    m.color[3].clamp(0.0, 1.0),
                ],
                roughness: m.roughness.clamp(0.0, 1.0),
                metallic: m.metallic.clamp(0.0, 1.0),
                emissive: [
                    m.emissive[0].max(0.0),
                    m.emissive[1].max(0.0),
                    m.emissive[2].max(0.0),
                ],
                emissive_strength: m.emissive_strength.max(0.0),
            })
            .collect()
    };

    let base_tris: usize = base_mesh
        .faces
        .iter()
        .map(|f| f.verts.len().saturating_sub(2))
        .sum();

    let mut lods: Vec<FcLod> = Vec::with_capacity(ratios.len());
    let mut lod0_packed: Option<PackedLodWithSources> = None;

    for (idx, &ratio) in ratios.iter().enumerate() {
        let packed = if ratio >= 0.9999 || base_tris <= 12 {
            pack_fcmesh_lod(&base_mesh, ratio, scale)?
        } else {
            match decimate_mesh(&base_mesh, ratio as f64, None, 0) {
                Ok(dec) if !dec.faces.is_empty() && !dec.verts.is_empty() => {
                    pack_fcmesh_lod(&dec, ratio, scale)?
                }
                _ => pack_fcmesh_lod(&base_mesh, ratio, scale)?,
            }
        };
        if idx == 0 {
            lods.push(packed.lod.clone());
            lod0_packed = Some(packed);
        } else {
            lods.push(packed.lod);
        }
    }

    let lod0 = lod0_packed.ok_or_else(|| "missing LOD0".to_string())?;
    let mut morphs: Vec<FcMorph> = Vec::with_capacity(opts.morphs.len());
    for (name, morph_mesh) in &opts.morphs {
        morphs.push(build_morph_deltas(
            name.clone(),
            &base_mesh,
            morph_mesh,
            &lod0,
            scale,
        )?);
    }

    let mut flags = 0u32;
    if !morphs.is_empty() {
        flags |= FCMESH_FLAG_HAS_MORPHS;
    }
    if !sockets.is_empty() {
        flags |= FCMESH_FLAG_HAS_SOCKETS;
    }
    if strict_ok {
        flags |= FCMESH_FLAG_STRICT_MANIFOLD_OK;
    }

    Ok(FcMeshDocument {
        flags,
        bounds_min: lod0.bounds_min,
        bounds_max: lod0.bounds_max,
        materials,
        lods,
        sockets,
        morphs,
    })
}

fn push_str_u16(out: &mut Vec<u8>, s: &str, label: &str) -> Result<(), String> {
    let bytes = s.as_bytes();
    let len = u16::try_from(bytes.len())
        .map_err(|_| format!("{label} name '{}' exceeds 65535 UTF-8 bytes", s))?;
    out.extend_from_slice(&len.to_le_bytes());
    out.extend_from_slice(bytes);
    Ok(())
}

/// Serialize an `FcMeshDocument` into canonical `FCMESH v1` little-endian bytes.
pub fn encode_fcmesh_bytes(doc: &FcMeshDocument) -> Result<Vec<u8>, String> {
    let mat_count = u16::try_from(doc.materials.len())
        .map_err(|_| format!("material_count {} exceeds u16::MAX", doc.materials.len()))?;
    let lod_count = u8::try_from(doc.lods.len())
        .map_err(|_| format!("lod_count {} exceeds u8::MAX", doc.lods.len()))?;
    let socket_count = u16::try_from(doc.sockets.len())
        .map_err(|_| format!("socket_count {} exceeds u16::MAX", doc.sockets.len()))?;
    let morph_count = u16::try_from(doc.morphs.len())
        .map_err(|_| format!("morph_count {} exceeds u16::MAX", doc.morphs.len()))?;

    let est_size: usize = 64
        + doc.materials.len() * 64
        + doc
            .lods
            .iter()
            .map(|l| 12 + l.vertices.len() * FCMESH_VERTEX_BYTES + l.indices.len() * 4)
            .sum::<usize>()
        + doc.sockets.len() * 64
        + doc
            .morphs
            .iter()
            .map(|m| 16 + m.deltas.len() * 28)
            .sum::<usize>();
    let mut out = Vec::with_capacity(est_size);

    // Header (44 bytes)
    out.extend_from_slice(&FCMESH_MAGIC);
    out.extend_from_slice(&doc.flags.to_le_bytes());
    for c in doc.bounds_min {
        out.extend_from_slice(&c.to_le_bytes());
    }
    for c in doc.bounds_max {
        out.extend_from_slice(&c.to_le_bytes());
    }
    out.extend_from_slice(&mat_count.to_le_bytes());
    out.push(lod_count);
    out.extend_from_slice(&socket_count.to_le_bytes());
    out.extend_from_slice(&morph_count.to_le_bytes());
    out.push(0u8); // reserved

    // Materials
    for m in &doc.materials {
        push_str_u16(&mut out, &m.name, "material")?;
        for c in m.base_color {
            out.extend_from_slice(&c.to_le_bytes());
        }
        out.extend_from_slice(&m.roughness.to_le_bytes());
        out.extend_from_slice(&m.metallic.to_le_bytes());
        for c in m.emissive {
            out.extend_from_slice(&c.to_le_bytes());
        }
        out.extend_from_slice(&m.emissive_strength.to_le_bytes());
    }

    // LODs
    for lod in &doc.lods {
        let v_count = u32::try_from(lod.vertices.len())
            .map_err(|_| format!("vertex_count {} exceeds u32::MAX", lod.vertices.len()))?;
        let i_count = u32::try_from(lod.indices.len())
            .map_err(|_| format!("index_count {} exceeds u32::MAX", lod.indices.len()))?;
        out.extend_from_slice(&lod.ratio.to_le_bytes());
        out.extend_from_slice(&v_count.to_le_bytes());
        out.extend_from_slice(&i_count.to_le_bytes());
        for v in &lod.vertices {
            for c in v.pos {
                out.extend_from_slice(&c.to_le_bytes());
            }
            for c in v.normal {
                out.extend_from_slice(&c.to_le_bytes());
            }
            for c in v.uv {
                out.extend_from_slice(&c.to_le_bytes());
            }
            out.extend_from_slice(&v.color);
            out.extend_from_slice(&v.mat_id.to_le_bytes());
            out.extend_from_slice(&v.flags.to_le_bytes());
            out.extend_from_slice(&v.bone_indices);
            out.extend_from_slice(&v.bone_weights);
        }
        for &ix in &lod.indices {
            out.extend_from_slice(&ix.to_le_bytes());
        }
    }

    // Sockets
    for s in &doc.sockets {
        push_str_u16(&mut out, &s.name, "socket")?;
        for c in s.pos {
            out.extend_from_slice(&c.to_le_bytes());
        }
        for c in s.rot_xyzw {
            out.extend_from_slice(&c.to_le_bytes());
        }
        for c in s.scale {
            out.extend_from_slice(&c.to_le_bytes());
        }
    }

    // Morphs
    for m in &doc.morphs {
        push_str_u16(&mut out, &m.name, "morph")?;
        let d_count = u32::try_from(m.deltas.len())
            .map_err(|_| format!("delta_count {} exceeds u32::MAX", m.deltas.len()))?;
        out.extend_from_slice(&d_count.to_le_bytes());
        for d in &m.deltas {
            out.extend_from_slice(&d.vertex_index.to_le_bytes());
            for c in d.dpos {
                out.extend_from_slice(&c.to_le_bytes());
            }
            for c in d.dnormal {
                out.extend_from_slice(&c.to_le_bytes());
            }
        }
    }

    Ok(out)
}

/// Export a `Scene` to in-memory `FCMESH v1` bytes and return its summary statistics.
pub fn write_scene_fcmesh_bytes(
    scene: &Scene,
    opts: &FcMeshExportOptions<'_>,
) -> Result<(Vec<u8>, FcMeshExportStats), String> {
    let doc = build_scene_fcmesh(scene, opts)?;
    let bytes = encode_fcmesh_bytes(&doc)?;
    let stats = FcMeshExportStats {
        bytes: bytes.len(),
        materials: doc.materials.len() as u16,
        sockets: doc.sockets.len() as u16,
        morphs: doc.morphs.len() as u16,
        strict_manifold_ok: (doc.flags & FCMESH_FLAG_STRICT_MANIFOLD_OK) != 0,
        bounds_min: doc.bounds_min,
        bounds_max: doc.bounds_max,
        lods: doc
            .lods
            .iter()
            .map(|l| FcLodStats {
                ratio: l.ratio,
                verts: l.vertices.len() as u32,
                tris: (l.indices.len() / 3) as u32,
            })
            .collect(),
    };
    Ok((bytes, stats))
}

/// Export a `Scene` directly to a `.fcmesh` file on disk.
pub fn write_scene_fcmesh_path(
    scene: &Scene,
    path: &Path,
    opts: &FcMeshExportOptions<'_>,
) -> Result<FcMeshExportStats, String> {
    let (bytes, stats) = write_scene_fcmesh_bytes(scene, opts)?;
    let file = File::create(path).map_err(|e| format!("create {}: {e}", path.display()))?;
    let mut w = BufWriter::new(file);
    w.write_all(&bytes).map_err(|e| e.to_string())?;
    w.flush().map_err(|e| e.to_string())?;
    Ok(stats)
}

/// Decode canonical `FCMESH v1` bytes into an `FcMeshDocument` (useful for verification & tooling).
pub fn decode_fcmesh_bytes(data: &[u8]) -> Result<FcMeshDocument, String> {
    let mut off = 0usize;
    let take = |off: &mut usize, n: usize| -> Result<&[u8], String> {
        let end = off.checked_add(n).ok_or_else(|| "FCMESH offset overflow".to_string())?;
        let slice = data
            .get(*off..end)
            .ok_or_else(|| format!("unexpected EOF in FCMESH at byte {}", *off))?;
        *off = end;
        Ok(slice)
    };
    let read_u8 = |off: &mut usize| -> Result<u8, String> { Ok(take(off, 1)?[0]) };
    let read_u16 = |off: &mut usize| -> Result<u16, String> {
        let b: [u8; 2] = take(off, 2)?
            .try_into()
            .map_err(|_| "short u16".to_string())?;
        Ok(u16::from_le_bytes(b))
    };
    let read_u32 = |off: &mut usize| -> Result<u32, String> {
        let b: [u8; 4] = take(off, 4)?
            .try_into()
            .map_err(|_| "short u32".to_string())?;
        Ok(u32::from_le_bytes(b))
    };
    let read_f32 = |off: &mut usize| -> Result<f32, String> {
        let b: [u8; 4] = take(off, 4)?
            .try_into()
            .map_err(|_| "short f32".to_string())?;
        Ok(f32::from_le_bytes(b))
    };
    let read_str = |off: &mut usize| -> Result<String, String> {
        let len = read_u16(off)? as usize;
        let bytes = take(off, len)?;
        String::from_utf8(bytes.to_vec()).map_err(|e| format!("invalid UTF-8 string: {e}"))
    };

    let magic = take(&mut off, 8)?;
    if magic != FCMESH_MAGIC {
        return Err(format!("invalid FCMESH magic: {magic:?}"));
    }
    let flags = read_u32(&mut off)?;
    let bounds_min = [
        read_f32(&mut off)?,
        read_f32(&mut off)?,
        read_f32(&mut off)?,
    ];
    let bounds_max = [
        read_f32(&mut off)?,
        read_f32(&mut off)?,
        read_f32(&mut off)?,
    ];
    let material_count = read_u16(&mut off)? as usize;
    let lod_count = read_u8(&mut off)? as usize;
    let socket_count = read_u16(&mut off)? as usize;
    let morph_count = read_u16(&mut off)? as usize;
    let _reserved = read_u8(&mut off)?;

    let mut materials = Vec::with_capacity(material_count);
    for _ in 0..material_count {
        let name = read_str(&mut off)?;
        let base_color = [
            read_f32(&mut off)?,
            read_f32(&mut off)?,
            read_f32(&mut off)?,
            read_f32(&mut off)?,
        ];
        let roughness = read_f32(&mut off)?;
        let metallic = read_f32(&mut off)?;
        let emissive = [
            read_f32(&mut off)?,
            read_f32(&mut off)?,
            read_f32(&mut off)?,
        ];
        let emissive_strength = read_f32(&mut off)?;
        materials.push(FcMaterial {
            name,
            base_color,
            roughness,
            metallic,
            emissive,
            emissive_strength,
        });
    }

    let mut lods = Vec::with_capacity(lod_count);
    for _ in 0..lod_count {
        let ratio = read_f32(&mut off)?;
        let vertex_count = read_u32(&mut off)? as usize;
        let index_count = read_u32(&mut off)? as usize;
        let mut vertices = Vec::with_capacity(vertex_count);
        for _ in 0..vertex_count {
            let pos = [
                read_f32(&mut off)?,
                read_f32(&mut off)?,
                read_f32(&mut off)?,
            ];
            let normal = [
                read_f32(&mut off)?,
                read_f32(&mut off)?,
                read_f32(&mut off)?,
            ];
            let uv = [read_f32(&mut off)?, read_f32(&mut off)?];
            let color_s = take(&mut off, 4)?;
            let color = [color_s[0], color_s[1], color_s[2], color_s[3]];
            let mat_id = read_u16(&mut off)?;
            let vflags = read_u16(&mut off)?;
            let bi_s = take(&mut off, 4)?;
            let bone_indices = [bi_s[0], bi_s[1], bi_s[2], bi_s[3]];
            let bw_s = take(&mut off, 4)?;
            let bone_weights = [bw_s[0], bw_s[1], bw_s[2], bw_s[3]];
            vertices.push(FcVertex {
                pos,
                normal,
                uv,
                color,
                mat_id,
                flags: vflags,
                bone_indices,
                bone_weights,
            });
        }
        let mut indices = Vec::with_capacity(index_count);
        for _ in 0..index_count {
            indices.push(read_u32(&mut off)?);
        }
        lods.push(FcLod {
            ratio,
            vertices,
            indices,
        });
    }

    let mut sockets = Vec::with_capacity(socket_count);
    for _ in 0..socket_count {
        let name = read_str(&mut off)?;
        let pos = [
            read_f32(&mut off)?,
            read_f32(&mut off)?,
            read_f32(&mut off)?,
        ];
        let rot_xyzw = [
            read_f32(&mut off)?,
            read_f32(&mut off)?,
            read_f32(&mut off)?,
            read_f32(&mut off)?,
        ];
        let scale = [
            read_f32(&mut off)?,
            read_f32(&mut off)?,
            read_f32(&mut off)?,
        ];
        sockets.push(FcSocket {
            name,
            pos,
            rot_xyzw,
            scale,
        });
    }

    let mut morphs = Vec::with_capacity(morph_count);
    for _ in 0..morph_count {
        let name = read_str(&mut off)?;
        let delta_count = read_u32(&mut off)? as usize;
        let mut deltas = Vec::with_capacity(delta_count);
        for _ in 0..delta_count {
            let vertex_index = read_u32(&mut off)?;
            let dpos = [
                read_f32(&mut off)?,
                read_f32(&mut off)?,
                read_f32(&mut off)?,
            ];
            let dnormal = [
                read_f32(&mut off)?,
                read_f32(&mut off)?,
                read_f32(&mut off)?,
            ];
            deltas.push(FcMorphDelta {
                vertex_index,
                dpos,
                dnormal,
            });
        }
        morphs.push(FcMorph { name, deltas });
    }

    if off != data.len() {
        return Err(format!(
            "trailing bytes in FCMESH: parsed {off} of {} bytes",
            data.len()
        ));
    }

    Ok(FcMeshDocument {
        flags,
        bounds_min,
        bounds_max,
        materials,
        lods,
        sockets,
        morphs,
    })
}

/// Parse a comma-separated LOD ratio specification (e.g. `"1.0,0.6,0.3"`).
pub fn parse_lod_ratios(spec: &str) -> Result<Vec<f32>, String> {
    let mut out = Vec::new();
    for raw in spec.split(',') {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            continue;
        }
        let val: f32 = trimmed
            .parse()
            .map_err(|_| format!("invalid LOD ratio '{trimmed}': expected float in (0.0, 1.0]"))?;
        if !val.is_finite() || val <= 0.0 || val > 1.0 {
            return Err(format!(
                "invalid LOD ratio '{trimmed}': expected value in (0.0, 1.0]"
            ));
        }
        out.push(val);
    }
    if out.is_empty() {
        return Err("LOD ratio list cannot be empty".into());
    }
    if out.len() > u8::MAX as usize {
        return Err(format!("too many LOD ratios ({} > 255)", out.len()));
    }
    Ok(out)
}

/// Export helper on `Unit` conversions verified in unit tests.
#[cfg(test)]
mod tests {
    use super::*;
    use crate::units::Unit;

    #[test]
    fn fcmesh_roundtrip_lods_sockets_and_morphs() {
        let mut scene = Scene::new();
        scene.unit = Unit::Meter;
        scene
            .add_sphere("body", 0.5, 20, 14, Vec3::new(0.0, 0.0, 0.5))
            .expect("sphere");
        // Assign non-default material
        let mut mat_mesh = (**scene.get_part("body").expect("body")).clone();
        mat_mesh.assign_material(
            Material {
                name: "ceramic_red".into(),
                color: [0.85, 0.2, 0.15, 1.0],
                metallic: 0.05,
                roughness: 0.4,
                emissive: [0.0, 0.0, 0.0],
                emissive_strength: 1.0,
                ..Default::default()
            },
            None,
        );
        scene.set_part("body", mat_mesh).expect("set_part");

        // Add a socket marker part — must become socket "grip" and be excluded from triangles!
        scene
            .add_box("socket_grip", 0.05, 0.05, 0.05, Vec3::new(0.6, 0.2, 0.5))
            .expect("socket");

        // Build a matching-topology morph mesh (stretched +0.1 along Z -> +0.1 along Y in Y-up)
        let (mut morphed, _, _) = extract_scene_for_fcmesh(&scene).expect("extract");
        for v in &mut morphed.verts {
            v.z += 0.1;
        }

        let opts = FcMeshExportOptions {
            lod_ratios: vec![1.0, 0.6, 0.3],
            morphs: vec![("tall".to_string(), &morphed)],
        };
        let (bytes, stats) = write_scene_fcmesh_bytes(&scene, &opts).expect("encode");
        assert_eq!(&bytes[0..8], &FCMESH_MAGIC);
        assert!(stats.strict_manifold_ok);
        assert_eq!(stats.materials, 1);
        assert_eq!(stats.sockets, 1);
        assert_eq!(stats.morphs, 1);
        assert_eq!(stats.lods.len(), 3);
        assert!(stats.lods[0].tris > stats.lods[1].tris);
        assert!(stats.lods[1].tris > stats.lods[2].tris);

        let decoded = decode_fcmesh_bytes(&bytes).expect("decode");
        assert_eq!(
            decoded.flags,
            FCMESH_FLAG_HAS_MORPHS | FCMESH_FLAG_HAS_SOCKETS | FCMESH_FLAG_STRICT_MANIFOLD_OK
        );
        assert_eq!(decoded.materials.len(), 1);
        assert_eq!(decoded.materials[0].name, "ceramic_red");
        assert_eq!(decoded.sockets.len(), 1);
        assert_eq!(decoded.sockets[0].name, "grip");
        // Z-up (0.6, 0.2, 0.5) -> Y-up (0.6, 0.5, -0.2)
        assert!((decoded.sockets[0].pos[0] - 0.6).abs() < 1e-4);
        assert!((decoded.sockets[0].pos[1] - 0.5).abs() < 1e-4);
        assert!((decoded.sockets[0].pos[2] - (-0.2)).abs() < 1e-4);
        assert_eq!(decoded.sockets[0].rot_xyzw, [0.0, 0.0, 0.0, 1.0]);
        assert_eq!(decoded.sockets[0].scale, [1.0, 1.0, 1.0]);

        // Verify socket geometry was excluded from bounds (body sphere radius 0.5 centered at Y=0.5)
        assert!(decoded.bounds_max[0] <= 0.501);

        // Verify vertex default skin weights and morph deltas
        assert_eq!(decoded.lods[0].vertices[0].bone_indices, [0, 0, 0, 0]);
        assert_eq!(decoded.lods[0].vertices[0].bone_weights, [255, 0, 0, 0]);
        assert_eq!(decoded.morphs.len(), 1);
        assert_eq!(decoded.morphs[0].name, "tall");
        assert_eq!(decoded.morphs[0].deltas.len(), decoded.lods[0].vertices.len());
        assert!((decoded.morphs[0].deltas[0].dpos[1] - 0.1).abs() < 1e-4);
    }

    #[test]
    fn parse_lod_ratios_validates_bounds() {
        assert_eq!(parse_lod_ratios("1.0, 0.6, 0.3").expect("ok"), vec![1.0, 0.6, 0.3]);
        assert!(parse_lod_ratios("").is_err());
        assert!(parse_lod_ratios("0.0").is_err());
        assert!(parse_lod_ratios("1.2").is_err());
    }
}
