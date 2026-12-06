//! forma: Unix-composable headless 3D modeling CLI for AI agents.
//!
//! Usage:
//!   forma eval [--dialect pipe|compact] [--unit m|cm|mm|um|in|ft] [--strict|--no-strict] [--no-fs] [--allow-import-dir DIR] [--json] [--scene] [--out FILE] [--render PNG] [--draw SVG] [file|-]
//!   forma render [--scene] [--no-fs] [--allow-import-dir DIR] [--size 512] [--view quad|front|back|right|left|top|iso] --out preview.png [file|-]
//!   forma draw [--scene] [--no-fs] [--allow-import-dir DIR] --out blueprint.svg [file|-]
//!   forma inspect [--unit m|cm|mm|um|in|ft] [--yup|--no-yup] [--json] <file.(glb|obj|stl)>
//!   forma spec [--dialect pipe|compact] [--topic TOPIC] [--gbnf]
//!   forma version | --version | -V

use forma_core::fcmesh::{
    extract_scene_for_fcmesh, parse_lod_ratios, FcMeshExportOptions,
};
use forma_core::{LintOptions, MeshInvariants, Scene, Unit};
use forma_lang::{
    eval_script, is_invariant_violation_err, spec_topic, Dialect, SPEC_COMPACT, SPEC_PIPE,
    SPEC_PIPE_GBNF,
};
use std::io::{self, Read};
use std::path::PathBuf;
use std::process;

const VERSION: &str = env!("CARGO_PKG_VERSION");

fn print_help() {
    println!(
        "forma {VERSION} — pure-Rust headless 3D polyhedral modeling engine for AI agents\n\
         \n\
         USAGE:\n\
           forma eval [--scene] [--out FILE] [--out-fcmesh FILE] [--lods 1.0,0.6,0.3] [--morph NAME=FILE] [--render PNG] [--render-6view PNG] [--view VIEW] [--size 512] [--draw SVG] [--unit UNIT] [--strict|--no-strict] [--no-fs] [--allow-import-dir DIR] [--critique] [--raw-box] [--json] [--dialect pipe|compact] [file|-]\n\
           forma lint [--unit UNIT] [--strict|--no-strict] [--no-fs] [--allow-import-dir DIR] [--raw-box] [--json] [--dialect pipe|compact] [file|-]\n\
           forma render [--scene] [--no-fs] [--allow-import-dir DIR] [--size 512] [--view quad|6view|front|back|right|left|top|iso] --out preview.png [file|-]\n\
           forma draw [--scene] [--no-fs] [--allow-import-dir DIR] --out blueprint.svg [file|-]\n\
           forma inspect [--unit m|cm|mm|um|in|ft] [--yup|--no-yup] [--json] <file.(glb|obj|stl)>\n\
           forma spec [--dialect pipe|compact] [--topic deform|curves|uv|remesh|scene] [--gbnf]\n\
           forma version | --version | -V\n\
           forma --help\n\
         \n\
         KEY OPTIONS:\n\
           --scene               Export/render/draw ALL named parts together\n\
                                 (default without --scene exports ONLY the last-modified part)\n\
           --out, -o FILE        Export mesh (.glb, .obj, .stl, .3mf, .step, .blend)\n\
           --out-fcmesh FILE     Export canonical FCMESH v1 binary (all visible parts, sockets, LODs, morphs)\n\
           --lods R0,R1,R2       Comma-separated QEM LOD ratios for --out-fcmesh (default: 1.0; e.g. 1.0,0.6,0.3)\n\
           --morph NAME=FILE     Add a named morph target from a matching-topology .forma script (repeatable)\n\
           --render PNG          Render studio preview PNG (combine with --scene for full assembly)\n\
           --render-6view PNG    Render 3x2 6-view studio PNG (FRONT, BACK, LEFT, RIGHT, TOP, HERO)\n\
           --view VIEW           Preview angle: quad|6view|front|back|right|left|top|iso (default: quad)\n\
           --size PX             Preview PNG size in pixels (default: 512)\n\
           --draw SVG            Emit 3-view orthographic blueprint SVG (combine with --scene for full assembly)\n\
           --unit, -u UNIT       Model unit: m|cm|mm|um|in|ft (default: m)\n\
           --strict/--no-strict  Enforce watertight manifold geometry (default: --strict)\n\
           --critique            Run deterministic craftsmanship lint & assembly contact checks\n\
           --json                Emit machine-readable JSON observation to stdout\n\
         \n\
         EXAMPLES:\n\
           forma eval --scene --out scene.glb --render preview.png scene.forma\n\
           forma spec --topic deform     # also: curves, uv, remesh, scene\n\
         \n\
         EXIT CODES:\n\
           0  Success\n\
           1  Script, I/O, or export error\n\
           2  Invalid CLI usage or flag\n\
           3  Strict manifold/invariant check failed"
    );
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() || args[0] == "-h" || args[0] == "--help" || args[0] == "help" {
        print_help();
        return;
    }

    match args[0].as_str() {
        "version" | "--version" | "-V" => {
            println!("forma {VERSION}");
            return;
        }
        "spec" => {
            let mut dialect = Dialect::Pipe;
            let mut gbnf = false;
            let mut topic: Option<String> = None;
            let mut i = 1;
            while i < args.len() {
                match args[i].as_str() {
                    "--dialect" | "-d" => {
                        if i + 1 >= args.len() {
                            eprintln!("ERR: --dialect requires value (pipe|compact)");
                            process::exit(2);
                        }
                        dialect = Dialect::parse_name(&args[i + 1]).unwrap_or_else(|e| {
                            eprintln!("ERR: {e}");
                            process::exit(2);
                        });
                        i += 2;
                    }
                    "--topic" | "-t" => {
                        if i + 1 >= args.len() {
                            eprintln!("ERR: --topic requires value (deform|curves|uv|remesh|scene)");
                            process::exit(2);
                        }
                        topic = Some(args[i + 1].clone());
                        i += 2;
                    }
                    "--gbnf" => {
                        gbnf = true;
                        i += 1;
                    }
                    arg if arg.starts_with('-') => {
                        eprintln!("ERR: unknown flag '{arg}' for `forma spec`. Run `forma --help`.");
                        process::exit(2);
                    }
                    arg if topic.is_none() => {
                        topic = Some(arg.to_string());
                        i += 1;
                    }
                    arg => {
                        eprintln!("ERR: unexpected argument '{arg}' for `forma spec`. Run `forma --help`.");
                        process::exit(2);
                    }
                }
            }
            if let Some(t) = topic {
                match spec_topic(&t) {
                    Ok(s) => println!("{s}"),
                    Err(e) => {
                        eprintln!("ERR: {e}");
                        process::exit(2);
                    }
                }
            } else if gbnf {
                println!("{SPEC_PIPE_GBNF}");
            } else {
                println!(
                    "{}",
                    match dialect {
                        Dialect::Pipe => SPEC_PIPE,
                        Dialect::Compact => SPEC_COMPACT,
                    }
                );
            }
            return;
        }
        "inspect" => {
            let mut unit = Unit::default();
            let mut as_json = false;
            let mut yup: Option<bool> = None;
            let mut mesh_file: Option<String> = None;
            let mut i = 1;
            while i < args.len() {
                match args[i].as_str() {
                    "--unit" | "-u" => {
                        if i + 1 >= args.len() {
                            eprintln!("ERR: --unit requires value (m|cm|mm|um|in|ft)");
                            process::exit(2);
                        }
                        unit = Unit::parse(&args[i + 1]).unwrap_or_else(|e| {
                            eprintln!("ERR: {e}");
                            process::exit(2);
                        });
                        i += 2;
                    }
                    "--json" => {
                        as_json = true;
                        i += 1;
                    }
                    "--yup" => {
                        yup = Some(true);
                        i += 1;
                    }
                    "--no-yup" => {
                        yup = Some(false);
                        i += 1;
                    }
                    arg if arg.starts_with('-') => {
                        eprintln!("ERR: unknown flag '{arg}' for `forma inspect`. Run `forma --help`.");
                        process::exit(2);
                    }
                    arg if mesh_file.is_none() => {
                        mesh_file = Some(arg.to_string());
                        i += 1;
                    }
                    arg => {
                        eprintln!("ERR: unexpected extra argument '{arg}' for `forma inspect`");
                        process::exit(2);
                    }
                }
            }
            let Some(path_str) = mesh_file else {
                eprintln!("ERR: `forma inspect` requires a mesh file (.glb, .obj, or .stl)");
                process::exit(2);
            };
            let path = PathBuf::from(&path_str);
            let t0 = std::time::Instant::now();
            match forma_core::import::import_mesh_with_opts(&path, yup) {
                Ok(mesh) => {
                    let inv = MeshInvariants::compute(&mesh);
                    let feats = forma_core::features::extract_features(&mesh);
                    let ms = t0.elapsed().as_secs_f64() * 1000.0;
                    let name = path
                        .file_stem()
                        .and_then(|s| s.to_str())
                        .unwrap_or("mesh");
                    let text = format!(
                        "OK [{ms:.2}ms]\n{}\n{}",
                        inv.summary_line(name),
                        feats.summary(name, unit)
                    );
                    if as_json {
                        println!(
                            "{}",
                            serde_json::json!({
                                "ok": true,
                                "elapsed_ms": ms,
                                "part": name,
                                "unit": unit.symbol(),
                                "invariants": inv,
                                "features": feats,
                                "text": text,
                            })
                        );
                    } else {
                        println!("{text}");
                    }
                }
                Err(e) => {
                    if as_json {
                        println!("{}", serde_json::json!({ "ok": false, "error": e }));
                    } else {
                        eprintln!("ERR: {e}");
                    }
                    process::exit(1);
                }
            }
            return;
        }
        "eval" | "lint" | "render" | "draw" => {}
        other => {
            eprintln!("ERR: unknown subcommand '{other}'. Run `forma --help`.");
            process::exit(2);
        }
    }

    let is_lint_cmd = args[0] == "lint";
    let is_render_cmd = args[0] == "render";
    let is_draw_cmd = args[0] == "draw";
    let mut dialect = Dialect::Pipe;
    let mut unit: Option<Unit> = None;
    let mut strict = true;
    let mut allow_fs_import = true;
    let mut fs_import_root: Option<PathBuf> = None;
    let mut critique = is_lint_cmd;
    let mut include_raw_box = false;
    let mut as_json = false;
    let mut export_scene = false;
    let mut out_path: Option<PathBuf> = None;
    let mut out_fcmesh_path: Option<PathBuf> = None;
    let mut lod_ratios: Vec<f32> = vec![1.0];
    let mut morph_specs: Vec<(String, PathBuf)> = Vec::new();
    let mut render_path: Option<PathBuf> = None;
    let mut render_6view_path: Option<PathBuf> = None;
    let mut draw_path: Option<PathBuf> = None;
    let mut render_size: usize = 512;
    let mut render_view: String = "quad".into();
    let mut in_file: Option<String> = None;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--dialect" | "-d" => {
                if i + 1 >= args.len() {
                    eprintln!("ERR: --dialect requires value (pipe|compact)");
                    process::exit(2);
                }
                dialect = Dialect::parse_name(&args[i + 1]).unwrap_or_else(|e| {
                    eprintln!("ERR: {e}");
                    process::exit(2);
                });
                i += 2;
            }
            "--unit" | "-u" => {
                if i + 1 >= args.len() {
                    eprintln!("ERR: --unit requires value (m|cm|mm|um|in|ft)");
                    process::exit(2);
                }
                unit = Some(Unit::parse(&args[i + 1]).unwrap_or_else(|e| {
                    eprintln!("ERR: {e}");
                    process::exit(2);
                }));
                i += 2;
            }
            "--out" | "-o" => {
                if i + 1 >= args.len() {
                    eprintln!("ERR: --out requires path");
                    process::exit(2);
                }
                if is_render_cmd {
                    render_path = Some(PathBuf::from(&args[i + 1]));
                } else if is_draw_cmd {
                    draw_path = Some(PathBuf::from(&args[i + 1]));
                } else {
                    out_path = Some(PathBuf::from(&args[i + 1]));
                }
                i += 2;
            }
            "--out-fcmesh" => {
                if i + 1 >= args.len() {
                    eprintln!("ERR: --out-fcmesh requires output path");
                    process::exit(2);
                }
                out_fcmesh_path = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--lods" => {
                if i + 1 >= args.len() {
                    eprintln!("ERR: --lods requires comma-separated ratios (e.g. 1.0,0.6,0.3)");
                    process::exit(2);
                }
                lod_ratios = parse_lod_ratios(&args[i + 1]).unwrap_or_else(|e| {
                    eprintln!("ERR: {e}");
                    process::exit(2);
                });
                i += 2;
            }
            "--morph" => {
                if i + 1 >= args.len() {
                    eprintln!("ERR: --morph requires NAME=PATH.forma");
                    process::exit(2);
                }
                let raw = &args[i + 1];
                let Some((name, path_str)) = raw.split_once('=') else {
                    eprintln!("ERR: invalid --morph '{raw}': expected NAME=PATH.forma");
                    process::exit(2);
                };
                if name.trim().is_empty() || path_str.trim().is_empty() {
                    eprintln!("ERR: invalid --morph '{raw}': name and path must be non-empty");
                    process::exit(2);
                }
                morph_specs.push((name.trim().to_string(), PathBuf::from(path_str.trim())));
                i += 2;
            }
            "--render" => {
                if i + 1 >= args.len() {
                    eprintln!("ERR: --render requires PNG path");
                    process::exit(2);
                }
                render_path = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--render-6view" => {
                if i + 1 >= args.len() {
                    eprintln!("ERR: --render-6view requires PNG path");
                    process::exit(2);
                }
                render_6view_path = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--draw" => {
                if i + 1 >= args.len() {
                    eprintln!("ERR: --draw requires SVG path");
                    process::exit(2);
                }
                draw_path = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--size" => {
                if i + 1 >= args.len() {
                    eprintln!("ERR: --size requires pixel integer");
                    process::exit(2);
                }
                render_size = args[i + 1].parse().unwrap_or_else(|_| {
                    eprintln!("ERR: invalid --size '{}': expected positive integer", args[i + 1]);
                    process::exit(2);
                });
                i += 2;
            }
            "--view" => {
                if i + 1 >= args.len() {
                    eprintln!("ERR: --view requires value (quad|front|back|right|left|top|iso)");
                    process::exit(2);
                }
                render_view = args[i + 1].clone();
                i += 2;
            }
            "--strict" => {
                strict = true;
                i += 1;
            }
            "--no-strict" => {
                strict = false;
                i += 1;
            }
            "--no-fs" => {
                allow_fs_import = false;
                i += 1;
            }
            "--allow-import-dir" | "--fs-root" => {
                if i + 1 >= args.len() {
                    eprintln!("ERR: {} requires a directory path", args[i]);
                    process::exit(2);
                }
                fs_import_root = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--critique" => {
                critique = true;
                i += 1;
            }
            "--raw-box" => {
                include_raw_box = true;
                i += 1;
            }
            "--json" => {
                as_json = true;
                i += 1;
            }
            "--scene" => {
                export_scene = true;
                i += 1;
            }
            arg if arg.starts_with('-') && arg != "-" => {
                eprintln!("ERR: unknown flag '{arg}'. Run `forma --help`.");
                process::exit(2);
            }
            arg => {
                if in_file.is_some() {
                    eprintln!("ERR: unexpected extra input file '{arg}' (only one script file is accepted)");
                    process::exit(2);
                }
                in_file = Some(arg.to_string());
                i += 1;
            }
        }
    }

    if is_render_cmd && render_path.is_none() {
        eprintln!("ERR: `forma render` requires `--out preview.png`");
        process::exit(2);
    }
    if is_draw_cmd && draw_path.is_none() {
        eprintln!("ERR: `forma draw` requires `--out blueprint.svg`");
        process::exit(2);
    }

    let src = match in_file.as_deref() {
        None | Some("-") => {
            let mut buf = String::new();
            if let Err(e) = io::stdin().read_to_string(&mut buf) {
                eprintln!("ERR: stdin read failed: {e}");
                process::exit(1);
            }
            buf
        }
        Some(path) => match std::fs::read_to_string(path) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("ERR: cannot read '{path}': {e}");
                process::exit(1);
            }
        },
    };

    let mut scene = Scene::new();
    scene.strict_manifold = strict;
    scene.allow_fs_import = allow_fs_import;
    scene.fs_import_root = fs_import_root;
    if let Some(u) = unit {
        scene.unit = u;
    }

    match eval_script(&mut scene, dialect, &src) {
        Ok(obs) => {
            let total_objs = scene.part_names().len() + scene.total_instance_count();
            let wrote_any = out_path.is_some() || render_path.is_some() || draw_path.is_some();
            if !export_scene && wrote_any && total_objs > 1 {
                let last = scene.last_part_name().unwrap_or("last");
                eprintln!(
                    "NOTE: scene has {total_objs} objects, but exported/rendered only the last part ('{last}') because --scene was not set. Pass --scene to export/render all {total_objs} objects together."
                );
            }
            if let Some(ref out) = out_path {
                if export_scene {
                    if let Err(e) = scene.export_scene_path(out) {
                        eprintln!("ERR: scene export failed: {e}");
                        process::exit(1);
                    }
                } else if let Err(e) = scene.export(out, None) {
                    eprintln!("ERR: export failed: {e}");
                    process::exit(1);
                }
            }
            if let Some(ref png) = render_path {
                let res = if export_scene {
                    scene.render_preview_scene_view(png, render_size, &render_view)
                } else {
                    scene.render_preview_view(png, None, render_size, &render_view)
                };
                if let Err(e) = res {
                    eprintln!("ERR: render failed: {e}");
                    process::exit(1);
                }
            }
            if let Some(ref png) = render_6view_path {
                if let Err(e) = scene.render_preview_scene_6view(png, render_size) {
                    eprintln!("ERR: 6-view render failed: {e}");
                    process::exit(1);
                }
            }
            let fcmesh_stats = if let Some(ref fc_out) = out_fcmesh_path {
                let mut morph_meshes: Vec<(String, forma_core::PolyMesh)> =
                    Vec::with_capacity(morph_specs.len());
                for (m_name, m_path) in &morph_specs {
                    let m_src = match std::fs::read_to_string(m_path) {
                        Ok(s) => s,
                        Err(e) => {
                            eprintln!("ERR: cannot read morph '{}' ({}): {e}", m_name, m_path.display());
                            process::exit(1);
                        }
                    };
                    let mut m_scene = Scene::new();
                    m_scene.strict_manifold = strict;
                    m_scene.allow_fs_import = allow_fs_import;
                    m_scene.fs_import_root = scene.fs_import_root.clone();
                    m_scene.unit = scene.unit;
                    if let Err(e) = eval_script(&mut m_scene, dialect, &m_src) {
                        eprintln!("ERR: morph '{}' eval failed: {e}", m_name);
                        process::exit(1);
                    }
                    match extract_scene_for_fcmesh(&m_scene) {
                        Ok((mesh, _, _)) => morph_meshes.push((m_name.clone(), mesh)),
                        Err(e) => {
                            eprintln!("ERR: morph '{}' extraction failed: {e}", m_name);
                            process::exit(1);
                        }
                    }
                }
                let morph_refs: Vec<(String, &forma_core::PolyMesh)> = morph_meshes
                    .iter()
                    .map(|(n, m)| (n.clone(), m))
                    .collect();
                let opts = FcMeshExportOptions {
                    lod_ratios,
                    morphs: morph_refs,
                };
                match scene.export_fcmesh_path(fc_out, &opts) {
                    Ok(stats) => Some(stats),
                    Err(e) => {
                        eprintln!("ERR: fcmesh export failed: {e}");
                        process::exit(1);
                    }
                }
            } else {
                None
            };
            if let Some(ref svg) = draw_path {
                let res = if export_scene {
                    scene.export_blueprint_svg_scene(svg)
                } else {
                    scene.export_blueprint_svg(svg, None)
                };
                if let Err(e) = res {
                    eprintln!("ERR: draw failed: {e}");
                    process::exit(1);
                }
            }
            let lint_report = if critique {
                let opts = LintOptions {
                    include_raw_box,
                    ..Default::default()
                };
                Some(scene.lint(opts))
            } else {
                None
            };
            if is_lint_cmd {
                let rep = lint_report.expect("is_lint_cmd forces critique = true");
                if as_json {
                    println!(
                        "{}",
                        serde_json::to_string(&rep)
                            .expect("LintReport serialization is infallible")
                    );
                } else {
                    println!("{}", rep.full_text());
                }
            } else if as_json {
                let mut val = serde_json::to_value(&obs)
                    .expect("Observation serialization is infallible");
                if let Some(obj) = val.as_object_mut() {
                    if let Some(rep) = lint_report {
                        obj.insert(
                            "lint".into(),
                            serde_json::to_value(&rep)
                                .expect("LintReport serialization is infallible"),
                        );
                    }
                    if let Some(stats) = fcmesh_stats {
                        obj.insert(
                            "fcmesh".into(),
                            serde_json::to_value(&stats)
                                .expect("FcMeshExportStats serialization is infallible"),
                        );
                    }
                }
                println!("{}", val);
            } else {
                println!("{}", obs.text);
                if let Some(rep) = lint_report {
                    if let Some(crit) = rep.critique_text() {
                        println!("{crit}");
                    }
                }
            }
            if strict && !obs.ok {
                process::exit(3);
            }
        }
        Err(e) => {
            if as_json {
                println!("{}", serde_json::json!({ "ok": false, "error": e }));
            } else {
                eprintln!("ERR: {e}");
            }
            if strict && is_invariant_violation_err(&e) {
                process::exit(3);
            }
            process::exit(1);
        }
    }
}
