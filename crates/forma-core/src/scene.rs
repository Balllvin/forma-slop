//! Transactional multi-part modeling scene with O(1) copy-on-write snapshots,
//! automatic topological invariant checks, and a compact (~100-token) LLM observation channel.

use crate::boolean::{boolean_op, BoolOp, OverlapCheck};
use crate::export::{export_mesh_with_name, export_mesh_with_unit, write_named_glb_bytes};
use crate::features::{extract_features, MeshFeatures};
use crate::instancing::{GlbSceneOptions, SceneExportNode, Trs};
use crate::invariants::MeshInvariants;
use crate::math::{Aabb, Vec3};
use crate::mesh::PolyMesh;
use crate::ops;
use crate::primitives;
use crate::selector::{EdgeSelector, FaceSelector};
use crate::units::Unit;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::{Arc, OnceLock};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum SceneError {
    #[error("unknown part '{0}' (existing parts: {1})")]
    UnknownPart(String, String),
    #[error("unknown checkpoint '{0}'{1}")]
    UnknownCheckpoint(String, String),
    #[error("nothing to undo")]
    NothingToUndo,
    #[error("scene has no parts to export")]
    EmptyScene,
    #[error("operation failed: {0}")]
    OpFailed(String),
    #[error("invariant violation on '{part}': {reason} (auto-rolled back)")]
    InvariantViolation { part: String, reason: String },
}

#[derive(Debug)]
struct CachedPart {
    mesh: Arc<PolyMesh>,
    inv: MeshInvariants,
    overlap: OnceLock<OverlapCheck>,
    self_ix: OnceLock<OverlapCheck>,
    features: OnceLock<MeshFeatures>,
}

impl CachedPart {
    fn new(
        mesh: Arc<PolyMesh>,
        inv: MeshInvariants,
        overlap: Option<OverlapCheck>,
        self_ix: Option<OverlapCheck>,
    ) -> Self {
        let overlap_cell = OnceLock::new();
        if let Some(ov) = overlap {
            let _ = overlap_cell.set(ov);
        }
        let self_ix_cell = OnceLock::new();
        if let Some(si) = self_ix {
            let _ = self_ix_cell.set(si);
        }
        Self {
            mesh,
            inv,
            overlap: overlap_cell,
            self_ix: self_ix_cell,
            features: OnceLock::new(),
        }
    }

    fn features(&self) -> &MeshFeatures {
        self.features.get_or_init(|| extract_features(&self.mesh))
    }

    fn overlap_check(&self) -> OverlapCheck {
        *self.overlap.get_or_init(|| {
            if self.inv.components > 1 {
                crate::boolean::check_overlapping_components(&self.mesh)
            } else {
                OverlapCheck::Clear
            }
        })
    }

    fn self_ix_check(&self) -> OverlapCheck {
        *self.self_ix.get_or_init(|| {
            crate::boolean::check_self_intersections(
                &self.mesh,
                crate::boolean::SELF_INTERSECTION_BUDGET,
            )
        })
    }
}

/// Lightweight scene-graph instance sharing an immutable `Arc<PolyMesh>` prototype with a TRS transform.
#[derive(Debug, Clone)]
pub struct SceneInstance {
    pub name: String,
    pub mesh: Arc<PolyMesh>,
    pub trs: Trs,
    pub group: Option<String>,
}

/// World bounds allow the contact sweep to skip most pairs without copying instance geometry.
struct ContactMesh<'a> {
    name: &'a str,
    source: &'a PolyMesh,
    transform: Option<Trs>,
    bounds: Aabb,
    transformed: std::cell::OnceCell<PolyMesh>,
}

impl ContactMesh<'_> {
    fn mesh(&self) -> &PolyMesh {
        match self.transform {
            Some(trs) => self.transformed.get_or_init(|| trs.transform_mesh(self.source)),
            None => self.source,
        }
    }
}

#[derive(Debug, Clone)]
struct SceneSnapshot {
    parts: BTreeMap<String, Arc<CachedPart>>,
    part_groups: BTreeMap<String, String>,
    instances: BTreeMap<String, Vec<SceneInstance>>,
    scalars: BTreeMap<String, f64>,
    last_modified: Option<String>,
    op_counter: u32,
    unit: Unit,
}

/// Full transactional savepoint for `eval_script`, isolated from `undo_stack` and `snapshots`
/// so in-script `undo()`, `rollback()`, and `checkpoint()` cannot corrupt error recovery.
#[derive(Debug, Clone)]
pub struct SceneTransaction {
    pre_snapshot: SceneSnapshot,
    pre_revision: u64,
    snapshots: BTreeMap<String, SceneSnapshot>,
    undo_stack: Vec<SceneSnapshot>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Observation {
    pub ok: bool,
    pub elapsed_ms: f64,
    pub parts: BTreeMap<String, MeshInvariants>,
    pub diff: String,
    pub warnings: Vec<String>,
    pub text: String,
}

#[derive(Debug, Clone)]
pub struct Scene {
    parts: BTreeMap<String, Arc<CachedPart>>,
    part_groups: BTreeMap<String, String>,
    instances: BTreeMap<String, Vec<SceneInstance>>,
    scalars: BTreeMap<String, f64>,
    last_modified: Option<String>,
    snapshots: BTreeMap<String, SceneSnapshot>,
    undo_stack: Vec<SceneSnapshot>,
    op_counter: u32,
    revision: u64,
    last_rendered_rev: Option<u64>,
    last_exported_rev: Option<u64>,
    /// Length unit of model coordinates (default metre); declared/converted by unit-aware exporters.
    pub unit: Unit,
    pub strict_manifold: bool,
    pub allow_fs_import: bool,
    pub fs_import_root: Option<std::path::PathBuf>,
    pub max_faces_per_part: usize,
    pub max_statements: usize,
    pub assets: BTreeMap<String, Vec<u8>>,
    pub query_notes: Vec<String>,
    pub eval_warnings: Vec<String>,
}

impl Default for Scene {
    fn default() -> Self {
        Self::new()
    }
}

impl Scene {
    pub fn new() -> Self {
        Self {
            parts: BTreeMap::new(),
            part_groups: BTreeMap::new(),
            instances: BTreeMap::new(),
            scalars: BTreeMap::new(),
            last_modified: None,
            snapshots: BTreeMap::new(),
            undo_stack: Vec::new(),
            op_counter: 0,
            revision: 0,
            last_rendered_rev: None,
            last_exported_rev: None,
            unit: Unit::default(),
            strict_manifold: false,
            allow_fs_import: true,
            fs_import_root: None,
            max_faces_per_part: 200_000,
            max_statements: 4_096,
            assets: BTreeMap::new(),
            query_notes: Vec::new(),
            eval_warnings: Vec::new(),
        }
    }

    /// Monotonic revision counter bumped whenever scene geometry, units, or rollback/undo state mutates.
    pub fn revision(&self) -> u64 {
        self.revision
    }

    /// Change the model unit as a standalone, undoable edit.
    pub fn set_unit(&mut self, unit: Unit) {
        if self.unit != unit {
            self.push_undo();
            self.unit = unit;
            self.revision += 1;
        }
    }

    /// Record that the current scene revision has been visually rendered (e.g. PNG preview).
    pub fn mark_rendered(&mut self) {
        self.last_rendered_rev = Some(self.revision);
    }

    /// Record that the current scene revision has been exported (e.g. GLB/STEP/3MF/STL/OBJ/SVG/BLEND).
    pub fn mark_exported(&mut self) {
        self.last_exported_rev = Some(self.revision);
    }

    /// Revision number of the most recent recorded render, if any.
    pub fn last_rendered_revision(&self) -> Option<u64> {
        self.last_rendered_rev
    }

    /// Revision number of the most recent recorded export, if any.
    pub fn last_exported_revision(&self) -> Option<u64> {
        self.last_exported_rev
    }

    /// True if a render was previously recorded and the scene has mutated since then.
    pub fn is_stale_since_render(&self) -> bool {
        self.last_rendered_rev.is_some_and(|r| r < self.revision)
    }

    /// True if an export was previously recorded and the scene has mutated since then.
    pub fn is_stale_since_export(&self) -> bool {
        self.last_exported_rev.is_some_and(|r| r < self.revision)
    }

    /// Compact verification/export freshness summary for agents and supervising Watchers.
    /// When `only_if_stale` is true, returns `None` unless the scene mutated after a prior render or export.
    pub fn sync_status(&self, only_if_stale: bool) -> Option<String> {
        let stale_r = self.is_stale_since_render();
        let stale_e = self.is_stale_since_export();
        if only_if_stale && !stale_r && !stale_e {
            return None;
        }
        let fmt_slot = |label: &str, rev: Option<u64>| match rev {
            None => format!("{label}=none"),
            Some(r) if r == self.revision => format!("{label}=r{r}(ok)"),
            Some(r) => format!("{label}=r{r}(stale)"),
        };
        Some(format!(
            "sync: rev=r{} {} {}",
            self.revision,
            fmt_slot("render", self.last_rendered_rev),
            fmt_slot("export", self.last_exported_rev),
        ))
    }

    /// Persist a scalar variable on the scene (participates in transactional checkpoints, rollbacks, and undo).
    pub fn set_scalar(&mut self, name: impl Into<String>, val: f64) {
        self.scalars.insert(name.into(), val);
    }

    /// Look up a persisted scalar variable on the scene.
    pub fn get_scalar(&self, name: &str) -> Option<f64> {
        self.scalars.get(name).copied()
    }

    /// Borrow all persisted scalar variables on the scene.
    pub fn scalars(&self) -> &BTreeMap<String, f64> {
        &self.scalars
    }

    /// Remove all persisted scalar variables from the scene.
    pub fn clear_scalars(&mut self) {
        self.scalars.clear();
    }

    /// Attach an in-memory binary asset (e.g. `.glb`, `.obj`, `.stl`) for zero-disk `load("name")` in servers/WASM.
    pub fn insert_asset(&mut self, name: impl Into<String>, bytes: Vec<u8>) {
        let key = name.into();
        if !self.assets.contains_key(&key) && self.assets.len() >= 32 {
            if let Some(first) = self.assets.keys().next().cloned() {
                self.assets.remove(&first);
            }
        }
        self.assets.insert(key, bytes);
    }

    /// Load a mesh from attached in-memory assets or (if `allow_fs_import`) from disk,
    /// with an optional explicit `yup` override for `.glb` imports.
    pub fn load_asset_mesh_with_opts(&self, path_or_key: &str, yup: Option<bool>) -> Result<PolyMesh, String> {
        let ext = Path::new(path_or_key).extension().and_then(|s| s.to_str());
        let mut mesh = if let Some(bytes) = self.assets.get(path_or_key) {
            crate::import::import_mesh_bytes_with_opts(bytes, ext.unwrap_or("glb"), yup)?
        } else {
            crate::import::import_mesh_with_opts(&self.resolve_import_path(path_or_key)?, yup)?
        };
        // glTF positions are always metres (and `.glb` export scales to
        // metres), so convert them back to the scene unit. `.obj`/`.stl`
        // carry no unit and are read as model units, matching their export.
        let is_glb = ext.map_or(self.assets.contains_key(path_or_key), |e| e.eq_ignore_ascii_case("glb"));
        let k = self.unit.meters_per_unit();
        if is_glb && k != 1.0 {
            let s = 1.0 / k;
            mesh.scale(Vec3::new(s, s, s));
        }
        Ok(mesh)
    }

    fn resolve_import_path(&self, path_or_key: &str) -> Result<std::path::PathBuf, String> {
        if !self.allow_fs_import {
            return Err(format!(
                "filesystem import disabled in sandboxed mode; upload '{path_or_key}' in request assets"
            ));
        }
        let target = Path::new(path_or_key);
        let Some(root) = &self.fs_import_root else {
            return Ok(target.to_owned());
        };
        let canon_root = std::fs::canonicalize(root)
            .map_err(|e| format!("invalid filesystem import root '{}': {e}", root.display()))?;
        let canon_file = std::fs::canonicalize(target)
            .map_err(|e| format!("cannot resolve import path '{path_or_key}': {e}"))?;
        if !canon_file.starts_with(&canon_root) {
            return Err(format!(
                "filesystem import path '{path_or_key}' escapes allowed directory '{}'",
                root.display()
            ));
        }
        Ok(canon_file)
    }

    /// Read a GLB as named, static CAD parts. Positions use the current scene's unit.
    pub fn load_glb_parts(&self, path_or_key: &str, yup: Option<bool>) -> Result<Vec<(String, PolyMesh)>, String> {
        let mut parts = if let Some(bytes) = self.assets.get(path_or_key) {
            crate::import::read_glb_parts(bytes, yup)?
        } else {
            let path = self.resolve_import_path(path_or_key)?;
            // Use the same bounded file read as single-part imports.
            crate::import::read_glb_parts_file(&path, yup)?
        };
        let scale = 1.0 / self.unit.meters_per_unit();
        if scale != 1.0 {
            for (_, mesh) in &mut parts {
                mesh.scale(Vec3::new(scale, scale, scale));
            }
        }
        Ok(parts)
    }

    /// Load a mesh from attached in-memory assets or (if `allow_fs_import`) from disk.
    pub fn load_asset_mesh(&self, path_or_key: &str) -> Result<PolyMesh, String> {
        self.load_asset_mesh_with_opts(path_or_key, None)
    }

    pub fn push_note(&mut self, note: impl Into<String>) {
        self.query_notes.push(note.into());
    }

    pub fn take_notes(&mut self) -> Vec<String> {
        std::mem::take(&mut self.query_notes)
    }

    pub fn push_warning(&mut self, warn: impl Into<String>) {
        self.eval_warnings.push(warn.into());
    }

    pub fn take_warnings(&mut self) -> Vec<String> {
        std::mem::take(&mut self.eval_warnings)
    }

    pub fn clearance(&self, a: &str, b: &str) -> Result<crate::spatial::ClearanceReport, SceneError> {
        let ma = self.get_part(a)?;
        let mb = self.get_part(b)?;
        Ok(crate::spatial::clearance(ma, mb))
    }

    pub fn section_z(&self, part: &str, z: f64) -> Result<crate::spatial::SectionReport, SceneError> {
        let m = self.get_part(part)?;
        Ok(crate::spatial::section_z(m, z))
    }

    /// Return lazily compiled, cached geometric features for a named part (or the latest part if `None`).
    pub fn features(&self, part: Option<&str>) -> Result<(&str, &MeshFeatures), SceneError> {
        let target = match part {
            Some(name) if !name.is_empty() => name,
            _ => self
                .last_part_name()
                .ok_or(SceneError::EmptyScene)?,
        };
        let (key, entry) = self
            .parts
            .get_key_value(target)
            .ok_or_else(|| SceneError::UnknownPart(target.to_string(), self.part_list_str()))?;
        Ok((key.as_str(), entry.features()))
    }

    pub fn render_preview(&self, path: &Path, part_opt: Option<&str>, size: usize) -> Result<(), SceneError> {
        let mesh = self.merged_mesh(part_opt)?;
        crate::render::render_quad_png(&mesh, path, size).map_err(SceneError::OpFailed)
    }

    pub fn render_preview_view(
        &self,
        path: &Path,
        part_opt: Option<&str>,
        size: usize,
        view: &str,
    ) -> Result<(), SceneError> {
        let mesh = self.merged_mesh(part_opt)?;
        crate::render::render_view_png(&mesh, path, size, view).map_err(SceneError::OpFailed)
    }

    /// Render a 2x2 studio quad preview PNG of ALL named parts in the scene combined.
    pub fn render_preview_scene(&self, path: &Path, size: usize) -> Result<(), SceneError> {
        let mesh = self.merged_scene_mesh()?;
        crate::render::render_quad_png(&mesh, path, size).map_err(SceneError::OpFailed)
    }

    /// Render a named view (`quad|6view|front|back|right|left|top|iso`) of ALL named parts in the scene combined.
    pub fn render_preview_scene_view(&self, path: &Path, size: usize, view: &str) -> Result<(), SceneError> {
        let mesh = self.merged_scene_mesh()?;
        crate::render::render_view_png(&mesh, path, size, view).map_err(SceneError::OpFailed)
    }

    /// Render a 3x2 6-view studio contact sheet (`FRONT`, `BACK`, `LEFT`, `RIGHT`, `TOP`, `HERO`)
    /// of all visible non-`socket_*` parts in the scene combined.
    pub fn render_preview_scene_6view(&self, path: &Path, size: usize) -> Result<(), SceneError> {
        let mesh = self.merged_visual_scene_mesh()?;
        crate::render::render_6view_png(&mesh, path, size).map_err(SceneError::OpFailed)
    }

    /// Render a 3x2 6-view studio contact sheet (`FRONT`, `BACK`, `LEFT`, `RIGHT`, `TOP`, `HERO`)
    /// of all visible non-`socket_*` parts in the scene directly to PNG bytes.
    pub fn render_preview_scene_6view_bytes(&self, size: usize) -> Result<Vec<u8>, SceneError> {
        let mesh = self.merged_visual_scene_mesh()?;
        crate::render::render_6view_png_bytes(&mesh, size).map_err(SceneError::OpFailed)
    }

    /// Export the evaluated scene to canonical `FCMESH v1` bytes (excluding `socket_*` geometry from triangles).
    pub fn export_fcmesh_bytes(
        &self,
        opts: &crate::fcmesh::FcMeshExportOptions<'_>,
    ) -> Result<(Vec<u8>, crate::fcmesh::FcMeshExportStats), SceneError> {
        crate::fcmesh::write_scene_fcmesh_bytes(self, opts).map_err(SceneError::OpFailed)
    }

    /// Export the evaluated scene to a canonical `FCMESH v1` file on disk.
    pub fn export_fcmesh_path(
        &self,
        path: &Path,
        opts: &crate::fcmesh::FcMeshExportOptions<'_>,
    ) -> Result<crate::fcmesh::FcMeshExportStats, SceneError> {
        crate::fcmesh::write_scene_fcmesh_path(self, path, opts).map_err(SceneError::OpFailed)
    }

    /// Render a named view (`quad|front|back|right|left|top|iso`) of a single part (or last modified part) to PNG bytes.
    pub fn render_preview_view_bytes(
        &self,
        part_opt: Option<&str>,
        size: usize,
        view: &str,
    ) -> Result<Vec<u8>, SceneError> {
        let mesh = self.merged_mesh(part_opt)?;
        crate::render::render_view_png_bytes(&mesh, size, view).map_err(SceneError::OpFailed)
    }

    /// Render a 2x2 studio quad preview PNG of ALL named parts in the scene directly to in-memory bytes.
    pub fn render_preview_scene_bytes(&self, size: usize) -> Result<Vec<u8>, SceneError> {
        let mesh = self.merged_scene_mesh()?;
        crate::render::render_quad_png_bytes(&mesh, size).map_err(SceneError::OpFailed)
    }

    /// Render a named view (`quad|front|back|right|left|top|iso`) of ALL named parts in the scene to PNG bytes.
    pub fn render_preview_scene_view_bytes(&self, size: usize, view: &str) -> Result<Vec<u8>, SceneError> {
        let mesh = self.merged_scene_mesh()?;
        crate::render::render_view_png_bytes(&mesh, size, view).map_err(SceneError::OpFailed)
    }

    pub fn export_blueprint_svg(&self, path: &Path, part_opt: Option<&str>) -> Result<(), SceneError> {
        let mesh = self.merged_mesh(part_opt)?;
        let title = part_opt.or_else(|| self.last_part_name()).unwrap_or("forma_part");
        crate::render::write_blueprint_svg_with_unit(&mesh, title, path, self.unit)
            .map_err(SceneError::OpFailed)
    }

    /// Export a 1200x900 engineering SVG blueprint of ALL named parts in the scene combined.
    pub fn export_blueprint_svg_scene(&self, path: &Path) -> Result<(), SceneError> {
        let mesh = self.merged_scene_mesh()?;
        crate::render::write_blueprint_svg_with_unit(&mesh, "forma_scene", path, self.unit)
            .map_err(SceneError::OpFailed)
    }

    /// Render a 1200x900 engineering SVG blueprint of ALL named parts in the scene as a String.
    pub fn export_blueprint_svg_scene_string(&self) -> Result<String, SceneError> {
        let mesh = self.merged_scene_mesh()?;
        crate::render::render_blueprint_svg_string_with_unit(&mesh, "forma_scene", self.unit)
            .map_err(SceneError::OpFailed)
    }

    /// Export `mesh` (typically from [`Scene::merged_mesh`]) to in-memory bytes by extension,
    /// using this scene's model unit.
    pub fn export_mesh_bytes(&self, mesh: &PolyMesh, ext: &str) -> Result<Vec<u8>, String> {
        crate::export::export_mesh_bytes_with_unit(mesh, ext, self.unit)
    }

    /// Export the selected or last modified part as GLB, preserving its name.
    /// A scene with only instances is exported as a merged mesh.
    pub fn export_part_glb_bytes(&self, part: Option<&str>) -> Result<Vec<u8>, SceneError> {
        if let Some(name) = part.or_else(|| self.last_part_name()) {
            let mesh = self.get_part(name)?;
            return write_named_glb_bytes(mesh, true, self.unit, name)
                .map_err(SceneError::OpFailed);
        }
        let mesh = self.merged_scene_mesh()?;
        self.export_mesh_bytes(&mesh, "glb")
            .map_err(SceneError::OpFailed)
    }

    /// Export ALL named scene parts and lightweight instances as a hierarchical glTF 2.0 `.glb`
    /// with automatic O(V) structural/geometric deduplication.
    pub fn export_scene_glb_bytes(&self, yup: bool) -> Result<Vec<u8>, SceneError> {
        let opts = GlbSceneOptions { yup, ..Default::default() };
        self.export_scene_glb_bytes_with_options(opts)
    }

    /// Export ALL named scene parts and lightweight instances with explicit `GlbSceneOptions`
    /// (including opt-in `EXT_mesh_gpu_instancing` via the quantized `int4` packaging policy).
    pub fn export_scene_glb_bytes_with_options(&self, opts: GlbSceneOptions) -> Result<Vec<u8>, SceneError> {
        let nodes: Vec<_> = self.placed_nodes().collect();
        crate::export::write_scene_glb_bytes_with_options(&nodes, self.unit, opts)
            .map_err(SceneError::OpFailed)
    }

    /// Iterate named parts followed by lightweight instances, including each world placement.
    pub fn placed_nodes(&self) -> impl Iterator<Item = SceneExportNode<'_>> {
        let parts = self.parts.iter().map(|(name, entry)| SceneExportNode {
            name,
            group: self.part_group(name),
            mesh: &entry.mesh,
            trs: Trs::IDENTITY,
        });
        let instances = self
            .instances
            .values()
            .flatten()
            .map(|inst| SceneExportNode {
                name: &inst.name,
                group: inst.group.as_deref(),
                mesh: &inst.mesh,
                trs: inst.trs,
            });
        parts.chain(instances)
    }

    /// Build a new scene of named meshes by mapping every placed vertex in world space.
    /// Instances become independent parts. Groups and the selected named part are preserved.
    pub fn map_world_vertices(&self, map: impl Fn(Vec3) -> Vec3) -> Self {
        let mut out = Self::new();
        // Coordinate changes preserve face counts. Open meshes must remain available for diagnostics.
        out.strict_manifold = false;
        out.max_faces_per_part = 0;
        out.allow_fs_import = self.allow_fs_import;
        out.fs_import_root = self.fs_import_root.clone();
        out.max_statements = self.max_statements;
        out.assets = self.assets.clone();
        out.query_notes = self.query_notes.clone();
        out.eval_warnings = self.eval_warnings.clone();
        out.unit = self.unit;

        for node in self.placed_nodes() {
            let mut mesh = node.world_mesh().into_owned();
            for point in &mut mesh.verts {
                *point = map(*point);
            }
            // An instance's generated name can coincide with an existing named part.
            let mut name = node.name.to_owned();
            let mut suffix = 2;
            while out.parts.contains_key(&name) {
                name = format!("{}_{suffix}", node.name);
                suffix += 1;
            }
            if let Some(group) = node.group {
                out.part_groups.insert(name.clone(), group.to_owned());
            }
            out.set_part(name, mesh)
                .expect("face budget and strict manifold checks are disabled");
        }
        if self.last_part_name().is_some() {
            out.last_modified.clone_from(&self.last_modified);
        }
        out.strict_manifold = self.strict_manifold;
        out.max_faces_per_part = self.max_faces_per_part;
        out
    }

    /// Collect every named scene part and transformed lightweight instance for multi-object export.
    fn collect_scene_meshes(&self) -> Result<Vec<(String, std::borrow::Cow<'_, PolyMesh>)>, SceneError> {
        if self.parts.is_empty() && self.instances.is_empty() {
            return Err(SceneError::EmptyScene);
        }
        Ok(self
            .placed_nodes()
            .map(|node| (node.name.to_owned(), node.world_mesh()))
            .collect())
    }

    /// Export ALL named scene parts and lightweight instances to in-memory bytes by extension
    /// (`glb`, `obj`, `stl`, `3mf`, `step`, `stp`, `png`, `svg`).
    pub fn export_scene_bytes(&self, ext: &str) -> Result<Vec<u8>, SceneError> {
        match ext.trim_start_matches('.').to_lowercase().as_str() {
            "glb" => self.export_scene_glb_bytes(true),
            "obj" => {
                let meshes = self.collect_scene_meshes()?;
                let refs: Vec<(&str, &PolyMesh)> = meshes
                    .iter()
                    .map(|(n, m)| (n.as_str(), m.as_ref()))
                    .collect();
                crate::export::write_scene_obj_bytes(&refs).map_err(SceneError::OpFailed)
            }
            "3mf" => {
                let meshes = self.collect_scene_meshes()?;
                let refs: Vec<(&str, &PolyMesh)> = meshes
                    .iter()
                    .map(|(n, m)| (n.as_str(), m.as_ref()))
                    .collect();
                crate::export::write_scene_3mf_bytes_with_unit(&refs, self.unit)
                    .map_err(SceneError::OpFailed)
            }
            "stl" => {
                let merged = self.merged_scene_mesh()?;
                crate::export::write_stl_binary_bytes(&merged).map_err(SceneError::OpFailed)
            }
            "step" | "stp" => {
                let meshes = self.collect_scene_meshes()?;
                let refs: Vec<(&str, &PolyMesh)> = meshes
                    .iter()
                    .map(|(n, m)| (n.as_str(), m.as_ref()))
                    .collect();
                crate::export::write_scene_step_bytes_with_unit(&refs, self.unit)
                    .map_err(SceneError::OpFailed)
            }
            "png" => self.render_preview_scene_bytes(512),
            "svg" => self
                .export_blueprint_svg_scene_string()
                .map(String::into_bytes),
            other => Err(SceneError::OpFailed(format!(
                "unsupported scene export extension '.{other}' (supported: .glb, .obj, .stl, .3mf, .step, .stp, .png, .svg)"
            ))),
        }
    }

    /// Export all named scene parts as a multi-part scene file
    /// (`.glb`, `.blend`, `.obj`, `.3mf`, `.stl`, `.step`, `.stp`, `.png`, `.svg`).
    #[cfg(not(target_arch = "wasm32"))]
    pub fn export_scene_path(&self, path: &Path) -> Result<usize, SceneError> {
        let ext = path
            .extension()
            .and_then(|s| s.to_str())
            .map(|s| s.to_lowercase())
            .unwrap_or_default();
        match ext.as_str() {
            "blend" => {
                let bytes = self.export_scene_glb_bytes(true)?;
                crate::export::write_blend_from_glb_bytes(&bytes, path)
                    .map_err(SceneError::OpFailed)?;
                let len = std::fs::metadata(path).map(|m| m.len() as usize).unwrap_or(0);
                Ok(len)
            }
            "glb" | "obj" | "3mf" | "stl" | "step" | "stp" | "png" | "svg" => {
                let bytes = self.export_scene_bytes(&ext)?;
                std::fs::write(path, &bytes).map_err(|e| SceneError::OpFailed(e.to_string()))?;
                Ok(bytes.len())
            }
            _ => Err(SceneError::OpFailed(format!(
                "unsupported scene export extension '.{ext}' (supported: .glb, .blend, .obj, .3mf, .stl, .step, .png, .svg)"
            ))),
        }
    }

    pub fn part_names(&self) -> Vec<String> {
        self.parts.keys().cloned().collect()
    }

    fn part_list_str(&self) -> String {
        if self.parts.is_empty() {
            "none".into()
        } else {
            self.part_names().join(", ")
        }
    }

    pub fn get_part(&self, name: &str) -> Result<&Arc<PolyMesh>, SceneError> {
        self.parts
            .get(name)
            .map(|entry| &entry.mesh)
            .ok_or_else(|| SceneError::UnknownPart(name.to_string(), self.part_list_str()))
    }

    /// Return cached `MeshInvariants` for a named part without recomputing.
    pub fn get_invariants(&self, name: &str) -> Result<&MeshInvariants, SceneError> {
        self.parts
            .get(name)
            .map(|entry| &entry.inv)
            .ok_or_else(|| SceneError::UnknownPart(name.to_string(), self.part_list_str()))
    }

    /// Snapshot cached `MeshInvariants` for all named parts without recomputing.
    pub fn invariants_map(&self) -> BTreeMap<String, MeshInvariants> {
        self.parts
            .iter()
            .map(|(name, entry)| (name.clone(), entry.inv.clone()))
            .collect()
    }

    fn capture_snapshot(&self) -> SceneSnapshot {
        SceneSnapshot {
            parts: self.parts.clone(),
            part_groups: self.part_groups.clone(),
            instances: self.instances.clone(),
            scalars: self.scalars.clone(),
            last_modified: self.last_modified.clone(),
            op_counter: self.op_counter,
            unit: self.unit,
        }
    }

    pub fn begin_transaction(&self) -> SceneTransaction {
        SceneTransaction {
            pre_snapshot: self.capture_snapshot(),
            pre_revision: self.revision,
            snapshots: self.snapshots.clone(),
            undo_stack: self.undo_stack.clone(),
        }
    }

    pub fn commit_transaction(&mut self, tx: SceneTransaction) {
        if self.revision > tx.pre_revision || self.unit != tx.pre_snapshot.unit {
            self.revision = tx.pre_revision + 1;
        }
        // Push the pre-eval snapshot onto undo_stack unless the script already shrank undo_stack
        // (e.g. standalone `eval("undo()")`), in which case preserve the user's explicit undo.
        if self.undo_stack.len() >= tx.undo_stack.len() {
            self.undo_stack.push(tx.pre_snapshot);
            if self.undo_stack.len() > 64 {
                self.undo_stack.remove(0);
            }
        }
    }

    pub fn abort_transaction(&mut self, tx: SceneTransaction) {
        self.parts = tx.pre_snapshot.parts;
        self.part_groups = tx.pre_snapshot.part_groups;
        self.instances = tx.pre_snapshot.instances;
        self.scalars = tx.pre_snapshot.scalars;
        self.last_modified = tx.pre_snapshot.last_modified;
        self.op_counter = tx.pre_snapshot.op_counter;
        self.revision = tx.pre_revision;
        self.unit = tx.pre_snapshot.unit;
        self.snapshots = tx.snapshots;
        self.undo_stack = tx.undo_stack;
        self.query_notes.clear();
        self.eval_warnings.clear();
    }

    pub fn push_undo(&mut self) {
        let snap = self.capture_snapshot();
        self.undo_stack.push(snap);
        if self.undo_stack.len() > 64 {
            self.undo_stack.remove(0);
        }
    }

    pub fn checkpoint(&mut self, name: &str) {
        if !self.snapshots.contains_key(name) && self.snapshots.len() >= 64 {
            if let Some(oldest) = self.snapshots.keys().next().cloned() {
                self.snapshots.remove(&oldest);
            }
        }
        let snap = self.capture_snapshot();
        self.snapshots.insert(name.to_string(), snap);
    }

    pub fn rollback(&mut self, name: &str) -> Result<(), SceneError> {
        let snap = self.snapshots.get(name).cloned().ok_or_else(|| {
            let avail = if self.snapshots.is_empty() {
                String::new()
            } else {
                let names: Vec<&str> = self.snapshots.keys().map(String::as_str).collect();
                format!(" (existing checkpoints: {})", names.join(", "))
            };
            SceneError::UnknownCheckpoint(name.to_string(), avail)
        })?;
        self.push_undo();
        self.parts = snap.parts;
        self.part_groups = snap.part_groups;
        self.instances = snap.instances;
        self.scalars = snap.scalars;
        self.last_modified = snap.last_modified;
        self.op_counter = snap.op_counter;
        self.revision += 1;
        self.unit = snap.unit;
        self.query_notes.clear();
        self.eval_warnings.clear();
        Ok(())
    }

    pub fn undo(&mut self) -> Result<(), SceneError> {
        let snap = self.undo_stack.pop().ok_or(SceneError::NothingToUndo)?;
        self.parts = snap.parts;
        self.part_groups = snap.part_groups;
        self.instances = snap.instances;
        self.scalars = snap.scalars;
        self.last_modified = snap.last_modified;
        self.op_counter = snap.op_counter;
        self.revision += 1;
        self.unit = snap.unit;
        self.query_notes.clear();
        self.eval_warnings.clear();
        Ok(())
    }

    pub fn next_op(&mut self) -> u32 {
        self.op_counter += 1;
        self.op_counter
    }

    pub fn set_part(&mut self, name: impl Into<String>, mut mesh: PolyMesh) -> Result<MeshInvariants, SceneError> {
        let name = name.into();
        if self.max_faces_per_part > 0 && mesh.faces.len() > self.max_faces_per_part {
            return Err(SceneError::OpFailed(format!(
                "part '{name}' has {} faces, exceeding safety budget ({})",
                mesh.faces.len(),
                self.max_faces_per_part
            )));
        }
        let mut inv = MeshInvariants::compute(&mesh);
        if inv.boundary_edges == 0 && inv.signed_volume < 0.0 {
            mesh.flip_winding();
            inv = MeshInvariants::compute(&mesh);
        }
        let mut cached_overlap = if inv.components <= 1 {
            Some(OverlapCheck::Clear)
        } else {
            None
        };
        let mut cached_self_ix = None;
        if self.strict_manifold {
            if mesh.faces.is_empty() {
                return Err(SceneError::InvariantViolation {
                    part: name,
                    reason: "empty result: no geometry is left (for cut/intersect the tool contains the part, the operands do not overlap, or what remains is thinner than the boolean tolerance)".into(),
                });
            }
            if !inv.watertight || !inv.consistent_winding || inv.non_manifold_edges > 0 || inv.nan_verts > 0 {
                let diag = crate::boolean::diagnose_bad_edges(&mesh)
                    .map(|d| format!("; {d}"))
                    .unwrap_or_default();
                return Err(SceneError::InvariantViolation {
                    part: name,
                    reason: format!(
                        "non-manifold result (WT={}, CW={}, NM={}, B={}, NaN={}){diag}",
                        inv.watertight,
                        inv.consistent_winding,
                        inv.non_manifold_edges,
                        inv.boundary_edges,
                        inv.nan_verts
                    ),
                });
            }
            if inv.has_negligible_volume() {
                return Err(SceneError::InvariantViolation {
                    part: name,
                    reason: format!(
                        "zero or negligible volume solid (vol={:.3e}, vol/area^1.5={:.1e}, minimum {:.0e})",
                        inv.signed_volume,
                        inv.compactness(),
                        crate::invariants::MIN_COMPACTNESS
                    ),
                });
            }
            let overlap = if inv.components > 1 {
                crate::boolean::check_overlapping_components(&mesh)
            } else {
                OverlapCheck::Clear
            };
            if overlap == OverlapCheck::Overlap {
                return Err(SceneError::InvariantViolation {
                    part: name,
                    reason: format!(
                        "overlapping/self-intersecting multi-shell mesh ({} components overlap; use union=true or separate instances)",
                        inv.components
                    ),
                });
            }
            if overlap == OverlapCheck::Unverified {
                return Err(SceneError::InvariantViolation {
                    part: name,
                    reason: format!(
                        "shell overlap check exceeded its work budget ({} shells too densely interleaved to verify; union or split the part, or run without --strict)",
                        inv.components
                    ),
                });
            }
            cached_overlap = Some(overlap);
            match crate::boolean::check_self_intersections_with_witness(&mesh, crate::boolean::SELF_INTERSECTION_BUDGET) {
                (OverlapCheck::Clear, _) => {
                    cached_self_ix = Some(OverlapCheck::Clear);
                }
                (OverlapCheck::Overlap, witness) => {
                    let loc = witness
                        .filter(|p| p.is_finite())
                        .map(|p| {
                            format!(
                                " near ({:.3}, {:.3}, {:.3}); reduce bevel/shell/solidify thickness or widen overlap/clearance",
                                p.x, p.y, p.z
                            )
                        })
                        .unwrap_or_default();
                    return Err(SceneError::InvariantViolation {
                        part: name,
                        reason: format!("self-intersecting surface (faces of one shell pass through each other){loc}"),
                    });
                }
                (OverlapCheck::Unverified, _) => {
                    return Err(SceneError::InvariantViolation {
                        part: name,
                        reason: "self-intersection check exceeded its work budget (mesh too dense to verify; simplify or run without --strict)".into(),
                    });
                }
            }
        }
        self.last_modified = Some(name.clone());
        self.scalars.remove(&name);
        let entry = Arc::new(CachedPart::new(
            Arc::new(mesh),
            inv.clone(),
            cached_overlap,
            cached_self_ix,
        ));
        self.parts.insert(name, entry);
        self.revision += 1;
        Ok(inv)
    }

    pub fn last_part_name(&self) -> Option<&str> {
        self.last_modified.as_deref().filter(|n| self.parts.contains_key(*n))
    }

    pub fn remove_part(&mut self, name: &str) -> Result<(), SceneError> {
        let removed_part = self.parts.remove(name).is_some();
        let removed_inst = self.instances.remove(name).is_some();
        self.part_groups.remove(name);
        if removed_part || removed_inst {
            if self.last_modified.as_deref() == Some(name) {
                self.last_modified = self.parts.keys().next_back().cloned();
            }
            self.revision += 1;
            Ok(())
        } else {
            Err(SceneError::UnknownPart(name.to_string(), self.part_list_str()))
        }
    }

    /// Assign a hierarchical slash-separated group path (e.g. `"pavilion/drum"`) to an existing part
    /// or instance set. Used by glTF scene export to build clean parent/child node hierarchies.
    pub fn set_part_group(&mut self, name: &str, group: impl AsRef<str>) -> Result<(), SceneError> {
        let clean: String = group
            .as_ref()
            .split('/')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .collect::<Vec<_>>()
            .join("/");
        let mut found = false;
        if self.parts.contains_key(name) {
            if clean.is_empty() {
                self.part_groups.remove(name);
            } else {
                self.part_groups.insert(name.to_string(), clean.clone());
            }
            found = true;
        }
        if let Some(list) = self.instances.get_mut(name) {
            let grp_opt = if clean.is_empty() { None } else { Some(clean) };
            for inst in list.iter_mut() {
                inst.group = grp_opt.clone();
            }
            found = true;
        }
        if !found {
            return Err(SceneError::UnknownPart(name.to_string(), self.part_list_str()));
        }
        self.revision += 1;
        Ok(())
    }

    /// Look up the hierarchical group path assigned to a named part, if any.
    pub fn part_group(&self, name: &str) -> Option<&str> {
        self.part_groups.get(name).map(String::as_str)
    }

    /// Register a lightweight instanced set sharing ONE `Arc<PolyMesh>` prototype across `transforms`.
    /// Under `strict_manifold`, validates the prototype ONCE (O(1) per instance!).
    pub fn add_instances(
        &mut self,
        name: impl Into<String>,
        mut proto: PolyMesh,
        transforms: Vec<Trs>,
        group: Option<String>,
    ) -> Result<usize, SceneError> {
        let name = name.into();
        if transforms.is_empty() {
            return Err(SceneError::OpFailed(format!("inst '{name}' requires at least 1 transform")));
        }
        if self.max_faces_per_part > 0 && proto.faces.len() > self.max_faces_per_part {
            return Err(SceneError::OpFailed(format!(
                "instance prototype '{name}' has {} faces, exceeding safety budget ({})",
                proto.faces.len(),
                self.max_faces_per_part
            )));
        }
        let mut inv = MeshInvariants::compute(&proto);
        if inv.boundary_edges == 0 && inv.signed_volume < 0.0 {
            proto.flip_winding();
            inv = MeshInvariants::compute(&proto);
        }
        if self.strict_manifold {
            if proto.faces.is_empty() {
                return Err(SceneError::InvariantViolation {
                    part: name,
                    reason: "empty instance prototype".into(),
                });
            }
            if !inv.watertight || !inv.consistent_winding || inv.non_manifold_edges > 0 || inv.nan_verts > 0 {
                return Err(SceneError::InvariantViolation {
                    part: name,
                    reason: format!(
                        "non-manifold instance prototype (WT={}, CW={}, NM={}, B={}, NaN={})",
                        inv.watertight,
                        inv.consistent_winding,
                        inv.non_manifold_edges,
                        inv.boundary_edges,
                        inv.nan_verts
                    ),
                });
            }
            if inv.has_negligible_volume() {
                return Err(SceneError::InvariantViolation {
                    part: name,
                    reason: format!("zero or negligible volume instance prototype (vol={:.3e})", inv.signed_volume),
                });
            }
            if let OverlapCheck::Overlap =
                crate::boolean::check_self_intersections(&proto, crate::boolean::SELF_INTERSECTION_BUDGET)
            {
                return Err(SceneError::InvariantViolation {
                    part: name,
                    reason: "self-intersecting instance prototype".into(),
                });
            }
        }
        let clean_group = group.and_then(|g| {
            let s: String = g
                .split('/')
                .map(str::trim)
                .filter(|seg| !seg.is_empty())
                .collect::<Vec<_>>()
                .join("/");
            if s.is_empty() { None } else { Some(s) }
        });
        let arc_proto = Arc::new(proto);
        let count = transforms.len();
        let entries: Vec<SceneInstance> = transforms
            .into_iter()
            .enumerate()
            .map(|(i, trs)| SceneInstance {
                name: if count == 1 {
                    name.clone()
                } else {
                    format!("{name}_{i}")
                },
                mesh: Arc::clone(&arc_proto),
                trs,
                group: clean_group.clone(),
            })
            .collect();
        self.instances.insert(name, entries);
        self.revision += 1;
        Ok(count)
    }

    /// Total number of lightweight scene instances currently registered across all instance sets.
    pub fn total_instance_count(&self) -> usize {
        self.instances.values().map(Vec::len).sum()
    }

    // --- High-level modeling commands ---

    pub fn add_box(&mut self, name: &str, sx: f64, sy: f64, sz: f64, at: Vec3) -> Result<MeshInvariants, SceneError> {
        if !sx.is_finite() || !sy.is_finite() || !sz.is_finite() || sx <= 1e-9 || sy <= 1e-9 || sz <= 1e-9 {
            return Err(SceneError::OpFailed(format!(
                "box requires positive dimensions (sx={sx}, sy={sy}, sz={sz})"
            )));
        }
        let op = self.next_op();
        let mut m = primitives::make_box(sx, sy, sz, op);
        m.translate(at);
        self.set_part(name, m)
    }

    pub fn add_cyl(&mut self, name: &str, r: f64, h: f64, segs: usize, at: Vec3, axis: char) -> Result<MeshInvariants, SceneError> {
        if !r.is_finite() || !h.is_finite() || r <= 1e-9 || h <= 1e-9 {
            return Err(SceneError::OpFailed(format!(
                "cyl requires positive radius and height (r={r}, h={h})"
            )));
        }
        let op = self.next_op();
        let mut m = primitives::make_cylinder(r, h, segs, op);
        match axis.to_ascii_lowercase() {
            'x' => m.rotate_deg(0.0, 90.0, 0.0),
            'y' => m.rotate_deg(90.0, 0.0, 0.0),
            _ => {}
        }
        m.translate(at);
        self.set_part(name, m)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "public Scene primitive constructor API"
    )]
    pub fn add_cone(&mut self, name: &str, r_bot: f64, r_top: f64, h: f64, segs: usize, at: Vec3, axis: char) -> Result<MeshInvariants, SceneError> {
        if !h.is_finite() || h <= 1e-9 || !r_bot.is_finite() || !r_top.is_finite() || r_bot < 0.0 || r_top < 0.0 || r_bot.max(r_top) <= 1e-9 {
            return Err(SceneError::OpFailed(format!(
                "cone requires positive height and at least one positive radius (r0={r_bot}, r1={r_top}, h={h})"
            )));
        }
        let op = self.next_op();
        let mut m = primitives::make_cone(r_bot, r_top, h, segs, op);
        match axis.to_ascii_lowercase() {
            'x' => m.rotate_deg(0.0, 90.0, 0.0),
            'y' => m.rotate_deg(90.0, 0.0, 0.0),
            _ => {}
        }
        m.translate(at);
        self.set_part(name, m)
    }

    pub fn add_sphere(&mut self, name: &str, r: f64, u: usize, v: usize, at: Vec3) -> Result<MeshInvariants, SceneError> {
        if !r.is_finite() || r <= 1e-9 {
            return Err(SceneError::OpFailed(format!("sphere requires positive radius (r={r})")));
        }
        let op = self.next_op();
        let mut m = primitives::make_sphere(r, u, v, op);
        m.translate(at);
        self.set_part(name, m)
    }

    pub fn add_torus(&mut self, name: &str, major: f64, minor: f64, maj_s: usize, min_s: usize, at: Vec3) -> Result<MeshInvariants, SceneError> {
        if !major.is_finite() || !minor.is_finite() || major <= 1e-9 || minor <= 1e-9 {
            return Err(SceneError::OpFailed(format!(
                "torus requires positive major and minor radii (R={major}, r={minor})"
            )));
        }
        let op = self.next_op();
        let mut m = primitives::make_torus(major, minor, maj_s, min_s, op);
        m.translate(at);
        self.set_part(name, m)
    }

    pub fn add_revolve(&mut self, name: &str, profile: &[(f64, f64)], segs: usize, at: Vec3) -> Result<MeshInvariants, SceneError> {
        let op = self.next_op();
        let mut m = primitives::make_revolve(profile, segs, op).map_err(SceneError::OpFailed)?;
        m.translate(at);
        self.set_part(name, m)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "public Scene primitive constructor API"
    )]
    pub fn add_arc_tube(
        &mut self,
        name: &str,
        center: Vec3,
        rx: f64,
        rz: f64,
        start_deg: f64,
        end_deg: f64,
        tube_r: f64,
        arc_segs: usize,
        ring_segs: usize,
    ) -> Result<MeshInvariants, SceneError> {
        let op = self.next_op();
        let m = primitives::make_arc_tube(center, rx, rz, start_deg, end_deg, tube_r, arc_segs, ring_segs, op)
            .map_err(SceneError::OpFailed)?;
        self.set_part(name, m)
    }

    pub fn add_tube(&mut self, name: &str, pts: &[Vec3], r: f64, ring_segs: usize, closed: bool) -> Result<MeshInvariants, SceneError> {
        let op = self.next_op();
        let m = primitives::make_tube(pts, r, ring_segs, closed, op).map_err(SceneError::OpFailed)?;
        self.set_part(name, m)
    }

    pub fn add_extrude_2d(&mut self, name: &str, pts: &[(f64, f64)], z0: f64, z1: f64) -> Result<MeshInvariants, SceneError> {
        let op = self.next_op();
        let m = primitives::make_extrude_2d(pts, z0, z1, op).map_err(SceneError::OpFailed)?;
        self.set_part(name, m)
    }

    pub fn boolean_parts(&mut self, target: &str, other: &str, op_kind: BoolOp, keep_other: bool) -> Result<MeshInvariants, SceneError> {
        let a = Arc::clone(self.get_part(target)?);
        let b = Arc::clone(self.get_part(other)?);
        let op = self.next_op();
        let res = boolean_op(&a, &b, op_kind, Some(other), op).map_err(SceneError::OpFailed)?;
        let inv = self.set_part(target, res)?;
        if !keep_other && target != other {
            self.parts.remove(other);
        }
        Ok(inv)
    }

    pub fn extrude(&mut self, target: &str, sel: &FaceSelector, dist: f64, dir: Option<Vec3>) -> Result<MeshInvariants, SceneError> {
        let m = Arc::clone(self.get_part(target)?);
        let op = self.next_op();
        let res = ops::extrude_faces(&m, sel, dist, dir, op).map_err(SceneError::OpFailed)?;
        self.set_part(target, res)
    }

    pub fn inset(&mut self, target: &str, sel: &FaceSelector, amount: f64, depth: f64) -> Result<MeshInvariants, SceneError> {
        let m = Arc::clone(self.get_part(target)?);
        let op = self.next_op();
        let res = ops::inset_faces(&m, sel, amount, depth, op).map_err(SceneError::OpFailed)?;
        self.set_part(target, res)
    }

    pub fn bevel(&mut self, target: &str, sel: &EdgeSelector, width: f64, segments: usize) -> Result<MeshInvariants, SceneError> {
        let m = Arc::clone(self.get_part(target)?);
        let op = self.next_op();
        let (res, warn) = ops::bevel_edges_with_warning(&m, sel, width, segments, op).map_err(SceneError::OpFailed)?;
        if let Some(msg) = warn {
            self.push_warning(msg);
        }
        self.set_part(target, res)
    }

    pub fn subsurf(&mut self, target: &str, levels: usize) -> Result<MeshInvariants, SceneError> {
        let m = Arc::clone(self.get_part(target)?);
        let op = self.next_op();
        if levels > 4 {
            self.push_warning(format!(
                "subsurf: levels={levels} clamped to 4 (supported range 0..=4)"
            ));
        }
        let res = ops::subsurf_catmull_clark(&m, levels, op);
        self.set_part(target, res)
    }

    pub fn shell(&mut self, target: &str, thickness: f64, open_top: bool) -> Result<MeshInvariants, SceneError> {
        let m = Arc::clone(self.get_part(target)?);
        let op = self.next_op();
        let res = ops::shell_solid(&m, thickness, open_top, op).map_err(SceneError::OpFailed)?;
        self.set_part(target, res)
    }

    pub fn transform(&mut self, target: &str, translate: Vec3, rotate_deg: Vec3, scale: Vec3) -> Result<MeshInvariants, SceneError> {
        if !scale.x.is_finite() || !scale.y.is_finite() || !scale.z.is_finite()
            || scale.x.abs() <= 1e-9 || scale.y.abs() <= 1e-9 || scale.z.abs() <= 1e-9
        {
            return Err(SceneError::OpFailed(format!(
                "scale requires non-zero finite axes (sx={}, sy={}, sz={})",
                scale.x, scale.y, scale.z
            )));
        }
        let mut m = (**self.get_part(target)?).clone();
        if (scale.x - 1.0).abs() > 1e-12 || (scale.y - 1.0).abs() > 1e-12 || (scale.z - 1.0).abs() > 1e-12 {
            m.scale(scale);
        }
        if rotate_deg.len_sq() > 1e-12 {
            m.rotate_deg(rotate_deg.x, rotate_deg.y, rotate_deg.z);
        }
        if translate.len_sq() > 1e-12 {
            m.translate(translate);
        }
        self.set_part(target, m)
    }

    /// Relational placement: place `target` resting on `z = z_val` (min_z aligned).
    pub fn align_bottom_z(&mut self, target: &str, z_val: f64) -> Result<MeshInvariants, SceneError> {
        let mut m = (**self.get_part(target)?).clone();
        let bb = m.aabb();
        if bb.is_valid() {
            m.translate(Vec3::new(0.0, 0.0, z_val - bb.min.z));
        }
        self.set_part(target, m)
    }

    /// Relational placement: place `target` directly on top of `base` (flush in Z).
    pub fn place_on(&mut self, target: &str, base: &str) -> Result<MeshInvariants, SceneError> {
        let base_bb = self.get_part(base)?.aabb();
        self.align_bottom_z(target, base_bb.max.z)
    }

    pub fn mirror(&mut self, target: &str, axis: char, union_with_orig: bool) -> Result<MeshInvariants, SceneError> {
        let m = Arc::clone(self.get_part(target)?);
        let op = self.next_op();
        let res = ops::mirror_mesh(&m, axis, union_with_orig, op).map_err(SceneError::OpFailed)?;
        self.set_part(target, res)
    }

    pub fn array_linear(&mut self, target: &str, count: usize, step: Vec3, union_all: bool) -> Result<MeshInvariants, SceneError> {
        let m = Arc::clone(self.get_part(target)?);
        let op = self.next_op();
        let res = ops::array_linear_bounded(&m, count, step, union_all, self.max_faces_per_part, op)
            .map_err(SceneError::OpFailed)?;
        self.set_part(target, res)
    }

    pub fn array_radial(&mut self, target: &str, count: usize, union_all: bool) -> Result<MeshInvariants, SceneError> {
        let m = Arc::clone(self.get_part(target)?);
        let op = self.next_op();
        let res = ops::array_radial_ex_bounded(&m, count, 0.0, 'z', union_all, self.max_faces_per_part, op)
            .map_err(SceneError::OpFailed)?;
        self.set_part(target, res)
    }

    /// Combine all visible non-`socket_*` scene parts and instances into a single `PolyMesh`
    /// (falls back to `merged_scene_mesh` if every part is a `socket_*` marker).
    pub fn merged_visual_scene_mesh(&self) -> Result<PolyMesh, SceneError> {
        if self.parts.is_empty() && self.instances.is_empty() {
            return Err(SceneError::EmptyScene);
        }
        let mut out: Option<PolyMesh> = None;
        for (name, p) in &self.parts {
            if name.starts_with(crate::fcmesh::SOCKET_PREFIX) {
                continue;
            }
            match &mut out {
                None => out = Some((*p.mesh).clone()),
                Some(acc) => acc.append_mesh(&p.mesh),
            }
        }
        for inst_list in self.instances.values() {
            for inst in inst_list {
                if inst.name.starts_with(crate::fcmesh::SOCKET_PREFIX) {
                    continue;
                }
                let transformed = inst.trs.transform_mesh(&inst.mesh);
                match &mut out {
                    None => out = Some(transformed),
                    Some(acc) => acc.append_mesh(&transformed),
                }
            }
        }
        match out {
            Some(m) => Ok(m),
            None => self.merged_scene_mesh(),
        }
    }

    /// Combine ALL named scene parts into a single `PolyMesh`, preserving every part's materials and colors.
    pub fn merged_scene_mesh(&self) -> Result<PolyMesh, SceneError> {
        if self.parts.is_empty() && self.instances.is_empty() {
            return Err(SceneError::EmptyScene);
        }
        let mut out: Option<PolyMesh> = None;
        for p in self.parts.values() {
            match &mut out {
                None => out = Some((*p.mesh).clone()),
                Some(acc) => acc.append_mesh(&p.mesh),
            }
        }
        for inst_list in self.instances.values() {
            for inst in inst_list {
                let transformed = inst.trs.transform_mesh(&inst.mesh);
                match &mut out {
                    None => out = Some(transformed),
                    Some(acc) => acc.append_mesh(&transformed),
                }
            }
        }
        out.ok_or(SceneError::EmptyScene)
    }

    /// Return the requested part, or the last modified part (avoiding exporting leaked temp operands).
    pub fn merged_mesh(&self, part_opt: Option<&str>) -> Result<PolyMesh, SceneError> {
        if let Some(p) = part_opt {
            return Ok((**self.get_part(p)?).clone());
        }
        if let Some(entry) = self.last_part_name().and_then(|last| self.parts.get(last)) {
            return Ok((*entry.mesh).clone());
        }
        self.merged_scene_mesh()
    }

    pub fn export(&self, path: &Path, part_opt: Option<&str>) -> Result<MeshInvariants, SceneError> {
        if let Some(p) = part_opt.or_else(|| self.last_part_name()) {
            let entry = self
                .parts
                .get(p)
                .ok_or_else(|| SceneError::UnknownPart(p.to_string(), self.part_list_str()))?;
            export_mesh_with_name(&entry.mesh, path, self.unit, p).map_err(SceneError::OpFailed)?;
            return Ok(entry.inv.clone());
        }
        let mesh = self.merged_scene_mesh()?;
        export_mesh_with_unit(&mesh, path, self.unit).map_err(SceneError::OpFailed)?;
        Ok(MeshInvariants::compute(&mesh))
    }

    /// Build a compact (~80-150 token) spatial & topological observation of the scene.
    pub fn observe(&self, elapsed_ms: f64, prev: Option<&BTreeMap<String, MeshInvariants>>) -> Observation {
        let mut invs = BTreeMap::new();
        let mut warnings = self.eval_warnings.clone();
        let mut lines = vec![String::new()];

        let mut all_manifold = true;
        let collapse_unchanged = prev.is_some() && self.parts.len() > 2;
        let mut unchanged_names: Vec<&str> = Vec::new();
        for (name, entry) in &self.parts {
            let inv = &entry.inv;
            let mut part_has_issue = false;
            if !inv.watertight || !inv.consistent_winding || inv.non_manifold_edges > 0 || inv.nan_verts > 0 || inv.has_negligible_volume() {
                all_manifold = false;
                part_has_issue = true;
                warnings.push(format!(
                    "part '{name}' invalid solid (WT={} CW={} NM={} B={} vol={:.3e})",
                    inv.watertight, inv.consistent_winding, inv.non_manifold_edges, inv.boundary_edges, inv.volume
                ));
            }
            let overlap = entry.overlap_check();
            if overlap == OverlapCheck::Overlap {
                all_manifold = false;
                part_has_issue = true;
                warnings.push(format!(
                    "part '{name}' has overlapping/self-intersecting shells ({} components; use union=true)",
                    inv.components
                ));
            }
            if overlap == OverlapCheck::Unverified {
                part_has_issue = true;
                warnings.push(format!(
                    "part '{name}': shell overlap check unverified (work budget exceeded; {} shells too densely interleaved to verify)",
                    inv.components
                ));
            }
            if overlap != OverlapCheck::Overlap {
                match entry.self_ix_check() {
                    OverlapCheck::Clear => {}
                    OverlapCheck::Overlap => {
                        all_manifold = false;
                        part_has_issue = true;
                        warnings.push(format!("part '{name}' has a self-intersecting surface (faces pass through each other)"));
                    }
                    OverlapCheck::Unverified => {
                        part_has_issue = true;
                        warnings.push(format!("part '{name}': self-intersection check unverified (work budget exceeded)"));
                    }
                }
            }
            if inv.degenerate_faces > 0 {
                part_has_issue = true;
                warnings.push(format!("part '{name}' has {} micro-sliver faces", inv.degenerate_faces));
            }
            let part_changed = match prev.and_then(|pm| pm.get(name)) {
                None => true,
                Some(old) => {
                    (inv.volume - old.volume).abs() > 1e-4
                        || inv.faces != old.faces
                        || inv.verts != old.verts
                        || inv.components != old.components
                        || (0..3).any(|k| {
                            (inv.bbox_min[k] - old.bbox_min[k]).abs() > 1e-5
                                || (inv.bbox_max[k] - old.bbox_max[k]).abs() > 1e-5
                        })
                }
            };
            if collapse_unchanged && !part_changed && !part_has_issue {
                unchanged_names.push(name.as_str());
            } else {
                lines.push(inv.summary_line(name));
            }
            invs.insert(name.clone(), inv.clone());
        }
        if !unchanged_names.is_empty() {
            const MAX_LISTED: usize = 12;
            let preview = if unchanged_names.len() <= MAX_LISTED {
                unchanged_names.join(", ")
            } else {
                format!(
                    "{}, +{} more",
                    unchanged_names[..MAX_LISTED].join(", "),
                    unchanged_names.len() - MAX_LISTED
                )
            };
            lines.push(format!("unchanged({}): {} (all WT=ok)", unchanged_names.len(), preview));
        }

        if !self.instances.is_empty() {
            let total_inst = self.total_instance_count();
            let summary: Vec<String> = self
                .instances
                .iter()
                .map(|(k, v)| {
                    if let Some(g) = v.first().and_then(|e| e.group.as_deref()) {
                        format!("{k} x{} [{g}]", v.len())
                    } else {
                        format!("{k} x{}", v.len())
                    }
                })
                .collect();
            lines.push(format!(
                "instances: {} ({} proto{}: {})",
                total_inst,
                self.instances.len(),
                if self.instances.len() == 1 { "" } else { "s" },
                summary.join(", ")
            ));
        }

        let status = if all_manifold { "OK" } else { "ERR" };
        let inst_suffix = if self.instances.is_empty() {
            String::new()
        } else {
            format!(" insts={}", self.total_instance_count())
        };
        lines[0] = if self.unit == Unit::default() {
            format!("{status} [{elapsed_ms:.2}ms] parts={}{inst_suffix}", self.parts.len())
        } else {
            format!(
                "{status} [{elapsed_ms:.2}ms] parts={}{inst_suffix} unit={}",
                self.parts.len(),
                self.unit
            )
        };

        let mut diff_parts = Vec::new();
        if let Some(prev_map) = prev {
            for (name, cur) in &invs {
                if let Some(old) = prev_map.get(name) {
                    let dv = cur.volume - old.volume;
                    let df = cur.faces as i64 - old.faces as i64;
                    if dv.abs() > 1e-4 || df != 0 {
                        diff_parts.push(format!("{name}: vol {dv:+.3} -> {:.3} | F {df:+}", cur.volume));
                    }
                } else {
                    diff_parts.push(format!("+{name} (vol={:.3})", cur.volume));
                }
            }
            for old_name in prev_map.keys() {
                if !invs.contains_key(old_name) {
                    diff_parts.push(format!("-{old_name}"));
                }
            }
        }
        let diff = diff_parts.join("; ");
        if !diff.is_empty() {
            lines.push(format!("diff: {diff}"));
        }
        if !warnings.is_empty() {
            lines.push(format!("WARN: {}", warnings.join(" | ")));
        }
        for note in &self.query_notes {
            lines.push(format!("query: {note}"));
        }
        if let Some(sync) = self.sync_status(true) {
            lines.push(sync);
        }

        Observation {
            ok: all_manifold,
            elapsed_ms,
            parts: invs,
            diff,
            warnings,
            text: lines.join("\n"),
        }
    }

    /// Return a compact invariant & tag report for a single named part (on-demand drill-down).
    pub fn observe_part(&self, name: &str) -> Result<String, SceneError> {
        let entry = self
            .parts
            .get(name)
            .ok_or_else(|| SceneError::UnknownPart(name.to_string(), self.part_list_str()))?;
        let mut lines = vec![entry.inv.summary_line(name)];
        if self.unit != Unit::default() {
            lines.push(format!("unit={}", self.unit));
        }
        if let Some(sync) = self.sync_status(false) {
            lines.push(sync);
        }
        Ok(lines.join("\n"))
    }

    /// Run deterministic Layer A geometric craftsmanship lint & pairwise assembly contact graph.
    pub fn lint(&self, opts: crate::invariants::LintOptions) -> crate::invariants::LintReport {
        use crate::invariants::{lint_part_invariants, LintFinding, LintReport, LintSeverity};
        use crate::spatial::{classify_contact, ContactKind, PartContact};

        let mut findings: Vec<LintFinding> = Vec::new();
        let total_parts = self.parts.len();
        for (name, entry) in &self.parts {
            lint_part_invariants(name, &entry.inv, total_parts, opts, &mut findings);
        }

        let mut entries = Vec::with_capacity(total_parts + self.total_instance_count());
        for (name, part) in &self.parts {
            entries.push(ContactMesh {
                name,
                source: &part.mesh,
                transform: None,
                bounds: Aabb {
                    min: Vec3::from_array(part.inv.bbox_min),
                    max: Vec3::from_array(part.inv.bbox_max),
                },
                transformed: Default::default(),
            });
        }
        for instances in self.instances.values() {
            let Some(first) = instances.first() else { continue };
            let local = first.mesh.aabb();
            for inst in instances {
                let mut bounds = Aabb::empty();
                for x in [local.min.x, local.max.x] {
                    for y in [local.min.y, local.max.y] {
                        for z in [local.min.z, local.max.z] {
                            bounds.include(inst.trs.apply_point(Vec3::new(x, y, z)));
                        }
                    }
                }
                entries.push(ContactMesh {
                    name: &inst.name,
                    source: &inst.mesh,
                    transform: (!inst.trs.is_identity()).then_some(inst.trs),
                    bounds,
                    transformed: Default::default(),
                });
            }
        }
        entries.sort_by(|a, b| a.bounds.min.x.total_cmp(&b.bounds.min.x));
        let mut scene_bounds = Aabb::empty();
        for entry in &entries {
            scene_bounds.include(entry.bounds.min);
            scene_bounds.include(entry.bounds.max);
        }
        let margin = opts.grazing_ratio * scene_bounds.size().len().max(1e-9);
        let mut contacts = Vec::new();
        // Preserve the previous maximum of 64 choose 2 comparisons on dense scenes.
        let mut remaining = 2016;
        'pairs: for (i, a) in entries.iter().enumerate() {
            for b in &entries[i + 1..] {
                if b.bounds.min.x > a.bounds.max.x + margin {
                    break;
                }
                if remaining == 0 {
                    findings.push(LintFinding {
                        severity: LintSeverity::Warn,
                        code: "CONTACT_CHECK_INCOMPLETE".into(),
                        part: "scene".into(),
                        message: "contact check reached its pair budget; some pairs were not checked".into(),
                    });
                    break 'pairs;
                }
                remaining -= 1;
                if !a.bounds.overlaps(&b.bounds, margin) {
                    continue;
                }
                let (na, nb) = if a.name <= b.name {
                    (a.name, b.name)
                } else {
                    (b.name, a.name)
                };
                let (kind, dist) = classify_contact(a.mesh(), b.mesh(), opts.grazing_ratio);
                if kind != ContactKind::Disjoint {
                    contacts.push(PartContact {
                        a: na.into(),
                        b: nb.into(),
                        kind,
                        min_distance: dist,
                    });
                }
                match kind {
                    ContactKind::Intersecting => findings.push(LintFinding {
                        severity: LintSeverity::Warn,
                        code: "PART_INTERSECTION".into(),
                        part: format!("{na}<->{nb}"),
                        message: "parts volumetrically interpenetrate (add clearance or boolean-union)".into(),
                    }),
                    ContactKind::NearGap => findings.push(LintFinding {
                        severity: LintSeverity::Warn,
                        code: "GRAZING_GAP".into(),
                        part: format!("{na}<->{nb}"),
                        message: format!(
                            "unintended micro-gap (min_dist={dist:.5}); seat flush with on()/align() or widen clearance"
                        ),
                    }),
                    ContactKind::FlushContact | ContactKind::Disjoint => {}
                }
            }
        }

        LintReport {
            clean: findings.is_empty(),
            findings,
            contacts,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cached_part_persists_across_snapshots_and_unverified_still_checks_self_ix() {
        let mut s = Scene::new();
        s.strict_manifold = true;
        s.add_box("a", 2.0, 2.0, 2.0, Vec3::ZERO).unwrap();
        let entry_ptr = Arc::clone(s.parts.get("a").unwrap());
        assert_eq!(entry_ptr.overlap.get(), Some(&OverlapCheck::Clear));
        assert_eq!(entry_ptr.self_ix.get(), Some(&OverlapCheck::Clear));

        s.checkpoint("v1");
        s.add_box("a", 4.0, 4.0, 4.0, Vec3::ZERO).unwrap();
        assert!(!Arc::ptr_eq(&entry_ptr, s.parts.get("a").unwrap()));
        s.rollback("v1").unwrap();
        assert!(Arc::ptr_eq(&entry_ptr, s.parts.get("a").unwrap()));

        // Simulate an Unverified multi-shell overlap alongside a self-intersecting single shell:
        // observe() must NOT skip self_ix_check() when overlap is Unverified.
        let mut m = primitives::make_box(2.0, 2.0, 2.0, 1);
        let corner = m
            .verts
            .iter()
            .position(|v| v.x > 0.0 && v.y > 0.0 && v.z > 0.0)
            .unwrap();
        m.verts[corner] = Vec3::new(-3.0, -3.0, -0.2);
        let inv = MeshInvariants::compute(&m);
        let entry = Arc::new(CachedPart::new(
            Arc::new(m),
            inv,
            Some(OverlapCheck::Unverified),
            None,
        ));
        let mut s2 = Scene::new();
        s2.parts.insert("bad".into(), entry);
        let obs = s2.observe(1.0, None);
        assert!(!obs.ok, "self-intersection must mark ok=false even when overlap is Unverified");
        assert!(obs.text.starts_with("ERR [1.00ms]"), "obs.text={}", obs.text);
        assert!(obs.warnings.iter().any(|w| w.contains("unverified")), "{:?}", obs.warnings);
        assert!(obs.warnings.iter().any(|w| w.contains("self-intersecting")), "{:?}", obs.warnings);
        assert_eq!(
            s2.parts.get("bad").unwrap().self_ix.get(),
            Some(&OverlapCheck::Overlap),
            "self_ix result should be cached after observe()"
        );
    }
}
