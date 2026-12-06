//! forma-core: Headless, transactional, agent-native 3D polyhedral modeling kernel.
//!
//! Designed around:
//! - Double-precision polyhedral meshes with persistent topological lineage/tags
//! - Semantic & geometric selectors (zero reliance on fragile integer indices)
//! - Tolerance-guided BVH-localized CSG booleans with coplanar tie-breaking, repair, and perturbation retry
//! - Catmull-Clark subdivision, polyhedral bevel, extrude, inset, revolve, sweep, shell, solidify, deformers
//! - Copy-on-write (Arc) transactional snapshots/rollback and automatic topological invariants
//! - Compact (~100-token) spatial/topological observation & delta channel
//! - Native binary GLB (glTF 2.0 Y-up), faceted STEP AP214, 3MF, OBJ, and binary STL export
//! - A scene-level model length unit (default metre) that unit-aware exporters (3MF, STEP, GLB) honour

pub mod boolean;
pub mod curves;
pub mod deform;
pub mod export;
pub mod fcmesh;
pub mod features;
pub mod import;
pub mod instancing;
pub mod invariants;
pub mod math;
pub mod mesh;
pub mod ops;
pub mod primitives;
pub mod remesh;
pub mod render;
pub mod scene;
pub mod selector;
pub mod spatial;
pub mod units;
pub mod uv;
pub mod uv_policy;

pub use features::{CylindricalFeature, MeshFeatures, PlanarRegion, WallThicknessReport};
pub use invariants::{LintFinding, LintOptions, LintReport, LintSeverity, MeshInvariants};
pub use mesh::{Face, LineageId, Material, PolyMesh};
pub use scene::{Observation, Scene, SceneError};
pub use selector::{EdgeSelector, FaceSelector};
pub use spatial::{ClearanceReport, ContactKind, PartContact, SectionReport};
pub use units::Unit;
