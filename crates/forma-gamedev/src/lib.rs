//! `forma-gamedev`: Opt-in pure-Rust game-asset compiler, QA gate, CLI, and stdio MCP plugin for Forma.
//!
//! Zero impact on core `forma` binary size, `forma.wasm`, or `forma-mcp` token budget.

pub mod bake;
pub mod bvh;
pub mod collider;
pub mod engine;
pub mod hull_policy;
pub mod lod;
pub mod materials;
pub mod mcp;
pub mod normals;
pub mod pack_glb;
pub mod qa;
pub mod qem_policy;
pub mod sdf_ao;
pub mod sidecar;
pub mod trim;
pub mod uv_policy;
pub mod uvs;
pub mod vcache;
pub mod vcolor;

pub use bake::{bake_pbr_maps, encode_rgb_png, BakedMapsSummary, BakedPbrMaps};
pub use bvh::TriBvh;
pub use collider::{
    convex_hull_3d, convex_hull_3d_capped, generate_colliders, generate_colliders_capped,
    ColliderKind, ColliderReport, ColliderSummary, GeneratedCollider, DEFAULT_MAX_HULL_VERTS,
};
pub use engine::{ColliderNamingKind, EnginePreset, GameEngine, PivotMode, SocketSpec};
pub use lod::{
    decimate_hullyeah_qem, decimate_hullyeah_qem_guarded, generate_lod_chain, LodLevel, LodOptions,
    LodSummary,
};
pub use materials::{
    build_palette_uv_atlas, parse_variant_spec, MaterialOverride, MaterialVariant, PaletteAtlas,
    PaletteAtlasSummary,
};
pub use normals::{compute_face_weighted_normals, DEFAULT_FWN_POWER, DEFAULT_FWN_SMOOTH_DEG};
pub use pack_glb::{
    compile_game_mesh, compile_game_scene, merge_parts_non_boolean, CompileOptions, CompileReport,
    CompiledGameAsset,
};
pub use qa::{
    audit_game_mesh, audit_game_scene, GameQaReport, QaCheck, QaOptions, QaStats, QaStatus,
};
pub use sdf_ao::{eval_fast_sdf_ao, SdfGrid};
pub use sidecar::{
    batch_compile_paths, build_asset_manifest, generate_godot_tscn, split_kit_scene, AssetManifest,
    BatchItemResult, BatchOptions, BatchReport, ManifestSocket, SplitKitOptions, SplitKitReport,
    SplitPartResult,
};
pub use trim::{project_trim_sheet_uv0, TrimSheetLayout, TrimSheetReport, TrimStrip};
pub use uvs::{
    apply_box_uv0, compute_triangle_tangents, generate_lightmap_uv1, measure_texel_density,
    project_box_uv0, unwrap_hullyeah_atlas, LightmapUv1Report, TexelDensityReport, Uv0Mode,
};
pub use vcache::{
    analyze_vertex_cache, build_vertex_fetch_remap, optimize_vertex_cache, VertexCacheStats,
};
pub use vcolor::{bake_vertex_colors, AoMode, BakeOptions};

use forma_core::import::import_mesh_bytes;
use forma_core::{PolyMesh, Scene};
use forma_lang::{eval_script, Dialect};
use std::path::Path;

#[derive(Debug, thiserror::Error)]
pub enum GameError {
    #[error("invalid option: {0}")]
    InvalidOption(String),
    #[error("invalid or empty geometry: {0}")]
    InvalidGeometry(String),
    #[error("import error: {0}")]
    Import(String),
    #[error("scene error: {0}")]
    Scene(#[from] forma_core::SceneError),
    #[error("forma-lang evaluation error: {0}")]
    Lang(String),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}

pub type Result<T> = std::result::Result<T, GameError>;

#[derive(Debug, Clone)]
pub enum LoadedGameInput {
    Mesh(PolyMesh),
    Scene(Scene),
}

impl LoadedGameInput {
    /// Merge into a single `PolyMesh` (non-boolean multi-material batch for multi-part scenes).
    pub fn into_merged_mesh(self) -> Result<PolyMesh> {
        match self {
            Self::Mesh(m) => Ok(m),
            Self::Scene(scene) => {
                let names = scene.part_names();
                if names.is_empty() {
                    return Err(GameError::InvalidGeometry("scene has no parts".into()));
                }
                let mut refs = Vec::with_capacity(names.len());
                for n in &names {
                    refs.push(scene.get_part(n)?.as_ref());
                }
                Ok(merge_parts_non_boolean(&refs))
            }
        }
    }

    /// Infer a clean default asset name from a loaded scene or fallback.
    #[must_use]
    pub fn default_asset_name(&self) -> String {
        match self {
            Self::Scene(s) => {
                let names = s.part_names();
                if names.len() == 1 {
                    names[0].clone()
                } else {
                    "asset".into()
                }
            }
            Self::Mesh(_) => "asset".into(),
        }
    }
}

/// Load a `.forma`, `.glb`, `.gltf`, `.obj`, `.stl`, or `.3mf` file from disk.
pub fn load_game_path(path: &Path) -> Result<LoadedGameInput> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let bytes = std::fs::read(path)?;
    load_game_bytes(&bytes, &ext)
}

/// Load geometry from raw bytes given a file extension (`forma`, `glb`, `obj`, `stl`, `3mf`).
pub fn load_game_bytes(bytes: &[u8], ext: &str) -> Result<LoadedGameInput> {
    match ext.to_ascii_lowercase().as_str() {
        "forma" | "fp" | "" => {
            let src = std::str::from_utf8(bytes)
                .map_err(|e| GameError::Lang(format!("script is not valid UTF-8: {e}")))?;
            let mut scene = Scene::new();
            eval_script(&mut scene, Dialect::Pipe, src).map_err(GameError::Lang)?;
            if scene.part_names().is_empty() {
                return Err(GameError::InvalidGeometry(
                    "Forma script produced no named parts".into(),
                ));
            }
            Ok(LoadedGameInput::Scene(scene))
        }
        other => {
            let mesh = import_mesh_bytes(bytes, other).map_err(GameError::Import)?;
            if mesh.faces.is_empty() {
                return Err(GameError::InvalidGeometry(format!(
                    "imported '{other}' file contains no faces"
                )));
            }
            Ok(LoadedGameInput::Mesh(mesh))
        }
    }
}

/// Load either a file path on disk (when it exists) or an inline Forma-Pipe script string.
pub fn load_game_path_or_inline(input: &str) -> Result<(LoadedGameInput, String)> {
    let path = Path::new(input);
    if path.exists() && path.is_file() {
        let stem = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("asset")
            .to_string();
        let loaded = load_game_path(path)?;
        return Ok((loaded, stem));
    }
    let loaded = load_game_bytes(input.as_bytes(), "forma")?;
    let name = loaded.default_asset_name();
    Ok((loaded, name))
}
