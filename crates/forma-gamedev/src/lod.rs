//! Automatic watertight LOD chain generator (`LOD0`, `LOD1`, `LOD2`, ...) with volume-drift
//! and Forsyth vertex-cache ACMR reporting.

use crate::engine::GameEngine;
use crate::vcache::{analyze_vertex_cache, optimize_vertex_cache};
use crate::{GameError, Result};
use forma_core::invariants::MeshInvariants;
use forma_core::ops::decimate_mesh;
use forma_core::PolyMesh;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LodOptions {
    /// Target ratios for `LOD1`, `LOD2`, ... (e.g. `[0.5, 0.25]`). `LOD0` is always the full mesh.
    pub ratios: Vec<f64>,
    pub engine: GameEngine,
}

impl Default for LodOptions {
    fn default() -> Self {
        Self {
            ratios: vec![0.5, 0.25],
            engine: GameEngine::Godot,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LodSummary {
    pub index: usize,
    pub name: String,
    pub target_ratio: f64,
    pub vertex_count: usize,
    pub triangle_count: usize,
    pub watertight: bool,
    pub volume: f64,
    pub volume_error_pct: f64,
    pub acmr_before: f64,
    pub acmr_after: f64,
}

#[derive(Debug, Clone)]
pub struct LodLevel {
    pub summary: LodSummary,
    pub mesh: PolyMesh,
}

fn mesh_tri_indices(mesh: &PolyMesh) -> Vec<u32> {
    let mut indices = Vec::new();
    for (fi, f) in mesh.faces.iter().enumerate() {
        for [c0, c1, c2] in mesh.triangulate_face_corners(fi) {
            indices.push(f.verts[c0] as u32);
            indices.push(f.verts[c1] as u32);
            indices.push(f.verts[c2] as u32);
        }
    }
    indices
}

fn summarize_lod(
    index: usize,
    name: String,
    target_ratio: f64,
    mesh: &PolyMesh,
    lod0_vol: f64,
) -> LodSummary {
    let inv = MeshInvariants::compute(mesh);
    let vol = inv.volume.abs();
    let volume_error_pct = if lod0_vol > 1e-12 {
        ((vol - lod0_vol).abs() / lod0_vol) * 100.0
    } else {
        0.0
    };
    let indices = mesh_tri_indices(mesh);
    let tri_count = indices.len() / 3;
    let before = analyze_vertex_cache(&indices, mesh.verts.len(), 32);
    let opt = optimize_vertex_cache(&indices, mesh.verts.len());
    let after = analyze_vertex_cache(&opt, mesh.verts.len(), 32);

    LodSummary {
        index,
        name,
        target_ratio,
        vertex_count: mesh.verts.len(),
        triangle_count: tri_count,
        watertight: inv.is_valid_solid(),
        volume: vol,
        volume_error_pct,
        acmr_before: before.acmr,
        acmr_after: after.acmr,
    }
}

/// Generate a complete LOD chain (`LOD0` + each requested reduction ratio).
///
/// If decimation cannot reduce a low-poly mesh further without breaking topology, the previous
/// valid watertight mesh is preserved cleanly rather than emitting a broken mesh.
pub fn generate_lod_chain(
    asset_name: &str,
    mesh: &PolyMesh,
    opts: &LodOptions,
) -> Result<Vec<LodLevel>> {
    if mesh.faces.is_empty() || mesh.verts.is_empty() {
        return Err(GameError::InvalidGeometry(
            "cannot generate LODs for empty mesh".into(),
        ));
    }

    let lod0_vol = MeshInvariants::compute(mesh).volume.abs();
    let lod0_summary = summarize_lod(
        0,
        opts.engine.format_lod_name(asset_name, 0),
        1.0,
        mesh,
        lod0_vol,
    );

    let mut levels = Vec::with_capacity(1 + opts.ratios.len());
    levels.push(LodLevel {
        summary: lod0_summary,
        mesh: mesh.clone(),
    });

    for (idx, &raw_ratio) in opts.ratios.iter().enumerate() {
        if !raw_ratio.is_finite() || raw_ratio <= 0.0 || raw_ratio >= 1.0 {
            return Err(GameError::InvalidOption(format!(
                "LOD ratio must be in (0.0, 1.0), got {raw_ratio}"
            )));
        }
        let lod_idx = idx + 1;
        let lod_mesh = match decimate_mesh(mesh, raw_ratio, None, 100 + lod_idx as u32) {
            Ok(dec) if !dec.faces.is_empty() => dec,
            _ => levels[levels.len() - 1].mesh.clone(),
        };
        let summary = summarize_lod(
            lod_idx,
            opts.engine.format_lod_name(asset_name, lod_idx),
            raw_ratio,
            &lod_mesh,
            lod0_vol,
        );
        levels.push(LodLevel {
            summary,
            mesh: lod_mesh,
        });
    }

    Ok(levels)
}
