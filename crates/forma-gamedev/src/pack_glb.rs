//! Game-ready binary glTF 2.0 (`.glb`) compiler.
//!
//! Packs multi-part Forma scenes into a single engine-ready `.glb` with:
//! - **Non-boolean multi-material batching** (1 mesh with N material primitives, deduplicated
//!   materials to minimize draw calls — addresses Forma issue #68).
//! - **Pivot normalization** (`BottomCenter`, `Center`, `BottomCorner`, or `Keep`).
//! - **Attribute-complete pipeline** in optimal order (`zeux/meshoptimizer#527`):
//!   `POSITION` + `NORMAL` + world-scale `TEXCOORD_0` + optional lightmap `TEXCOORD_1` +
//!   optional baked `COLOR_0` + MikkTSpace `TANGENT` -> vertex deduplication -> Forsyth
//!   vertex-cache reordering + vertex fetch reordering.
//! - **Engine-convention scene hierarchy**:
//!   - Root node `<asset_name>` with `LOD0` (+ optional `LOD1..N`)
//!   - Collider child nodes named for the target engine (Godot `-convcolonly` on BOTH node &
//!     mesh names per `godot#115869`; UE5 `UBX_`/`USP_`/`UCP_`/`UCX_`; Unity/Three/Bevy `_COL_`)
//!   - `SOCKET_<name>` empty attachment nodes
//! - **glTF 2.0 PBR + optional `KHR_materials_unlit`** for stylized / vertex-colored assets.

use crate::collider::{generate_colliders, ColliderKind, ColliderReport};
use crate::engine::{GameEngine, PivotMode, SocketSpec};
use crate::lod::{generate_lod_chain, LodOptions, LodSummary};
use crate::uvs::{
    compute_triangle_tangents, generate_lightmap_uv1, measure_texel_density, project_box_uv0,
    unwrap_hullyeah_atlas, LightmapUv1Report, TexelDensityReport, Uv0Mode,
};
use crate::vcache::{analyze_vertex_cache, build_vertex_fetch_remap, optimize_vertex_cache};
use crate::vcolor::{bake_vertex_colors, srgb_to_linear_f32, BakeOptions};
use crate::{GameError, Result};
use forma_core::math::Vec3;
use forma_core::{Material, PolyMesh, Scene};
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use std::collections::HashMap;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompileOptions {
    pub engine: GameEngine,
    pub asset_name: String,
    pub pivot: PivotMode,
    /// UV0 strategy: `Box` (world-scale tiling) or `Atlas` (Hullyeah adaptive non-overlapping `[0,1]^2`).
    pub uv0_mode: Uv0Mode,
    /// Meters per UV tile for world-scale box UV0 (`None` preserves existing mesh UVs if present).
    pub box_uv_meters: Option<f64>,
    /// Emit non-overlapping lightmap `TEXCOORD_1`.
    pub generate_uv1: bool,
    pub uv1_res: u32,
    pub uv1_gutter_px: f64,
    /// Emit MikkTSpace-compatible `TANGENT` (`VEC4`).
    pub generate_tangents: bool,
    /// Optional procedural vertex color baker (`COLOR_0`).
    pub bake_vcolor: Option<BakeOptions>,
    /// Run Forsyth vertex cache + vertex fetch optimization.
    pub optimize_vcache: bool,
    /// Optional LOD reduction ratios for `LOD1..N` (e.g. `[0.5, 0.25]`). Empty = LOD0 only.
    pub lod_ratios: Vec<f64>,
    /// Optional physics collider generator.
    pub collider: Option<ColliderKind>,
    pub max_hulls: usize,
    pub concavity_threshold: f64,
    /// Named attachment sockets (`SOCKET_<name>`).
    pub sockets: Vec<SocketSpec>,
    /// Emit `KHR_materials_unlit` on materials (for baked-lighting / stylized / retro assets).
    pub unlit: bool,
}

impl CompileOptions {
    #[must_use]
    pub fn for_engine(engine: GameEngine, asset_name: impl Into<String>) -> Self {
        let preset = engine.preset();
        Self {
            engine,
            asset_name: asset_name.into(),
            pivot: PivotMode::BottomCenter,
            uv0_mode: Uv0Mode::Box,
            box_uv_meters: Some(preset.default_box_uv_meters),
            generate_uv1: preset.default_lightmap_uv1,
            uv1_res: 512,
            uv1_gutter_px: 4.0,
            generate_tangents: preset.default_tangents,
            bake_vcolor: None,
            optimize_vcache: true,
            lod_ratios: Vec::new(),
            collider: Some(ColliderKind::ConvexDecomp),
            max_hulls: 8,
            concavity_threshold: 0.08,
            sockets: Vec::new(),
            unlit: false,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompileReport {
    pub engine: GameEngine,
    pub asset_name: String,
    pub pivot: PivotMode,
    pub pivot_offset: [f64; 3],
    pub glb_bytes: usize,
    pub draw_calls_lod0: usize,
    pub material_count: usize,
    pub lod0_vertices: usize,
    pub lod0_triangles: usize,
    pub acmr_before: f64,
    pub acmr_after: f64,
    pub atvr_after: f64,
    pub texel_density: TexelDensityReport,
    pub lightmap_uv1: Option<LightmapUv1Report>,
    pub has_tangents: bool,
    pub has_vertex_colors: bool,
    pub unlit: bool,
    pub lods: Vec<LodSummary>,
    pub collider_report: Option<ColliderReport>,
    pub socket_names: Vec<String>,
    pub node_names: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct CompiledGameAsset {
    pub glb: Vec<u8>,
    pub report: CompileReport,
}

/// Convert Forma Z-up `(x, y, z)` to glTF 2.0 Y-up `(x, z, -y)` (determinant +1, preserves CCW).
#[inline]
fn forma_to_gltf_pos(p: Vec3) -> [f32; 3] {
    [p.x as f32, p.z as f32, -p.y as f32]
}

#[inline]
fn forma_to_gltf_norm(n: Vec3) -> [f32; 3] {
    let nu = if n.len_sq() > 1e-18 {
        n.normalized()
    } else {
        Vec3::Z
    };
    [nu.x as f32, nu.z as f32, -nu.y as f32]
}

/// Combine multiple scene parts non-destructively (no CSG boolean!) into one merged `PolyMesh`
/// preserving every face's material (deduplicated by material properties) and tags.
#[must_use]
pub fn merge_parts_non_boolean(parts: &[&PolyMesh]) -> PolyMesh {
    let mut out = PolyMesh::new();
    out.materials.clear();

    let mut mat_lookup: HashMap<String, u16> = HashMap::new();
    let mat_key = |m: &Material| -> String {
        format!(
            "{}|{:.4},{:.4},{:.4},{:.4}|{:.4}|{:.4}|{:.4},{:.4},{:.4}|{:.4}|{:.4}|{:.4}|{}",
            m.name,
            m.color[0],
            m.color[1],
            m.color[2],
            m.color[3],
            m.metallic,
            m.roughness,
            m.emissive[0],
            m.emissive[1],
            m.emissive[2],
            m.emissive_strength,
            m.transmission,
            m.ior,
            m.double_sided
        )
    };

    for &part in parts {
        let base_v = out.verts.len();
        out.verts.extend_from_slice(&part.verts);

        // Preserve smooth shading preference if any part uses it
        if out.smooth_angle_deg.is_none() && part.smooth_angle_deg.is_some() {
            out.smooth_angle_deg = part.smooth_angle_deg;
            out.weighted_normals = part.weighted_normals;
        }

        // Map local material IDs into deduplicated merged material palette
        let mut local_to_global: Vec<u16> = Vec::with_capacity(part.materials.len().max(1));
        if part.materials.is_empty() {
            let def = Material::default();
            let k = mat_key(&def);
            let gid = *mat_lookup.entry(k).or_insert_with(|| {
                let id = out.materials.len() as u16;
                out.materials.push(def);
                id
            });
            local_to_global.push(gid);
        } else {
            for m in &part.materials {
                let k = mat_key(m);
                let gid = *mat_lookup.entry(k).or_insert_with(|| {
                    let id = out.materials.len() as u16;
                    out.materials.push(m.clone());
                    id
                });
                local_to_global.push(gid);
            }
        }

        for f in &part.faces {
            let mut nf = f.clone();
            for vi in &mut nf.verts {
                *vi += base_v;
            }
            nf.mat_id = local_to_global
                .get(f.mat_id as usize)
                .copied()
                .unwrap_or(0);
            nf.surface = None;
            out.faces.push(nf);
        }
    }

    if out.materials.is_empty() {
        out.materials.push(Material::default());
    }
    out
}

fn compute_pivot_offset(mesh: &PolyMesh, mode: PivotMode) -> Vec3 {
    let bb = mesh.aabb();
    let c = bb.center();
    match mode {
        PivotMode::Keep => Vec3::ZERO,
        PivotMode::BottomCenter => Vec3::new(-c.x, -c.y, -bb.min.z),
        PivotMode::Center => Vec3::new(-c.x, -c.y, -c.z),
        PivotMode::BottomCorner => Vec3::new(-bb.min.x, -bb.min.y, -bb.min.z),
    }
}

fn translate_mesh_in_place(mesh: &mut PolyMesh, delta: Vec3) {
    if delta.len_sq() <= 1e-24 {
        return;
    }
    for v in &mut mesh.verts {
        *v += delta;
    }
}

/// Binary glTF 2.0 buffer & descriptor builder.
struct GlbBuilder {
    bin: Vec<u8>,
    buffer_views: Vec<Value>,
    accessors: Vec<Value>,
    materials: Vec<Value>,
    meshes: Vec<Value>,
    nodes: Vec<Value>,
    extensions_used: Vec<String>,
}

impl GlbBuilder {
    fn new() -> Self {
        Self {
            bin: Vec::new(),
            buffer_views: Vec::new(),
            accessors: Vec::new(),
            materials: Vec::new(),
            meshes: Vec::new(),
            nodes: Vec::new(),
            extensions_used: Vec::new(),
        }
    }

    fn mark_extension(&mut self, ext: &str) {
        if !self.extensions_used.iter().any(|e| e == ext) {
            self.extensions_used.push(ext.to_string());
        }
    }

    fn align4(&mut self) {
        while !self.bin.len().is_multiple_of(4) {
            self.bin.push(0);
        }
    }

    fn push_vec3_accessor(
        &mut self,
        data: &[[f32; 3]],
        with_bounds: bool,
        target: Option<u32>,
    ) -> usize {
        self.align4();
        let byte_offset = self.bin.len();
        let mut min_v = [f32::INFINITY; 3];
        let mut max_v = [f32::NEG_INFINITY; 3];
        for v in data {
            for k in 0..3 {
                min_v[k] = min_v[k].min(v[k]);
                max_v[k] = max_v[k].max(v[k]);
                self.bin.extend_from_slice(&v[k].to_le_bytes());
            }
        }
        let byte_length = self.bin.len() - byte_offset;
        let bv_idx = self.buffer_views.len();
        let mut bv = Map::new();
        bv.insert("buffer".into(), json!(0));
        bv.insert("byteOffset".into(), json!(byte_offset));
        bv.insert("byteLength".into(), json!(byte_length));
        if let Some(t) = target {
            bv.insert("target".into(), json!(t));
        }
        self.buffer_views.push(Value::Object(bv));

        let acc_idx = self.accessors.len();
        let mut acc = Map::new();
        acc.insert("bufferView".into(), json!(bv_idx));
        acc.insert("componentType".into(), json!(5126)); // FLOAT
        acc.insert("count".into(), json!(data.len()));
        acc.insert("type".into(), json!("VEC3"));
        if with_bounds && !data.is_empty() {
            acc.insert("min".into(), json!(min_v));
            acc.insert("max".into(), json!(max_v));
        }
        self.accessors.push(Value::Object(acc));
        acc_idx
    }

    fn push_vec2_accessor(&mut self, data: &[[f32; 2]]) -> usize {
        self.align4();
        let byte_offset = self.bin.len();
        for v in data {
            self.bin.extend_from_slice(&v[0].to_le_bytes());
            self.bin.extend_from_slice(&v[1].to_le_bytes());
        }
        let byte_length = self.bin.len() - byte_offset;
        let bv_idx = self.buffer_views.len();
        self.buffer_views.push(json!({
            "buffer": 0,
            "byteOffset": byte_offset,
            "byteLength": byte_length,
            "target": 34962
        }));
        let acc_idx = self.accessors.len();
        self.accessors.push(json!({
            "bufferView": bv_idx,
            "componentType": 5126,
            "count": data.len(),
            "type": "VEC2"
        }));
        acc_idx
    }

    fn push_vec4_accessor(&mut self, data: &[[f32; 4]]) -> usize {
        self.align4();
        let byte_offset = self.bin.len();
        for v in data {
            for c in v {
                self.bin.extend_from_slice(&c.to_le_bytes());
            }
        }
        let byte_length = self.bin.len() - byte_offset;
        let bv_idx = self.buffer_views.len();
        self.buffer_views.push(json!({
            "buffer": 0,
            "byteOffset": byte_offset,
            "byteLength": byte_length,
            "target": 34962
        }));
        let acc_idx = self.accessors.len();
        self.accessors.push(json!({
            "bufferView": bv_idx,
            "componentType": 5126,
            "count": data.len(),
            "type": "VEC4"
        }));
        acc_idx
    }

    fn push_index_accessor(&mut self, indices: &[u32]) -> usize {
        self.align4();
        let byte_offset = self.bin.len();
        for &idx in indices {
            self.bin.extend_from_slice(&idx.to_le_bytes());
        }
        let byte_length = self.bin.len() - byte_offset;
        let bv_idx = self.buffer_views.len();
        self.buffer_views.push(json!({
            "buffer": 0,
            "byteOffset": byte_offset,
            "byteLength": byte_length,
            "target": 34963
        }));
        let acc_idx = self.accessors.len();
        self.accessors.push(json!({
            "bufferView": bv_idx,
            "componentType": 5125, // UNSIGNED_INT
            "count": indices.len(),
            "type": "SCALAR"
        }));
        acc_idx
    }

    fn add_material(&mut self, m: &Material, unlit: bool) -> usize {
        let idx = self.materials.len();
        let base_color = [
            srgb_to_linear_f32(m.color[0]),
            srgb_to_linear_f32(m.color[1]),
            srgb_to_linear_f32(m.color[2]),
            m.color[3].clamp(0.0, 1.0),
        ];

        let mut obj = Map::new();
        obj.insert("name".into(), json!(m.name));
        obj.insert(
            "pbrMetallicRoughness".into(),
            json!({
                "baseColorFactor": base_color,
                "metallicFactor": m.metallic.clamp(0.0, 1.0),
                "roughnessFactor": m.roughness.clamp(0.0, 1.0),
            }),
        );
        if m.is_alpha_blended() {
            obj.insert("alphaMode".into(), json!("BLEND"));
        }
        if m.double_sided {
            obj.insert("doubleSided".into(), json!(true));
        }
        if m.has_emissive() {
            obj.insert(
                "emissiveFactor".into(),
                json!([
                    srgb_to_linear_f32(m.emissive[0]),
                    srgb_to_linear_f32(m.emissive[1]),
                    srgb_to_linear_f32(m.emissive[2]),
                ]),
            );
        }

        let mut exts = Map::new();
        if unlit {
            exts.insert("KHR_materials_unlit".into(), json!({}));
            self.mark_extension("KHR_materials_unlit");
        }
        if m.has_emissive() && (m.emissive_strength - 1.0).abs() > 1e-4 {
            exts.insert(
                "KHR_materials_emissive_strength".into(),
                json!({ "emissiveStrength": m.emissive_strength.max(0.0) }),
            );
            self.mark_extension("KHR_materials_emissive_strength");
        }
        if m.transmission > 1e-4 {
            exts.insert(
                "KHR_materials_transmission".into(),
                json!({ "transmissionFactor": m.transmission.clamp(0.0, 1.0) }),
            );
            self.mark_extension("KHR_materials_transmission");
        }
        if (m.ior - 1.5).abs() > 1e-4 {
            exts.insert(
                "KHR_materials_ior".into(),
                json!({ "ior": m.ior.clamp(1.0, 3.0) }),
            );
            self.mark_extension("KHR_materials_ior");
        }
        if !exts.is_empty() {
            obj.insert("extensions".into(), Value::Object(exts));
        }

        self.materials.push(Value::Object(obj));
        idx
    }

    fn finish(mut self, root_nodes: Vec<usize>) -> Vec<u8> {
        self.align4();
        let mut root = Map::new();
        root.insert(
            "asset".into(),
            json!({
                "version": "2.0",
                "generator": "forma-gamedev 0.1.0"
            }),
        );
        root.insert("scene".into(), json!(0));
        root.insert("scenes".into(), json!([{ "nodes": root_nodes }]));
        root.insert("nodes".into(), Value::Array(self.nodes));
        root.insert("meshes".into(), Value::Array(self.meshes));
        if !self.materials.is_empty() {
            root.insert("materials".into(), Value::Array(self.materials));
        }
        root.insert("accessors".into(), Value::Array(self.accessors));
        root.insert("bufferViews".into(), Value::Array(self.buffer_views));
        root.insert("buffers".into(), json!([{ "byteLength": self.bin.len() }]));
        if !self.extensions_used.is_empty() {
            root.insert("extensionsUsed".into(), json!(self.extensions_used));
        }

        let mut json_bytes = serde_json::to_vec(&Value::Object(root)).unwrap_or_default();
        while !json_bytes.len().is_multiple_of(4) {
            json_bytes.push(b' ');
        }

        let total_len = 12 + 8 + json_bytes.len() + 8 + self.bin.len();
        let mut glb = Vec::with_capacity(total_len);
        // Header
        glb.extend_from_slice(&0x4654_6C67_u32.to_le_bytes()); // "glTF"
        glb.extend_from_slice(&2_u32.to_le_bytes()); // version 2
        glb.extend_from_slice(&(total_len as u32).to_le_bytes());
        // JSON chunk
        glb.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
        glb.extend_from_slice(&0x4E4F_534A_u32.to_le_bytes()); // "JSON"
        glb.extend_from_slice(&json_bytes);
        // BIN chunk
        glb.extend_from_slice(&(self.bin.len() as u32).to_le_bytes());
        glb.extend_from_slice(&0x004E_4942_u32.to_le_bytes()); // "BIN\0"
        glb.extend_from_slice(&self.bin);
        glb
    }
}

struct PackedPrimStats {
    draw_calls: usize,
    vertices: usize,
    triangles: usize,
    acmr_before: f64,
    acmr_after: f64,
    atvr_after: f64,
}

#[derive(Hash, PartialEq, Eq)]
struct VertKey {
    pos: [i32; 3],
    norm: [i32; 3],
    uv0: [i32; 2],
    uv1: [i32; 2],
    col: [u16; 4],
}

#[inline]
fn quant_f32(v: f32, scale: f32) -> i32 {
    (v * scale).round() as i32
}

struct VisualPackSettings<'a> {
    uv0_faces: &'a [Vec<[f32; 2]>],
    uv1_faces: Option<&'a [Vec<[f32; 2]>]>,
    vcol_faces: Option<&'a [Vec<[f32; 4]>]>,
    generate_tangents: bool,
    optimize_vcache: bool,
    mat_index_map: &'a [usize],
}

/// Pack a `PolyMesh` into a glTF mesh with 1 primitive per distinct material used.
fn pack_visual_mesh(
    builder: &mut GlbBuilder,
    mesh_name: &str,
    mesh: &PolyMesh,
    cfg: &VisualPackSettings<'_>,
) -> (usize, PackedPrimStats) {
    let corner_normals = mesh.compute_corner_normals();

    // Group faces by mat_id so each material is a single draw call primitive
    let mut mat_order: Vec<u16> = Vec::new();
    let mut by_mat: HashMap<u16, Vec<usize>> = HashMap::new();
    for (fi, f) in mesh.faces.iter().enumerate() {
        by_mat
            .entry(f.mat_id)
            .or_insert_with(|| {
                mat_order.push(f.mat_id);
                Vec::new()
            })
            .push(fi);
    }

    let mut primitives = Vec::with_capacity(mat_order.len());
    let mut total_verts = 0usize;
    let mut total_tris = 0usize;
    let mut weighted_acmr_before = 0.0_f64;
    let mut weighted_acmr_after = 0.0_f64;
    let mut weighted_atvr_after = 0.0_f64;

    for mat_id in mat_order {
        let Some(face_indices) = by_mat.get(&mat_id) else {
            continue;
        };

        let mut positions: Vec<[f32; 3]> = Vec::new();
        let mut normals: Vec<[f32; 3]> = Vec::new();
        let mut uv0s: Vec<[f32; 2]> = Vec::new();
        let mut uv1s: Vec<[f32; 2]> = Vec::new();
        let mut colors: Vec<[f32; 4]> = Vec::new();
        let mut indices: Vec<u32> = Vec::new();
        let mut dedup: HashMap<VertKey, u32> = HashMap::new();

        for &fi in face_indices {
            let f = &mesh.faces[fi];
            let tris = mesh.triangulate_face_corners(fi);
            for [c0, c1, c2] in tris {
                for ci in [c0, c1, c2] {
                    let vi = f.verts[ci];
                    let pos = forma_to_gltf_pos(mesh.verts[vi]);
                    let norm = forma_to_gltf_norm(
                        corner_normals
                            .get(fi)
                            .and_then(|cn| cn.get(ci))
                            .copied()
                            .unwrap_or(Vec3::Z),
                    );
                    let uv0 = cfg
                        .uv0_faces
                        .get(fi)
                        .and_then(|u| u.get(ci))
                        .copied()
                        .unwrap_or([0.0, 0.0]);
                    let uv1 = cfg
                        .uv1_faces
                        .and_then(|all| all.get(fi))
                        .and_then(|u| u.get(ci))
                        .copied()
                        .unwrap_or([0.0, 0.0]);
                    let col = cfg
                        .vcol_faces
                        .and_then(|all| all.get(fi))
                        .and_then(|c| c.get(ci))
                        .copied()
                        .unwrap_or([1.0, 1.0, 1.0, 1.0]);

                    let key = VertKey {
                        pos: [
                            quant_f32(pos[0], 1e4),
                            quant_f32(pos[1], 1e4),
                            quant_f32(pos[2], 1e4),
                        ],
                        norm: [
                            quant_f32(norm[0], 1e3),
                            quant_f32(norm[1], 1e3),
                            quant_f32(norm[2], 1e3),
                        ],
                        uv0: [quant_f32(uv0[0], 1e4), quant_f32(uv0[1], 1e4)],
                        uv1: [quant_f32(uv1[0], 1e4), quant_f32(uv1[1], 1e4)],
                        col: [
                            (col[0].clamp(0.0, 1.0) * 65535.0).round() as u16,
                            (col[1].clamp(0.0, 1.0) * 65535.0).round() as u16,
                            (col[2].clamp(0.0, 1.0) * 65535.0).round() as u16,
                            (col[3].clamp(0.0, 1.0) * 65535.0).round() as u16,
                        ],
                    };

                    let idx = *dedup.entry(key).or_insert_with(|| {
                        let new_i = positions.len() as u32;
                        positions.push(pos);
                        normals.push(norm);
                        uv0s.push(uv0);
                        if cfg.uv1_faces.is_some() {
                            uv1s.push(uv1);
                        }
                        if cfg.vcol_faces.is_some() {
                            colors.push(col);
                        }
                        new_i
                    });
                    indices.push(idx);
                }
            }
        }

        if indices.is_empty() {
            continue;
        }

        // Compute tangents BEFORE vertex-cache reordering (zeux/meshoptimizer#527)
        let mut tangents = if cfg.generate_tangents {
            Some(compute_triangle_tangents(&positions, &normals, &uv0s, &indices))
        } else {
            None
        };

        let stats_before = analyze_vertex_cache(&indices, positions.len(), 32);
        if cfg.optimize_vcache {
            let vcache_idx = optimize_vertex_cache(&indices, positions.len());
            let (remapped_idx, new_to_old) = build_vertex_fetch_remap(&vcache_idx, positions.len());
            positions = new_to_old.iter().map(|&o| positions[o]).collect();
            normals = new_to_old.iter().map(|&o| normals[o]).collect();
            uv0s = new_to_old.iter().map(|&o| uv0s[o]).collect();
            if !uv1s.is_empty() {
                uv1s = new_to_old.iter().map(|&o| uv1s[o]).collect();
            }
            if !colors.is_empty() {
                colors = new_to_old.iter().map(|&o| colors[o]).collect();
            }
            if let Some(tans) = tangents.as_mut() {
                *tans = new_to_old.iter().map(|&o| tans[o]).collect();
            }
            indices = remapped_idx;
        }
        let stats_after = analyze_vertex_cache(&indices, positions.len(), 32);

        let prim_tris = indices.len() / 3;
        total_verts += positions.len();
        total_tris += prim_tris;
        weighted_acmr_before += stats_before.acmr * prim_tris as f64;
        weighted_acmr_after += stats_after.acmr * prim_tris as f64;
        weighted_atvr_after += stats_after.atvr * prim_tris as f64;

        let pos_acc = builder.push_vec3_accessor(&positions, true, Some(34962));
        let norm_acc = builder.push_vec3_accessor(&normals, false, Some(34962));
        let uv0_acc = builder.push_vec2_accessor(&uv0s);
        let idx_acc = builder.push_index_accessor(&indices);

        let mut attrs = Map::new();
        attrs.insert("POSITION".into(), json!(pos_acc));
        attrs.insert("NORMAL".into(), json!(norm_acc));
        attrs.insert("TEXCOORD_0".into(), json!(uv0_acc));
        if !uv1s.is_empty() {
            let uv1_acc = builder.push_vec2_accessor(&uv1s);
            attrs.insert("TEXCOORD_1".into(), json!(uv1_acc));
        }
        if let Some(tans) = &tangents {
            let tan_acc = builder.push_vec4_accessor(tans);
            attrs.insert("TANGENT".into(), json!(tan_acc));
        }
        if !colors.is_empty() {
            let col_acc = builder.push_vec4_accessor(&colors);
            attrs.insert("COLOR_0".into(), json!(col_acc));
        }

        let gltf_mat_idx = cfg
            .mat_index_map
            .get(mat_id as usize)
            .copied()
            .unwrap_or(0);
        primitives.push(json!({
            "attributes": Value::Object(attrs),
            "indices": idx_acc,
            "material": gltf_mat_idx,
            "mode": 4
        }));
    }

    let mesh_idx = builder.meshes.len();
    let draw_calls = primitives.len();
    builder.meshes.push(json!({
        "name": mesh_name,
        "primitives": primitives
    }));

    let denom = total_tris.max(1) as f64;
    (
        mesh_idx,
        PackedPrimStats {
            draw_calls,
            vertices: total_verts,
            triangles: total_tris,
            acmr_before: weighted_acmr_before / denom,
            acmr_after: weighted_acmr_after / denom,
            atvr_after: weighted_atvr_after / denom,
        },
    )
}

/// Pack a lightweight collider mesh (positions + indices only; minimal footprint).
fn pack_collider_mesh(builder: &mut GlbBuilder, name: &str, mesh: &PolyMesh) -> usize {
    let positions: Vec<[f32; 3]> = mesh.verts.iter().map(|&v| forma_to_gltf_pos(v)).collect();
    let mut indices: Vec<u32> = Vec::new();
    for (fi, f) in mesh.faces.iter().enumerate() {
        for [c0, c1, c2] in mesh.triangulate_face_corners(fi) {
            indices.push(f.verts[c0] as u32);
            indices.push(f.verts[c1] as u32);
            indices.push(f.verts[c2] as u32);
        }
    }
    let pos_acc = builder.push_vec3_accessor(&positions, true, Some(34962));
    let idx_acc = builder.push_index_accessor(&indices);
    let mesh_idx = builder.meshes.len();
    builder.meshes.push(json!({
        "name": name,
        "primitives": [{
            "attributes": { "POSITION": pos_acc },
            "indices": idx_acc,
            "mode": 4
        }]
    }));
    mesh_idx
}

/// Compile a single `PolyMesh` into a game-ready `.glb` + structured report.
pub fn compile_game_mesh(mesh: &PolyMesh, opts: &CompileOptions) -> Result<CompiledGameAsset> {
    if mesh.faces.is_empty() || mesh.verts.is_empty() {
        return Err(GameError::InvalidGeometry(
            "cannot compile an empty mesh".into(),
        ));
    }

    let mut working = mesh.clone();
    if working.materials.is_empty() {
        working.materials.push(Material::default());
    }

    // 1. Apply pivot normalization uniformly to geometry and sockets
    let pivot_delta = compute_pivot_offset(&working, opts.pivot);
    translate_mesh_in_place(&mut working, pivot_delta);

    // 2. Build LOD chain (`LOD0` + optional decimated `LOD1..N`)
    let lod_levels = generate_lod_chain(
        &opts.asset_name,
        &working,
        &LodOptions {
            ratios: opts.lod_ratios.clone(),
            engine: opts.engine,
        },
    )?;

    // 3. Build colliders (from pivoted LOD0 geometry)
    let (colliders, collider_report) = match opts.collider {
        Some(kind) => {
            let (cols, rep) = generate_colliders(
                &opts.asset_name,
                &working,
                kind,
                opts.engine,
                opts.max_hulls,
                opts.concavity_threshold,
            )?;
            (cols, Some(rep))
        }
        None => (Vec::new(), None),
    };

    // 4. Pack binary glTF 2.0
    let mut builder = GlbBuilder::new();
    let mut mat_index_map = Vec::with_capacity(working.materials.len());
    for m in &working.materials {
        mat_index_map.push(builder.add_material(m, opts.unlit));
    }

    let mut child_node_indices: Vec<usize> = Vec::new();
    let mut node_names: Vec<String> = Vec::new();

    // Pack LOD0 (full UVs, optional lightmap UV1, optional baked COLOR_0, tangents, Forsyth)
    let (lod0_uv0, uv0_atlas_rep): (Vec<Vec<[f32; 2]>>, Option<LightmapUv1Report>) =
        match opts.uv0_mode {
            Uv0Mode::Atlas => {
                let (uvs, rep) =
                    unwrap_hullyeah_atlas(&working, 45.0, opts.uv1_res, opts.uv1_gutter_px);
                (uvs, Some(rep))
            }
            Uv0Mode::Box => {
                let uvs = match opts.box_uv_meters {
                    Some(scale) => project_box_uv0(&working, scale),
                    None => {
                        let has_all = working
                            .faces
                            .iter()
                            .all(|f| f.uvs.len() == f.verts.len() && !f.uvs.is_empty());
                        if has_all {
                            working.faces.iter().map(|f| f.uvs.clone()).collect()
                        } else {
                            project_box_uv0(&working, opts.engine.preset().default_box_uv_meters)
                        }
                    }
                };
                (uvs, None)
            }
        };
    let texel_density = measure_texel_density(&working, &lod0_uv0, 1024);

    let (lod0_uv1, lightmap_report) = if opts.generate_uv1 {
        if let Some(atlas_rep) = uv0_atlas_rep {
            // Reuse the already-computed Hullyeah non-overlapping atlas for UV1 (0 extra work!)
            (Some(lod0_uv0.clone()), Some(atlas_rep))
        } else {
            let (uv1, rep) = generate_lightmap_uv1(&working, opts.uv1_res, opts.uv1_gutter_px);
            (Some(uv1), Some(rep))
        }
    } else {
        (None, None)
    };

    let lod0_vcol = opts
        .bake_vcolor
        .as_ref()
        .map(|bake| bake_vertex_colors(&working, bake));

    let lod0_name = if opts.lod_ratios.is_empty() {
        opts.asset_name.clone()
    } else {
        opts.engine.format_lod_name(&opts.asset_name, 0)
    };

    let (lod0_mesh_idx, lod0_stats) = pack_visual_mesh(
        &mut builder,
        &lod0_name,
        &working,
        &VisualPackSettings {
            uv0_faces: &lod0_uv0,
            uv1_faces: lod0_uv1.as_deref(),
            vcol_faces: lod0_vcol.as_deref(),
            generate_tangents: opts.generate_tangents,
            optimize_vcache: opts.optimize_vcache,
            mat_index_map: &mat_index_map,
        },
    );
    let lod0_node_idx = builder.nodes.len();
    builder.nodes.push(json!({
        "name": lod0_name,
        "mesh": lod0_mesh_idx,
        "extras": { "forma_role": "visual", "lod": 0 }
    }));
    child_node_indices.push(lod0_node_idx);
    node_names.push(lod0_name);

    // Pack LOD1..N
    let mut lod_summaries: Vec<LodSummary> = Vec::with_capacity(lod_levels.len());
    for (i, lvl) in lod_levels.iter().enumerate() {
        lod_summaries.push(lvl.summary.clone());
        if i == 0 {
            continue;
        }
        let lod_uv0 = match opts.uv0_mode {
            Uv0Mode::Atlas => {
                unwrap_hullyeah_atlas(&lvl.mesh, 45.0, opts.uv1_res, opts.uv1_gutter_px).0
            }
            Uv0Mode::Box => {
                let scale = opts
                    .box_uv_meters
                    .unwrap_or_else(|| opts.engine.preset().default_box_uv_meters);
                project_box_uv0(&lvl.mesh, scale)
            }
        };
        let lod_vcol = opts
            .bake_vcolor
            .as_ref()
            .map(|bake| bake_vertex_colors(&lvl.mesh, bake));
        let (lod_mesh_idx, _) = pack_visual_mesh(
            &mut builder,
            &lvl.summary.name,
            &lvl.mesh,
            &VisualPackSettings {
                uv0_faces: &lod_uv0,
                uv1_faces: None,
                vcol_faces: lod_vcol.as_deref(),
                generate_tangents: opts.generate_tangents,
                optimize_vcache: opts.optimize_vcache,
                mat_index_map: &mat_index_map,
            },
        );
        let n_idx = builder.nodes.len();
        builder.nodes.push(json!({
            "name": lvl.summary.name,
            "mesh": lod_mesh_idx,
            "extras": { "forma_role": "visual", "lod": i }
        }));
        child_node_indices.push(n_idx);
        node_names.push(lvl.summary.name.clone());
    }

    // Pack collider nodes (Godot suffix is explicitly placed on BOTH node name and mesh name!)
    for col in &colliders {
        let col_mesh_idx = pack_collider_mesh(&mut builder, &col.name, &col.mesh);
        let n_idx = builder.nodes.len();
        builder.nodes.push(json!({
            "name": col.name,
            "mesh": col_mesh_idx,
            "extras": {
                "forma_role": "collider",
                "collider_kind": col.kind,
                "engine": opts.engine.as_str()
            }
        }));
        child_node_indices.push(n_idx);
        node_names.push(col.name.clone());
    }

    // Pack SOCKET_ attachment nodes
    let mut socket_names = Vec::with_capacity(opts.sockets.len());
    for sock in &opts.sockets {
        let sname = opts.engine.format_socket_name(&sock.name);
        let p = Vec3::new(sock.position[0], sock.position[1], sock.position[2]) + pivot_delta;
        let t = forma_to_gltf_pos(p);
        let n_idx = builder.nodes.len();
        builder.nodes.push(json!({
            "name": sname,
            "translation": t,
            "extras": { "forma_role": "socket" }
        }));
        child_node_indices.push(n_idx);
        socket_names.push(sname.clone());
        node_names.push(sname);
    }

    // Root container node when multiple nodes exist (or LODs / colliders / sockets are present)
    let root_nodes = if child_node_indices.len() == 1 {
        child_node_indices
    } else {
        let root_idx = builder.nodes.len();
        let root_name = format!("{}_root", opts.asset_name);
        builder.nodes.push(json!({
            "name": root_name,
            "children": child_node_indices,
            "extras": {
                "forma_engine": opts.engine.as_str(),
                "forma_asset": opts.asset_name
            }
        }));
        node_names.insert(0, root_name);
        vec![root_idx]
    };

    let material_count = builder.materials.len();
    let glb = builder.finish(root_nodes);

    let report = CompileReport {
        engine: opts.engine,
        asset_name: opts.asset_name.clone(),
        pivot: opts.pivot,
        pivot_offset: [pivot_delta.x, pivot_delta.y, pivot_delta.z],
        glb_bytes: glb.len(),
        draw_calls_lod0: lod0_stats.draw_calls,
        material_count,
        lod0_vertices: lod0_stats.vertices,
        lod0_triangles: lod0_stats.triangles,
        acmr_before: lod0_stats.acmr_before,
        acmr_after: lod0_stats.acmr_after,
        atvr_after: lod0_stats.atvr_after,
        texel_density,
        lightmap_uv1: lightmap_report,
        has_tangents: opts.generate_tangents,
        has_vertex_colors: opts.bake_vcolor.is_some(),
        unlit: opts.unlit,
        lods: lod_summaries,
        collider_report,
        socket_names,
        node_names,
    };

    Ok(CompiledGameAsset { glb, report })
}

/// Compile all named parts of a Forma `Scene` into one engine-ready `.glb` via non-boolean
/// multi-material batching (zero CSG union overhead).
pub fn compile_game_scene(scene: &Scene, opts: &CompileOptions) -> Result<CompiledGameAsset> {
    let names = scene.part_names();
    if names.is_empty() {
        return Err(GameError::InvalidGeometry(
            "scene has no parts to compile".into(),
        ));
    }
    let mut part_refs = Vec::with_capacity(names.len());
    for name in &names {
        part_refs.push(scene.get_part(name)?.as_ref());
    }
    let merged = merge_parts_non_boolean(&part_refs);
    compile_game_mesh(&merged, opts)
}
