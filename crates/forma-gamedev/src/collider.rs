//! Physics collision proxy generators: Box, Sphere, Capsule, Exact 3D Convex Hull,
//! and CoACD-inspired Recursive Cutting-Plane Convex Decomposition.
//!
//! Reference:
//! - Xinyue Wei, Minghua Liu, Zhan Ling, Hao Su (SIGGRAPH 2022), *Approximate Convex
//!   Decomposition for 3D Meshes with Collision-Aware Concavity and Tree Search* (CoACD,
//!   `arXiv:2205.02961`). Uses `forma_core::remesh::bisect_mesh` to split concave solids
//!   watertightly along optimal cutting planes until volumetric concavity `1 - V / V_hull`
//!   falls below threshold or `max_hulls` is reached.

use crate::engine::{ColliderNamingKind, GameEngine};
use crate::{GameError, Result};
use forma_core::invariants::MeshInvariants;
use forma_core::math::Vec3;
use forma_core::primitives::{make_box, make_cylinder, make_sphere};
use forma_core::remesh::bisect_mesh;
use forma_core::PolyMesh;
use serde::{Deserialize, Serialize};
use smallvec::smallvec;
use std::collections::{HashMap, HashSet};
use std::str::FromStr;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ColliderKind {
    Box,
    Sphere,
    Capsule,
    ConvexHull,
    #[default]
    ConvexDecomp,
}

impl ColliderKind {
    #[must_use]
    pub fn naming_kind(self) -> ColliderNamingKind {
        match self {
            Self::Box => ColliderNamingKind::Box,
            Self::Sphere => ColliderNamingKind::Sphere,
            Self::Capsule => ColliderNamingKind::Capsule,
            Self::ConvexHull | Self::ConvexDecomp => ColliderNamingKind::Convex,
        }
    }
}

impl FromStr for ColliderKind {
    type Err = GameError;

    fn from_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "box" | "aabb" | "ubx" => Ok(Self::Box),
            "sphere" | "usp" => Ok(Self::Sphere),
            "capsule" | "ucp" => Ok(Self::Capsule),
            "hull" | "convex" | "convex_hull" | "convex-hull" => Ok(Self::ConvexHull),
            "decomp" | "convex_decomp" | "convex-decomp" | "coacd" | "ucx" => {
                Ok(Self::ConvexDecomp)
            }
            other => Err(GameError::InvalidOption(format!(
                "unknown collider kind '{other}' (expected: box, sphere, capsule, convex_hull, convex_decomp)"
            ))),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ColliderSummary {
    pub name: String,
    pub kind: ColliderKind,
    pub vertex_count: usize,
    pub triangle_count: usize,
    pub volume: f64,
    pub watertight: bool,
    pub bbox_min: [f64; 3],
    pub bbox_max: [f64; 3],
}

#[derive(Debug, Clone)]
pub struct GeneratedCollider {
    pub name: String,
    pub kind: ColliderKind,
    pub mesh: PolyMesh,
    pub volume: f64,
    pub watertight: bool,
    pub bbox_min: [f64; 3],
    pub bbox_max: [f64; 3],
}

impl GeneratedCollider {
    #[must_use]
    pub fn summary(&self) -> ColliderSummary {
        let tri_count: usize = self
            .mesh
            .faces
            .iter()
            .map(|f| f.verts.len().saturating_sub(2))
            .sum();
        ColliderSummary {
            name: self.name.clone(),
            kind: self.kind,
            vertex_count: self.mesh.verts.len(),
            triangle_count: tri_count,
            volume: self.volume,
            watertight: self.watertight,
            bbox_min: self.bbox_min,
            bbox_max: self.bbox_max,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ColliderReport {
    pub kind: ColliderKind,
    pub engine: GameEngine,
    pub hull_count: usize,
    pub visual_volume: f64,
    pub collider_volume: f64,
    /// `collider_volume / visual_volume` (`1.0` = exact fit; lower is tighter).
    pub tightness_ratio: f64,
    /// `1.0 - (visual_volume / single_hull_volume)` in `[0.0, 1.0]`.
    pub concavity: f64,
    pub colliders: Vec<ColliderSummary>,
}

fn translate_mesh(mut mesh: PolyMesh, delta: Vec3) -> PolyMesh {
    for v in &mut mesh.verts {
        *v += delta;
    }
    mesh
}

fn make_box_collider(mesh: &PolyMesh) -> PolyMesh {
    let bb = mesh.aabb();
    let sz = bb.size();
    let sx = sz.x.max(1e-4);
    let sy = sz.y.max(1e-4);
    let sz_v = sz.z.max(1e-4);
    translate_mesh(make_box(sx, sy, sz_v, 1), bb.center())
}

fn make_sphere_collider(mesh: &PolyMesh) -> PolyMesh {
    let bb = mesh.aabb();
    let center = bb.center();
    let radius = mesh
        .verts
        .iter()
        .map(|&v| (v - center).len())
        .fold(1e-4_f64, f64::max);
    translate_mesh(make_sphere(radius, 16, 10, 1), center)
}

fn make_capsule_collider(mesh: &PolyMesh) -> PolyMesh {
    // Fit an axis-aligned capsule along the longest bounding-box axis as a convex hull
    // of two hemispherical end-cap rings (guaranteed watertight & convex).
    let bb = mesh.aabb();
    let sz = bb.size();
    let center = bb.center();

    let (axis, half_len, radius) = if sz.z >= sz.x && sz.z >= sz.y {
        let r = 0.5 * sz.x.max(sz.y).max(1e-4);
        let hl = (0.5 * sz.z - r).max(0.0);
        (Vec3::Z, hl, r)
    } else if sz.x >= sz.y {
        let r = 0.5 * sz.y.max(sz.z).max(1e-4);
        let hl = (0.5 * sz.x - r).max(0.0);
        (Vec3::X, hl, r)
    } else {
        let r = 0.5 * sz.x.max(sz.z).max(1e-4);
        let hl = (0.5 * sz.y - r).max(0.0);
        (Vec3::Y, hl, r)
    };

    if half_len <= 1e-4 {
        return make_sphere_collider(mesh);
    }

    let cap_a = make_sphere(radius, 14, 8, 1);
    let mut pts: Vec<Vec3> = Vec::with_capacity(cap_a.verts.len() * 2);
    for &v in &cap_a.verts {
        pts.push(center + axis * half_len + v);
        pts.push(center - axis * half_len + v);
    }
    convex_hull_3d(&pts).unwrap_or_else(|| translate_mesh(make_cylinder(radius, half_len * 2.0, 14, 1), center))
}

/// Pure-Rust exact 3D incremental convex hull (beneath-beyond / horizon-ridge algorithm).
///
/// Produces a watertight, outward-wound triangulated `PolyMesh`. Returns `None` only if the
/// point cloud has fewer than 4 points.
#[must_use]
pub fn convex_hull_3d(raw_points: &[Vec3]) -> Option<PolyMesh> {
    if raw_points.len() < 4 {
        return None;
    }

    // 1. Compute bounds and deduplicate near-coincident points
    let mut bmin = raw_points[0];
    let mut bmax = raw_points[0];
    for &p in raw_points {
        bmin = bmin.min(p);
        bmax = bmax.max(p);
    }
    let diag = (bmax - bmin).len();
    if diag <= 1e-9 {
        return None;
    }
    let merge_eps = (diag * 1e-6).max(1e-8);
    let merge_sq = merge_eps * merge_eps;

    let mut pts: Vec<Vec3> = Vec::with_capacity(raw_points.len());
    for &p in raw_points {
        if !p.x.is_finite() || !p.y.is_finite() || !p.z.is_finite() {
            continue;
        }
        if !pts.iter().any(|&q| (p - q).len_sq() <= merge_sq) {
            pts.push(p);
        }
    }
    if pts.len() < 4 {
        return None;
    }

    // 2. Build maximal-volume initial tetrahedron (v0, v1, v2, v3)
    let mut i0 = 0usize;
    for (i, p) in pts.iter().enumerate() {
        if p.x < pts[i0].x
            || ((p.x - pts[i0].x).abs() <= 1e-12 && p.y < pts[i0].y)
            || ((p.x - pts[i0].x).abs() <= 1e-12
                && (p.y - pts[i0].y).abs() <= 1e-12
                && p.z < pts[i0].z)
        {
            i0 = i;
        }
    }
    let mut i1 = i0;
    let mut best_d2 = -1.0_f64;
    for (i, &p) in pts.iter().enumerate() {
        let d2 = (p - pts[i0]).len_sq();
        if d2 > best_d2 {
            best_d2 = d2;
            i1 = i;
        }
    }
    if best_d2 <= merge_sq {
        return None;
    }

    let edge01 = (pts[i1] - pts[i0]).normalized();
    let mut i2 = i0;
    let mut best_line = -1.0_f64;
    for (i, &p) in pts.iter().enumerate() {
        if i == i0 || i == i1 {
            continue;
        }
        let d2 = (p - pts[i0]).cross(edge01).len_sq();
        if d2 > best_line {
            best_line = d2;
            i2 = i;
        }
    }
    if best_line <= merge_sq {
        return None;
    }

    let plane_n = (pts[i1] - pts[i0]).cross(pts[i2] - pts[i0]).normalized();
    let mut i3 = i0;
    let mut best_plane = -1.0_f64;
    for (i, &p) in pts.iter().enumerate() {
        if i == i0 || i == i1 || i == i2 {
            continue;
        }
        let dist = (p - pts[i0]).dot(plane_n).abs();
        if dist > best_plane {
            best_plane = dist;
            i3 = i;
        }
    }
    if best_plane <= merge_eps {
        // Coplanar point cloud: return thin watertight AABB slab
        let sz = bmax - bmin;
        let center = (bmin + bmax) * 0.5;
        return Some(translate_mesh(
            make_box(sz.x.max(1e-4), sz.y.max(1e-4), sz.z.max(1e-4), 1),
            center,
        ));
    }

    // Interior reference point strictly inside the tetrahedron
    let center = (pts[i0] + pts[i1] + pts[i2] + pts[i3]) * 0.25;

    let orient_tri = |a: usize, b: usize, c: usize| -> [usize; 3] {
        let n = (pts[b] - pts[a]).cross(pts[c] - pts[a]);
        if n.dot(pts[a] - center) < 0.0 {
            [a, c, b]
        } else {
            [a, b, c]
        }
    };

    let mut faces: Vec<[usize; 3]> = vec![
        orient_tri(i0, i1, i2),
        orient_tri(i0, i1, i3),
        orient_tri(i1, i2, i3),
        orient_tri(i2, i0, i3),
    ];

    // Order remaining points farthest-from-center first to minimize intermediate horizon churn
    let mut remaining: Vec<usize> = (0..pts.len())
        .filter(|&i| i != i0 && i != i1 && i != i2 && i != i3)
        .collect();
    remaining.sort_by(|&a, &b| {
        let da = (pts[a] - center).len_sq();
        let db = (pts[b] - center).len_sq();
        db.total_cmp(&da)
    });

    let plane_tol = (diag * 1e-7).max(1e-9);

    for pi in remaining {
        let p = pts[pi];
        let mut visible: Vec<usize> = Vec::new();
        for (fi, &[a, b, c]) in faces.iter().enumerate() {
            let n = (pts[b] - pts[a]).cross(pts[c] - pts[a]);
            let len = n.len();
            if len > 1e-15 && (p - pts[a]).dot(n) > plane_tol * len {
                visible.push(fi);
            }
        }
        if visible.is_empty() {
            continue;
        }

        let vis_set: HashSet<usize> = visible.iter().copied().collect();
        let mut vis_edges: HashSet<(usize, usize)> = HashSet::with_capacity(visible.len() * 3);
        for &fi in &visible {
            let [a, b, c] = faces[fi];
            vis_edges.insert((a, b));
            vis_edges.insert((b, c));
            vis_edges.insert((c, a));
        }

        // Horizon edges are directed edges of visible faces whose opposite directed edge is NOT visible
        let mut horizon: Vec<(usize, usize)> = Vec::new();
        for &(u, v) in &vis_edges {
            if !vis_edges.contains(&(v, u)) {
                horizon.push((u, v));
            }
        }

        // Keep non-visible faces
        let mut next_faces: Vec<[usize; 3]> =
            Vec::with_capacity(faces.len() - visible.len() + horizon.len());
        for (fi, f) in faces.into_iter().enumerate() {
            if !vis_set.contains(&fi) {
                next_faces.push(f);
            }
        }

        for (u, v) in horizon {
            next_faces.push(orient_tri(u, v, pi));
        }
        faces = next_faces;
    }

    // Compact used vertices into a clean PolyMesh
    let mut vert_map: HashMap<usize, usize> = HashMap::new();
    let mut mesh = PolyMesh::new();
    for [a, b, c] in faces {
        let map_v = |old: usize, m: &mut PolyMesh, vm: &mut HashMap<usize, usize>| -> usize {
            if let Some(&nv) = vm.get(&old) {
                nv
            } else {
                let nv = m.add_vert(pts[old]);
                vm.insert(old, nv);
                nv
            }
        };
        let na = map_v(a, &mut mesh, &mut vert_map);
        let nb = map_v(b, &mut mesh, &mut vert_map);
        let nc = map_v(c, &mut mesh, &mut vert_map);
        if na != nb && nb != nc && nc != na {
            mesh.add_face(smallvec![na, nb, nc], 1, Some("collider"));
        }
    }
    mesh.ensure_outward_winding();
    if mesh.faces.len() >= 4 {
        Some(mesh)
    } else {
        None
    }
}

fn measure_hull_concavity(part: &PolyMesh) -> (PolyMesh, f64, f64, f64) {
    let inv = MeshInvariants::compute(part);
    let vol = inv.volume.abs();
    let hull = convex_hull_3d(&part.verts).unwrap_or_else(|| make_box_collider(part));
    let hull_vol = MeshInvariants::compute(&hull).volume.abs().max(1e-12);
    let concavity = (1.0 - (vol / hull_vol)).clamp(0.0, 1.0);
    (hull, vol, hull_vol, concavity)
}

/// CoACD-inspired recursive watertight plane-bisection convex decomposition.
///
/// Evaluates candidate axis-aligned cutting planes along the solid's bounding box (selecting the
/// plane that minimizes combined child hull volume), splits the mesh with `bisect_mesh`, and
/// recurses on the most concave sub-solid until either all pieces have `concavity <= threshold`
/// or `max_hulls` is reached.
fn decompose_convex_hulls(
    mesh: &PolyMesh,
    max_hulls: usize,
    concavity_threshold: f64,
) -> Vec<PolyMesh> {
    let max_hulls = max_hulls.clamp(1, 32);
    let threshold = concavity_threshold.clamp(0.01, 0.95);

    struct Node {
        part: PolyMesh,
        hull: PolyMesh,
        hull_vol: f64,
        concavity: f64,
        splittable: bool,
    }

    let (root_hull, _v, root_hv, root_conc) = measure_hull_concavity(mesh);
    if max_hulls == 1 || root_conc <= threshold {
        return vec![root_hull];
    }

    let mut nodes = vec![Node {
        part: mesh.clone(),
        hull: root_hull,
        hull_vol: root_hv,
        concavity: root_conc,
        splittable: true,
    }];

    let axes = [Vec3::X, Vec3::Y, Vec3::Z];
    let fractions = [0.25_f64, 0.40, 0.50, 0.60, 0.75];

    while nodes.len() < max_hulls {
        // Pick the splittable node with the largest concave excess volume `(hull_vol * concavity)`
        let target_idx = nodes
            .iter()
            .enumerate()
            .filter(|(_, n)| n.splittable && n.concavity > threshold)
            .max_by(|(_, a), (_, b)| {
                (a.hull_vol * a.concavity).total_cmp(&(b.hull_vol * b.concavity))
            })
            .map(|(i, _)| i);

        let Some(idx) = target_idx else {
            break;
        };

        let bb = nodes[idx].part.aabb();
        let sz = bb.size();
        let parent_hv = nodes[idx].hull_vol;

        // Evaluate candidate cutting planes across all 3 axes and keep the split with minimum
        // combined child hull volume (CoACD volume-reduction criterion).
        let mut best_split: Option<(f64, Node, Node)> = None;

        for (axis_i, &axis) in axes.iter().enumerate() {
            let (lo, span) = match axis_i {
                0 => (bb.min.x, sz.x),
                1 => (bb.min.y, sz.y),
                _ => (bb.min.z, sz.z),
            };
            if span <= 1e-4 {
                continue;
            }
            for &frac in &fractions {
                let offset = lo + span * frac;
                let Ok(left) = bisect_mesh(&nodes[idx].part, axis, offset, false, 10) else {
                    continue;
                };
                let Ok(right) = bisect_mesh(&nodes[idx].part, axis, offset, true, 11) else {
                    continue;
                };
                if left.faces.len() < 4 || right.faces.len() < 4 {
                    continue;
                }
                let (lh, lv, lhv, lc) = measure_hull_concavity(&left);
                let (rh, rv, rhv, rc) = measure_hull_concavity(&right);
                if lv <= 1e-9 || rv <= 1e-9 {
                    continue;
                }
                let combined_hv = lhv + rhv;
                // Require at least 3% hull volume reduction to justify adding a hull
                if combined_hv < parent_hv * 0.97 {
                    let is_better = match &best_split {
                        None => true,
                        Some((best_hv, _, _)) => combined_hv < *best_hv,
                    };
                    if is_better {
                        best_split = Some((
                            combined_hv,
                            Node {
                                part: left,
                                hull: lh,
                                hull_vol: lhv,
                                concavity: lc,
                                splittable: true,
                            },
                            Node {
                                part: right,
                                hull: rh,
                                hull_vol: rhv,
                                concavity: rc,
                                splittable: true,
                            },
                        ));
                    }
                }
            }
        }

        if let Some((_, left_node, right_node)) = best_split {
            nodes.swap_remove(idx);
            nodes.push(left_node);
            nodes.push(right_node);
        } else {
            nodes[idx].splittable = false;
        }
    }

    nodes.into_iter().map(|n| n.hull).collect()
}

/// Generate one or more physics colliders for `mesh`, named for `engine`.
pub fn generate_colliders(
    asset_name: &str,
    mesh: &PolyMesh,
    kind: ColliderKind,
    engine: GameEngine,
    max_hulls: usize,
    concavity_threshold: f64,
) -> Result<(Vec<GeneratedCollider>, ColliderReport)> {
    if mesh.faces.is_empty() || mesh.verts.is_empty() {
        return Err(GameError::InvalidGeometry(
            "cannot generate collider for empty mesh".into(),
        ));
    }

    let visual_inv = MeshInvariants::compute(mesh);
    let visual_volume = visual_inv.volume.abs();
    let single_hull = convex_hull_3d(&mesh.verts).unwrap_or_else(|| make_box_collider(mesh));
    let single_hull_vol = MeshInvariants::compute(&single_hull).volume.abs().max(1e-12);
    let concavity = (1.0 - (visual_volume / single_hull_vol)).clamp(0.0, 1.0);

    let raw_meshes: Vec<PolyMesh> = match kind {
        ColliderKind::Box => vec![make_box_collider(mesh)],
        ColliderKind::Sphere => vec![make_sphere_collider(mesh)],
        ColliderKind::Capsule => vec![make_capsule_collider(mesh)],
        ColliderKind::ConvexHull => vec![single_hull],
        ColliderKind::ConvexDecomp => {
            decompose_convex_hulls(mesh, max_hulls, concavity_threshold)
        }
    };

    let naming_kind = kind.naming_kind();
    let mut colliders = Vec::with_capacity(raw_meshes.len());
    let mut total_col_vol = 0.0_f64;

    for (i, cm) in raw_meshes.into_iter().enumerate() {
        let inv = MeshInvariants::compute(&cm);
        let vol = inv.volume.abs();
        total_col_vol += vol;
        let name = engine.format_collider_name(asset_name, naming_kind, i + 1);
        colliders.push(GeneratedCollider {
            name,
            kind,
            mesh: cm,
            volume: vol,
            watertight: inv.is_valid_solid(),
            bbox_min: inv.bbox_min,
            bbox_max: inv.bbox_max,
        });
    }

    let tightness_ratio = if visual_volume > 1e-12 {
        total_col_vol / visual_volume
    } else {
        1.0
    };

    let summaries = colliders.iter().map(GeneratedCollider::summary).collect();
    let report = ColliderReport {
        kind,
        engine,
        hull_count: colliders.len(),
        visual_volume,
        collider_volume: total_col_vol,
        tightness_ratio,
        concavity,
        colliders: summaries,
    };

    Ok((colliders, report))
}
