//! Game-ready UV0, Lightmap UV1, texel density analysis, and MikkTSpace-compatible tangents.
//!
//! Addresses:
//! - Uniform world-scale Z-up-aligned box UV0 projection (Fixes Forma issue #67: uniform
//!   texel density across walls, crates, and props of different sizes with no sideways grain).
//! - Non-overlapping `[0, 1]^2` lightmap UV1 shelf packing with mipmap-safe gutter padding
//!   (`gutter_px / map_res`) for Unreal Lightmass, Unity Progressive Lightmapper, and Godot SDFGI.
//! - Lengyel / MikkTSpace-compatible orthogonalized `TANGENT` (`[tx, ty, tz, handedness]`)
//!   computed before vertex cache optimization (per `zeux/meshoptimizer#527`).

use forma_core::math::Vec3;
use forma_core::PolyMesh;
use serde::{Deserialize, Serialize};

/// Uniform world-scale box projection (`1 UV unit = scale_per_uv` model units) for every face corner.
///
/// Projection planes keep Z-up upright on all vertical walls (`+X`, `-X`, `+Y`, `-Y`) so bricks,
/// wood grain, and paneling never rotate sideways across corners, and project `+Z`/`-Z` onto `XY`.
#[must_use]
pub fn project_box_uv0(mesh: &PolyMesh, scale_per_uv: f64) -> Vec<Vec<[f32; 2]>> {
    let inv = if scale_per_uv.is_finite() && scale_per_uv > 1e-9 {
        1.0 / scale_per_uv
    } else {
        1.0
    };

    mesh.faces
        .iter()
        .enumerate()
        .map(|(fi, f)| {
            let n = mesh.face_normal(fi);
            let ax = n.x.abs();
            let ay = n.y.abs();
            let az = n.z.abs();
            f.verts
                .iter()
                .map(|&vi| {
                    let p = mesh.verts.get(vi).copied().unwrap_or(Vec3::ZERO);
                    let (u, v) = if az >= ax && az >= ay {
                        // Top / bottom cap -> XY plane
                        if n.z >= 0.0 {
                            (p.x * inv, p.y * inv)
                        } else {
                            (p.x * inv, -p.y * inv)
                        }
                    } else if ax >= ay {
                        // +X / -X vertical wall -> Y horizontal, Z vertical (upright!)
                        if n.x >= 0.0 {
                            (p.y * inv, p.z * inv)
                        } else {
                            (-p.y * inv, p.z * inv)
                        }
                    } else {
                        // +Y / -Y vertical wall -> X horizontal, Z vertical (upright!)
                        if n.y >= 0.0 {
                            (-p.x * inv, p.z * inv)
                        } else {
                            (p.x * inv, p.z * inv)
                        }
                    };
                    [u as f32, v as f32]
                })
                .collect()
        })
        .collect()
}

/// Apply world-scale box UV0 directly onto a `PolyMesh`'s per-face UV arrays.
pub fn apply_box_uv0(mesh: &mut PolyMesh, scale_per_uv: f64) {
    let uvs = project_box_uv0(mesh, scale_per_uv);
    for (face, face_uvs) in mesh.faces.iter_mut().zip(uvs) {
        face.uvs = face_uvs;
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TexelDensityReport {
    pub texture_res: u32,
    pub sample_triangles: usize,
    pub min_px_per_m: f64,
    pub median_px_per_m: f64,
    pub max_px_per_m: f64,
    /// `max / min` ratio (1.0 = perfectly uniform texel density).
    pub variance_ratio: f64,
    pub degenerate_uv_tris: usize,
}

/// Measure texel density (`sqrt(uv_area / world_area) * texture_res`) across all triangles.
#[must_use]
pub fn measure_texel_density(
    mesh: &PolyMesh,
    face_uvs: &[Vec<[f32; 2]>],
    texture_res: u32,
) -> TexelDensityReport {
    let res = f64::from(texture_res.max(1));
    let mut densities: Vec<f64> = Vec::new();
    let mut degenerate_uv_tris = 0usize;

    for (fi, f) in mesh.faces.iter().enumerate() {
        let Some(uvs) = face_uvs.get(fi) else {
            continue;
        };
        if uvs.len() != f.verts.len() {
            continue;
        }
        for [c0, c1, c2] in mesh.triangulate_face_corners(fi) {
            let p0 = mesh.verts[f.verts[c0]];
            let p1 = mesh.verts[f.verts[c1]];
            let p2 = mesh.verts[f.verts[c2]];
            let world_area = 0.5 * (p1 - p0).cross(p2 - p0).len();
            if world_area <= 1e-12 {
                continue;
            }
            let u0 = uvs[c0];
            let u1 = uvs[c1];
            let u2 = uvs[c2];
            let du1 = f64::from(u1[0] - u0[0]);
            let dv1 = f64::from(u1[1] - u0[1]);
            let du2 = f64::from(u2[0] - u0[0]);
            let dv2 = f64::from(u2[1] - u0[1]);
            let uv_area = 0.5 * (du1 * dv2 - dv1 * du2).abs();
            if uv_area <= 1e-12 {
                degenerate_uv_tris += 1;
                continue;
            }
            let px_per_m = (uv_area / world_area).sqrt() * res;
            if px_per_m.is_finite() && px_per_m > 0.0 {
                densities.push(px_per_m);
            }
        }
    }

    if densities.is_empty() {
        return TexelDensityReport {
            texture_res,
            sample_triangles: 0,
            min_px_per_m: 0.0,
            median_px_per_m: 0.0,
            max_px_per_m: 0.0,
            variance_ratio: 0.0,
            degenerate_uv_tris,
        };
    }

    densities.sort_by(|a, b| a.total_cmp(b));
    let min_px_per_m = densities[0];
    let max_px_per_m = densities[densities.len() - 1];
    let median_px_per_m = densities[densities.len() / 2];
    let variance_ratio = if min_px_per_m > 1e-9 {
        max_px_per_m / min_px_per_m
    } else {
        f64::INFINITY
    };

    TexelDensityReport {
        texture_res,
        sample_triangles: densities.len(),
        min_px_per_m,
        median_px_per_m,
        max_px_per_m,
        variance_ratio,
        degenerate_uv_tris,
    }
}

#[derive(Debug, Clone)]
struct FaceChart {
    face_idx: usize,
    local_uvs: Vec<[f64; 2]>,
    width: f64,
    height: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LightmapUv1Report {
    pub map_res: u32,
    pub gutter_px: f64,
    pub chart_count: usize,
    pub utilization: f64,
    pub in_unit_bounds: bool,
    pub overlapping_charts: usize,
}

/// Generate a strictly non-overlapping `[0, 1]^2` lightmap UV1 atlas using orthogonal per-face
/// planar projections packed with a deterministic shelf packer and mipmap-safe gutter padding.
#[must_use]
pub fn generate_lightmap_uv1(
    mesh: &PolyMesh,
    map_res: u32,
    gutter_px: f64,
) -> (Vec<Vec<[f32; 2]>>, LightmapUv1Report) {
    let res = map_res.max(32);
    let gutter_px = gutter_px.clamp(1.0, (f64::from(res) * 0.1).max(1.0));
    let gutter_uv = gutter_px / f64::from(res);

    let mut charts: Vec<FaceChart> = Vec::with_capacity(mesh.faces.len());
    let mut total_world_area = 0.0_f64;

    for (fi, f) in mesh.faces.iter().enumerate() {
        if f.verts.len() < 3 {
            continue;
        }
        let n = mesh.face_normal(fi);
        let n_unit = if n.len_sq() > 1e-18 {
            n.normalized()
        } else {
            Vec3::Z
        };
        // Stable orthonormal tangent basis (t, b) on the face plane
        let ref_up = if n_unit.z.abs() < 0.9 {
            Vec3::Z
        } else {
            Vec3::X
        };
        let t = ref_up.cross(n_unit).normalized();
        let b = n_unit.cross(t).normalized();

        let mut min_u = f64::INFINITY;
        let mut min_v = f64::INFINITY;
        let mut max_u = f64::NEG_INFINITY;
        let mut max_v = f64::NEG_INFINITY;
        let mut pts = Vec::with_capacity(f.verts.len());
        for &vi in &f.verts {
            let p = mesh.verts.get(vi).copied().unwrap_or(Vec3::ZERO);
            let u = p.dot(t);
            let v = p.dot(b);
            min_u = min_u.min(u);
            min_v = min_v.min(v);
            max_u = max_u.max(u);
            max_v = max_v.max(v);
            pts.push([u, v]);
        }
        let mut width = (max_u - min_u).max(1e-6);
        let mut height = (max_v - min_v).max(1e-6);
        let mut local_uvs: Vec<[f64; 2]> = pts
            .into_iter()
            .map(|[u, v]| [u - min_u, v - min_v])
            .collect();

        // Orient wider dimension horizontally to tighten shelf heights
        if height > width {
            std::mem::swap(&mut width, &mut height);
            for uv in &mut local_uvs {
                *uv = [uv[1], uv[0]];
            }
        }
        total_world_area += mesh.face_area(fi).max(0.0);
        charts.push(FaceChart {
            face_idx: fi,
            local_uvs,
            width,
            height,
        });
    }

    // Sort tallest first (standard Next-Fit Decreasing Height / shelf packing)
    charts.sort_by(|a, b| {
        b.height
            .total_cmp(&a.height)
            .then_with(|| b.width.total_cmp(&a.width))
            .then_with(|| a.face_idx.cmp(&b.face_idx))
    });

    if charts.is_empty() {
        return (
            vec![Vec::new(); mesh.faces.len()],
            LightmapUv1Report {
                map_res: res,
                gutter_px,
                chart_count: 0,
                utilization: 0.0,
                in_unit_bounds: true,
                overlapping_charts: 0,
            },
        );
    }

    struct ChartPlacement {
        chart_idx: usize,
        ox: f64,
        oy: f64,
        w: f64,
        h: f64,
    }

    // Binary search maximum uniform scale factor `s` such that all charts + gutters fit in `[0, 1]^2`.
    let try_pack = |scale: f64| -> Option<Vec<ChartPlacement>> {
        let mut placements = Vec::with_capacity(charts.len());
        let mut cursor_x = gutter_uv;
        let mut cursor_y = gutter_uv;
        let mut shelf_h = 0.0_f64;

        for (ci, c) in charts.iter().enumerate() {
            let w = c.width * scale;
            let h = c.height * scale;
            if w + 2.0 * gutter_uv > 1.0 || h + 2.0 * gutter_uv > 1.0 {
                return None;
            }
            if cursor_x + w + gutter_uv > 1.0 {
                cursor_x = gutter_uv;
                cursor_y += shelf_h + gutter_uv;
                shelf_h = 0.0;
            }
            if cursor_y + h + gutter_uv > 1.0 {
                return None;
            }
            placements.push(ChartPlacement {
                chart_idx: ci,
                ox: cursor_x,
                oy: cursor_y,
                w,
                h,
            });
            cursor_x += w + gutter_uv;
            shelf_h = shelf_h.max(h);
        }
        Some(placements)
    };

    // Upper bound on scale from total chart bounding area and largest chart dimension
    let max_dim = charts
        .iter()
        .map(|c| c.width.max(c.height))
        .fold(1e-6_f64, f64::max);
    let total_bbox_area: f64 = charts.iter().map(|c| c.width * c.height).sum();
    let mut hi = ((1.0 - 2.0 * gutter_uv) / max_dim)
        .min((1.0 / total_bbox_area.max(1e-12)).sqrt())
        .max(1e-6);
    let mut lo = 0.0_f64;

    // Ensure hi is infeasible or start higher if tiny charts
    while try_pack(hi).is_some() && hi < 1e6 {
        lo = hi;
        hi *= 2.0;
    }
    for _ in 0..36 {
        let mid = 0.5 * (lo + hi);
        if try_pack(mid).is_some() {
            lo = mid;
        } else {
            hi = mid;
        }
    }

    let best_scale = lo;
    let placements = try_pack(best_scale).unwrap_or_default();

    let mut out: Vec<Vec<[f32; 2]>> = mesh
        .faces
        .iter()
        .map(|f| vec![[0.0_f32, 0.0_f32]; f.verts.len()])
        .collect();
    let mut rects: Vec<[f64; 4]> = Vec::with_capacity(placements.len());
    let mut in_unit_bounds = true;

    for ChartPlacement {
        chart_idx: ci,
        ox,
        oy,
        w,
        h,
    } in placements
    {
        let chart = &charts[ci];
        rects.push([ox, oy, ox + w, oy + h]);
        let dst = &mut out[chart.face_idx];
        for (k, &[lu, lv]) in chart.local_uvs.iter().enumerate() {
            let u = ox + lu * best_scale;
            let v = oy + lv * best_scale;
            if !(0.0..=1.0).contains(&u) || !(0.0..=1.0).contains(&v) {
                in_unit_bounds = false;
            }
            if k < dst.len() {
                dst[k] = [u as f32, v as f32];
            }
        }
    }

    let mut overlapping_charts = 0usize;
    let eps = 1e-7;
    for i in 0..rects.len() {
        for j in (i + 1)..rects.len() {
            let a = rects[i];
            let b = rects[j];
            let sep = a[2] <= b[0] + eps
                || b[2] <= a[0] + eps
                || a[3] <= b[1] + eps
                || b[3] <= a[1] + eps;
            if !sep {
                overlapping_charts += 1;
            }
        }
    }

    let utilization = (total_world_area * best_scale * best_scale).clamp(0.0, 1.0);
    let report = LightmapUv1Report {
        map_res: res,
        gutter_px,
        chart_count: charts.len(),
        utilization,
        in_unit_bounds,
        overlapping_charts,
    };
    (out, report)
}

/// Compute Lengyel / MikkTSpace-compatible per-vertex orthogonalized tangents `[tx, ty, tz, w]`
/// where `w ∈ {-1.0, +1.0}` encodes bitangent handedness `B = w * (N × T)`.
///
/// Must be called **before** vertex-cache reordering so tangent smoothing sees the exact triangle
/// neighborhood (per `zeux/meshoptimizer#527`).
#[must_use]
pub fn compute_triangle_tangents(
    positions: &[[f32; 3]],
    normals: &[[f32; 3]],
    uvs: &[[f32; 2]],
    indices: &[u32],
) -> Vec<[f32; 4]> {
    let n = positions.len();
    let mut tan1 = vec![[0.0_f64; 3]; n];
    let mut tan2 = vec![[0.0_f64; 3]; n];

    for tri in indices.chunks_exact(3) {
        let i0 = tri[0] as usize;
        let i1 = tri[1] as usize;
        let i2 = tri[2] as usize;
        if i0 >= n || i1 >= n || i2 >= n {
            continue;
        }
        let p0 = positions[i0];
        let p1 = positions[i1];
        let p2 = positions[i2];
        let w0 = uvs[i0];
        let w1 = uvs[i1];
        let w2 = uvs[i2];

        let x1 = f64::from(p1[0] - p0[0]);
        let y1 = f64::from(p1[1] - p0[1]);
        let z1 = f64::from(p1[2] - p0[2]);
        let x2 = f64::from(p2[0] - p0[0]);
        let y2 = f64::from(p2[1] - p0[1]);
        let z2 = f64::from(p2[2] - p0[2]);

        let s1 = f64::from(w1[0] - w0[0]);
        let t1 = f64::from(w1[1] - w0[1]);
        let s2 = f64::from(w2[0] - w0[0]);
        let t2 = f64::from(w2[1] - w0[1]);

        let denom = s1 * t2 - s2 * t1;
        if denom.abs() <= 1e-12 {
            continue;
        }
        let r = 1.0 / denom;
        let sdir = [
            (t2 * x1 - t1 * x2) * r,
            (t2 * y1 - t1 * y2) * r,
            (t2 * z1 - t1 * z2) * r,
        ];
        let tdir = [
            (s1 * x2 - s2 * x1) * r,
            (s1 * y2 - s2 * y1) * r,
            (s1 * z2 - s2 * z1) * r,
        ];

        for idx in [i0, i1, i2] {
            for k in 0..3 {
                tan1[idx][k] += sdir[k];
                tan2[idx][k] += tdir[k];
            }
        }
    }

    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let nv = Vec3::new(
            f64::from(normals[i][0]),
            f64::from(normals[i][1]),
            f64::from(normals[i][2]),
        );
        let n_unit = if nv.len_sq() > 1e-12 {
            nv.normalized()
        } else {
            Vec3::Y
        };
        let t_raw = Vec3::new(tan1[i][0], tan1[i][1], tan1[i][2]);
        // Gram-Schmidt orthogonalize T against N
        let t_orth = t_raw - n_unit * n_unit.dot(t_raw);
        let (t_unit, handedness) = if t_orth.len_sq() > 1e-12 {
            let tu = t_orth.normalized();
            let b_raw = Vec3::new(tan2[i][0], tan2[i][1], tan2[i][2]);
            let w = if n_unit.cross(tu).dot(b_raw) < 0.0 {
                -1.0_f32
            } else {
                1.0_f32
            };
            (tu, w)
        } else {
            // Degenerate UV fallback: pick deterministic orthogonal basis
            let fallback_ref = if n_unit.y.abs() < 0.9 {
                Vec3::Y
            } else {
                Vec3::X
            };
            let tu = fallback_ref.cross(n_unit).normalized();
            (tu, 1.0_f32)
        };
        out.push([t_unit.x as f32, t_unit.y as f32, t_unit.z as f32, handedness]);
    }
    out
}
