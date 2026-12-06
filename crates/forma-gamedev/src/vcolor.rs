//! Procedural vertex color baker (`COLOR_0`) for stylized, retro, low-poly, and untextured props.
//!
//! Addresses Forma issue #65 (vertex color / `COLOR_0` support for stylized games):
//! - **Raycast Ambient Occlusion (AO):** deterministic Fibonacci hemisphere sampling with
//!   AABB-culled Möller-Trumbore triangle intersection (no random noise, 100% reproducible).
//! - **Z-height vertical gradient:** grounded base darkening -> bright crown lift.
//! - **Directional lighting / Toon cel-shading ramp:** smooth or N-step quantized sun ramp.
//! - **Convex dihedral edge wear:** subtly brightens sharp convex rims for hand-painted / cel readability.
//!
//! Output colors are **linear RGBA** `[r, g, b, a]` ready for glTF 2.0 `COLOR_0`.

use forma_core::math::{Aabb, Vec3};
use forma_core::PolyMesh;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::f64::consts::PI;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BakeOptions {
    /// Number of Fibonacci hemisphere rays per face-corner for ambient occlusion (`0` disables AO).
    pub ao_rays: usize,
    /// Ray length as a fraction of the mesh bounding-box diagonal (default `0.45`).
    pub ao_radius_factor: f64,
    /// AO darkening intensity in `[0.0, 1.0]` (default `0.55`).
    pub ao_strength: f64,
    /// Display sRGB tint at the bottom of the bounding box (default `[0.78, 0.80, 0.86]`).
    pub bottom_tint_srgb: [f32; 3],
    /// Display sRGB tint at the top of the bounding box (default `[1.0, 1.0, 1.0]`).
    pub top_tint_srgb: [f32; 3],
    /// Strength of the vertical Z gradient in `[0.0, 1.0]` (default `0.35`).
    pub gradient_strength: f64,
    /// Directional sun vector in Forma Z-up space (default `[0.55, -0.45, 0.70]`).
    pub sun_dir: [f64; 3],
    /// Optional quantized cel-shading steps (e.g., `Some(3)` for 3-band toon shading, `None` for smooth).
    pub toon_steps: Option<u8>,
    /// Directional/toon lighting influence in `[0.0, 1.0]` (default `0.35`).
    pub light_strength: f64,
    /// Convex rim edge-wear highlight boost in `[0.0, 1.0]` (default `0.15`).
    pub edge_wear_strength: f64,
}

impl Default for BakeOptions {
    fn default() -> Self {
        Self {
            ao_rays: 16,
            ao_radius_factor: 0.45,
            ao_strength: 0.55,
            bottom_tint_srgb: [0.78, 0.80, 0.86],
            top_tint_srgb: [1.0, 1.0, 1.0],
            gradient_strength: 0.35,
            sun_dir: [0.55, -0.45, 0.70],
            toon_steps: None,
            light_strength: 0.35,
            edge_wear_strength: 0.15,
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct RayTri {
    v0: Vec3,
    e1: Vec3,
    e2: Vec3,
    bmin: Vec3,
    bmax: Vec3,
}

#[inline]
pub(crate) fn srgb_to_linear_f32(c: f32) -> f32 {
    let c = c.clamp(0.0, 1.0);
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

fn ray_hits_aabb(orig: Vec3, inv_dir: Vec3, bmin: Vec3, bmax: Vec3, t_max: f64) -> bool {
    let tx1 = (bmin.x - orig.x) * inv_dir.x;
    let tx2 = (bmax.x - orig.x) * inv_dir.x;
    let mut tmin = tx1.min(tx2);
    let mut tmax = tx1.max(tx2);

    let ty1 = (bmin.y - orig.y) * inv_dir.y;
    let ty2 = (bmax.y - orig.y) * inv_dir.y;
    tmin = tmin.max(ty1.min(ty2));
    tmax = tmax.min(ty1.max(ty2));

    let tz1 = (bmin.z - orig.z) * inv_dir.z;
    let tz2 = (bmax.z - orig.z) * inv_dir.z;
    tmin = tmin.max(tz1.min(tz2));
    tmax = tmax.min(tz1.max(tz2));

    tmax >= tmin.max(0.0) && tmin <= t_max
}

fn ray_hits_tri(orig: Vec3, dir: Vec3, tri: &RayTri, t_min: f64, t_max: f64) -> bool {
    let h = dir.cross(tri.e2);
    let a = tri.e1.dot(h);
    if a.abs() < 1e-11 {
        return false;
    }
    let f = 1.0 / a;
    let s = orig - tri.v0;
    let u = f * s.dot(h);
    if !(0.0..=1.0).contains(&u) {
        return false;
    }
    let q = s.cross(tri.e1);
    let v = f * dir.dot(q);
    if v < 0.0 || u + v > 1.0 {
        return false;
    }
    let t = f * tri.e2.dot(q);
    t > t_min && t < t_max
}

/// Generate deterministic cosine-weighted Fibonacci hemisphere directions around `+Z`.
fn fibonacci_hemisphere(count: usize) -> Vec<Vec3> {
    if count == 0 {
        return Vec::new();
    }
    let golden_angle = PI * (3.0 - 5.0_f64.sqrt());
    (0..count)
        .map(|i| {
            let z = ((i as f64 + 0.5) / count as f64).clamp(0.05, 0.999);
            let r = (1.0 - z * z).max(0.0).sqrt();
            let theta = golden_angle * (i as f64);
            Vec3::new(r * theta.cos(), r * theta.sin(), z)
        })
        .collect()
}

/// Compute per-vertex convex dihedral edge sharpness in `[0.0, 1.0]`.
fn compute_vertex_convexity(mesh: &PolyMesh) -> Vec<f64> {
    let mut edge_faces: HashMap<(usize, usize), Vec<usize>> = HashMap::new();
    let face_normals: Vec<Vec3> = (0..mesh.faces.len())
        .map(|fi| mesh.face_normal(fi))
        .collect();
    let face_centers: Vec<Vec3> = mesh
        .faces
        .iter()
        .map(|f| {
            let mut acc = Vec3::ZERO;
            for &vi in &f.verts {
                acc += mesh.verts[vi];
            }
            if f.verts.is_empty() {
                Vec3::ZERO
            } else {
                acc / (f.verts.len() as f64)
            }
        })
        .collect();

    for (fi, f) in mesh.faces.iter().enumerate() {
        let k = f.verts.len();
        for i in 0..k {
            let a = f.verts[i];
            let b = f.verts[(i + 1) % k];
            let key = if a < b { (a, b) } else { (b, a) };
            edge_faces.entry(key).or_default().push(fi);
        }
    }

    let mut vert_sharpness = vec![0.0_f64; mesh.verts.len()];
    for ((a, b), fis) in edge_faces {
        if fis.len() != 2 {
            continue;
        }
        let f0 = fis[0];
        let f1 = fis[1];
        let n0 = face_normals[f0];
        let n1 = face_normals[f1];
        if n0.len_sq() <= 1e-12 || n1.len_sq() <= 1e-12 {
            continue;
        }
        let dot = n0.dot(n1).clamp(-1.0, 1.0);
        // Check convexity: vector from face 0 center to face 1 center points opposite to n0 on convex edges
        let c01 = face_centers[f1] - face_centers[f0];
        let is_convex = c01.dot(n0) < -1e-7;
        if is_convex {
            let sharpness = ((1.0 - dot) * 0.5).clamp(0.0, 1.0);
            vert_sharpness[a] = vert_sharpness[a].max(sharpness);
            vert_sharpness[b] = vert_sharpness[b].max(sharpness);
        }
    }
    vert_sharpness
}

/// Bake linear RGBA vertex colors (`COLOR_0`) for every face corner of `mesh`.
///
/// The returned `Vec<Vec<[f32; 4]>>` mirrors `mesh.faces[fi].verts[ci]`.
#[must_use]
pub fn bake_vertex_colors(mesh: &PolyMesh, opts: &BakeOptions) -> Vec<Vec<[f32; 4]>> {
    if mesh.faces.is_empty() || mesh.verts.is_empty() {
        return Vec::new();
    }

    let bb: Aabb = mesh.aabb();
    let diag = bb.size().len().max(1e-4);
    let ao_radius = (diag * opts.ao_radius_factor.clamp(0.05, 5.0)).max(1e-3);
    let ray_eps = diag * 1e-3;
    let z_span = (bb.max.z - bb.min.z).max(1e-6);

    // Build raycast triangle list only when AO is enabled
    let ray_tris: Vec<RayTri> = if opts.ao_rays > 0 && opts.ao_strength > 1e-4 {
        let mut tris = Vec::new();
        for (fi, f) in mesh.faces.iter().enumerate() {
            for [c0, c1, c2] in mesh.triangulate_face_corners(fi) {
                let v0 = mesh.verts[f.verts[c0]];
                let v1 = mesh.verts[f.verts[c1]];
                let v2 = mesh.verts[f.verts[c2]];
                let e1 = v1 - v0;
                let e2 = v2 - v0;
                if e1.cross(e2).len_sq() <= 1e-18 {
                    continue;
                }
                let bmin = v0.min(v1).min(v2);
                let bmax = v0.max(v1).max(v2);
                tris.push(RayTri {
                    v0,
                    e1,
                    e2,
                    bmin,
                    bmax,
                });
            }
        }
        tris
    } else {
        Vec::new()
    };

    let hemi = fibonacci_hemisphere(opts.ao_rays.min(64));
    let corner_normals = mesh.compute_corner_normals();
    let vert_convexity = if opts.edge_wear_strength > 1e-4 {
        compute_vertex_convexity(mesh)
    } else {
        vec![0.0; mesh.verts.len()]
    };

    let sun_raw = Vec3::new(opts.sun_dir[0], opts.sun_dir[1], opts.sun_dir[2]);
    let sun_dir = if sun_raw.len_sq() > 1e-12 {
        sun_raw.normalized()
    } else {
        Vec3::new(0.55, -0.45, 0.70).normalized()
    };

    let bot_lin = [
        f64::from(srgb_to_linear_f32(opts.bottom_tint_srgb[0])),
        f64::from(srgb_to_linear_f32(opts.bottom_tint_srgb[1])),
        f64::from(srgb_to_linear_f32(opts.bottom_tint_srgb[2])),
    ];
    let top_lin = [
        f64::from(srgb_to_linear_f32(opts.top_tint_srgb[0])),
        f64::from(srgb_to_linear_f32(opts.top_tint_srgb[1])),
        f64::from(srgb_to_linear_f32(opts.top_tint_srgb[2])),
    ];
    let grad_s = opts.gradient_strength.clamp(0.0, 1.0);
    let ao_s = opts.ao_strength.clamp(0.0, 1.0);
    let light_s = opts.light_strength.clamp(0.0, 1.0);
    let wear_s = opts.edge_wear_strength.clamp(0.0, 1.0);

    mesh.faces
        .iter()
        .enumerate()
        .map(|(fi, f)| {
            let f_norm = mesh.face_normal(fi);
            let f_norm_u = if f_norm.len_sq() > 1e-12 {
                f_norm.normalized()
            } else {
                Vec3::Z
            };
            let mut face_cols = Vec::with_capacity(f.verts.len());
            for (ci, &vi) in f.verts.iter().enumerate() {
                let p = mesh.verts[vi];
                let n = corner_normals
                    .get(fi)
                    .and_then(|cn| cn.get(ci))
                    .copied()
                    .unwrap_or(f_norm_u);
                let n_unit = if n.len_sq() > 1e-12 {
                    n.normalized()
                } else {
                    f_norm_u
                };

                // 1. Raycast AO (with small normal offset so rays do not self-hit the origin face)
                let ao_factor = if !hemi.is_empty() && !ray_tris.is_empty() {
                    let ref_up = if n_unit.z.abs() < 0.9 {
                        Vec3::Z
                    } else {
                        Vec3::X
                    };
                    let tangent = ref_up.cross(n_unit).normalized();
                    let bitangent = n_unit.cross(tangent).normalized();
                    // Offset slightly along both corner normal and face normal
                    let ray_orig = p + (n_unit + f_norm_u).normalized() * ray_eps;
                    let mut hits = 0usize;
                    for &local_d in &hemi {
                        let dir = (tangent * local_d.x + bitangent * local_d.y + n_unit * local_d.z)
                            .normalized();
                        let inv_dir = Vec3::new(
                            if dir.x.abs() > 1e-12 {
                                1.0 / dir.x
                            } else {
                                1e12_f64.copysign(dir.x)
                            },
                            if dir.y.abs() > 1e-12 {
                                1.0 / dir.y
                            } else {
                                1e12_f64.copysign(dir.y)
                            },
                            if dir.z.abs() > 1e-12 {
                                1.0 / dir.z
                            } else {
                                1e12_f64.copysign(dir.z)
                            },
                        );
                        if !ray_hits_aabb(ray_orig, inv_dir, bb.min, bb.max, ao_radius) {
                            continue;
                        }
                        let mut occluded = false;
                        for tri in &ray_tris {
                            if ray_hits_aabb(ray_orig, inv_dir, tri.bmin, tri.bmax, ao_radius)
                                && ray_hits_tri(ray_orig, dir, tri, ray_eps * 0.25, ao_radius)
                            {
                                occluded = true;
                                break;
                            }
                        }
                        if occluded {
                            hits += 1;
                        }
                    }
                    let occ = hits as f64 / hemi.len() as f64;
                    1.0 - ao_s * occ
                } else {
                    1.0
                };

                // 2. Vertical Z gradient
                let z_t = ((p.z - bb.min.z) / z_span).clamp(0.0, 1.0);
                let grad_rgb = [
                    1.0 + grad_s * ((bot_lin[0] + (top_lin[0] - bot_lin[0]) * z_t) - 1.0),
                    1.0 + grad_s * ((bot_lin[1] + (top_lin[1] - bot_lin[1]) * z_t) - 1.0),
                    1.0 + grad_s * ((bot_lin[2] + (top_lin[2] - bot_lin[2]) * z_t) - 1.0),
                ];

                // 3. Directional sun / toon cel ramp
                let half_lambert = (n_unit.dot(sun_dir) * 0.5 + 0.5).clamp(0.0, 1.0);
                let ramp = match opts.toon_steps {
                    Some(steps) if steps >= 2 => {
                        let s = f64::from(steps - 1);
                        (half_lambert * s).round() / s
                    }
                    _ => half_lambert,
                };
                let light_mult = (1.0 - light_s) + light_s * (0.45 + 0.55 * ramp);

                // 4. Convex edge-wear highlight
                let wear_boost = 1.0 + wear_s * vert_convexity.get(vi).copied().unwrap_or(0.0);

                let shade = ao_factor * light_mult * wear_boost;
                face_cols.push([
                    (grad_rgb[0] * shade).clamp(0.0, 1.0) as f32,
                    (grad_rgb[1] * shade).clamp(0.0, 1.0) as f32,
                    (grad_rgb[2] * shade).clamp(0.0, 1.0) as f32,
                    1.0_f32,
                ]);
            }
            face_cols
        })
        .collect()
}
