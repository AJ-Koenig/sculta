//! Pure-Rust LSCM (Least Squares Conformal Maps) UV Unwrapping + Rotating-Calipers
//! Orientation + MaxRects Best-Short-Side-Fit (BSSF) UV Atlas Packer.
//!
//! Zero external crates; populates `Face::uvs` directly for non-overlapping `[0, 1]^2`
//! game-engine / baking-ready `TEXCOORD_0` export in glTF 2.0.

use crate::math::Vec3;
use crate::mesh::{edge_key, PolyMesh};
use serde::Serialize;
use std::collections::{HashMap, HashSet, VecDeque};

#[derive(Debug, Clone, Serialize)]
pub struct UvStats {
    pub charts: usize,
    pub utilization: f64,
    pub mean_stretch: f64,
    pub max_stretch: f64,
    pub inverted_tris: usize,
}

#[derive(Clone)]
struct Chart {
    /// Original face indices belonging to this chart
    faces: Vec<usize>,
    /// Per-face local corner vertex ids (parallel to `faces`)
    face_local_verts: Vec<Vec<usize>>,
    /// Solved 2D UVs per local vertex
    uvs: Vec<[f64; 2]>,
    /// Bounding box width/height in normalized texel-density units
    w: f64,
    h: f64,
    /// Number of non-degenerate 3D triangles that inverted or collapsed in UV space
    bad_tris: usize,
}

/// Split a face list into face-edge-connected components so no UV chart ever has disconnected islands.
fn split_connected_components(faces: &[usize], face_nbrs: &[Vec<usize>]) -> Vec<Vec<usize>> {
    let set: HashSet<usize> = faces.iter().copied().collect();
    let mut seen: HashSet<usize> = HashSet::with_capacity(faces.len());
    let mut comps = Vec::new();
    let mut q = VecDeque::new();
    for &start in faces {
        if !seen.insert(start) { continue; }
        q.push_back(start);
        let mut comp = Vec::new();
        while let Some(fi) = q.pop_front() {
            comp.push(fi);
            for &nb in &face_nbrs[fi] {
                if set.contains(&nb) && seen.insert(nb) {
                    q.push_back(nb);
                }
            }
        }
        comps.push(comp);
    }
    comps
}

/// Segment mesh faces into smooth dihedral-angle charts (`<= angle_deg`), ensuring every chart is
/// a single connected, open topological disk with bounded angular drift (zero foldovers!).
fn segment_charts(mesh: &PolyMesh, angle_deg: f64) -> Vec<Vec<usize>> {
    let nf = mesh.faces.len();
    let cos_thresh = angle_deg.clamp(5.0, 179.0).to_radians().cos();
    let face_n: Vec<Vec3> = (0..nf).map(|fi| mesh.face_normal(fi)).collect();
    let adj = mesh.build_adjacency();

    let mut face_nbrs: Vec<Vec<usize>> = vec![Vec::new(); nf];
    for inc in adj.edge_faces.values() {
        if inc.len() == 2 {
            let (a, b) = (inc[0], inc[1]);
            face_nbrs[a].push(b);
            face_nbrs[b].push(a);
        }
    }
    for nbrs in &mut face_nbrs {
        nbrs.sort_unstable();
        nbrs.dedup();
    }

    let mut visited = vec![false; nf];
    let mut raw_charts: Vec<Vec<usize>> = Vec::new();
    let mut q = VecDeque::new();

    for start in 0..nf {
        if visited[start] || face_n[start].len_sq() <= 1e-18 { continue; }
        visited[start] = true;
        q.push_back(start);
        let mut chart = Vec::new();
        let seed_n = face_n[start];
        while let Some(fi) = q.pop_front() {
            chart.push(fi);
            for &nb in &face_nbrs[fi] {
                if visited[nb] { continue; }
                // Attach collinear/micro-sliver stitch faces directly to their neighboring chart
                if face_n[nb].len_sq() <= 1e-18 {
                    visited[nb] = true;
                    chart.push(nb);
                    continue;
                }
                // Local dihedral smoothness + bounded 75-deg drift gives cleaner cylindrical/curved charts;
                // downstream zero-inversion check splits any chart that still folds.
                if face_n[fi].dot(face_n[nb]) >= cos_thresh && seed_n.dot(face_n[nb]) >= 0.2588 {
                    visited[nb] = true;
                    q.push_back(nb);
                }
            }
        }
        raw_charts.push(chart);
    }
    // Any isolated degenerate faces not adjacent to a valid face get their own fallback chart
    for (start, seen) in visited.iter_mut().enumerate() {
        if !*seen {
            *seen = true;
            raw_charts.push(vec![start]);
        }
    }

    let mut out = Vec::with_capacity(raw_charts.len() * 2);
    let mut work: VecDeque<(Vec<usize>, usize)> = raw_charts.into_iter().map(|c| (c, 0)).collect();
    while let Some((chart, depth)) = work.pop_front() {
        if chart.len() <= 2 || depth >= 2 || has_chart_boundary(mesh, &chart) {
            out.push(chart);
            continue;
        }
        let mut mean_c = Vec3::ZERO;
        for &fi in &chart { mean_c += mesh.face_centroid(fi); }
        mean_c = mean_c / (chart.len() as f64);
        let mut left = Vec::new();
        let mut right = Vec::new();
        for fi in chart {
            if mesh.face_centroid(fi).x <= mean_c.x { left.push(fi); } else { right.push(fi); }
        }
        for half in [left, right] {
            if !half.is_empty() {
                for comp in split_connected_components(&half, &face_nbrs) {
                    work.push_back((comp, depth + 1));
                }
            }
        }
    }
    out
}

fn has_chart_boundary(mesh: &PolyMesh, faces: &[usize]) -> bool {
    let mut ec: HashMap<(usize, usize), usize> = HashMap::with_capacity(faces.len() * 3);
    for &fi in faces {
        let vs = &mesh.faces[fi].verts;
        let k = vs.len();
        for i in 0..k {
            *ec.entry(edge_key(vs[i], vs[(i + 1) % k])).or_insert(0) += 1;
        }
    }
    ec.values().any(|&c| c == 1)
}

/// Count non-degenerate 3D triangles that have inverted or collapsed 2D UV area.
fn count_bad_uv_tris(
    mesh: &PolyMesh,
    faces: &[usize],
    face_local_verts: &[Vec<usize>],
    uvs: &[[f64; 2]],
    area_3d: f64,
) -> (usize, f64) {
    let mut uv_area_abs = 0.0f64;
    for (idx, &fi) in faces.iter().enumerate() {
        let lv = &face_local_verts[idx];
        for [ca, cb, cc] in mesh.triangulate_face_corners(fi) {
            let (a, b, c) = (lv[ca], lv[cb], lv[cc]);
            uv_area_abs += 0.5
                * ((uvs[b][0] - uvs[a][0]) * (uvs[c][1] - uvs[a][1])
                    - (uvs[c][0] - uvs[a][0]) * (uvs[b][1] - uvs[a][1]))
                .abs();
        }
    }
    let scale_sq = if uv_area_abs > 1e-18 && area_3d > 1e-18 {
        area_3d / uv_area_abs
    } else {
        1.0
    };
    let mut bad = 0usize;
    for (idx, &fi) in faces.iter().enumerate() {
        let lv = &face_local_verts[idx];
        let fv = &mesh.faces[fi].verts;
        for [ca, cb, cc] in mesh.triangulate_face_corners(fi) {
            let va = mesh.verts[fv[ca]];
            let vb = mesh.verts[fv[cb]];
            let vc = mesh.verts[fv[cc]];
            let a3 = 0.5 * (vb - va).cross(vc - va).len();
            let (a, b, c) = (lv[ca], lv[cb], lv[cc]);
            let sa = 0.5
                * ((uvs[b][0] - uvs[a][0]) * (uvs[c][1] - uvs[a][1])
                    - (uvs[c][0] - uvs[a][0]) * (uvs[b][1] - uvs[a][1]))
                * scale_sq;
            if a3 <= 1e-12 {
                if !sa.is_finite() || sa < -1e-12 {
                    bad += 1;
                }
                continue;
            }
            if !sa.is_finite() || sa <= 1e-6 * a3 {
                bad += 1;
            }
        }
    }
    (bad, uv_area_abs)
}

/// Project a single chart via planar orthonormal basis (exact 0-distortion for flat charts)
/// OR Least Squares Conformal Maps (LSCM) via pure-Rust sparse Conjugate Gradient for curved charts!
fn solve_chart_lscm(mesh: &PolyMesh, faces: &[usize]) -> Chart {
    let mut g2l: HashMap<usize, usize> = HashMap::new();
    let mut local_to_global: Vec<usize> = Vec::new();
    let mut face_local_verts: Vec<Vec<usize>> = Vec::with_capacity(faces.len());
    let mut area_3d = 0.0f64;
    let mut avg_n = Vec3::ZERO;

    for &fi in faces {
        let a = mesh.face_area(fi);
        area_3d += a;
        let fnm = mesh.face_normal(fi);
        if fnm.len_sq() > 1e-18 {
            avg_n += fnm * a.max(1e-12);
        }
        let mut lv = Vec::with_capacity(mesh.faces[fi].verts.len());
        for &gvi in &mesh.faces[fi].verts {
            let lvi = *g2l.entry(gvi).or_insert_with(|| {
                let id = local_to_global.len();
                local_to_global.push(gvi);
                id
            });
            lv.push(lvi);
        }
        face_local_verts.push(lv);
    }

    let n_verts = local_to_global.len();
    let n_dir = if avg_n.len_sq() > 1e-18 { avg_n.normalized() } else { Vec3::Z };

    // Build orthonormal tangent basis (t1, t2) orthogonal to avg_n
    let up = if n_dir.z.abs() < 0.9 { Vec3::Z } else { Vec3::X };
    let t1 = up.cross(n_dir).normalized();
    let t2 = n_dir.cross(t1).normalized();

    // Check if chart is nearly planar (all non-degenerate face normals within ~1 deg of avg_n)
    let is_planar = faces.iter().all(|&fi| {
        let fnm = mesh.face_normal(fi);
        fnm.len_sq() <= 1e-18 || fnm.dot(n_dir) > 0.99985
    });
    let planar_uvs: Vec<[f64; 2]> = local_to_global
        .iter()
        .map(|&gvi| {
            let p = mesh.verts[gvi];
            [p.dot(t1), p.dot(t2)]
        })
        .collect();
    let (planar_bad, _) = count_bad_uv_tris(mesh, faces, &face_local_verts, &planar_uvs, area_3d);
    let mut uvs = planar_uvs;
    let mut best_bad = planar_bad;

    if !is_planar && n_verts >= 4 {
        // Collect triangles in local vertex indices
        let mut tris: Vec<[usize; 3]> = Vec::new();
        for (idx, &fi) in faces.iter().enumerate() {
            let lv = &face_local_verts[idx];
            for [ca, cb, cc] in mesh.triangulate_face_corners(fi) {
                tris.push([lv[ca], lv[cb], lv[cc]]);
            }
        }

        // Find boundary vertices of this chart and pin the 2 farthest apart (classic LSCM pinning!)
        let mut ec: HashMap<(usize, usize), usize> = HashMap::new();
        for t in &tris {
            for &(a, b) in &[(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
                *ec.entry(edge_key(a, b)).or_insert(0) += 1;
            }
        }
        let mut bverts: HashSet<usize> = HashSet::new();
        for (&(a, b), &c) in &ec {
            if c == 1 {
                bverts.insert(a);
                bverts.insert(b);
            }
        }
        let mut bvec: Vec<usize> = if bverts.len() >= 2 {
            bverts.into_iter().collect()
        } else {
            (0..n_verts).collect()
        };
        bvec.sort_unstable();
        let (mut pin0, mut pin1) = (bvec[0], bvec[1]);
        let mut best_d2 = -1.0f64;
        let step = (bvec.len() / 48).max(1);
        for i in (0..bvec.len()).step_by(step) {
            let pa = mesh.verts[local_to_global[bvec[i]]];
            for j in ((i + 1)..bvec.len()).step_by(step) {
                let pb = mesh.verts[local_to_global[bvec[j]]];
                let d2 = (pa - pb).len_sq();
                if d2 > best_d2 {
                    best_d2 = d2;
                    pin0 = bvec[i];
                    pin1 = bvec[j];
                }
            }
        }

        // Assemble sparse normal equations A^T A x = A^T b for free vertices (u_i, v_i)
        let mut free_map = vec![usize::MAX; n_verts];
        let mut free_verts = Vec::with_capacity(n_verts.saturating_sub(2));
        for vi in 0..n_verts {
            if vi != pin0 && vi != pin1 {
                free_map[vi] = free_verts.len();
                free_verts.push(vi);
            }
        }
        let nf_dof = free_verts.len() * 2;
        if nf_dof > 0 && best_d2 > 1e-18 {
            // Pin at well-conditioned canonical coordinates (0, 0) and (d3, 0)
            let d3 = best_d2.sqrt();
            let p0_uv = [0.0f64, 0.0f64];
            let p1_uv = [d3, 0.0f64];
            let mut pin_vals = vec![[0.0f64; 2]; n_verts];
            pin_vals[pin0] = p0_uv;
            pin_vals[pin1] = p1_uv;

            // Similarity-align planar initial guess to the canonical pin frame
            let mut init_uv = uvs.clone();
            let du = uvs[pin1][0] - uvs[pin0][0];
            let dv = uvs[pin1][1] - uvs[pin0][1];
            let plen2 = du * du + dv * dv;
            if plen2 > 1e-18 {
                let inv_p = d3 / plen2;
                let cu = du * inv_p;
                let cv = dv * inv_p;
                let o0 = uvs[pin0];
                for p in &mut init_uv {
                    let rx = p[0] - o0[0];
                    let ry = p[1] - o0[1];
                    p[0] = rx * cu + ry * cv;
                    p[1] = -rx * cv + ry * cu;
                }
            }
            init_uv[pin0] = p0_uv;
            init_uv[pin1] = p1_uv;

            let mut ata: Vec<HashMap<usize, f64>> = vec![HashMap::new(); nf_dof];
            let mut atb = vec![0.0f64; nf_dof];

            for &[i0, i1, i2] in &tris {
                let p0 = mesh.verts[local_to_global[i0]];
                let p1 = mesh.verts[local_to_global[i1]];
                let p2 = mesh.verts[local_to_global[i2]];
                let e1 = p1 - p0;
                let e2 = p2 - p0;
                let l1 = e1.len();
                if l1 < 1e-12 { continue; }
                let x_ax = e1 / l1;
                let n_tri = e1.cross(e2);
                let area2 = n_tri.len();
                if area2 < 1e-12 { continue; }
                let y_ax = (n_tri / area2).cross(x_ax);

                let x1 = l1;
                let x2 = e2.dot(x_ax);
                let y2 = e2.dot(y_ax);
                let inv_sqrt_a = 1.0 / (area2 * 0.5).sqrt().max(1e-9);

                let denom = (x1 * y2).abs().max(1e-12);
                let sgn = if x1 * y2 >= 0.0 { 1.0 } else { -1.0 };
                let gx = [-y2 * sgn / denom, y2 * sgn / denom, 0.0];
                let gy = [(x2 - x1) * sgn / denom, -x2 * sgn / denom, x1 * sgn / denom];

                let vs = [i0, i1, i2];
                for row_kind in 0..2 {
                    let mut terms: [(usize, f64); 6] = [(0, 0.0); 6];
                    let mut n_terms = 0usize;
                    let mut rhs = 0.0f64;
                    for k in 0..3 {
                        let (cu, cv) = if row_kind == 0 {
                            (gx[k] * inv_sqrt_a, -gy[k] * inv_sqrt_a)
                        } else {
                            (gy[k] * inv_sqrt_a, gx[k] * inv_sqrt_a)
                        };
                        let vi = vs[k];
                        if free_map[vi] == usize::MAX {
                            rhs -= cu * pin_vals[vi][0] + cv * pin_vals[vi][1];
                        } else {
                            let fi = free_map[vi];
                            if cu.abs() > 1e-14 { terms[n_terms] = (2 * fi, cu); n_terms += 1; }
                            if cv.abs() > 1e-14 { terms[n_terms] = (2 * fi + 1, cv); n_terms += 1; }
                        }
                    }
                    for a in 0..n_terms {
                        let (ra, va) = terms[a];
                        atb[ra] += va * rhs;
                        for b in 0..n_terms {
                            let (cb, vb) = terms[b];
                            *ata[ra].entry(cb).or_insert(0.0) += va * vb;
                        }
                    }
                }
            }

            let mut inv_diag = vec![1.0f64; nf_dof];
            for r in 0..nf_dof {
                let d = ata[r].entry(r).or_insert(0.0);
                *d += 1e-9;
                inv_diag[r] = 1.0 / (*d);
            }
            let mut x = vec![0.0f64; nf_dof];
            for (fi, &vi) in free_verts.iter().enumerate() {
                x[2 * fi] = init_uv[vi][0];
                x[2 * fi + 1] = init_uv[vi][1];
            }
            let mut row_ptr = Vec::with_capacity(nf_dof + 1);
            let mut col_idx = Vec::with_capacity(nf_dof * 8);
            let mut row_val = Vec::with_capacity(nf_dof * 8);
            row_ptr.push(0usize);
            for r in 0..nf_dof {
                let mut entries: Vec<(usize, f64)> = ata[r].iter().map(|(&c, &v)| (c, v)).collect();
                entries.sort_unstable_by_key(|&(c, _)| c);
                for (c, v) in entries {
                    col_idx.push(c);
                    row_val.push(v);
                }
                row_ptr.push(col_idx.len());
            }
            let mut ap = vec![0.0f64; nf_dof];
            let matvec_into = |v: &[f64], y: &mut [f64]| {
                for r in 0..nf_dof {
                    let mut s = 0.0;
                    for idx in row_ptr[r]..row_ptr[r + 1] {
                        s += row_val[idx] * v[col_idx[idx]];
                    }
                    y[r] = s;
                }
            };

            let mut ax0 = vec![0.0f64; nf_dof];
            matvec_into(&x, &mut ax0);
            let mut r: Vec<f64> = (0..nf_dof).map(|i| atb[i] - ax0[i]).collect();
            let mut z: Vec<f64> = (0..nf_dof).map(|i| r[i] * inv_diag[i]).collect();
            let mut p = z.clone();
            let mut rz: f64 = r.iter().zip(z.iter()).map(|(a, b)| a * b).sum();
            let rz_tol = (rz.abs() * 1e-14).max(1e-18);
            let max_iters = (nf_dof * 3).clamp(80, 480);

            for _ in 0..max_iters {
                if rz.abs() <= rz_tol { break; }
                matvec_into(&p, &mut ap);
                let pap: f64 = p.iter().zip(ap.iter()).map(|(a, b)| a * b).sum();
                if pap.abs() < 1e-22 { break; }
                let alpha = rz / pap;
                for i in 0..nf_dof {
                    x[i] += alpha * p[i];
                    r[i] -= alpha * ap[i];
                }
                let mut rz_new = 0.0;
                for i in 0..nf_dof {
                    z[i] = r[i] * inv_diag[i];
                    rz_new += r[i] * z[i];
                }
                let beta = rz_new / rz.max(1e-24);
                for i in 0..nf_dof {
                    p[i] = z[i] + beta * p[i];
                }
                rz = rz_new;
            }

            let mut solved_uvs = init_uv;
            let mut all_ok = true;
            for (fi, &vi) in free_verts.iter().enumerate() {
                let (u, v) = (x[2 * fi], x[2 * fi + 1]);
                if !u.is_finite() || !v.is_finite() {
                    all_ok = false;
                    break;
                }
                solved_uvs[vi] = [u, v];
            }
            if all_ok {
                let mut uv_area = 0.0f64;
                for &[a, b, c] in &tris {
                    let (u0, v0) = (solved_uvs[a][0], solved_uvs[a][1]);
                    let (u1, v1) = (solved_uvs[b][0], solved_uvs[b][1]);
                    let (u2, v2) = (solved_uvs[c][0], solved_uvs[c][1]);
                    uv_area += 0.5 * ((u1 - u0) * (v2 - v0) - (u2 - u0) * (v1 - v0));
                }
                if uv_area < 0.0 {
                    for uv in &mut solved_uvs { uv[0] = -uv[0]; }
                }
                if uv_area.abs() > 1e-12 {
                    let (lscm_bad, _) =
                        count_bad_uv_tris(mesh, faces, &face_local_verts, &solved_uvs, area_3d);
                    // Prefer LSCM whenever it achieves zero inversions or beats planar fallback
                    if lscm_bad == 0 || lscm_bad <= best_bad {
                        uvs = solved_uvs;
                        best_bad = lscm_bad;
                    }
                }
            }
        }
    }

    // Exact 2D Monotone-Chain Convex Hull + Exact Edge-Aligned Rotating Calipers OBB!
    let mut pts: Vec<[f64; 2]> = uvs.clone();
    pts.sort_by(|a, b| a[0].total_cmp(&b[0]).then_with(|| a[1].total_cmp(&b[1])));
    pts.dedup_by(|a, b| (a[0] - b[0]).abs() < 1e-11 && (a[1] - b[1]).abs() < 1e-11);
    let cross2 = |o: [f64; 2], a: [f64; 2], b: [f64; 2]| -> f64 {
        (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    };
    let mut hull: Vec<[f64; 2]> = Vec::with_capacity(pts.len());
    if pts.len() >= 3 {
        let mut lower = Vec::new();
        for &p in &pts {
            while lower.len() >= 2 && cross2(lower[lower.len() - 2], lower[lower.len() - 1], p) <= 0.0 {
                lower.pop();
            }
            lower.push(p);
        }
        let mut upper = Vec::new();
        for &p in pts.iter().rev() {
            while upper.len() >= 2 && cross2(upper[upper.len() - 2], upper[upper.len() - 1], p) <= 0.0 {
                upper.pop();
            }
            upper.push(p);
        }
        lower.pop();
        upper.pop();
        hull = lower;
        hull.extend(upper);
    }
    let test_pts: &[[f64; 2]] = if hull.len() >= 3 { &hull } else { &uvs };
    let mut best_ang = 0.0f64;
    let mut best_bb_area = f64::INFINITY;
    if hull.len() >= 3 {
        let nh = hull.len();
        for i in 0..nh {
            let a = hull[i];
            let b = hull[(i + 1) % nh];
            let dx = b[0] - a[0];
            let dy = b[1] - a[1];
            if dx * dx + dy * dy < 1e-18 { continue; }
            let ang = -dy.atan2(dx);
            let (s, c) = ang.sin_cos();
            let (mut min_u, mut max_u) = (f64::INFINITY, f64::NEG_INFINITY);
            let (mut min_v, mut max_v) = (f64::INFINITY, f64::NEG_INFINITY);
            for &[u, v] in test_pts {
                let ru = u * c - v * s;
                let rv = u * s + v * c;
                min_u = min_u.min(ru); max_u = max_u.max(ru);
                min_v = min_v.min(rv); max_v = max_v.max(rv);
            }
            let area = (max_u - min_u) * (max_v - min_v);
            if area < best_bb_area {
                best_bb_area = area;
                best_ang = ang;
            }
        }
    } else {
        best_ang = 0.0;
    }
    let (s, c) = best_ang.sin_cos();
    let (mut min_u, mut max_u) = (f64::INFINITY, f64::NEG_INFINITY);
    let (mut min_v, mut max_v) = (f64::INFINITY, f64::NEG_INFINITY);
    for uv in &mut uvs {
        let ru = uv[0] * c - uv[1] * s;
        let rv = uv[0] * s + uv[1] * c;
        uv[0] = ru; uv[1] = rv;
        min_u = min_u.min(ru); max_u = max_u.max(ru);
        min_v = min_v.min(rv); max_v = max_v.max(rv);
    }

    // Normalize chart to uniform texel density: scale UV area to match 3D surface area!
    let mut uv_area_abs = 0.0f64;
    for (idx, &fi) in faces.iter().enumerate() {
        let lv = &face_local_verts[idx];
        for [ca, cb, cc] in mesh.triangulate_face_corners(fi) {
            let (a, b, c) = (lv[ca], lv[cb], lv[cc]);
            uv_area_abs += 0.5 * ((uvs[b][0] - uvs[a][0]) * (uvs[c][1] - uvs[a][1])
                - (uvs[c][0] - uvs[a][0]) * (uvs[b][1] - uvs[a][1])).abs();
        }
    }
    let texel_scale = if uv_area_abs > 1e-12 && area_3d > 1e-12 {
        (area_3d / uv_area_abs).sqrt()
    } else {
        1.0
    };
    for uv in &mut uvs {
        uv[0] = (uv[0] - min_u) * texel_scale;
        uv[1] = (uv[1] - min_v) * texel_scale;
    }
    let w = ((max_u - min_u) * texel_scale).max(1e-5);
    let h = ((max_v - min_v) * texel_scale).max(1e-5);

    Chart {
        faces: faces.to_vec(),
        face_local_verts,
        uvs,
        w,
        h,
        bad_tris: best_bad,
    }
}

#[derive(Clone, Copy)]
struct Rect {
    x: f64,
    y: f64,
    w: f64,
    h: f64,
}

#[derive(Clone, Copy)]
enum PackHeuristic {
    Bssf, // Best Short Side Fit
    Blsf, // Best Long Side Fit
    Baf,  // Best Area Fit
    Bl,   // Bottom-Left
    Cp,   // Contact Point (maximizes touching perimeter!)
}

/// Try packing rectangles into `[0, bin] x [0, bin]` using a specific sort order + MaxRects heuristic.
fn try_pack_single(
    sizes: &[(f64, f64)],
    order: &[usize],
    heur: PackHeuristic,
    bin: f64,
    pad: f64,
) -> Option<Vec<(f64, f64, bool)>> {
    let mut free = vec![Rect { x: 0.0, y: 0.0, w: bin, h: bin }];
    let mut placed = vec![(0.0, 0.0, false); sizes.len()];
    let mut used: Vec<Rect> = if matches!(heur, PackHeuristic::Cp) {
        Vec::with_capacity(sizes.len())
    } else {
        Vec::new()
    };

    for &idx in order {
        let rw = sizes[idx].0 + pad;
        let rh = sizes[idx].1 + pad;
        let mut best_p1 = f64::INFINITY;
        let mut best_p2 = f64::INFINITY;
        let mut best_pos: Option<(f64, f64, f64, f64, bool)> = None;

        for fr in &free {
            for &(cand_w, cand_h, rot) in &[(rw, rh, false), (rh, rw, true)] {
                if cand_w <= fr.w + 1e-9 && cand_h <= fr.h + 1e-9 {
                    let (p1, p2) = match heur {
                        PackHeuristic::Bssf => ((fr.w - cand_w).min(fr.h - cand_h), (fr.w - cand_w).max(fr.h - cand_h)),
                        PackHeuristic::Blsf => ((fr.w - cand_w).max(fr.h - cand_h), (fr.w - cand_w).min(fr.h - cand_h)),
                        PackHeuristic::Baf  => (fr.w * fr.h - cand_w * cand_h, (fr.w - cand_w).min(fr.h - cand_h)),
                        PackHeuristic::Bl   => (fr.y + cand_h, fr.x),
                        PackHeuristic::Cp   => {
                            let mut contact = 0.0f64;
                            if fr.x < 1e-6 || (fr.x + cand_w - bin).abs() < 1e-6 { contact += cand_h; }
                            if fr.y < 1e-6 || (fr.y + cand_h - bin).abs() < 1e-6 { contact += cand_w; }
                            for u in &used {
                                if (u.x - (fr.x + cand_w)).abs() < 1e-5 || (u.x + u.w - fr.x).abs() < 1e-5 {
                                    let ov = (u.y + u.h).min(fr.y + cand_h) - u.y.max(fr.y);
                                    if ov > 0.0 { contact += ov; }
                                }
                                if (u.y - (fr.y + cand_h)).abs() < 1e-5 || (u.y + u.h - fr.y).abs() < 1e-5 {
                                    let ov = (u.x + u.w).min(fr.x + cand_w) - u.x.max(fr.x);
                                    if ov > 0.0 { contact += ov; }
                                }
                            }
                            (-contact, (fr.w - cand_w).min(fr.h - cand_h))
                        }
                    };
                    if p1 < best_p1 - 1e-9 || ((p1 - best_p1).abs() <= 1e-9 && p2 < best_p2) {
                        best_p1 = p1;
                        best_p2 = p2;
                        best_pos = Some((fr.x, fr.y, cand_w, cand_h, rot));
                    }
                }
            }
        }

        let (px, py, pw, ph, rot) = best_pos?;
        placed[idx] = (px + pad * 0.5, py + pad * 0.5, rot);
        if matches!(heur, PackHeuristic::Cp) {
            used.push(Rect { x: px, y: py, w: pw, h: ph });
        }

        let mut next_free: Vec<Rect> = Vec::with_capacity(free.len() + 4);
        for fr in &free {
            if px >= fr.x + fr.w - 1e-9 || px + pw <= fr.x + 1e-9 || py >= fr.y + fr.h - 1e-9 || py + ph <= fr.y + 1e-9 {
                next_free.push(*fr);
                continue;
            }
            if px > fr.x + 1e-9 {
                next_free.push(Rect { x: fr.x, y: fr.y, w: px - fr.x, h: fr.h });
            }
            if px + pw < fr.x + fr.w - 1e-9 {
                next_free.push(Rect { x: px + pw, y: fr.y, w: (fr.x + fr.w) - (px + pw), h: fr.h });
            }
            if py > fr.y + 1e-9 {
                next_free.push(Rect { x: fr.x, y: fr.y, w: fr.w, h: py - fr.y });
            }
            if py + ph < fr.y + fr.h - 1e-9 {
                next_free.push(Rect { x: fr.x, y: py + ph, w: fr.w, h: (fr.y + fr.h) - (py + ph) });
            }
        }
        let mut pruned: Vec<Rect> = Vec::with_capacity(next_free.len());
        for i in 0..next_free.len() {
            let a = next_free[i];
            if a.w < 1e-6 || a.h < 1e-6 { continue; }
            let mut contained = false;
            for j in 0..next_free.len() {
                if i == j { continue; }
                let b = next_free[j];
                if a.x >= b.x - 1e-9 && a.y >= b.y - 1e-9
                    && a.x + a.w <= b.x + b.w + 1e-9
                    && a.y + a.h <= b.y + b.h + 1e-9
                {
                    contained = true;
                    break;
                }
            }
            if !contained {
                pruned.push(a);
            }
        }
        free = pruned;
    }
    Some(placed)
}

/// Multi-strategy MaxRects packer: evaluates 6 sort orders across 4 heuristics (BSSF, BAF, BL, CP)
/// plus deterministic 2-opt swaps, returning the first feasible packing at the target bin size.
fn try_pack_maxrects(sizes: &[(f64, f64)], bin: f64, pad: f64) -> Option<Vec<(f64, f64, bool)>> {
    let n = sizes.len();
    let mut ord_max: Vec<usize> = (0..n).collect();
    ord_max.sort_by(|&a, &b| {
        sizes[b].0.max(sizes[b].1).total_cmp(&sizes[a].0.max(sizes[a].1))
            .then_with(|| (sizes[b].0 * sizes[b].1).total_cmp(&(sizes[a].0 * sizes[a].1)))
    });
    let mut ord_area: Vec<usize> = (0..n).collect();
    ord_area.sort_by(|&a, &b| (sizes[b].0 * sizes[b].1).total_cmp(&(sizes[a].0 * sizes[a].1)));
    let mut ord_perim: Vec<usize> = (0..n).collect();
    ord_perim.sort_by(|&a, &b| (sizes[b].0 + sizes[b].1).total_cmp(&(sizes[a].0 + sizes[a].1)));

    let mut ord_diff: Vec<usize> = (0..n).collect();
    ord_diff.sort_by(|&a, &b| {
        (sizes[b].0 - sizes[b].1).abs().total_cmp(&(sizes[a].0 - sizes[a].1).abs())
            .then_with(|| (sizes[b].0 * sizes[b].1).total_cmp(&(sizes[a].0 * sizes[a].1)))
    });
    let mut ord_min: Vec<usize> = (0..n).collect();
    ord_min.sort_by(|&a, &b| {
        sizes[b].0.min(sizes[b].1).total_cmp(&sizes[a].0.min(sizes[a].1))
            .then_with(|| sizes[b].0.max(sizes[b].1).total_cmp(&sizes[a].0.max(sizes[a].1)))
    });
    let mut ord_ratio: Vec<usize> = (0..n).collect();
    ord_ratio.sort_by(|&a, &b| {
        let ra = sizes[a].0.max(sizes[a].1) / sizes[a].0.min(sizes[a].1).max(1e-6);
        let rb = sizes[b].0.max(sizes[b].1) / sizes[b].0.min(sizes[b].1).max(1e-6);
        rb.total_cmp(&ra).then_with(|| (sizes[b].0 * sizes[b].1).total_cmp(&(sizes[a].0 * sizes[a].1)))
    });

    // Fast heuristics first, then deeper ContactPoint & extra sort orders
    for ord in [&ord_max, &ord_area, &ord_perim, &ord_diff, &ord_min, &ord_ratio] {
        for heur in [PackHeuristic::Bssf, PackHeuristic::Blsf, PackHeuristic::Baf, PackHeuristic::Bl] {
            if let Some(p) = try_pack_single(sizes, ord, heur, bin, pad) {
                return Some(p);
            }
        }
    }
    if n <= 36 {
        for ord in [&ord_area, &ord_max, &ord_perim] {
            if let Some(p) = try_pack_single(sizes, ord, PackHeuristic::Cp, bin, pad) {
                return Some(p);
            }
        }
    }
    // Deterministic local 2-opt order swap search for compact chart sets (boosts 5-28 chart meshes!)
    let perm_trials: usize = 21;
    if n >= 4 && n <= 28 {
        let mut ord = ord_area.clone();
        let mut seed: u64 = 0x9E37_79B9_7F4A_7C15 ^ (n as u64);
        for _ in 0..perm_trials {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let i = ((seed >> 33) as usize) % n;
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let j = ((seed >> 33) as usize) % n;
            if i == j { continue; }
            ord.swap(i, j);
            if let Some(p) = try_pack_single(sizes, &ord, PackHeuristic::Bssf, bin, pad) {
                return Some(p);
            }
            if let Some(p) = try_pack_single(sizes, &ord, PackHeuristic::Baf, bin, pad) {
                return Some(p);
            }
            ord.swap(i, j);
        }
    }
    None
}

/// Unwrap `mesh` using dihedral angle seam segmentation + LSCM + rotating-calipers +
/// multi-strategy MaxRects atlas packing.
/// Writes non-overlapping `[0, 1]^2` UV coordinates directly onto `mesh.faces[fi].uvs`.
pub fn unwrap_lscm(mesh: &mut PolyMesh, angle_deg: f64, margin: f32) -> Result<UvStats, String> {
    if mesh.faces.is_empty() || mesh.verts.is_empty() {
        return Err("unwrap: empty mesh".into());
    }
    let chart_face_lists = segment_charts(mesh, angle_deg);
    let adj = mesh.build_adjacency();
    let mut face_nbrs: Vec<Vec<usize>> = vec![Vec::new(); mesh.faces.len()];
    for inc in adj.edge_faces.values() {
        if inc.len() == 2 {
            face_nbrs[inc[0]].push(inc[1]);
            face_nbrs[inc[1]].push(inc[0]);
        }
    }
    for nbrs in &mut face_nbrs {
        nbrs.sort_unstable();
        nbrs.dedup();
    }

    // Compute total 3D surface area to guide concave & elongated-strip chart refinement
    let total_mesh_area: f64 = (0..mesh.faces.len()).map(|fi| mesh.face_area(fi)).sum();

    // Pass 1: Zero-inversion repair + recursive concave/hollow chart bisection.
    let mut charts: Vec<Chart> = Vec::with_capacity(chart_face_lists.len() + 16);
    let mut pending: VecDeque<(Vec<usize>, usize)> = chart_face_lists.into_iter().map(|fl| (fl, 0)).collect();
    let split_fill_thresh: f64 = 0.8200;
    let split_min_faces: usize = 6;
    let split_gain_ratio: f64 = 0.9200;
    let split_max_depth: usize = 4;
    let inv_max_depth: usize = 10;
    while let Some((fl, depth)) = pending.pop_front() {
        let ch = solve_chart_lscm(mesh, &fl);

        // Priority 1: eliminate any inverted or collapsed UV triangles by splitting offending charts
        if ch.bad_tris > 0 && fl.len() >= 2 && depth < inv_max_depth {
            let mut bad_faces = Vec::new();
            let mut good_faces = Vec::new();
            for (lfi, &fi) in ch.faces.iter().enumerate() {
                let lv = &ch.face_local_verts[lfi];
                let fv = &mesh.faces[fi].verts;
                let mut face_bad = false;
                for [ca, cb, cc] in mesh.triangulate_face_corners(fi) {
                    let a3 = 0.5
                        * (mesh.verts[fv[cb]] - mesh.verts[fv[ca]])
                            .cross(mesh.verts[fv[cc]] - mesh.verts[fv[ca]])
                            .len();
                    let (a, b, c) = (lv[ca], lv[cb], lv[cc]);
                    let sa = 0.5
                        * ((ch.uvs[b][0] - ch.uvs[a][0]) * (ch.uvs[c][1] - ch.uvs[a][1])
                            - (ch.uvs[c][0] - ch.uvs[a][0]) * (ch.uvs[b][1] - ch.uvs[a][1]));
                    if a3 <= 1e-12 {
                        if !sa.is_finite() || sa < -1e-12 {
                            face_bad = true;
                            break;
                        }
                        continue;
                    }
                    if !sa.is_finite() || sa <= 1e-6 * a3 {
                        face_bad = true;
                        break;
                    }
                }
                if face_bad {
                    bad_faces.push(fi);
                } else {
                    good_faces.push(fi);
                }
            }
            let halves = if !bad_faces.is_empty() && !good_faces.is_empty() {
                [good_faces, bad_faces]
            } else {
                // Split along the longest 3D bounding-box axis (or mid-index fallback)
                let mut a_faces = Vec::new();
                let mut b_faces = Vec::new();
                let mut bb_min = Vec3::splat(f64::INFINITY);
                let mut bb_max = Vec3::splat(f64::NEG_INFINITY);
                for &fi in &fl {
                    let c = mesh.face_centroid(fi);
                    bb_min = bb_min.min(c);
                    bb_max = bb_max.max(c);
                }
                let ext = bb_max - bb_min;
                let axis = if ext.x >= ext.y && ext.x >= ext.z {
                    0
                } else if ext.y >= ext.z {
                    1
                } else {
                    2
                };
                let mid = 0.5 * (bb_min.to_array()[axis] + bb_max.to_array()[axis]);
                for &fi in &fl {
                    if mesh.face_centroid(fi).to_array()[axis] <= mid {
                        a_faces.push(fi);
                    } else {
                        b_faces.push(fi);
                    }
                }
                if a_faces.is_empty() || b_faces.is_empty() {
                    let half = fl.len() / 2;
                    a_faces = fl[..half].to_vec();
                    b_faces = fl[half..].to_vec();
                }
                [a_faces, b_faces]
            };
            for half in halves {
                for comp in split_connected_components(&half, &face_nbrs) {
                    pending.push_back((comp, depth + 1));
                }
            }
            continue;
        }

        // Priority 2: bisect hollow/concave charts that waste significant atlas area
        let ch_bb = (ch.w * ch.h).max(1e-9);
        let area3: f64 = ch.faces.iter().map(|&fi| mesh.face_area(fi)).sum();
        let fill = area3 / ch_bb;
        let waste_significant = (ch_bb - area3) > 0.004 * total_mesh_area.max(1e-6);
        if depth < split_max_depth && fl.len() >= split_min_faces && fill < split_fill_thresh && waste_significant {
            let mut best_children: Option<(f64, Vec<Vec<usize>>)> = None;
            let split_pad_weight: f64 = 0.0050;
            for split_u in [true, false] {
                let span = if split_u { ch.w } else { ch.h };
                for &frac in &[0.28f64, 0.40, 0.50, 0.60, 0.72] {
                    let cut = span * frac;
                    let mut a_faces = Vec::new();
                    let mut b_faces = Vec::new();
                    for (lfi, &fi) in ch.faces.iter().enumerate() {
                        let lv = &ch.face_local_verts[lfi];
                        let avg = lv.iter().map(|&v| if split_u { ch.uvs[v][0] } else { ch.uvs[v][1] }).sum::<f64>()
                            / (lv.len().max(1) as f64);
                        if avg <= cut { a_faces.push(fi); } else { b_faces.push(fi); }
                    }
                    if a_faces.len() < 2 || b_faces.len() < 2 { continue; }
                    let mut comps = Vec::new();
                    let mut sum_bb = 0.0;
                    let mut any_bad = false;
                    for half in [a_faces, b_faces] {
                        for comp in split_connected_components(&half, &face_nbrs) {
                            let sub = solve_chart_lscm(mesh, &comp);
                            if sub.bad_tris > 0 {
                                any_bad = true;
                                break;
                            }
                            let p = split_pad_weight * ch.w.max(ch.h);
                            sum_bb += (sub.w + p) * (sub.h + p);
                            comps.push(comp);
                        }
                        if any_bad { break; }
                    }
                    let better = match &best_children {
                        None => true,
                        Some((b, _)) => sum_bb < *b,
                    };
                    if !any_bad && sum_bb < ch_bb * split_gain_ratio && better {
                        best_children = Some((sum_bb, comps));
                    }
                }
            }
            if let Some((_, comps)) = best_children {
                for comp in comps {
                    pending.push_back((comp, depth + 1));
                }
                continue;
            }
        }
        charts.push(ch);
    }

    // Pass 2: Bisect ultra-elongated multi-face strips whose length forces the square UV atlas
    // to bloat far beyond `sqrt(total_mesh_area)` (e.g., long rails, beams, trim strips).
    let target_max_side = (total_mesh_area.sqrt() * 1.15).max(1e-4);
    let mut final_charts: Vec<Chart> = Vec::with_capacity(charts.len() + 16);
    let mut long_queue: VecDeque<(Chart, usize)> = charts.into_iter().map(|c| (c, 0)).collect();
    while let Some((ch, depth)) = long_queue.pop_front() {
        let max_side = ch.w.max(ch.h);
        if depth < 4 && ch.faces.len() >= 2 && max_side > target_max_side {
            let split_u = ch.w >= ch.h;
            let span = if split_u { ch.w } else { ch.h };
            let mut best_split: Option<(f64, Vec<Chart>)> = None;
            for &frac in &[0.50f64, 0.40, 0.60, 0.30, 0.70] {
                let cut = span * frac;
                let mut a_faces = Vec::new();
                let mut b_faces = Vec::new();
                for (lfi, &fi) in ch.faces.iter().enumerate() {
                    let lv = &ch.face_local_verts[lfi];
                    let avg = lv
                        .iter()
                        .map(|&v| if split_u { ch.uvs[v][0] } else { ch.uvs[v][1] })
                        .sum::<f64>()
                        / (lv.len().max(1) as f64);
                    if avg <= cut {
                        a_faces.push(fi);
                    } else {
                        b_faces.push(fi);
                    }
                }
                if a_faces.is_empty() || b_faces.is_empty() {
                    continue;
                }
                let mut subs = Vec::new();
                let mut worst_side = 0.0f64;
                let mut ok = true;
                for half in [a_faces, b_faces] {
                    for comp in split_connected_components(&half, &face_nbrs) {
                        let sub = solve_chart_lscm(mesh, &comp);
                        if sub.bad_tris > ch.bad_tris {
                            ok = false;
                            break;
                        }
                        worst_side = worst_side.max(sub.w.max(sub.h));
                        subs.push(sub);
                    }
                    if !ok {
                        break;
                    }
                }
                let better = match &best_split {
                    None => true,
                    Some((b, _)) => worst_side < *b,
                };
                if ok && worst_side < max_side * 0.90 && better {
                    best_split = Some((worst_side, subs));
                }
            }
            if let Some((_, subs)) = best_split {
                for sub in subs {
                    long_queue.push_back((sub, depth + 1));
                }
                continue;
            }
        }
        final_charts.push(ch);
    }
    let charts = final_charts;

    let sizes: Vec<(f64, f64)> = charts.iter().map(|c| (c.w, c.h)).collect();
    let total_rect_area: f64 = sizes.iter().map(|(w, h)| w * h).sum();
    let max_dim: f64 = sizes.iter().map(|(w, h)| w.max(*h)).fold(0.0, f64::max);
    // Guard NaN/non-finite margins and cap fractional margin so N * m_frac^2 <= 0.45,
    // guaranteeing finite-bin packing feasibility even for >400 charts.
    let mut m_frac = if margin.is_finite() {
        (margin as f64).clamp(0.0, 0.05)
    } else {
        0.0
    };
    if !sizes.is_empty() && m_frac > 0.0 {
        let max_feasible = (0.45 / sizes.len() as f64).sqrt();
        if m_frac > max_feasible {
            m_frac = max_feasible;
        }
    }

    // Multi-strategy MaxRects binary search
    let mut lo = total_rect_area.sqrt().max(max_dim) * 0.96;
    let mut hi = (total_rect_area.sqrt() * 2.5).max(max_dim * 2.0) + 1e-4;
    let mut grow_steps = 0usize;
    while try_pack_maxrects(&sizes, hi, hi * m_frac).is_none() {
        hi *= 1.5;
        grow_steps += 1;
        if !hi.is_finite() || grow_steps >= 64 {
            // Fall back to zero padding with a guaranteed finite shelf bound
            m_frac = 0.0;
            hi = (sizes.iter().map(|(w, h)| w.max(*h)).sum::<f64>()).max(1e-3) * 1.1;
            break;
        }
    }
    // Pack with `bin + pad` virtual space so outer edges don't waste an extra full margin,
    // while keeping strict >= margin separation between every pair of islands!
    let mut mr_pack = try_pack_maxrects(&sizes, hi + hi * m_frac, hi * m_frac)
        .or_else(|| {
            m_frac = 0.0;
            let safe_hi = (sizes.iter().map(|(w, h)| w.max(*h)).sum::<f64>()).max(1e-3) * 1.1;
            hi = safe_hi;
            try_pack_maxrects(&sizes, safe_hi, 0.0)
        })
        .unwrap_or_else(|| {
            // Ultimate non-panicking strip fallback
            let mut x = 0.0;
            let mut out = Vec::with_capacity(sizes.len());
            for &(w, _h) in &sizes {
                out.push((x, 0.0, false));
                x += w;
            }
            hi = x.max(max_dim).max(1e-4);
            out
        });
    let mut best_bin = hi;
    for _ in 0..16 {
        let mid = 0.5 * (lo + hi);
        let pad = mid * m_frac;
        if let Some(p) = try_pack_maxrects(&sizes, mid + pad, pad) {
            // Verify all placed islands fit within [0, mid] after removing outer half-pad
            let ok = p.iter().enumerate().all(|(i, &(x, y, rot))| {
                let (w, h) = if rot { (sizes[i].1, sizes[i].0) } else { sizes[i] };
                let nx = x - pad * 0.5;
                let ny = y - pad * 0.5;
                nx >= -1e-9 && ny >= -1e-9 && nx + w <= mid + 1e-6 && ny + h <= mid + 1e-6
            });
            if ok {
                mr_pack = p.into_iter().map(|(x, y, rot)| ((x - pad * 0.5).max(0.0), (y - pad * 0.5).max(0.0), rot)).collect();
                best_bin = mid;
                hi = mid;
            } else {
                lo = mid;
            }
        } else {
            lo = mid;
        }
    }
    let best_pack: Vec<(f64, f64, u8)> = mr_pack
        .into_iter()
        .map(|(x, y, rot)| (x, y, if rot { 1 } else { 0 }))
        .collect();

    let inv_bin = 1.0 / best_bin.max(1e-9);
    let mut total_uv_area = 0.0f64;
    let mut stretch_sum = 0.0f64;
    let mut max_stretch = 1.0f64;
    let mut tri_cnt = 0usize;
    let mut inverted_tris = 0usize;

    for (ci, chart) in charts.iter().enumerate() {
        let (ox, oy, rot) = best_pack[ci];
        let mut packed_uv: Vec<[f32; 2]> = Vec::with_capacity(chart.uvs.len());
        for &[u, v] in &chart.uvs {
            let (ru, rv) = match rot {
                0 => (u, v),
                1 => (v, chart.w - u),
                2 => (chart.w - u, chart.h - v),
                _ => (chart.h - v, u),
            };
            let pu = ((ox + ru) * inv_bin).clamp(0.0, 1.0) as f32;
            let pv = ((oy + rv) * inv_bin).clamp(0.0, 1.0) as f32;
            packed_uv.push([pu, pv]);
        }
        for (local_fi, &fi) in chart.faces.iter().enumerate() {
            let lv = &chart.face_local_verts[local_fi];
            let face_uvs: Vec<[f32; 2]> = lv.iter().map(|&lvi| packed_uv[lvi]).collect();
            // Compute UV area & conformal stretch metrics
            for [ca, cb, cc] in mesh.triangulate_face_corners(fi) {
                let ua = face_uvs[ca];
                let ub = face_uvs[cb];
                let uc = face_uvs[cc];
                let signed_a = 0.5 * ((ub[0] - ua[0]) as f64 * (uc[1] - ua[1]) as f64
                    - (uc[0] - ua[0]) as f64 * (ub[1] - ua[1]) as f64);
                if signed_a < -1e-10 {
                    inverted_tris += 1;
                }
                total_uv_area += signed_a.abs();
                let va = mesh.verts[mesh.faces[fi].verts[ca]];
                let vb = mesh.verts[mesh.faces[fi].verts[cb]];
                let vc = mesh.verts[mesh.faces[fi].verts[cc]];
                let a3 = 0.5 * (vb - va).cross(vc - va).len();
                if a3 > 1e-12 && signed_a.abs() > 1e-12 {
                    // Conformal stretch via ratio of singular values (L2 stretch proxy)
                    let e1_3 = (vb - va).len_sq();
                    let e2_3 = (vc - va).len_sq();
                    let e3_3 = (vc - vb).len_sq();
                    let e1_2 = ((ub[0] - ua[0]) as f64).powi(2) + ((ub[1] - ua[1]) as f64).powi(2);
                    let e2_2 = ((uc[0] - ua[0]) as f64).powi(2) + ((uc[1] - ua[1]) as f64).powi(2);
                    let e3_2 = ((uc[0] - ub[0]) as f64).powi(2) + ((uc[1] - ub[1]) as f64).powi(2);
                    let q3 = (e1_3 + e2_3 + e3_3) / (4.0 * 3.0f64.sqrt() * a3);
                    let q2 = (e1_2 + e2_2 + e3_2) / (4.0 * 3.0f64.sqrt() * signed_a.abs());
                    let ratio = (q2 / q3.max(1e-9)).max(q3 / q2.max(1e-9)).clamp(1.0, 20.0);
                    stretch_sum += ratio;
                    max_stretch = max_stretch.max(ratio);
                    tri_cnt += 1;
                }
            }
            mesh.faces[fi].uvs = face_uvs;
        }
    }

    Ok(UvStats {
        charts: charts.len(),
        utilization: total_uv_area.clamp(0.0, 1.0),
        mean_stretch: if tri_cnt > 0 { stretch_sum / (tri_cnt as f64) } else { 1.0 },
        max_stretch,
        inverted_tris,
    })
}
