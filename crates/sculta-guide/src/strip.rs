//! One strip of output rows: rasterise, draw the visible lines, shade, filter.

use crate::color::linear_to_srgb;
use crate::render::{
    Seg, Shade, Tri, View, BORDER, MARGIN, NONE, SHARP_SILHOUETTE, SMOOTH_SILHOUETTE,
};
use sculta_core::math::Vec3;

/// Everything a strip reads, shared by all strips of a picture.
pub(crate) struct StripCtx<'a> {
    pub view: &'a View,
    /// Projected vertices: sample-space x, y and view distance.
    pub proj: &'a [[f64; 3]],
    pub tris: &'a [Tri],
    /// Triangles' vertices after merging vertices at the same place.
    pub ctri: &'a [[u32; 3]],
    /// Merged vertices on a border or non-manifold edge.
    pub vbound: &'a [bool],
    pub can_occlude: &'a [bool],
    pub face_n: &'a [Vec3],
    pub verts: &'a [Vec3],
    pub shades: &'a [Shade<'a>],
    /// Per object: drawn as a hole.
    pub holdout: &'a [bool],
    pub segs: &'a [Seg],
    /// Samples per pixel along each axis.
    pub ss: usize,
    /// Picture width in samples.
    pub ws: usize,
    pub w: usize,
    pub h: usize,
    pub eps: f64,
    /// Background, premultiplied linear RGBA.
    pub bg: [f32; 4],
    pub line_col: [f32; 3],
    pub ramp_table: usize,
    /// Film filter taps (sample offset, weight), separable.
    pub kernel: &'a [(i64, f32)],
    pub ksum: f32,
    pub debug_lines: bool,
    pub mitre_joins: bool,
    pub tapered: bool,
}

/// How a run of a line ends.
const END_ROUND: u8 = 0;
const END_TAPER: u8 = 1;
const END_JOIN: u8 = 2;

/// Occluder grid cell size, in samples.
const CELL: i64 = 8;

/// Barycentric weights of sample-space point (x, y) in a projected triangle, or `None` if it is degenerate.
fn bary(p: &[[f64; 3]; 3], x: f64, y: f64) -> Option<[f64; 3]> {
    let area =
        (p[1][0] - p[0][0]) * (p[2][1] - p[0][1]) - (p[2][0] - p[0][0]) * (p[1][1] - p[0][1]);
    if area.abs() < 1e-300 {
        return None;
    }
    let w0 = ((p[1][0] - x) * (p[2][1] - y) - (p[2][0] - x) * (p[1][1] - y)) / area;
    let w1 = ((p[2][0] - x) * (p[0][1] - y) - (p[0][0] - x) * (p[2][1] - y)) / area;
    Some([w0, w1, 1.0 - w0 - w1])
}

/// Render output rows `y0..y1` into `dst` (RGBA8, `(y1 - y0) * w * 4` bytes).
pub(crate) fn render_strip(
    c: &StripCtx<'_>,
    y0: usize,
    y1: usize,
    tri_ids: &[u32],
    seg_ids: &[u32],
    dst: &mut [u8],
) -> Result<(), ()> {
    let ss = c.ss;
    let ssf = ss as f64;
    // the region in sample rows, margins included: [ry0, ry1)
    let ry0 = (y0 as i64 - MARGIN as i64) * ss as i64;
    let ry1 = (y1 as i64 + MARGIN as i64) * ss as i64;
    let rows = (ry1 - ry0) as usize;
    let ws = c.ws;
    let n = rows * ws;
    let view = c.view;
    let tri_proj = |ti: u32| -> [[f64; 3]; 3] { c.tris[ti as usize].v.map(|v| c.proj[v as usize]) };

    // ---- rasterise: nearest view distance and its triangle per sample
    let mut zbuf = vec![f32::INFINITY; n];
    let mut tbuf = vec![NONE; n];
    for &ti in tri_ids {
        let p = tri_proj(ti);
        if view.persp && (p[0][2] <= 0.0 || p[1][2] <= 0.0 || p[2][2] <= 0.0) {
            continue;
        }
        let z = [view.zlin(p[0][2]), view.zlin(p[1][2]), view.zlin(p[2][2])];
        let area =
            (p[1][0] - p[0][0]) * (p[2][1] - p[0][1]) - (p[2][0] - p[0][0]) * (p[1][1] - p[0][1]);
        if area.abs() < 1e-12 {
            continue;
        }
        let inv = 1.0 / area;
        let xmin = p.iter().map(|q| q[0]).fold(f64::MAX, f64::min);
        let xmax = p.iter().map(|q| q[0]).fold(f64::MIN, f64::max);
        let ymin = p.iter().map(|q| q[1]).fold(f64::MAX, f64::min);
        let ymax = p.iter().map(|q| q[1]).fold(f64::MIN, f64::max);
        let sx0 = ((xmin - 0.5).ceil().max(0.0)) as i64;
        let sx1 = ((xmax - 0.5).floor()).min(ws as f64 - 1.0) as i64;
        let sy0 = ((ymin - 0.5).ceil() as i64).max(ry0);
        let sy1 = ((ymax - 0.5).floor() as i64).min(ry1 - 1);
        if sx0 > sx1 || sy0 > sy1 {
            continue;
        }
        // barycentric weights are linear in x along a row: w_k = a_k * px + b_k(py)
        let ax = [(p[1][1] - p[2][1]) * inv, (p[2][1] - p[0][1]) * inv];
        for sy in sy0..=sy1 {
            let py = sy as f64 + 0.5;
            let row = ((sy - ry0) as usize) * ws;
            let b0 = (p[1][0] * (p[2][1] - py) - p[2][0] * (p[1][1] - py)) * inv;
            let b1 = (p[2][0] * (p[0][1] - py) - p[0][0] * (p[2][1] - py)) * inv;
            let coef = [(ax[0], b0), (ax[1], b1), (-ax[0] - ax[1], 1.0 - b0 - b1)];
            let (mut lo, mut hi) = (sx0 as f64 + 0.5, sx1 as f64 + 0.5);
            for &(a, b) in &coef {
                if a.abs() < 1e-300 {
                    if b < 0.0 {
                        hi = lo - 1.0;
                    }
                } else if a > 0.0 {
                    lo = lo.max(-b / a);
                } else {
                    hi = hi.min(-b / a);
                }
            }
            if hi < lo {
                continue;
            }
            // the exact test below decides the samples at the span's ends
            let rx0 = ((lo - 0.5).floor() as i64 - 1).max(sx0);
            let rx1 = ((hi - 0.5).ceil() as i64 + 1).min(sx1);
            for sx in rx0..=rx1 {
                let px = sx as f64 + 0.5;
                let w0 = ((p[1][0] - px) * (p[2][1] - py) - (p[2][0] - px) * (p[1][1] - py)) * inv;
                let w1 = ((p[2][0] - px) * (p[0][1] - py) - (p[0][0] - px) * (p[2][1] - py)) * inv;
                let w2 = 1.0 - w0 - w1;
                if w0 < 0.0 || w1 < 0.0 || w2 < 0.0 {
                    continue;
                }
                let d = view.dist(w0 * z[0] + w1 * z[1] + w2 * z[2]) as f32;
                let idx = row + sx as usize;
                if d < zbuf[idx] {
                    zbuf[idx] = d;
                    tbuf[idx] = ti;
                }
            }
        }
    }

    // ---- occluder grid: each triangle listed in every CELL x CELL cell it may cover; the grid reaches
    // MARGIN pixels past the frame's sides, where lines can still be hidden
    let gm = (MARGIN * ss) as i64;
    let gw = (ws as i64 + 2 * gm + CELL - 1) / CELL;
    let gh = (ry1 - ry0 + CELL - 1) / CELL;
    let mut grid: Vec<Vec<u32>> = vec![Vec::new(); (gw * gh) as usize];
    for &ti in tri_ids {
        if !c.can_occlude[ti as usize] {
            continue;
        }
        let p = tri_proj(ti);
        let ymin = p.iter().map(|q| q[1]).fold(f64::MAX, f64::min);
        let ymax = p.iter().map(|q| q[1]).fold(f64::MIN, f64::max);
        if ymax < ry0 as f64 || ymin >= ry1 as f64 {
            continue;
        }
        let cy0 = ((ymin.floor() as i64) - ry0).max(0) / CELL;
        let cy1 = ((ymax.floor() as i64) - ry0).min(ry1 - ry0 - 1) / CELL;
        // the triangle's x range inside a horizontal band [ya, yb]
        let xr = |ya: f64, yb: f64| -> Option<(f64, f64)> {
            let (mut lo, mut hi) = (f64::MAX, f64::MIN);
            for q in &p {
                if q[1] >= ya && q[1] <= yb {
                    lo = lo.min(q[0]);
                    hi = hi.max(q[0]);
                }
            }
            for e in 0..3 {
                let (a, b) = (p[e], p[(e + 1) % 3]);
                for yy in [ya, yb] {
                    if (a[1] - yy) * (b[1] - yy) <= 0.0 && (a[1] - b[1]).abs() > 1e-300 {
                        let x = a[0] + (b[0] - a[0]) * (yy - a[1]) / (b[1] - a[1]);
                        lo = lo.min(x);
                        hi = hi.max(x);
                    }
                }
            }
            (lo <= hi).then_some((lo, hi))
        };
        for cy in cy0..=cy1 {
            let ya = (ry0 + cy * CELL) as f64;
            let Some((lo, hi)) = xr(ya, ya + CELL as f64) else {
                continue;
            };
            let cx0 = ((lo.floor() as i64).max(-gm) + gm) / CELL;
            let cx1 = ((hi.floor() as i64).min(ws as i64 + gm - 1) + gm) / CELL;
            for cx in cx0..=cx1.max(cx0) {
                if cx < gw {
                    grid[(cy * gw + cx) as usize].push(ti);
                }
            }
        }
    }

    // ---- visibility, Freestyle's way
    // Triangles that never hide a line: its own; for a smooth silhouette, those sharing a non-boundary
    // vertex with its triangle; for any other line, those holding it in their plane.
    let skip = |ti: u32, s: &Seg| -> bool {
        if ti == s.own[0] || ti == s.own[1] {
            return true;
        }
        if s.kind == SMOOTH_SILHOUETTE {
            let tv = &c.ctri[ti as usize];
            return c.ctri[s.own[0] as usize]
                .iter()
                .any(|v| !c.vbound[*v as usize] && tv.contains(v));
        }
        let n = c.face_n[ti as usize];
        let p0 = c.verts[c.tris[ti as usize].v[0] as usize];
        let (wa, wb) = (Vec3::from_array(s.wa), Vec3::from_array(s.wb));
        let dir = (wb - wa).normalized();
        n.dot(dir).abs() <= 1e-6 && n.dot(wa - p0).abs() <= 1e-6
    };
    // whether triangle `ti` lies in front of the point (x, y) at view distance d
    let occludes = |ti: u32, x: f64, y: f64, d: f64| -> bool {
        let p = tri_proj(ti);
        let Some([w0, w1, w2]) = bary(&p, x, y) else {
            return false;
        };
        if w0 < -1e-12 || w1 < -1e-12 || w2 < -1e-12 {
            return false;
        }
        let dt =
            view.dist(w0 * view.zlin(p[0][2]) + w1 * view.zlin(p[1][2]) + w2 * view.zlin(p[2][2]));
        dt < d - c.eps
    };
    let vis = |x: f64, y: f64, d: f64, s: &Seg| -> bool {
        let cx = ((x.floor() as i64) + gm).div_euclid(CELL);
        let cy = ((y.floor() as i64) - ry0).div_euclid(CELL);
        if cx < 0 || cx >= gw || cy < 0 || cy >= gh {
            return true;
        }
        let dz = view.zlin(d);
        !grid[(cy * gw + cx) as usize].iter().any(|&ti| {
            // cheap reject: the triangle lies wholly behind the point
            let t = &c.tris[ti as usize];
            let zs = t.v.map(|v| view.zlin(c.proj[v as usize][2]));
            let behind = if view.persp {
                zs.iter().copied().fold(f64::MIN, f64::max) < dz
            } else {
                zs.iter().copied().fold(f64::MAX, f64::min) > dz
            };
            !behind && !skip(ti, s) && occludes(ti, x, y, d)
        })
    };

    // ---- line shapes, stamped into a mask of line kinds
    let mut mask = vec![0u8; n];
    // Blender's RoundCapShader: the stroke runs on one line width past its end, narrowing in
    // n = max(5, width) steps to a point; the half width at step t is sqrt(1 - ((t + 1) / n)^2).
    let n_cap = |r: f64| -> f64 { (2.0 * r / ssf).floor().max(5.0) };
    let cap_w = |d: f64, n: f64| -> f64 {
        let x = d * n;
        if x >= n {
            return -1.0;
        }
        let t = x.floor();
        let w = |t: f64| {
            if t <= 0.0 {
                1.0
            } else {
                (1.0 - ((t + 1.0) / n) * ((t + 1.0) / n)).max(0.0).sqrt()
            }
        };
        let (w0, w1) = (w(t), w(t + 1.0));
        w0 + (w1 - w0) * (x - t)
    };
    // a run of a line from a to b along `dir`, half width r; each end a half disc or tapered
    let stamp = |mask: &mut [u8],
                 a: [f64; 2],
                 b: [f64; 2],
                 dir: [f64; 2],
                 r: f64,
                 kind: u8,
                 taper: [bool; 2]| {
        let ext = 2.0 * r;
        let x0 = ((a[0].min(b[0]) - ext - 0.5).floor().max(0.0)) as i64;
        let x1 = ((a[0].max(b[0]) + ext - 0.5).ceil()).min(ws as f64 - 1.0) as i64;
        let ys0 = ((a[1].min(b[1]) - ext - 0.5).floor() as i64).max(ry0);
        let ys1 = ((a[1].max(b[1]) + ext - 0.5).ceil() as i64).min(ry1 - 1);
        let len = (b[0] - a[0]) * dir[0] + (b[1] - a[1]) * dir[1];
        let r2 = r * r;
        let nc = n_cap(r);
        for sy in ys0..=ys1 {
            let py = sy as f64 + 0.5;
            let row = ((sy - ry0) as usize) * ws;
            for sx in x0..=x1 {
                let px = sx as f64 + 0.5;
                let (qx, qy) = (px - a[0], py - a[1]);
                let u = qx * dir[0] + qy * dir[1];
                let e = (qx * dir[1] - qy * dir[0]).abs();
                let inside = if u < 0.0 {
                    if taper[0] {
                        e <= r * cap_w(-u / (2.0 * r), nc)
                    } else {
                        qx * qx + qy * qy <= r2
                    }
                } else if u > len {
                    if taper[1] {
                        e <= r * cap_w((u - len) / (2.0 * r), nc)
                    } else {
                        let (bx, by) = (px - b[0], py - b[1]);
                        bx * bx + by * by <= r2
                    }
                } else {
                    e <= r
                };
                if inside {
                    mask[row + sx as usize] = kind;
                }
            }
        }
    };
    // Freestyle's strip at a join of directions d1 (in) and d2 (out) at p: the outer offset lines meet at
    // the mitre point, unless it lies more than twice the half width out (turns sharper than 120 degrees,
    // left round)
    let mitre = |mask: &mut [u8], p: [f64; 2], d1: [f64; 2], d2: [f64; 2], r: f64, kind: u8| {
        let mut n1 = [d1[1], -d1[0]];
        if n1[0] * d2[0] + n1[1] * d2[1] > 0.0 {
            n1 = [-n1[0], -n1[1]];
        }
        let mut n2 = [d2[1], -d2[0]];
        if n2[0] * d1[0] + n2[1] * d1[1] < 0.0 {
            n2 = [-n2[0], -n2[1]];
        }
        let (ux, uy) = (n1[0] + n2[0], n1[1] + n2[1]);
        let ul = (ux * ux + uy * uy).sqrt();
        if ul < 1e-9 {
            return;
        }
        let u = [ux / ul, uy / ul];
        let cosp = u[0] * n1[0] + u[1] * n1[1];
        if cosp < 0.5 || (u[0] * d2[0] + u[1] * d2[1]).abs() < 0.05 {
            return;
        }
        let m = r / cosp;
        let q = [
            p,
            [p[0] + r * n1[0], p[1] + r * n1[1]],
            [p[0] + m * u[0], p[1] + m * u[1]],
            [p[0] + r * n2[0], p[1] + r * n2[1]],
        ];
        let x0 = (q.iter().map(|v| v[0]).fold(f64::MAX, f64::min) - 0.5)
            .floor()
            .max(0.0) as i64;
        let x1 = (q.iter().map(|v| v[0]).fold(f64::MIN, f64::max) - 0.5)
            .ceil()
            .min(ws as f64 - 1.0) as i64;
        let ys0 = ((q.iter().map(|v| v[1]).fold(f64::MAX, f64::min) - 0.5).floor() as i64).max(ry0);
        let ys1 =
            ((q.iter().map(|v| v[1]).fold(f64::MIN, f64::max) - 0.5).ceil() as i64).min(ry1 - 1);
        let side = |a: [f64; 2], b: [f64; 2], x: f64, y: f64| {
            (b[0] - a[0]) * (y - a[1]) - (b[1] - a[1]) * (x - a[0])
        };
        let sgn = side(q[0], q[1], q[2][0], q[2][1]).signum();
        for sy in ys0..=ys1 {
            let py = sy as f64 + 0.5;
            let row = ((sy - ry0) as usize) * ws;
            for sx in x0..=x1 {
                let px = sx as f64 + 0.5;
                if (0..4).all(|k| side(q[k], q[(k + 1) % 4], px, py) * sgn >= 0.0) {
                    mask[row + sx as usize] = kind;
                }
            }
        }
    };
    let cap = if c.tapered { END_TAPER } else { END_ROUND };

    // ---- walk each line in half-sample steps, drawing its visible runs; only where the depth buffer
    // can answer (one sample row inside the strip's margins)
    let (wy0, wy1) = ((ry0 + 1) as f64, (ry1 - 1) as f64);
    for &si in seg_ids {
        let s = c.segs[si as usize];
        let (a, b) = (s.a, s.b);
        let (mut t0, mut t1) = (0.0f64, 1.0f64);
        let dyv = b[1] - a[1];
        if dyv.abs() < 1e-12 {
            if a[1] < wy0 || a[1] >= wy1 {
                continue;
            }
        } else {
            let ta = (wy0 - a[1]) / dyv;
            let tb = (wy1 - a[1]) / dyv;
            t0 = t0.max(ta.min(tb));
            t1 = t1.min(ta.max(tb));
            if t0 > t1 {
                continue;
            }
        }
        let dl = ((b[0] - a[0]) * (b[0] - a[0]) + (b[1] - a[1]) * (b[1] - a[1])).sqrt();
        let steps = ((dl * (t1 - t0) / 0.5).ceil() as usize).max(1);
        let (za, zb) = (view.zlin(a[2]), view.zlin(b[2]));
        let at = |t: f64| -> [f64; 3] {
            [
                a[0] + (b[0] - a[0]) * t,
                a[1] + (b[1] - a[1]) * t,
                view.dist(za + (zb - za) * t),
            ]
        };
        let dir = if dl > 0.0 {
            [(b[0] - a[0]) / dl, (b[1] - a[1]) / dl]
        } else {
            [1.0, 0.0]
        };
        // where visibility changes between a visible and a hidden sample, find the change
        let edge_t = |tv: f64, th: f64| -> f64 {
            let (mut lo, mut hi) = (tv, th);
            for _ in 0..10 {
                let m = 0.5 * (lo + hi);
                let q = at(m);
                if vis(q[0], q[1], q[2], &s) {
                    lo = m;
                } else {
                    hi = m;
                }
            }
            lo
        };
        // an end at the line's own vertex: joined if the chain runs on through a visible neighbour
        let end_style = |e: usize| -> u8 {
            let nb = s.jn[e];
            let q = at(e as f64);
            if nb == NONE || !vis(q[0], q[1], q[2], &c.segs[nb as usize]) {
                cap
            } else if c.mitre_joins {
                END_JOIN
            } else {
                END_ROUND
            }
        };
        let draw = |mask: &mut [u8], ts: f64, s0: u8, te: f64, s1: u8| {
            let (pa, pb) = (at(ts), at(te));
            let (pa, pb) = ([pa[0], pa[1]], [pb[0], pb[1]]);
            stamp(
                mask,
                pa,
                pb,
                dir,
                s.r,
                s.kind,
                [s0 == END_TAPER, s1 == END_TAPER],
            );
            for (style, p, d, f) in [
                (s0, pa, [-dir[0], -dir[1]], s.jf[0]),
                (s1, pb, dir, s.jf[1]),
            ] {
                let fl = ((f[0] - p[0]) * (f[0] - p[0]) + (f[1] - p[1]) * (f[1] - p[1])).sqrt();
                if style == END_JOIN && fl > 0.0 {
                    mitre(
                        mask,
                        p,
                        d,
                        [(f[0] - p[0]) / fl, (f[1] - p[1]) / fl],
                        s.r,
                        s.kind,
                    );
                }
            }
        };
        // a run cut by the strip's edge ends round (the next strip draws on from there)
        let mut run: Option<(f64, u8)> = None;
        let (mut last_t, mut prev_t) = (t0, t0);
        for k in 0..=steps {
            let t = t0 + (t1 - t0) * (k as f64 / steps as f64);
            let q = at(t);
            if vis(q[0], q[1], q[2], &s) {
                if run.is_none() {
                    run = Some(if k > 0 {
                        (edge_t(t, prev_t), cap)
                    } else if t0 > 0.0 {
                        (t, END_ROUND)
                    } else {
                        (t, end_style(0))
                    });
                }
                last_t = t;
            } else if let Some((ts, st)) = run.take() {
                draw(&mut mask, ts, st, edge_t(last_t, t), cap);
            }
            prev_t = t;
        }
        if let Some((ts, st)) = run {
            draw(
                &mut mask,
                ts,
                st,
                last_t,
                if t1 < 1.0 { END_ROUND } else { end_style(1) },
            );
        }
    }

    // ---- shade every sample (premultiplied linear RGBA), lines over surfaces
    let mut col = vec![[0f32; 4]; n];
    for (idx, out) in col.iter_mut().enumerate() {
        if mask[idx] != 0 {
            *out = if c.debug_lines {
                match mask[idx] {
                    BORDER => [0.8, 0.0, 0.0, 1.0],
                    SHARP_SILHOUETTE => [0.0, 0.6, 0.0, 1.0],
                    SMOOTH_SILHOUETTE => [0.0, 0.1, 0.9, 1.0],
                    _ => [0.8, 0.0, 0.8, 1.0],
                }
            } else {
                [c.line_col[0], c.line_col[1], c.line_col[2], 1.0]
            };
            continue;
        }
        let ti = tbuf[idx];
        if ti == NONE {
            *out = c.bg;
            continue;
        }
        let t = &c.tris[ti as usize];
        if c.holdout[t.obj as usize] {
            *out = [0.0; 4];
            continue;
        }
        let sh = &c.shades[t.look as usize];
        let px = (idx % ws) as f64 + 0.5;
        let py = ((idx / ws) as i64 + ry0) as f64 + 0.5;
        // the sample's place on the triangle, for the normal and the image
        let at = || {
            let p = tri_proj(ti);
            let [w0, w1, w2] = bary(&p, px, py)?;
            Some(if view.persp {
                let (a, b, cc) = (w0 / p[0][2], w1 / p[1][2], w2 / p[2][2]);
                let s = a + b + cc;
                [a / s, b / s, cc / s]
            } else {
                [w0, w1, w2]
            })
        };
        let tint = |b: [f32; 3], w: Option<[f64; 3]>| -> [f32; 4] {
            let Some((tex, scale, offset)) = sh.tex else {
                return [b[0], b[1], b[2], 1.0];
            };
            let [w0, w1, w2] = w.unwrap_or([1.0, 0.0, 0.0]);
            let uv =
                |k: usize| w0 * t.uv[0][k] as f64 + w1 * t.uv[1][k] as f64 + w2 * t.uv[2][k] as f64;
            let texel = tex.sample(uv(0), uv(1));
            let m = |k: usize| b[k] * (texel[k] * scale[k] + offset[k]);
            [m(0), m(1), m(2), 1.0]
        };
        if sh.flat {
            *out = tint(sh.bands[0], if sh.tex.is_some() { at() } else { None });
            continue;
        }
        let Some([w0, w1, w2]) = at() else {
            continue;
        };
        let mut nrm = [0f64; 3];
        for (k, x) in nrm.iter_mut().enumerate() {
            *x = w0 * t.ns[0][k] as f64 + w1 * t.ns[1][k] as f64 + w2 * t.ns[2][k] as f64;
        }
        let nv = Vec3::new(nrm[0], nrm[1], nrm[2]);
        let nv = if t.front { nv } else { -nv };
        let ln = nv.len();
        let fac = if ln > 1e-20 {
            let nv = nv / ln;
            let dotl = nv.dot(view.right) * sh.light[0]
                + nv.dot(view.up) * sh.light[1]
                + nv.dot(view.fwd) * sh.light[2];
            ((dotl + 1.0) * 0.5).clamp(0.0, 1.0)
        } else {
            0.5
        };
        // read through Blender's baked ramp table
        let fac = if c.ramp_table > 1 {
            let m = (c.ramp_table - 1) as f32;
            ((fac as f32).clamp(0.0, 1.0) * m).floor() as f64 / m as f64
        } else {
            fac
        };
        let bi = if fac < sh.band_edges[0] {
            0
        } else if fac < sh.band_edges[1] {
            1
        } else {
            2
        };
        *out = tint(sh.bands[bi], Some([w0, w1, w2]));
    }

    // ---- film filter: horizontal into per-pixel columns, then vertical
    let w = c.w;
    let kr_lo = c.kernel.first().map(|k| k.0).unwrap_or(0);
    let kr_hi = c.kernel.last().map(|k| k.0).unwrap_or(0);
    let need_r0 = (y0 * ss) as i64 + kr_lo;
    let need_r1 = ((y1 - 1) * ss) as i64 + kr_hi + 1;
    let hrows = (need_r1 - need_r0) as usize;
    let mut hbuf = vec![[0f32; 4]; hrows * w];
    for hr in 0..hrows {
        let sy = need_r0 + hr as i64;
        if sy < ry0 || sy >= ry1 || sy < 0 || sy >= (c.h * ss) as i64 {
            continue;
        }
        let srow = &col[((sy - ry0) as usize) * ws..((sy - ry0) as usize + 1) * ws];
        for (x, d) in hbuf[hr * w..(hr + 1) * w].iter_mut().enumerate() {
            let base = (x * ss) as i64;
            let mut acc = [0f32; 4];
            for &(m, k) in c.kernel {
                let sx = base + m;
                if sx < 0 || sx >= ws as i64 {
                    continue;
                }
                let v = srow[sx as usize];
                for (a, v) in acc.iter_mut().zip(v) {
                    *a += v * k;
                }
            }
            *d = acc;
        }
    }
    let norm = 1.0 / (c.ksum * c.ksum);
    let expected = (y1 - y0) * w * 4;
    if dst.len() != expected {
        return Err(());
    }
    for y in y0..y1 {
        let base = (y * ss) as i64;
        let orow = &mut dst[(y - y0) * w * 4..(y - y0 + 1) * w * 4];
        for x in 0..w {
            let mut acc = [0f32; 4];
            for &(m, k) in c.kernel {
                let hr = base + m - need_r0;
                if hr < 0 || hr as usize >= hrows {
                    continue;
                }
                let v = hbuf[hr as usize * w + x];
                for (a, v) in acc.iter_mut().zip(v) {
                    *a += v * k;
                }
            }
            let a = (acc[3] * norm).clamp(0.0, 1.0);
            let o = &mut orow[x * 4..x * 4 + 4];
            if a <= 0.0 {
                o.copy_from_slice(&[0, 0, 0, 0]);
                continue;
            }
            // straight alpha, display sRGB
            let inv_a = norm / a;
            for k in 0..3 {
                o[k] = (linear_to_srgb((acc[k] * inv_a) as f64) * 255.0 + 0.5) as u8;
            }
            o[3] = (a * 255.0 + 0.5) as u8;
        }
    }
    Ok(())
}
