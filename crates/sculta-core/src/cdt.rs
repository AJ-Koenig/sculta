//! Small constrained Delaunay triangulation of one triangle with interior points and segments,
//! used by the boolean split step to cut a triangle exactly along its intersection segments.
//!
//! Every routine reports failure instead of guessing: the caller then falls back to the plane
//! splitter. Sizes are tiny (tens of points), so lookups are linear scans.

const NONE: u32 = u32::MAX;

#[inline]
fn orient(a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> f64 {
    (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
}

#[inline]
fn incircle(a: [f64; 2], b: [f64; 2], c: [f64; 2], d: [f64; 2]) -> f64 {
    let (adx, ady) = (a[0] - d[0], a[1] - d[1]);
    let (bdx, bdy) = (b[0] - d[0], b[1] - d[1]);
    let (cdx, cdy) = (c[0] - d[0], c[1] - d[1]);
    let ad = adx * adx + ady * ady;
    let bd = bdx * bdx + bdy * bdy;
    let cd = cdx * cdx + cdy * cdy;
    adx * (bdy * cd - bd * cdy) - ady * (bdx * cd - bd * cdx) + ad * (bdx * cdy - bdy * cdx)
}

/// Counter-clockwise triangles over `p`; `nb[t][i]` is the triangle across the edge opposite
/// vertex `i` of `t`, `fixed[t][i]` marks that edge as a constraint (or the outer boundary).
pub(crate) struct Cdt {
    pub p: Vec<[f64; 2]>,
    pub t: Vec<[u32; 3]>,
    nb: Vec<[u32; 3]>,
    pub fixed: Vec<[bool; 3]>,
    /// Distance below which a point counts as on a line.
    tol: f64,
    last: usize,
}

impl Cdt {
    /// Start from one counter-clockwise triangle; its edges are the fixed outer boundary.
    pub fn new(c: [[f64; 2]; 3], tol: f64) -> Option<Self> {
        let o = orient(c[0], c[1], c[2]);
        if o <= 0.0 || o.is_nan() {
            return None;
        }
        Some(Self { p: c.to_vec(), t: vec![[0, 1, 2]], nb: vec![[NONE; 3]], fixed: vec![[true; 3]], tol, last: 0 })
    }

    #[inline]
    fn pt(&self, v: u32) -> [f64; 2] {
        self.p[v as usize]
    }

    /// Signed distance of `q` from the edge opposite vertex `i` of `t` (positive inside).
    #[inline]
    fn edge_dist(&self, t: usize, i: usize, q: [f64; 2]) -> f64 {
        let tri = self.t[t];
        let a = self.pt(tri[(i + 1) % 3]);
        let b = self.pt(tri[(i + 2) % 3]);
        let len = ((b[0] - a[0]).powi(2) + (b[1] - a[1]).powi(2)).sqrt();
        if len <= 0.0 {
            return f64::NAN;
        }
        orient(a, b, q) / len
    }

    fn locate(&mut self, q: [f64; 2]) -> Option<usize> {
        let mut t = self.last.min(self.t.len() - 1);
        'walk: for _ in 0..(4 * self.t.len() + 8) {
            for i in 0..3 {
                let d = self.edge_dist(t, i, q);
                if d.is_nan() {
                    return None;
                }
                if d < -self.tol {
                    let n = self.nb[t][i];
                    if n == NONE {
                        return None;
                    }
                    t = n as usize;
                    continue 'walk;
                }
            }
            self.last = t;
            return Some(t);
        }
        // A walk can cycle on near-degenerate input: scan instead.
        let found = (0..self.t.len()).find(|&t| (0..3).all(|i| self.edge_dist(t, i, q) >= -self.tol))?;
        self.last = found;
        Some(found)
    }

    #[inline]
    fn replace_nb(&mut self, t: u32, old: u32, new: u32) {
        if t == NONE {
            return;
        }
        let n = &mut self.nb[t as usize];
        for k in n.iter_mut() {
            if *k == old {
                *k = new;
                return;
            }
        }
    }

    /// Insert `q`; returns its vertex index (an existing one if `q` coincides with a vertex).
    pub fn insert(&mut self, q: [f64; 2]) -> Option<u32> {
        let t = self.locate(q)?;
        let d = [self.edge_dist(t, 0, q), self.edge_dist(t, 1, q), self.edge_dist(t, 2, q)];
        let on: Vec<usize> = (0..3).filter(|&i| d[i] <= self.tol).collect();
        let v = self.p.len() as u32;
        match on.len() {
            0 => {
                self.p.push(q);
                self.split_tri(t, v);
            }
            1 => {
                self.p.push(q);
                self.split_edge(t, on[0], v)?;
            }
            _ => {
                // On two edges: the shared corner.
                let k = (0..3).find(|k| !on.contains(k))?;
                return Some(self.t[t][k]);
            }
        }
        Some(v)
    }

    fn split_tri(&mut self, t: usize, v: u32) {
        let [a, b, c] = self.t[t];
        let [na, nbb, nc] = self.nb[t];
        let [fa, fb, fc] = self.fixed[t];
        let t0 = t as u32;
        let t1 = self.t.len() as u32;
        let t2 = t1 + 1;
        self.t[t] = [a, b, v];
        self.nb[t] = [t1, t2, nc];
        self.fixed[t] = [false, false, fc];
        self.t.push([b, c, v]);
        self.nb.push([t2, t0, na]);
        self.fixed.push([false, false, fa]);
        self.t.push([c, a, v]);
        self.nb.push([t0, t1, nbb]);
        self.fixed.push([false, false, fb]);
        self.replace_nb(na, t0, t1);
        self.replace_nb(nbb, t0, t2);
        self.legalize(&mut vec![(t0, 2), (t1, 2), (t2, 2)]);
    }

    fn split_edge(&mut self, t: usize, i: usize, v: u32) -> Option<()> {
        let tri = self.t[t];
        let (a, b, c) = (tri[i], tri[(i + 1) % 3], tri[(i + 2) % 3]);
        let u = self.nb[t][i];
        let f = self.fixed[t][i];
        let n_ab = self.nb[t][(i + 2) % 3];
        let f_ab = self.fixed[t][(i + 2) % 3];
        let n_ca = self.nb[t][(i + 1) % 3];
        let f_ca = self.fixed[t][(i + 1) % 3];
        let t0 = t as u32;
        let t1 = self.t.len() as u32;
        let (u0, u1) = if u == NONE { (NONE, NONE) } else { (u, t1 + 1) };
        // T0 = [a, b, v], T1 = [a, v, c]
        self.t[t] = [a, b, v];
        self.nb[t] = [u1, t1, n_ab];
        self.fixed[t] = [f, false, f_ab];
        self.t.push([a, v, c]);
        self.nb.push([u0, n_ca, t0]);
        self.fixed.push([f, f_ca, false]);
        self.replace_nb(n_ca, t0, t1);
        let mut stack = vec![(t0, 2), (t1, 1)];
        if u != NONE {
            let ut = self.t[u as usize];
            let j = (0..3).find(|&j| ut[j] != b && ut[j] != c)?;
            let d = ut[j];
            if ut[(j + 1) % 3] != c || ut[(j + 2) % 3] != b {
                return None;
            }
            let n_dc = self.nb[u as usize][(j + 2) % 3];
            let f_dc = self.fixed[u as usize][(j + 2) % 3];
            let n_bd = self.nb[u as usize][(j + 1) % 3];
            let f_bd = self.fixed[u as usize][(j + 1) % 3];
            // U0 = [d, c, v], U1 = [d, v, b]
            self.t[u as usize] = [d, c, v];
            self.nb[u as usize] = [t1, u1, n_dc];
            self.fixed[u as usize] = [f, false, f_dc];
            self.t.push([d, v, b]);
            self.nb.push([t0, n_bd, u0]);
            self.fixed.push([f, f_bd, false]);
            self.replace_nb(n_bd, u0, u1);
            stack.push((u0, 2));
            stack.push((u1, 1));
        }
        self.legalize(&mut stack);
        Some(())
    }

    /// Flip the edge opposite vertex `k` of `t`: `t = [w, b, c]`, neighbour `[d, c, b]` become
    /// `t = [w, b, d]` and `u = [w, d, c]`. Returns `u`.
    fn flip(&mut self, t: usize, k: usize) -> Option<usize> {
        let tri = self.t[t];
        let (w, b, c) = (tri[k], tri[(k + 1) % 3], tri[(k + 2) % 3]);
        let u = self.nb[t][k];
        if u == NONE {
            return None;
        }
        let ui = u as usize;
        let ut = self.t[ui];
        let j = (0..3).find(|&j| ut[j] != b && ut[j] != c)?;
        let d = ut[j];
        let (x1, fx1) = (self.nb[t][(k + 1) % 3], self.fixed[t][(k + 1) % 3]);
        let (x2, fx2) = (self.nb[t][(k + 2) % 3], self.fixed[t][(k + 2) % 3]);
        let (y1, fy1) = (self.nb[ui][(j + 1) % 3], self.fixed[ui][(j + 1) % 3]);
        let (y2, fy2) = (self.nb[ui][(j + 2) % 3], self.fixed[ui][(j + 2) % 3]);
        self.t[t] = [w, b, d];
        self.nb[t] = [y1, u, x2];
        self.fixed[t] = [fy1, false, fx2];
        self.t[ui] = [w, d, c];
        self.nb[ui] = [y2, x1, t as u32];
        self.fixed[ui] = [fy2, fx1, false];
        self.replace_nb(x1, t as u32, u);
        self.replace_nb(y1, u, t as u32);
        Some(ui)
    }

    fn legalize(&mut self, stack: &mut Vec<(u32, usize)>) {
        let mut guard = 0usize;
        while let Some((t, k)) = stack.pop() {
            guard += 1;
            if guard > 64 * self.t.len() + 64 {
                return;
            }
            let t = t as usize;
            if self.fixed[t][k] {
                continue;
            }
            let u = self.nb[t][k];
            if u == NONE {
                continue;
            }
            let tri = self.t[t];
            let (b, c) = (tri[(k + 1) % 3], tri[(k + 2) % 3]);
            let ut = self.t[u as usize];
            let Some(j) = (0..3).find(|&j| ut[j] != b && ut[j] != c) else { continue };
            let d = self.pt(ut[j]);
            let (pw, pb, pc) = (self.pt(tri[k]), self.pt(b), self.pt(c));
            // Flip only into two strictly positive triangles.
            if incircle(pw, pb, pc, d) > 0.0 && orient(pw, pb, d) > 0.0 && orient(pw, d, pc) > 0.0 {
                if let Some(ui) = self.flip(t, k) {
                    stack.push((t as u32, 0));
                    stack.push((ui as u32, 0));
                }
            }
        }
    }

    fn find_edge(&self, a: u32, b: u32) -> Option<(usize, usize)> {
        for (ti, tri) in self.t.iter().enumerate() {
            for k in 0..3 {
                let (u, v) = (tri[(k + 1) % 3], tri[(k + 2) % 3]);
                if (u == a && v == b) || (u == b && v == a) {
                    return Some((ti, k));
                }
            }
        }
        None
    }

    fn mark_fixed(&mut self, t: usize, k: usize) {
        self.fixed[t][k] = true;
        let u = self.nb[t][k];
        if u != NONE {
            let tri = self.t[t];
            let (b, c) = (tri[(k + 1) % 3], tri[(k + 2) % 3]);
            let ut = self.t[u as usize];
            if let Some(j) = (0..3).find(|&j| ut[j] != b && ut[j] != c) {
                self.fixed[u as usize][j] = true;
            }
        }
    }

    /// Strict crossing of segment `a-b` and segment `u-v` (no shared or touching endpoints).
    fn crosses(&self, a: u32, b: u32, u: u32, v: u32) -> bool {
        if u == a || u == b || v == a || v == b {
            return false;
        }
        let (pa, pb, pu, pv) = (self.pt(a), self.pt(b), self.pt(u), self.pt(v));
        let o1 = orient(pa, pb, pu);
        let o2 = orient(pa, pb, pv);
        let o3 = orient(pu, pv, pa);
        let o4 = orient(pu, pv, pb);
        ((o1 > 0.0 && o2 < 0.0) || (o1 < 0.0 && o2 > 0.0)) && ((o3 > 0.0 && o4 < 0.0) || (o3 < 0.0 && o4 > 0.0))
    }

    /// Make `a-b` an edge of the triangulation by edge flips (no new vertices) and fix it.
    pub fn constrain(&mut self, a: u32, b: u32) -> Option<()> {
        if a == b {
            return Some(());
        }
        let (pa, pb) = (self.pt(a), self.pt(b));
        let len = ((pb[0] - pa[0]).powi(2) + (pb[1] - pa[1]).powi(2)).sqrt();
        if len <= self.tol {
            return None;
        }
        // A vertex lying on the segment splits it.
        let mut on_seg: Option<(f64, u32)> = None;
        for w in 0..self.p.len() as u32 {
            if w == a || w == b {
                continue;
            }
            let pw = self.pt(w);
            if (orient(pa, pb, pw) / len).abs() > self.tol {
                continue;
            }
            let s = ((pw[0] - pa[0]) * (pb[0] - pa[0]) + (pw[1] - pa[1]) * (pb[1] - pa[1])) / (len * len);
            if s * len > self.tol && (1.0 - s) * len > self.tol && on_seg.is_none_or(|(s0, _)| s < s0) {
                on_seg = Some((s, w));
            }
        }
        if let Some((_, w)) = on_seg {
            self.constrain(a, w)?;
            return self.constrain(w, b);
        }
        if let Some((t, k)) = self.find_edge(a, b) {
            self.mark_fixed(t, k);
            return Some(());
        }
        let mut queue: std::collections::VecDeque<(u32, u32)> = std::collections::VecDeque::new();
        for (ti, tri) in self.t.iter().enumerate() {
            for k in 0..3 {
                let n = self.nb[ti][k];
                if n != NONE && (n as usize) < ti {
                    continue;
                }
                let (u, v) = (tri[(k + 1) % 3], tri[(k + 2) % 3]);
                if self.crosses(a, b, u, v) {
                    if self.fixed[ti][k] {
                        return None;
                    }
                    queue.push_back((u, v));
                }
            }
        }
        let mut stall = 0usize;
        let cap = 64 * (self.t.len() + 4);
        let mut steps = 0usize;
        while let Some((u, v)) = queue.pop_front() {
            steps += 1;
            if steps > cap || stall > queue.len() + 1 {
                return None;
            }
            let (t, k) = self.find_edge(u, v)?;
            let tri = self.t[t];
            let n = self.nb[t][k];
            if n == NONE {
                return None;
            }
            let (w, eb, ec) = (tri[k], tri[(k + 1) % 3], tri[(k + 2) % 3]);
            let ut = self.t[n as usize];
            let j = (0..3).find(|&j| ut[j] != eb && ut[j] != ec)?;
            let d = ut[j];
            let (pw, peb, pec, pd) = (self.pt(w), self.pt(eb), self.pt(ec), self.pt(d));
            if !(orient(pw, peb, pd) > 0.0 && orient(pw, pd, pec) > 0.0) {
                queue.push_back((u, v));
                stall += 1;
                continue;
            }
            stall = 0;
            self.flip(t, k)?;
            if self.crosses(a, b, w, d) {
                queue.push_back((w, d));
            }
        }
        let (t, k) = self.find_edge(a, b)?;
        self.mark_fixed(t, k);
        Some(())
    }

    /// Regions: triangles connected across non-fixed edges. Returns a label per triangle.
    pub fn regions(&self) -> Vec<u32> {
        let mut label = vec![NONE; self.t.len()];
        let mut next = 0u32;
        let mut stack: Vec<usize> = Vec::new();
        for s in 0..self.t.len() {
            if label[s] != NONE {
                continue;
            }
            label[s] = next;
            stack.push(s);
            while let Some(t) = stack.pop() {
                for k in 0..3 {
                    let n = self.nb[t][k];
                    if n != NONE && !self.fixed[t][k] && label[n as usize] == NONE {
                        label[n as usize] = next;
                        stack.push(n as usize);
                    }
                }
            }
            next += 1;
        }
        label
    }

    /// Twice the area of the starting triangle (its three corners are points 0, 1, 2).
    pub fn area2_of_corners(&self) -> f64 {
        orient(self.p[0], self.p[1], self.p[2])
    }

    /// Twice the area of triangle `t` (positive for a valid triangulation).
    pub fn area2(&self, t: usize) -> f64 {
        let tri = self.t[t];
        orient(self.pt(tri[0]), self.pt(tri[1]), self.pt(tri[2]))
    }
}
