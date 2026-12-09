//! Output-side check of a lifted analytic B-Rep, run before any STEP bytes are committed.
//!
//! Lifting ([`crate::step_brep`]) only *proposes* an analytic solid. This module re-reads that
//! proposal — the vertices, edge curves, and face loops that would be written — and rejects it
//! when the B-Rep is not a valid, faithful image of the watertight mesh it was lifted from. A
//! rejected solid falls back to faceted STEP; it is never written as a wrong analytic shell.
//!
//! Every check is a pure function of the proposed B-Rep and its source mesh:
//!
//! - **Topology**: each edge is used exactly once in each direction, and every loop closes
//!   vertex-to-vertex.
//! - **Vertices**: corner snapping moves a vertex no further than the chord band of the surfaces
//!   it lies on, and never merges vertices that were distinct in the mesh. (Vertices or edges
//!   that are already that close in the mesh are left alone: a faceted fallback would carry them
//!   too.)
//! - **Edges**: both end vertices lie on the edge curve; the curve, traversed from its start
//!   vertex to its end vertex, stays within a sagitta-scale band of the mesh polyline it
//!   replaces (widened by how far snapping moved its end vertices), and on every neighbouring
//!   face surface.
//! - **Faces**: the boundary vector area `½∮ r × dr` matches the mesh region's vector area
//!   (an inverted or collapsed face misses by about twice its own area). Planar faces must also
//!   have exactly one counter-clockwise outer loop, clockwise holes, and no crossing or
//!   overlapping loop segments.
//! - **Volume**: the analytic volume (mesh regions lifted onto their surfaces, Richardson
//!   extrapolated) stays within a chord-sagitta bound of the mesh volume. The estimate is
//!   reported so outside verifiers can compare a CAD kernel's volume against it.
//!
//! The tolerances are relative to each edge's own size, not only to the whole part, so a
//! 0.06 mm thread facet is judged at its own scale on a 100 mm part.

#![expect(
    clippy::neg_cmp_op_on_partial_ord,
    reason = "every tolerance test is written `!(x <= tol)` so that a NaN fails it"
)]

use crate::analytic::{ortho_ref_dir, AnalyticSurface};
use crate::math::Vec3;
use std::fmt;

/// Geometric definition of one B-Rep edge curve, exactly as it will be written to STEP.
#[derive(Clone, Debug)]
pub(crate) enum CurveGeom {
    /// Straight line from `p0` towards `p1` (the edge's start and end vertices).
    Line { p0: Vec3, p1: Vec3 },
    Circle {
        center: Vec3,
        axis: Vec3,
        ref_dir: Vec3,
        radius: f64,
    },
    Ellipse {
        center: Vec3,
        axis: Vec3,
        major_dir: Vec3,
        semi_major: f64,
        semi_minor: f64,
    },
    /// Clamped cubic B-spline whose knot multiplicities are `[4, 3, …, 3, 4]`, so control
    /// points `3k..=3k+3` form Bézier segment `k`.
    BSpline {
        ctrl: Vec<Vec3>,
        knots: Vec<f64>,
        mults: Vec<usize>,
        closed: bool,
    },
}

impl CurveGeom {
    pub(crate) fn is_curved(&self) -> bool {
        !matches!(self, Self::Line { .. })
    }
}

/// One proposed B-Rep edge.
pub(crate) struct CheckEdge {
    /// Start and end vertex indices into [`CheckModel::verts`] (equal for closed edges).
    pub v0: usize,
    pub v1: usize,
    pub closed: bool,
    pub curve: CurveGeom,
    /// The mesh polyline this edge replaces, in mesh (unsnapped) positions, start to end.
    pub witness: Vec<Vec3>,
}

/// One proposed B-Rep face.
pub(crate) struct CheckFace {
    pub surface: AnalyticSurface,
    pub same_sense: bool,
    /// `true` for an untagged planar facet (counted as faceted, not analytic).
    pub facet: bool,
    /// Loops as `(edge index, same_sense)` sequences.
    pub loops: Vec<Vec<(usize, bool)>>,
    /// Index of the loop written as `FACE_OUTER_BOUND`.
    pub outer: Option<usize>,
    /// Source mesh triangles of this face's region, in mesh positions.
    pub tris: Vec<[Vec3; 3]>,
    /// For curved faces, how each triangle lifts onto the analytic face (parallel to `tris`).
    /// Empty for planar faces, whose volume comes from their exact boundary.
    pub lift: Vec<TriLift>,
}

/// How one mesh triangle of a curved face maps onto the analytic B-Rep face, so the lifted
/// triangles meet the face's true edges instead of leaving chord-sized gaps at seams.
#[derive(Clone, Copy, Debug)]
pub(crate) struct TriLift {
    /// Lifted corner positions: the snapped B-Rep vertex, a point on the seam curve, or the
    /// surface projection of an interior vertex.
    pub corners: [Vec3; 3],
    /// How points on edge `k` (corner `k` to `k + 1`) are lifted.
    pub seam: [SeamLift; 3],
}

/// Where the points of one mesh triangle edge go when a curved face is lifted.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) enum SeamLift {
    /// Interior edge: onto this face's surface.
    #[default]
    Free,
    /// Seam written as the intersection with this surface: onto both surfaces.
    Surface(AnalyticSurface),
    /// Seam written as the straight mesh edge (a facet's edge). The face still lies on its
    /// surface: a CAD kernel trims it along the edge's projection there (its pcurve), so the
    /// points go onto this face's surface. Kept on the chord instead, a sliver triangle whose
    /// other edge is lifted folds over and its volume flips sign. The sliver left open between
    /// the edge and its projection is accounted for separately (see [`kernel_ref_point`]).
    Chord,
}

/// A complete proposed solid.
pub(crate) struct CheckModel {
    /// B-Rep vertex positions (after corner snapping).
    pub verts: Vec<Vec3>,
    /// The same vertices' mesh positions (before snapping).
    pub mesh_verts: Vec<Vec3>,
    pub edges: Vec<CheckEdge>,
    pub faces: Vec<CheckFace>,
    /// Characteristic length (bounding-box diagonal, at least 1 model unit).
    pub char_len: f64,
}

/// Summary of a solid that passed every check.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CheckStats {
    pub faces: usize,
    /// Faces on a tagged analytic surface (the rest are untagged planar facets).
    pub analytic_faces: usize,
    pub edges: usize,
    /// Signed volume of the source mesh.
    pub vol_mesh: f64,
    /// Estimated volume of the analytic B-Rep.
    pub vol_brep: f64,
    /// Largest legitimate `|vol_brep - vol_mesh|` given the mesh's chord sagitta.
    pub vol_bound: f64,
    /// Largest distance between an edge curve and the mesh polyline it replaces.
    pub max_edge_dev: f64,
}

/// Why a proposed B-Rep was rejected.
#[derive(Clone, Debug, PartialEq)]
pub enum Defect {
    EdgeUse { edge: usize, forward: u32, reverse: u32 },
    OpenLoop { face: usize },
    CoincidentVertices { a: usize, b: usize },
    VertexOffMesh { vertex: usize, dist: f64, tol: f64 },
    DegenerateEdge { edge: usize },
    EdgeEndOffCurve { edge: usize, dist: f64, tol: f64 },
    EdgeOffMesh { edge: usize, dev: f64, tol: f64 },
    EdgeOffSurface { edge: usize, face: usize, dist: f64, tol: f64 },
    FaceArea { face: usize, mesh_area: f64, error: f64, tol: f64 },
    FaceOrientation { face: usize },
    PlanarOuterLoops { face: usize, count: usize },
    LoopCrossing { face: usize },
    Volume { mesh: f64, brep: f64, bound: f64 },
}

impl Defect {
    /// Stable short code, used for fallback-reason histograms.
    #[must_use]
    pub fn code(&self) -> &'static str {
        match self {
            Self::EdgeUse { .. } => "edge-use",
            Self::OpenLoop { .. } => "open-loop",
            Self::CoincidentVertices { .. } => "coincident-vertices",
            Self::VertexOffMesh { .. } => "vertex-off-mesh",
            Self::DegenerateEdge { .. } => "degenerate-edge",
            Self::EdgeEndOffCurve { .. } => "edge-end-off-curve",
            Self::EdgeOffMesh { .. } => "edge-off-mesh",
            Self::EdgeOffSurface { .. } => "edge-off-surface",
            Self::FaceArea { .. } => "face-area",
            Self::FaceOrientation { .. } => "face-orientation",
            Self::PlanarOuterLoops { .. } => "outer-loops",
            Self::LoopCrossing { .. } => "loop-crossing",
            Self::Volume { .. } => "volume",
        }
    }

    /// Faces of `model` the defect is local to, sorted: the named face, the faces that use the
    /// named edge, or the faces around the named vertices. Empty for a defect of the whole
    /// solid (volume), which no face downgrade can repair.
    pub(crate) fn involved_faces(&self, model: &CheckModel) -> Vec<usize> {
        let faces_where = |pred: &dyn Fn(&CheckEdge, usize) -> bool| -> Vec<usize> {
            (0..model.faces.len())
                .filter(|&fi| {
                    model.faces[fi]
                        .loops
                        .iter()
                        .flatten()
                        .any(|&(e, _)| model.edges.get(e).is_some_and(|edge| pred(edge, e)))
                })
                .collect()
        };
        match *self {
            // Off a facet's plane: demoting the curved neighbour makes the edge a facet seam.
            Self::EdgeOffSurface { edge, face, .. } if model.faces.get(face).is_some_and(|f| f.facet) => {
                faces_where(&|_, e| e == edge)
            }
            Self::OpenLoop { face }
            | Self::EdgeOffSurface { face, .. }
            | Self::FaceArea { face, .. }
            | Self::FaceOrientation { face }
            | Self::PlanarOuterLoops { face, .. }
            | Self::LoopCrossing { face } => vec![face],
            Self::EdgeUse { edge, .. }
            | Self::DegenerateEdge { edge }
            | Self::EdgeEndOffCurve { edge, .. }
            | Self::EdgeOffMesh { edge, .. } => faces_where(&|_, e| e == edge),
            Self::VertexOffMesh { vertex, .. } => faces_where(&|ed, _| ed.v0 == vertex || ed.v1 == vertex),
            Self::CoincidentVertices { a, b } => {
                faces_where(&|ed, _| [a, b].contains(&ed.v0) || [a, b].contains(&ed.v1))
            }
            Self::Volume { .. } => Vec::new(),
        }
    }
}

impl fmt::Display for Defect {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::EdgeUse { edge, forward, reverse } => {
                write!(f, "edge {edge} used {forward}x forward, {reverse}x reversed")
            }
            Self::OpenLoop { face } => write!(f, "face {face} has a loop that does not close"),
            Self::CoincidentVertices { a, b } => write!(f, "vertices {a} and {b} coincide"),
            Self::VertexOffMesh { vertex, dist, tol } => {
                write!(f, "vertex {vertex} moved {dist:.2e} from its mesh position (tol {tol:.2e})")
            }
            Self::DegenerateEdge { edge } => write!(f, "edge {edge} has zero length"),
            Self::EdgeEndOffCurve { edge, dist, tol } => {
                write!(f, "edge {edge} vertex is {dist:.2e} off its curve (tol {tol:.2e})")
            }
            Self::EdgeOffMesh { edge, dev, tol } => {
                write!(f, "edge {edge} curve is {dev:.2e} from the mesh edge (tol {tol:.2e})")
            }
            Self::EdgeOffSurface { edge, face, dist, tol } => write!(
                f,
                "edge {edge} is {dist:.2e} off the surface of face {face} (tol {tol:.2e})"
            ),
            Self::FaceArea { face, mesh_area, error, tol } => write!(
                f,
                "face {face} is inverted or collapsed (area error {error:.2e} on {mesh_area:.2e}, tol {tol:.2e})"
            ),
            Self::FaceOrientation { face } => {
                write!(f, "face {face} surface normal points into the solid")
            }
            Self::PlanarOuterLoops { face, count } => {
                write!(f, "planar face {face} has {count} counter-clockwise loops")
            }
            Self::LoopCrossing { face } => write!(f, "face {face} has crossing or overlapping loops"),
            Self::Volume { mesh, brep, bound } => write!(
                f,
                "analytic volume {brep:.6} differs from mesh volume {mesh:.6} by more than {bound:.2e}"
            ),
        }
    }
}

/// Maximum legitimate distance `(inward, outward)` between a mesh point and its tagged analytic
/// surface: the chord sagitta of a `segs >= 16` polygon, plus CSG split points that sit on chords.
#[must_use]
pub(crate) fn surface_band(surf: &AnalyticSurface, char_len: f64) -> (f64, f64) {
    let base = 1e-4 * char_len;
    // Chord sagitta of an inscribed 16-gon is R * (1 - cos(pi/16)) ~= 0.0192 * R.
    // A CSG split point on a chord face can sit inward by up to ~0.025 * R (negative signed dist)
    // and outward by at most `base`.
    match *surf {
        AnalyticSurface::Plane { .. } => (base, base),
        AnalyticSurface::Cylinder { radius, .. } | AnalyticSurface::Sphere { radius, .. } => {
            (base.max(0.036 * radius), base)
        }
        AnalyticSurface::Cone {
            base_radius,
            semi_angle,
            ..
        } => {
            let eff_r = base_radius.max(char_len * 0.25 * semi_angle.sin());
            (base.max(0.036 * eff_r), base)
        }
        AnalyticSurface::Torus {
            major_radius,
            minor_radius,
            ..
        } => (base.max(0.036 * (major_radius + minor_radius)), base),
    }
}

/// Tolerance used when lifting an edge onto a closed-form curve (`2e-4 × char_len`).
#[must_use]
pub(crate) fn curve_tol(char_len: f64) -> f64 {
    2e-4 * char_len
}

/// How far an edge's curve may pass from either of its vertices: the curve tolerance, tightened
/// to a twentieth of a short edge's mesh length.
#[must_use]
pub(crate) fn edge_end_tol(char_len: f64, witness_len: f64) -> f64 {
    (1e-6 * char_len).max(curve_tol(char_len).min(0.05 * witness_len))
}

/// Run every check. Returns the solid's statistics, or the first defect found.
pub(crate) fn check(model: &CheckModel) -> Result<CheckStats, Defect> {
    let char_len = model.char_len;
    let vtol = 1e-6 * char_len;
    let ctol = curve_tol(char_len);

    check_topology(model)?;
    check_vertices(model, vtol)?;

    // Faces incident to each edge, for the edge-on-surface check.
    let mut edge_faces: Vec<Vec<usize>> = vec![Vec::new(); model.edges.len()];
    for (fi, face) in model.faces.iter().enumerate() {
        for lp in &face.loops {
            for &(e, _) in lp {
                if !edge_faces[e].contains(&fi) {
                    edge_faces[e].push(fi);
                }
            }
        }
    }

    // Corner snapping may move a vertex onto the exact surface intersection, at most by the band
    // of a surface it lies on (the facet sagitta); an edge leaving it may deviate as far.
    let face_band = |fi: usize| {
        let (i, o) = surface_band(&model.faces[fi].surface, char_len);
        i.max(o)
    };
    let mut vert_band = vec![0.0_f64; model.verts.len()];
    for (ei, edge) in model.edges.iter().enumerate() {
        for &fi in &edge_faces[ei] {
            let b = face_band(fi);
            vert_band[edge.v0] = vert_band[edge.v0].max(b);
            vert_band[edge.v1] = vert_band[edge.v1].max(b);
        }
    }
    let disp = |v: usize| model.mesh_verts.get(v).map_or(0.0, |&m| (model.verts[v] - m).len());
    for (v, &band) in vert_band.iter().enumerate() {
        let tol = band.max(ctol);
        let d = disp(v);
        if !(d <= tol) {
            return Err(Defect::VertexOffMesh { vertex: v, dist: d, tol });
        }
    }

    // Common origin for boundary integrals (exact for closed loops; keeps magnitudes small).
    let origin = model_center(model);

    // Edges: sample once, keep the samples for the face checks.
    let mut samples: Vec<Vec<Vec3>> = Vec::with_capacity(model.edges.len());
    let mut edge_va: Vec<Vec3> = Vec::with_capacity(model.edges.len());
    let mut edge_va_curve: Vec<Vec3> = Vec::with_capacity(model.edges.len());
    let mut edge_dev: Vec<f64> = Vec::with_capacity(model.edges.len());
    let mut max_edge_dev = 0.0_f64;
    for (ei, edge) in model.edges.iter().enumerate() {
        let p0 = model.verts[edge.v0];
        let p1 = model.verts[edge.v1];
        let wlen = polyline_len(&edge.witness);
        // A zero-length edge, or a short one that snapping collapsed. Edges that are this short
        // in the mesh itself stay: a faceted fallback would carry the same edge.
        let span = (p1 - p0).len();
        let zero = wlen <= f64::EPSILON * model.char_len || (!edge.closed && span <= f64::EPSILON * model.char_len);
        let collapsed = !edge.closed && !edge.curve.is_curved() && span <= vtol && wlen > 2.0 * vtol;
        if zero || collapsed {
            return Err(Defect::DegenerateEdge { edge: ei });
        }

        // Both vertices on the curve.
        let end_tol = edge_end_tol(char_len, wlen);
        for p in [p0, p1] {
            let d = dist_to_curve(&edge.curve, p);
            if !(d <= end_tol) {
                return Err(Defect::EdgeEndOffCurve { edge: ei, dist: d, tol: end_tol });
            }
        }

        let pts = sample_edge(&edge.curve, p0, p1, edge.closed, edge.witness.len());
        if pts.len() < 2 || pts.iter().any(|p| !p.is_finite()) {
            return Err(Defect::DegenerateEdge { edge: ei });
        }

        // The curve stays close to the mesh polyline it replaces (two-sided).
        let band = edge_faces[ei].iter().map(|&fi| face_band(fi)).fold(0.0_f64, f64::max).max(ctol);
        // Mesh vertices on a cut can sit inside a curved surface by its facet sagitta, which the
        // band covers; a curve on the wrong branch or the wrong side of an arc is off by about
        // the radius, far outside it.
        let dev_tol = vtol.max(band).max(disp(edge.v0)).max(disp(edge.v1));
        // Windowed distance is exact above `dev_tol`; for short witnesses compute it exactly so
        // the face-area tolerance built from it is never an underestimate.
        let exact_below = if edge.witness.len() <= 16 { 0.0 } else { dev_tol };
        let dev = hausdorff_polylines(&pts, &edge.witness, exact_below);
        if !(dev <= dev_tol) {
            return Err(Defect::EdgeOffMesh { edge: ei, dev, tol: dev_tol });
        }
        max_edge_dev = max_edge_dev.max(dev);

        // The curve lies on every neighbouring face surface.
        for &fi in &edge_faces[ei] {
            let surf = &model.faces[fi].surface;
            let (i, o) = surface_band(surf, char_len);
            let tol = i.max(o).max(ctol);
            let dist = pts
                .iter()
                .map(|&p| surf.signed_distance(p).abs())
                .fold(0.0_f64, f64::max);
            if !(dist <= tol) {
                return Err(Defect::EdgeOffSurface { edge: ei, face: fi, dist, tol });
            }
        }

        edge_dev.push(dev);
        samples.push(pts);
        edge_va.push(edge_vector_area(&edge.curve, p0, p1, edge.closed, origin, true));
        edge_va_curve.push(edge_vector_area(&edge.curve, p0, p1, edge.closed, origin, false));
    }

    // Exact boundary vector area `½∮ (r - o) × dr` of every face, from its edge curves. The area
    // check closes the tiny gaps between curve ends and off-curve vertices so its result does not
    // depend on the origin; the volume estimate follows the curves alone, as a CAD kernel does.
    let sum_loops = |va: &[Vec3]| -> Vec<Vec3> {
        model
            .faces
            .iter()
            .map(|f| {
                f.loops
                    .iter()
                    .flatten()
                    .fold(Vec3::ZERO, |acc, &(e, ss)| if ss { acc + va[e] } else { acc - va[e] })
            })
            .collect()
    };
    let face_va = sum_loops(&edge_va);
    let face_va_curve = sum_loops(&edge_va_curve);

    // Faces.
    let mut analytic_faces = 0usize;
    for (fi, face) in model.faces.iter().enumerate() {
        if !face.facet {
            analytic_faces += 1;
        }
        check_face_area(fi, face, model, face_va[fi], &edge_dev, vtol)?;
        if matches!(face.surface, AnalyticSurface::Plane { .. }) {
            check_planar_loops(fi, face, &samples, vtol)?;
        }
    }

    // Volume.
    let (vol_mesh, vol_brep, vol_bound) = volumes(model, origin, Some(&face_va_curve));
    if !(vol_brep.is_finite() && (vol_brep - vol_mesh).abs() <= vol_bound) {
        return Err(Defect::Volume {
            mesh: vol_mesh,
            brep: vol_brep,
            bound: vol_bound,
        });
    }

    Ok(CheckStats {
        faces: model.faces.len(),
        analytic_faces,
        edges: model.edges.len(),
        vol_mesh,
        vol_brep,
        vol_bound,
        max_edge_dev,
    })
}

/// Statistics for a solid built by an exact construction (full sphere or torus) that needs
/// no per-edge checks: counts plus the volume estimate.
pub(crate) fn exact_stats(model: &CheckModel) -> CheckStats {
    let (vol_mesh, vol_brep, vol_bound) = volumes(model, model_center(model), None);
    CheckStats {
        faces: model.faces.len(),
        analytic_faces: model.faces.iter().filter(|f| !f.facet).count(),
        edges: model.edges.len(),
        vol_mesh,
        vol_brep,
        vol_bound,
        max_edge_dev: 0.0,
    }
}

fn check_topology(model: &CheckModel) -> Result<(), Defect> {
    let mut uses = vec![(0u32, 0u32); model.edges.len()];
    for (fi, face) in model.faces.iter().enumerate() {
        for lp in &face.loops {
            if lp.is_empty() {
                return Err(Defect::OpenLoop { face: fi });
            }
            for (k, &(e, ss)) in lp.iter().enumerate() {
                if ss {
                    uses[e].0 += 1;
                } else {
                    uses[e].1 += 1;
                }
                let (_, end) = oriented_ends(&model.edges[e], ss);
                let (next_e, next_ss) = lp[(k + 1) % lp.len()];
                let (next_start, _) = oriented_ends(&model.edges[next_e], next_ss);
                if end != next_start {
                    return Err(Defect::OpenLoop { face: fi });
                }
            }
        }
    }
    for (ei, &(fwd, rev)) in uses.iter().enumerate() {
        if fwd != 1 || rev != 1 {
            return Err(Defect::EdgeUse {
                edge: ei,
                forward: fwd,
                reverse: rev,
            });
        }
    }
    Ok(())
}

fn oriented_ends(edge: &CheckEdge, same_sense: bool) -> (usize, usize) {
    if same_sense {
        (edge.v0, edge.v1)
    } else {
        (edge.v1, edge.v0)
    }
}

fn mesh_dist(model: &CheckModel, a: usize, b: usize) -> f64 {
    match (model.mesh_verts.get(a), model.mesh_verts.get(b)) {
        (Some(&pa), Some(&pb)) => (pb - pa).len(),
        _ => f64::INFINITY,
    }
}

fn check_vertices(model: &CheckModel, vtol: f64) -> Result<(), Defect> {
    // Hash grid with cell size `vtol`: any pair within `vtol` lies in neighbouring cells.
    let cell = |p: Vec3| {
        let q = |x: f64| (x / vtol).floor() as i64;
        (q(p.x), q(p.y), q(p.z))
    };
    let mut grid: std::collections::HashMap<(i64, i64, i64), Vec<usize>> =
        std::collections::HashMap::with_capacity(model.verts.len());
    for (i, &p) in model.verts.iter().enumerate() {
        grid.entry(cell(p)).or_default().push(i);
    }
    for (a, &pa) in model.verts.iter().enumerate() {
        let (cx, cy, cz) = cell(pa);
        for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    let Some(ids) = grid.get(&(cx + dx, cy + dy, cz + dz)) else {
                        continue;
                    };
                    for &b in ids {
                        // Only a pair that snapping collapsed is a lift defect: vertices that close
                        // in the mesh itself are the same in a faceted fallback.
                        if b != a
                            && (model.verts[b] - pa).len() <= vtol
                            && mesh_dist(model, a, b) > 2.0 * vtol
                        {
                            return Err(Defect::CoincidentVertices { a: a.min(b), b: a.max(b) });
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

fn check_face_area(
    fi: usize,
    face: &CheckFace,
    model: &CheckModel,
    brep_va: Vec3,
    edge_dev: &[f64],
    vtol: f64,
) -> Result<(), Defect> {
    let mut mesh_va = Vec3::ZERO;
    let mut mesh_area = 0.0;
    let mut agreement = 0.0;
    for t in &face.tris {
        let c = (t[1] - t[0]).cross(t[2] - t[0]) * 0.5;
        mesh_va += c;
        mesh_area += c.len();
        let centroid = (t[0] + t[1] + t[2]) * (1.0 / 3.0);
        agreement += c.dot(face.surface.oriented_normal(centroid, face.same_sense));
    }
    // The written surface sense must agree with the mesh's outward triangle normals.
    if !(agreement > 0.0) {
        return Err(Defect::FaceOrientation { face: fi });
    }

    let mut slack = 0.0;
    for lp in &face.loops {
        for &(e, _) in lp {
            let len = polyline_len(&model.edges[e].witness);
            slack += edge_dev[e].max(vtol) * len;
        }
    }

    // Perturbing a closed boundary by `δ` changes `½∮ r × dr` by at most about `∮|δ||dr|`.
    let tol = 2.0 * slack + 1e-6 * mesh_area + 1e-9 * model.char_len * model.char_len;
    let error = (brep_va - mesh_va).len();
    if !(error <= tol) {
        return Err(Defect::FaceArea {
            face: fi,
            mesh_area,
            error,
            tol,
        });
    }
    Ok(())
}

/// Concatenate the sampled edges of one loop in traversal order (closing point omitted).
fn loop_points(lp: &[(usize, bool)], samples: &[Vec<Vec3>]) -> Vec<Vec3> {
    let mut pts = Vec::new();
    for &(e, ss) in lp {
        let s = &samples[e];
        if ss {
            pts.extend_from_slice(&s[..s.len() - 1]);
        } else {
            pts.extend(s[1..].iter().rev());
        }
    }
    pts
}

fn check_planar_loops(fi: usize, face: &CheckFace, samples: &[Vec<Vec3>], vtol: f64) -> Result<(), Defect> {
    let AnalyticSurface::Plane { origin, normal, .. } = face.surface else {
        return Ok(());
    };
    let n = if face.same_sense { normal } else { -normal };
    let u = ortho_ref_dir(n, None);
    let v = n.cross(u).normalized();
    let to2 = |p: Vec3| {
        let d = p - origin;
        (d.dot(u), d.dot(v))
    };

    let loops2: Vec<Vec<(f64, f64)>> = face
        .loops
        .iter()
        .map(|lp| loop_points(lp, samples).into_iter().map(to2).collect())
        .collect();

    // Exactly one counter-clockwise loop, and it is the outer bound.
    let mut ccw = Vec::new();
    for (li, l) in loops2.iter().enumerate() {
        if shoelace(l) > 0.0 {
            ccw.push(li);
        }
    }
    if ccw.len() != 1 || face.outer != Some(ccw[0]) {
        return Err(Defect::PlanarOuterLoops {
            face: fi,
            count: ccw.len(),
        });
    }

    // No two loop segments cross or overlap.
    let mut segs: Vec<Seg2> = Vec::new();
    for l in &loops2 {
        for i in 0..l.len() {
            segs.push((l[i], l[(i + 1) % l.len()]));
        }
    }
    // Near-exact geometry only: a needle-thin but valid facet has nearly collinear edges, and a
    // CAD kernel reading the file resolves geometry far below `vtol`.
    if segments_cross(&mut segs, vtol * 1e-3) {
        return Err(Defect::LoopCrossing { face: fi });
    }
    Ok(())
}

fn shoelace(l: &[(f64, f64)]) -> f64 {
    let n = l.len();
    let mut a = 0.0;
    for i in 0..n {
        let (x0, y0) = l[i];
        let (x1, y1) = l[(i + 1) % n];
        a += x0 * y1 - x1 * y0;
    }
    0.5 * a
}

/// `true` when two segments cross properly or overlap collinearly over more than `eps`.
/// Segments that only touch at an endpoint (consecutive segments, loops meeting at a vertex)
/// do not count.
/// A 2D segment in a face's plane.
type Seg2 = ((f64, f64), (f64, f64));

fn segments_cross(segs: &mut [Seg2], eps: f64) -> bool {
    segs.sort_by(|a, b| a.0 .0.min(a.1 .0).total_cmp(&b.0 .0.min(b.1 .0)));
    for i in 0..segs.len() {
        let (a, b) = segs[i];
        let max_x = a.0.max(b.0);
        for &(c, d) in &segs[i + 1..] {
            if c.0.min(d.0) > max_x + eps {
                break;
            }
            if seg_pair_bad(a, b, c, d, eps) {
                return true;
            }
        }
    }
    false
}

fn seg_pair_bad(a: (f64, f64), b: (f64, f64), c: (f64, f64), d: (f64, f64), eps: f64) -> bool {
    let orient = |p: (f64, f64), q: (f64, f64), r: (f64, f64)| (q.0 - p.0) * (r.1 - p.1) - (q.1 - p.1) * (r.0 - p.0);
    let len_ab = ((b.0 - a.0).powi(2) + (b.1 - a.1).powi(2)).sqrt();
    let len_cd = ((d.0 - c.0).powi(2) + (d.1 - c.1).powi(2)).sqrt();
    if len_ab <= eps || len_cd <= eps {
        return false;
    }
    // Signed distances of each endpoint from the other segment's line.
    let dc = orient(a, b, c) / len_ab;
    let dd = orient(a, b, d) / len_ab;
    let da = orient(c, d, a) / len_cd;
    let db = orient(c, d, b) / len_cd;

    if dc.abs() <= eps && dd.abs() <= eps {
        // Collinear: overlap length along `ab`.
        let ux = (b.0 - a.0) / len_ab;
        let uy = (b.1 - a.1) / len_ab;
        let t = |p: (f64, f64)| (p.0 - a.0) * ux + (p.1 - a.1) * uy;
        let (t0, t1) = (t(c).min(t(d)), t(c).max(t(d)));
        let overlap = t1.min(len_ab) - t0.max(0.0);
        return overlap > eps;
    }
    (dc > eps && dd < -eps || dc < -eps && dd > eps) && (da > eps && db < -eps || da < -eps && db > eps)
}

fn polyline_len(pts: &[Vec3]) -> f64 {
    pts.windows(2).map(|w| (w[1] - w[0]).len()).sum()
}

fn dist_point_segment(p: Vec3, a: Vec3, b: Vec3) -> f64 {
    let ab = b - a;
    let l2 = ab.len_sq();
    if l2 <= 1e-300 {
        return (p - a).len();
    }
    let t = ((p - a).dot(ab) / l2).clamp(0.0, 1.0);
    (p - (a + ab * t)).len()
}

fn dist_point_polyline(p: Vec3, poly: &[Vec3]) -> f64 {
    if poly.len() == 1 {
        return (p - poly[0]).len();
    }
    poly.windows(2)
        .map(|w| dist_point_segment(p, w[0], w[1]))
        .fold(f64::INFINITY, f64::min)
}

/// Two-sided Hausdorff distance between two polylines that run in the same direction.
///
/// Each point is first measured against a few segments around its arc-length position on the
/// other polyline. That windowed distance is an upper bound; only when it exceeds `tol` is the
/// point re-measured against every segment, so the result is exact whenever it matters for the
/// `<= tol` decision.
/// Largest distance between an open edge curve from `p0` to `p1` and the straight chord between
/// them (both ways). Used by the lifter to accept a conic on a facet seam only if it hugs the
/// facet's edge.
pub(crate) fn curve_chord_dev(curve: &CurveGeom, p0: Vec3, p1: Vec3) -> f64 {
    let pts = sample_edge(curve, p0, p1, false, 2);
    if pts.len() < 2 || pts.iter().any(|p| !p.is_finite()) {
        return f64::INFINITY;
    }
    hausdorff_polylines(&pts, &[p0, p1], 0.0)
}

fn hausdorff_polylines(a: &[Vec3], b: &[Vec3], tol: f64) -> f64 {
    directed_dev(a, b, tol).max(directed_dev(b, a, tol))
}

fn directed_dev(a: &[Vec3], b: &[Vec3], tol: f64) -> f64 {
    if b.len() < 2 {
        return a.iter().map(|&p| dist_point_polyline(p, b)).fold(0.0_f64, f64::max);
    }
    const WINDOW: usize = 3;
    let cum = |pts: &[Vec3]| {
        let mut c = Vec::with_capacity(pts.len());
        let mut acc = 0.0;
        c.push(0.0);
        for w in pts.windows(2) {
            acc += (w[1] - w[0]).len();
            c.push(acc);
        }
        c
    };
    let (ca, cb) = (cum(a), cum(b));
    let (la, lb) = (*ca.last().unwrap_or(&0.0), *cb.last().unwrap_or(&0.0));
    let nseg = b.len() - 1;
    let mut j = 0usize;
    let mut worst = 0.0_f64;
    for (i, &p) in a.iter().enumerate() {
        let target = if la > 0.0 { ca[i] / la * lb } else { 0.0 };
        while j + 1 < nseg && cb[j + 1] < target {
            j += 1;
        }
        let lo = j.saturating_sub(WINDOW);
        let hi = (j + WINDOW).min(nseg - 1);
        let mut d = (lo..=hi)
            .map(|k| dist_point_segment(p, b[k], b[k + 1]))
            .fold(f64::INFINITY, f64::min);
        if d > tol {
            d = dist_point_polyline(p, b);
        }
        worst = worst.max(d);
    }
    worst
}

/// Orthonormal frame `(x, y, z)` for a conic, built the same way the STEP writer builds
/// `AXIS2_PLACEMENT_3D`.
fn conic_frame(axis: Vec3, ref_dir: Vec3) -> (Vec3, Vec3, Vec3) {
    let z = if axis.len_sq() > 1e-24 { axis.normalized() } else { Vec3::Z };
    let x = ortho_ref_dir(z, Some(ref_dir));
    let y = z.cross(x).normalized();
    (x, y, z)
}

fn conic_param(center: Vec3, x: Vec3, y: Vec3, sx: f64, sy: f64, p: Vec3) -> f64 {
    let d = p - center;
    (d.dot(y) / sy).atan2(d.dot(x) / sx)
}

/// Distance from `p` to the (unbounded) curve.
pub(crate) fn dist_to_curve(curve: &CurveGeom, p: Vec3) -> f64 {
    match curve {
        CurveGeom::Line { p0, p1 } => {
            let d = *p1 - *p0;
            let l = d.len();
            if l <= 1e-300 {
                return (p - *p0).len();
            }
            let u = d / l;
            let w = p - *p0;
            (w - u * w.dot(u)).len()
        }
        CurveGeom::Circle {
            center,
            axis,
            ref_dir,
            radius,
        } => {
            let (_, _, z) = conic_frame(*axis, *ref_dir);
            let d = p - *center;
            let h = d.dot(z);
            let r = (d - z * h).len();
            h.hypot(r - radius)
        }
        CurveGeom::Ellipse {
            center,
            axis,
            major_dir,
            semi_major,
            semi_minor,
        } => {
            let (x, y, _) = conic_frame(*axis, *major_dir);
            // Refine the closest parameter a few Newton steps from the angular guess.
            let mut t = conic_param(*center, x, y, *semi_major, *semi_minor, p);
            let eval = |t: f64| *center + x * (semi_major * t.cos()) + y * (semi_minor * t.sin());
            for _ in 0..8 {
                let c = eval(t);
                let d1 = x * (-semi_major * t.sin()) + y * (semi_minor * t.cos());
                let d2 = x * (-semi_major * t.cos()) + y * (-semi_minor * t.sin());
                let r = c - p;
                let g = r.dot(d1);
                let h = d1.dot(d1) + r.dot(d2);
                if h.abs() < 1e-300 {
                    break;
                }
                t -= g / h;
            }
            (eval(t) - p).len()
        }
        CurveGeom::BSpline { ctrl, .. } => {
            // Vertices sit at the clamped ends; measure to the end control points and the
            // sampled curve.
            let pts = sample_bspline(ctrl, 8);
            dist_point_polyline(p, &pts)
        }
    }
}

/// `½∫ (r - o) × dr` along the bounded edge from `p0` to `p1`. Closed form for lines, circles,
/// and ellipses; dense Bézier sampling for B-splines. Summed around a closed loop this is the
/// loop's vector area, independent of `o`.
fn edge_vector_area(curve: &CurveGeom, p0: Vec3, p1: Vec3, closed: bool, o: Vec3, close_gaps: bool) -> Vec3 {
    match curve {
        CurveGeom::Line { .. } => (p0 - o).cross(p1 - o) * 0.5,
        CurveGeom::Circle {
            center,
            axis,
            ref_dir,
            radius,
        } => {
            let (x, y, z) = conic_frame(*axis, *ref_dir);
            conic_vector_area(*center - o, x, y, z, *radius, *radius, *center, p0, p1, closed, close_gaps)
        }
        CurveGeom::Ellipse {
            center,
            axis,
            major_dir,
            semi_major,
            semi_minor,
        } => {
            let (x, y, z) = conic_frame(*axis, *major_dir);
            conic_vector_area(*center - o, x, y, z, *semi_major, *semi_minor, *center, p0, p1, closed, close_gaps)
        }
        CurveGeom::BSpline { ctrl, .. } => {
            let mut pts = sample_bspline(ctrl, 32);
            if close_gaps {
                pts.insert(0, p0);
                pts.push(p1);
            }
            pts.windows(2)
                .fold(Vec3::ZERO, |acc, w| acc + (w[0] - o).cross(w[1] - o) * 0.5)
        }
    }
}

/// For `r(t) = c + a·cos t·x + b·sin t·y`: `½∫ r × r' dt = ½[c × (r(t1) − r(t0)) + a·b·(t1 − t0)·z]`.
#[expect(clippy::too_many_arguments, reason = "conic frame, semi-axes, and bounded range")]
fn conic_vector_area(
    c_rel: Vec3,
    x: Vec3,
    y: Vec3,
    z: Vec3,
    a: f64,
    b: f64,
    center: Vec3,
    p0: Vec3,
    p1: Vec3,
    closed: bool,
    close_gaps: bool,
) -> Vec3 {
    let (t0, t1) = conic_range(center, x, y, a, b, p0, p1, closed);
    let r = |t: f64| x * (a * t.cos()) + y * (b * t.sin());
    // An end vertex may sit off the curve within its tolerance: close the gaps with the short
    // segments p0 → r(t0) and r(t1) → p1 so the loop's integral does not depend on the origin.
    let (q0, q1) = (c_rel + r(t0), c_rel + r(t1));
    let gaps = if close_gaps {
        (p0 - center + c_rel).cross(q0) + q1.cross(p1 - center + c_rel)
    } else {
        Vec3::ZERO
    };
    (c_rel.cross(r(t1) - r(t0)) + z * (a * b * (t1 - t0)) + gaps) * 0.5
}

#[expect(clippy::too_many_arguments, reason = "conic frame, semi-axes, and bounded range")]
fn conic_range(center: Vec3, x: Vec3, y: Vec3, sx: f64, sy: f64, p0: Vec3, p1: Vec3, closed: bool) -> (f64, f64) {
    use std::f64::consts::TAU;
    let t0 = conic_param(center, x, y, sx, sy, p0);
    let mut t1 = conic_param(center, x, y, sx, sy, p1);
    if closed {
        t1 = t0 + TAU;
    } else {
        while t1 <= t0 {
            t1 += TAU;
        }
    }
    (t0, t1)
}

fn model_center(model: &CheckModel) -> Vec3 {
    let mut bb = crate::math::Aabb::empty();
    for f in &model.faces {
        for t in &f.tris {
            for &p in t {
                bb.include(p);
            }
        }
    }
    if bb.is_valid() {
        bb.center()
    } else {
        Vec3::ZERO
    }
}

/// The reference point a CAD kernel integrates volume about: the mean of every edge-use endpoint,
/// as OpenCASCADE's `BRepGProp` takes it (the vertices a `TopExp_Explorer` visits face by face).
/// A curved face bounded by a facet's straight edge (`SeamLift::Chord`) meets the facet across a
/// sliver up to the chord sagitta wide, so the shell is closed only to that tolerance and its
/// divergence volume depends, slightly, on this point. The estimate adds that dependence for the
/// slivers it knows of, so it stays comparable with what a kernel reports.
fn kernel_ref_point(model: &CheckModel) -> Vec3 {
    let mut sum = Vec3::ZERO;
    let mut n = 0usize;
    for &(e, _) in model.faces.iter().flat_map(|f| f.loops.iter().flatten()) {
        let edge = &model.edges[e];
        sum += model.verts[edge.v0] + model.verts[edge.v1];
        n += 2;
    }
    if n == 0 {
        model_center(model)
    } else {
        sum * (1.0 / n as f64)
    }
}

/// Sample the bounded edge from `p0` to `p1` along the curve's parametric direction, the way a
/// STEP reader interprets `EDGE_CURVE(start, end, curve, .T.)`.
fn sample_edge(curve: &CurveGeom, p0: Vec3, p1: Vec3, closed: bool, witness_pts: usize) -> Vec<Vec3> {
    let mut pts = sample_curve(curve, p0, p1, closed, witness_pts);
    // An end vertex may sit off the curve within its tolerance; the edge starts and ends at it.
    if let [first, .., last] = pts.as_mut_slice() {
        *first = p0;
        *last = p1;
    }
    pts
}

fn sample_curve(curve: &CurveGeom, p0: Vec3, p1: Vec3, closed: bool, witness_pts: usize) -> Vec<Vec3> {
    let n = (2 * witness_pts.saturating_sub(1)).clamp(8, 512);
    match curve {
        // A straight edge needs no interior samples beyond one per mesh segment.
        CurveGeom::Line { .. } => {
            let n = witness_pts.saturating_sub(1).max(1);
            (0..=n).map(|i| p0.lerp(p1, i as f64 / n as f64)).collect()
        }
        CurveGeom::Circle {
            center,
            axis,
            ref_dir,
            radius,
        } => {
            let (x, y, _) = conic_frame(*axis, *ref_dir);
            sample_conic(*center, x, y, *radius, *radius, p0, p1, closed, n)
        }
        CurveGeom::Ellipse {
            center,
            axis,
            major_dir,
            semi_major,
            semi_minor,
        } => {
            let (x, y, _) = conic_frame(*axis, *major_dir);
            sample_conic(*center, x, y, *semi_major, *semi_minor, p0, p1, closed, n)
        }
        CurveGeom::BSpline { ctrl, .. } => {
            let segs = (ctrl.len().saturating_sub(1)) / 3;
            let per = (n / segs.max(1)).clamp(2, 16);
            sample_bspline(ctrl, per)
        }
    }
}

#[expect(clippy::too_many_arguments, reason = "conic frame, semi-axes, and bounded range")]
fn sample_conic(
    center: Vec3,
    x: Vec3,
    y: Vec3,
    sx: f64,
    sy: f64,
    p0: Vec3,
    p1: Vec3,
    closed: bool,
    n: usize,
) -> Vec<Vec3> {
    let (t0, t1) = conic_range(center, x, y, sx, sy, p0, p1, closed);
    (0..=n)
        .map(|i| {
            let t = t0 + (t1 - t0) * (i as f64 / n as f64);
            center + x * (sx * t.cos()) + y * (sy * t.sin())
        })
        .collect()
}

fn sample_bspline(ctrl: &[Vec3], per_seg: usize) -> Vec<Vec3> {
    let segs = (ctrl.len().saturating_sub(1)) / 3;
    if segs == 0 {
        return ctrl.to_vec();
    }
    let mut out = Vec::with_capacity(segs * per_seg + 1);
    out.push(ctrl[0]);
    for k in 0..segs {
        let [b0, b1, b2, b3] = [ctrl[3 * k], ctrl[3 * k + 1], ctrl[3 * k + 2], ctrl[3 * k + 3]];
        for i in 1..=per_seg {
            let t = i as f64 / per_seg as f64;
            let s = 1.0 - t;
            out.push(b0 * (s * s * s) + b1 * (3.0 * s * s * t) + b2 * (3.0 * s * t * t) + b3 * (t * t * t));
        }
    }
    out
}

/// `(mesh volume, estimated analytic volume, legitimate bound on their difference)`.
///
/// By the divergence theorem `V = ⅓ Σ_faces ∫ (r − o)·n dA`. A planar face contributes
/// `⅓ (p − o)·A`, with `A` its exact boundary vector area (`face_va`), so holes and arcs count
/// at their true analytic size. A curved face is estimated by lifting each of its triangles onto
/// the surface at subdivision levels `k = 4` and `k = 8` and Richardson-extrapolating the chord
/// error away (`V(k) ≈ V* + C/k²`, so `V* ≈ (4·V(8) − V(4)) / 3`).
fn volumes(model: &CheckModel, o: Vec3, face_va: Option<&[Vec3]>) -> (f64, f64, f64) {
    let tet = |a: Vec3, b: Vec3, c: Vec3| (a - o).dot((b - o).cross(c - o)) / 6.0;
    // Vector area of the slivers between chord seams and their projections onto curved faces.
    let mut sliver_va = Vec3::ZERO;

    let mut v_mesh = 0.0;
    let mut v2 = 0.0;
    let mut v4 = 0.0;
    let mut bound = 0.0;
    for (fi, f) in model.faces.iter().enumerate() {
        let planar = match (f.surface, face_va) {
            (AnalyticSurface::Plane { origin, .. }, Some(va)) => Some((origin - o).dot(va[fi]) / 3.0),
            _ => None,
        };
        if let Some(vp) = planar {
            v2 += vp;
            v4 += vp;
            // A fitted plane may sit off the (nearly coplanar) mesh triangles it replaces: each
            // triangle's volume can move by at most its area times its distance from the plane.
            if !f.facet {
                for t in &f.tris {
                    let off = t.iter().map(|&p| f.surface.signed_distance(p).abs()).fold(0.0, f64::max);
                    bound += (t[1] - t[0]).cross(t[2] - t[0]).len() * 0.5 * off;
                }
            }
        }
        for (ti, t) in f.tris.iter().enumerate() {
            let vm = tet(t[0], t[1], t[2]);
            v_mesh += vm;
            if planar.is_some() {
                continue;
            }
            if f.facet {
                v2 += vm;
                v4 += vm;
                continue;
            }
            let lift = f.lift.get(ti).copied();
            let (coarse, fine, sliver) = lifted_tri_volumes(&f.surface, t, lift, model.char_len, &tet);
            v2 += coarse;
            v4 += fine;
            sliver_va += sliver;
            let (i, out) = surface_band(&f.surface, model.char_len);
            let area = (t[1] - t[0]).cross(t[2] - t[0]).len() * 0.5;
            bound += area * i.max(out);
        }
    }
    // Moving the reference point from `o` to `r` adds `(r - o)·A/3`, where `A` is the shell's
    // net vector area: minus that of its open slivers.
    let shift = if sliver_va == Vec3::ZERO { 0.0 } else { (kernel_ref_point(model) - o).dot(sliver_va) / 3.0 };
    let v_brep = (4.0 * v4 - v2) / 3.0 + shift;
    let cl = model.char_len;
    (v_mesh, v_brep, bound + 1e-9 * cl * cl * cl)
}

/// Volumes of one triangle lifted onto its face at a coarse and a fine subdivision (`k` and
/// `2k`), and the vector area of the slivers between its chord seams and their lifted images.
/// The coarse grid is every other point of the fine grid, so each point is projected once.
/// Gently curved triangles use `k = 2`; strongly curved ones (normals at the corners more than
/// 15° apart, or a singular corner such as a cone apex) use `k = 4`.
fn lifted_tri_volumes(
    surf: &AnalyticSurface,
    t: &[Vec3; 3],
    lift: Option<TriLift>,
    char_len: f64,
    tet: &impl Fn(Vec3, Vec3, Vec3) -> f64,
) -> (f64, f64, Vec3) {
    const KMAX: usize = 8;
    let [a, b, c] = *t;
    let normals = t.map(|p| surf.unit_normal(p));
    let gentle = (0..3).all(|i| normals[i].dot(normals[(i + 1) % 3]) > 15f64.to_radians().cos());
    #[expect(non_snake_case, reason = "grid resolution constant")]
    let K: usize = if gentle { 4 } else { KMAX };
    let kf = K as f64;
    let max_step = 0.03 * char_len;
    // Grid point (i, j) is `a + (b - a)·i/K + (c - a)·j/K`. Corners take their lifted position;
    // points on a seam edge written as an intersection go onto both surfaces; everything else
    // (a facet's chord seam included) onto this face's surface.
    let lift_pt = |i: usize, j: usize| {
        let p = a + (b - a) * (i as f64 / kf) + (c - a) * (j as f64 / kf);
        let Some(l) = lift else {
            return surf.project_point(p);
        };
        if (i, j) == (0, 0) {
            return l.corners[0];
        }
        if (i, j) == (K, 0) {
            return l.corners[1];
        }
        if (i, j) == (0, K) {
            return l.corners[2];
        }
        // Edge 0: a->b (j == 0); edge 1: b->c (i + j == K); edge 2: c->a (i == 0).
        let edge = if j == 0 {
            Some(0)
        } else if i + j == K {
            Some(1)
        } else if i == 0 {
            Some(2)
        } else {
            None
        };
        match edge.map_or(SeamLift::Free, |e| l.seam[e]) {
            SeamLift::Surface(other) => crate::analytic::project_2_surfaces(surf, &other, p, max_step),
            SeamLift::Chord | SeamLift::Free => surf.project_point(p),
        }
    };
    let mut grid = [[Vec3::ZERO; KMAX + 1]; KMAX + 1];
    for (j, row) in grid.iter_mut().enumerate().take(K + 1) {
        for (i, cell) in row.iter_mut().enumerate().take(K + 1 - j) {
            *cell = lift_pt(i, j);
        }
    }
    let vol = |step: usize| {
        let k = K / step;
        let g = |i: usize, j: usize| grid[j * step][i * step];
        let mut v = 0.0;
        for j in 0..k {
            for i in 0..(k - j) {
                let (p00, p10, p01) = (g(i, j), g(i + 1, j), g(i, j + 1));
                v += tet(p00, p10, p01);
                if i + j + 1 < k {
                    v += tet(p10, g(i + 1, j + 1), p01);
                }
            }
        }
        v
    };
    // Each sliver is bounded by the lifted seam, walked against the face (end to start), and the
    // straight chord back (start to end), so the slivers and the faces form a closed shell.
    let mut sliver = Vec3::ZERO;
    if let Some(l) = lift {
        for (e, seam) in l.seam.iter().enumerate() {
            if !matches!(seam, SeamLift::Chord) {
                continue;
            }
            let pt = |s: usize| match e {
                0 => grid[0][s],
                1 => grid[s][K - s],
                _ => grid[K - s][0],
            };
            let origin = pt(0);
            let mut prev = pt(K) - origin;
            for s in (0..K).rev() {
                let cur = pt(s) - origin;
                sliver += prev.cross(cur) * 0.5;
                prev = cur;
            }
        }
    }
    (vol(2), vol(1), sliver)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Unit cube `[0,1]^3` as six planar faces with outward normals and line edges.
    fn cube() -> CheckModel {
        let verts: Vec<Vec3> = (0..8)
            .map(|i| Vec3::new((i & 1) as f64, ((i >> 1) & 1) as f64, ((i >> 2) & 1) as f64))
            .collect();
        // Faces as CCW vertex cycles seen from outside, with outward normals.
        let quads: [([usize; 4], Vec3); 6] = [
            ([0, 2, 3, 1], Vec3::new(0.0, 0.0, -1.0)),
            ([4, 5, 7, 6], Vec3::new(0.0, 0.0, 1.0)),
            ([0, 1, 5, 4], Vec3::new(0.0, -1.0, 0.0)),
            ([2, 6, 7, 3], Vec3::new(0.0, 1.0, 0.0)),
            ([0, 4, 6, 2], Vec3::new(-1.0, 0.0, 0.0)),
            ([1, 3, 7, 5], Vec3::new(1.0, 0.0, 0.0)),
        ];
        let mut edges: Vec<CheckEdge> = Vec::new();
        let mut faces = Vec::new();
        for (q, n) in quads {
            let mut lp = Vec::new();
            for k in 0..4 {
                let (a, b) = (q[k], q[(k + 1) % 4]);
                if let Some(ei) = edges.iter().position(|e| e.v0 == b && e.v1 == a) {
                    lp.push((ei, false));
                } else {
                    edges.push(CheckEdge {
                        v0: a,
                        v1: b,
                        closed: false,
                        curve: CurveGeom::Line { p0: verts[a], p1: verts[b] },
                        witness: vec![verts[a], verts[b]],
                    });
                    lp.push((edges.len() - 1, true));
                }
            }
            let p = |i: usize| verts[q[i]];
            faces.push(CheckFace {
                surface: AnalyticSurface::plane(p(0), n),
                same_sense: true,
                facet: false,
                loops: vec![lp],
                outer: Some(0),
                tris: vec![[p(0), p(1), p(2)], [p(0), p(2), p(3)]],
                lift: Vec::new(),
            });
        }
        CheckModel {
            mesh_verts: verts.clone(),
            verts,
            edges,
            faces,
            char_len: 3f64.sqrt(),
        }
    }

    #[test]
    fn valid_cube_passes() {
        let stats = check(&cube()).expect("cube is valid");
        assert_eq!(stats.faces, 6);
        assert_eq!(stats.edges, 12);
        assert!((stats.vol_mesh - 1.0).abs() < 1e-12);
        assert!((stats.vol_brep - 1.0).abs() < 1e-12);
    }

    #[test]
    fn flipped_face_is_rejected() {
        let mut m = cube();
        // Reverse the top face's loop: it now winds clockwise about its outward normal.
        let lp = &mut m.faces[1].loops[0];
        lp.reverse();
        for e in lp.iter_mut() {
            e.1 = !e.1;
        }
        // Topology now double-uses edges, the first check to trip.
        assert!(matches!(check(&m), Err(Defect::EdgeUse { .. })));
    }

    #[test]
    fn inverted_face_surface_is_rejected() {
        let mut m = cube();
        m.faces[1].same_sense = false;
        assert_eq!(check(&m).unwrap_err(), Defect::FaceOrientation { face: 1 });
    }

    #[test]
    fn coincident_vertices_are_rejected() {
        let mut m = cube();
        m.verts[7] = m.verts[6];
        let err = check(&m).unwrap_err();
        assert_eq!(err, Defect::CoincidentVertices { a: 6, b: 7 });
    }

    #[test]
    fn vertex_snapped_far_from_its_mesh_position_is_rejected() {
        let mut m = cube();
        m.mesh_verts[0] = Vec3::new(0.0, 0.0, 0.01);
        match check(&m).unwrap_err() {
            Defect::VertexOffMesh { vertex: 0, dist, .. } => assert!((dist - 0.01).abs() < 1e-12),
            other => panic!("expected VertexOffMesh, got {other}"),
        }
    }

    #[test]
    fn arc_on_the_wrong_side_is_rejected() {
        // Replace the bottom face's edge 0->2 (x=0, z=0) by a circle bulging far out of the
        // mesh edge: the curve no longer follows the mesh polyline it replaces.
        let mut m = cube();
        let ei = m.edges.iter().position(|e| e.v0 == 0 && e.v1 == 2).unwrap();
        m.edges[ei].curve = CurveGeom::Circle {
            center: Vec3::new(0.0, 0.5, 0.0),
            axis: Vec3::new(0.0, 0.0, 1.0),
            ref_dir: Vec3::new(0.0, -1.0, 0.0),
            radius: 0.5,
        };
        assert!(matches!(check(&m), Err(Defect::EdgeOffMesh { .. })));
    }

    #[test]
    fn collinear_overlap_is_a_crossing() {
        let mut segs = vec![((0.0, 0.0), (1.0, 0.0)), ((1.0, 0.0), (0.0, 0.0))];
        assert!(segments_cross(&mut segs, 1e-9));
        let mut touching = vec![((0.0, 0.0), (1.0, 0.0)), ((1.0, 0.0), (1.0, 1.0))];
        // A needle triangle's two long edges share an endpoint and are almost collinear.
        let mut needle = vec![((0.0, 0.0), (1.0, 1.0)), ((1.0 + 1e-6, 1.0 + 2e-6), (0.0, 0.0))];
        assert!(!segments_cross(&mut needle, 1e-9));
        assert!(!segments_cross(&mut touching, 1e-9));
        let mut crossing = vec![((0.0, 0.0), (1.0, 1.0)), ((0.0, 1.0), (1.0, 0.0))];
        assert!(segments_cross(&mut crossing, 1e-9));
    }

    #[test]
    fn circle_samples_follow_parametric_direction() {
        let c = CurveGeom::Circle {
            center: Vec3::ZERO,
            axis: Vec3::Z,
            ref_dir: Vec3::X,
            radius: 1.0,
        };
        // From +X to +Y counter-clockwise is a quarter turn; the midpoint is at 45°.
        let pts = sample_edge(&c, Vec3::X, Vec3::new(0.0, 1.0, 0.0), false, 2);
        let mid = pts[pts.len() / 2];
        assert!((mid - Vec3::new(0.5f64.sqrt(), 0.5f64.sqrt(), 0.0)).len() < 1e-9);
        // From +Y to +X is three quarters of a turn through -X.
        let pts = sample_edge(&c, Vec3::new(0.0, 1.0, 0.0), Vec3::X, false, 2);
        let mid = pts[pts.len() / 2];
        assert!((mid - Vec3::new(-(0.5f64.sqrt()), -(0.5f64.sqrt()), 0.0)).len() < 1e-9);
    }

    #[test]
    fn chord_seam_sliver_does_not_fold_when_lifted() {
        // A sliver of a faceted bore: corners `a` and `c` on the cylinder, `b` on the chord between
        // them (a split point a thread left there). Its edges at `b` are facet seams written as
        // straight lines; its long edge is interior. A CAD kernel trims the cylinder along the
        // seams' projections, so the lifted sliver stays on the cylinder; keeping the seams on the
        // chord while the long edge bulges out would fold it across the chord's sagitta.
        let r = 5.0;
        let surf = AnalyticSurface::cylinder(Vec3::ZERO, Vec3::Z, r);
        let theta = std::f64::consts::PI / 16.0;
        let a = Vec3::new(r, 0.0, 0.0);
        let c = Vec3::new(r * theta.cos(), r * theta.sin(), 0.0);
        let b = (a + c) * 0.5 + Vec3::new(0.0, 0.0, 0.01);
        // Outward winding: (c - a) × (b - a) points away from the axis.
        let t = [a, c, b];
        let lift = TriLift {
            corners: t,
            seam: [SeamLift::Free, SeamLift::Chord, SeamLift::Chord],
        };
        // On the cylinder `(p - o)·n = r` for every `o` on the axis, so the lifted volume does not
        // depend on where along the axis it is measured from. A fold is a flat lens across the
        // chord, facing along the axis, whose share grows with that distance.
        let lifted = |o: Vec3| {
            let tet = |p: Vec3, q: Vec3, s: Vec3| (p - o).dot((q - o).cross(s - o)) / 6.0;
            let (coarse, fine, _) = lifted_tri_volumes(&surf, &t, Some(lift), 1.0, &tet);
            (4.0 * fine - coarse) / 3.0
        };
        let dz = 10.0;
        let drift = (lifted(Vec3::new(0.0, 0.0, -dz)) - lifted(Vec3::ZERO)).abs();
        let sagitta = r * (1.0 - (theta / 2.0).cos());
        let lens = (2.0 / 3.0) * (c - a).len() * sagitta;
        assert!(drift < 0.25 * lens * dz / 3.0, "sliver folded: volume drifts by {drift} (lens {lens})");
    }
}
