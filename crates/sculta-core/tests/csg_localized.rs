//! Stress tests for long boolean chains on a growing part, the case the localized boolean and
//! the incremental self-intersection certificate serve: every intermediate result must be a
//! closed 2-manifold with the exact volume, and a certified result must pass the full
//! self-intersection check from scratch.

use sculta_core::boolean::{boolean_batch, boolean_op, check_self_intersections, BoolOp, OverlapCheck};
use sculta_core::invariants::MeshInvariants;
use sculta_core::math::Vec3;
use sculta_core::mesh::PolyMesh;
use sculta_core::primitives::{make_box, make_cylinder};
use std::f64::consts::PI;

/// Deterministic xorshift stream in `[0, 1)`.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
}

fn ngon_area(r: f64, segs: usize) -> f64 {
    0.5 * segs as f64 * r * r * (2.0 * PI / segs as f64).sin()
}

fn rod(r: f64, h: f64, segs: usize, at: Vec3, spin_deg: f64) -> PolyMesh {
    let mut c = make_cylinder(r, h, segs, 0);
    c.rotate_deg(0.0, 0.0, spin_deg);
    c.translate(at);
    c
}

/// The same geometry without the cached self-intersection certificate.
fn uncertified(m: &PolyMesh) -> PolyMesh {
    let mut out = PolyMesh::new();
    out.verts = m.verts.clone();
    out.faces = m.faces.clone();
    out
}

fn assert_closed(m: &PolyMesh, what: &str) -> MeshInvariants {
    let inv = MeshInvariants::compute(m);
    assert!(
        inv.watertight && inv.non_manifold_edges == 0 && inv.non_manifold_verts == 0 && inv.boundary_edges == 0,
        "{what}: not a closed manifold: WT={} NM={} NMV={} B={}",
        inv.watertight,
        inv.non_manifold_edges,
        inv.non_manifold_verts,
        inv.boundary_edges
    );
    assert!(inv.consistent_winding, "{what}: inconsistent winding");
    inv
}

fn assert_no_self_intersections(m: &PolyMesh, what: &str) {
    assert_eq!(check_self_intersections(&uncertified(m), u64::MAX), OverlapCheck::Clear, "{what}: self-intersects");
}

#[test]
fn sequential_holes_keep_exact_volume_and_genus() {
    let (sx, sy, sz) = (10.0, 6.0, 0.5);
    let mut part = make_box(sx, sy, sz, 0);
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    let (r, segs) = (0.12, 24);
    let mut holes = 0usize;
    for i in 0..12 {
        for j in 0..5 {
            if (i * 5 + j) % 3 == 1 {
                continue; // leave gaps so later holes land next to long fan slivers
            }
            let x = -4.4 + 0.8 * i as f64 + 0.2 * (rng.next() - 0.5);
            let y = -2.4 + 1.2 * j as f64 + 0.2 * (rng.next() - 0.5);
            let tool = rod(r, 1.0, segs, Vec3::new(x, y, 0.0), 360.0 * rng.next());
            part = boolean_op(&part, &tool, BoolOp::Difference, None, holes as u32 + 1).expect("cut");
            holes += 1;
            let inv = assert_closed(&part, &format!("after hole {holes}"));
            let want = sx * sy * sz - holes as f64 * ngon_area(r, segs) * sz;
            assert!((inv.volume - want).abs() <= 1e-8 * want, "after hole {holes}: volume {} != {want}", inv.volume);
            assert_eq!(inv.genus, holes as i64, "after hole {holes}");
            if holes % 10 == 0 {
                assert_no_self_intersections(&part, &format!("after hole {holes}"));
            }
        }
    }
    assert_no_self_intersections(&part, "final");
}

/// Random overlapping cuts, some breaking through the plate's edges and some tilted, applied in
/// two orders: both results must be closed, free of self-intersections and agree in volume (to
/// 1e-6: near-coincident tool faces are snapped within the kernel's tolerances, so the two orders
/// can differ by round-off-sized slivers, while a dropped or extra feature shows up near 1e-3).
fn overlapping_cuts_case(seed: u64) {
    let base = make_box(8.0, 5.0, 1.0, 0);
    let mut rng = Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
    for _ in 0..4 {
        rng.next();
    }
    let mut tools: Vec<PolyMesh> = Vec::new();
    for k in 0..24 {
        let at = Vec3::new(8.4 * (rng.next() - 0.5), 5.4 * (rng.next() - 0.5), 0.6 * (rng.next() - 0.5));
        let tilt = if k % 5 == 4 { 25.0 * (rng.next() - 0.5) } else { 0.0 };
        let mut t = if k % 3 == 0 {
            make_box(0.3 + 0.5 * rng.next(), 0.2 + 0.4 * rng.next(), 0.7, 0)
        } else {
            make_cylinder(0.1 + 0.25 * rng.next(), 0.8, 12 + (k % 4) * 6, 0)
        };
        t.rotate_deg(tilt, 0.5 * tilt, 360.0 * rng.next());
        t.translate(at);
        tools.push(t);
    }
    let run = |order: &mut dyn Iterator<Item = &PolyMesh>| {
        let mut part = base.clone();
        for (i, t) in order.enumerate() {
            part = boolean_op(&part, t, BoolOp::Difference, None, i as u32 + 1).expect("cut");
            assert_closed(&part, &format!("seed {seed}: cut {i}"));
        }
        part
    };
    let fwd = run(&mut tools.iter());
    let rev = run(&mut tools.iter().rev());
    let (a, b) = (assert_closed(&fwd, "forward"), assert_closed(&rev, "reverse"));
    assert!((a.volume - b.volume).abs() <= 1e-6 * a.volume, "seed {seed}: volume {} vs {}", a.volume, b.volume);
    assert_eq!(a.genus, b.genus, "seed {seed}");
    assert_eq!(a.components, b.components, "seed {seed}");
    assert_no_self_intersections(&fwd, &format!("seed {seed}: forward"));
    assert_no_self_intersections(&rev, &format!("seed {seed}: reverse"));
}

/// Two seeds by default; `SCULTA_CSG_FUZZ=<n>` runs `n` more.
#[test]
fn overlapping_and_edge_cuts_commute() {
    let extra: u64 = std::env::var("SCULTA_CSG_FUZZ").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
    for seed in 1..=2 + extra {
        overlapping_cuts_case(seed);
    }
}

#[test]
fn sequential_bosses_union_volume() {
    let (sx, sy, sz) = (6.0, 4.0, 0.5);
    let mut part = make_box(sx, sy, sz, 0);
    let (r, h, segs) = (0.15, 0.6, 16);
    let mut n = 0usize;
    for i in 0..6 {
        for j in 0..4 {
            // Half the boss is buried in the plate, half stands above its top face.
            let at = Vec3::new(-2.5 + 1.0 * i as f64, -1.5 + 1.0 * j as f64, sz / 2.0);
            part = boolean_op(&part, &rod(r, h, segs, at, 7.0 * n as f64), BoolOp::Union, None, n as u32 + 1)
                .expect("union");
            n += 1;
            let inv = assert_closed(&part, &format!("after boss {n}"));
            let want = sx * sy * sz + n as f64 * ngon_area(r, segs) * (h / 2.0);
            assert!((inv.volume - want).abs() <= 1e-8 * want, "after boss {n}: volume {} != {want}", inv.volume);
            assert_eq!(inv.genus, 0);
        }
    }
    assert_no_self_intersections(&part, "final");
}

#[test]
fn batch_cut_matches_sequential_cuts() {
    let base = make_box(10.0, 6.0, 0.5, 0);
    let pts: Vec<Vec3> = (0..30)
        .map(|i| Vec3::new(-4.5 + (i % 10) as f64, -2.0 + 2.0 * (i / 10) as f64, 0.0))
        .collect();
    let tools: Vec<PolyMesh> = pts.iter().map(|&p| rod(0.2, 1.0, 20, p, 0.0)).collect();
    let batch = boolean_batch(&base, &tools, BoolOp::Difference, None, 1).expect("batch");
    let mut seq = base;
    for (i, t) in tools.iter().enumerate() {
        seq = boolean_op(&seq, t, BoolOp::Difference, None, i as u32 + 1).expect("cut");
    }
    let (a, b) = (assert_closed(&batch, "batch"), assert_closed(&seq, "sequential"));
    let want = 10.0 * 6.0 * 0.5 - 30.0 * ngon_area(0.2, 20) * 0.5;
    assert!((a.volume - want).abs() <= 1e-8 * want, "batch volume {} != {want}", a.volume);
    assert!((b.volume - want).abs() <= 1e-8 * want, "sequential volume {} != {want}", b.volume);
    assert_eq!((a.genus, b.genus), (30, 30));
    assert_no_self_intersections(&batch, "batch");
    assert_no_self_intersections(&seq, "sequential");
}
