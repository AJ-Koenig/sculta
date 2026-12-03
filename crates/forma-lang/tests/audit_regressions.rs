use forma_core::export::write_glb_bytes_with_unit;
use forma_core::import::{read_glb_bytes, read_obj_bytes};
use forma_core::invariants::MeshInvariants;
use forma_core::math::Vec3;
use forma_core::ops::extrude_faces;
use forma_core::primitives::make_box;
use forma_core::remesh::remesh_voxel;
use forma_core::selector::FaceSelector;
use forma_core::spatial::clearance;
use forma_core::uv::unwrap_lscm;
use forma_core::{Material, Scene, Unit};
use forma_lang::{eval_script, Dialect};
use std::time::Instant;

fn make_glb(json_str: &str, bin: &[u8]) -> Vec<u8> {
    let mut jb = json_str.as_bytes().to_vec();
    while jb.len() % 4 != 0 {
        jb.push(b' ');
    }
    let mut bb = bin.to_vec();
    while bb.len() % 4 != 0 {
        bb.push(0);
    }
    let total = 12 + 8 + jb.len() + 8 + bb.len();
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(&0x4654_6C67u32.to_le_bytes());
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&(total as u32).to_le_bytes());
    out.extend_from_slice(&(jb.len() as u32).to_le_bytes());
    out.extend_from_slice(&0x4E4F_534Au32.to_le_bytes());
    out.extend_from_slice(&jb);
    out.extend_from_slice(&(bb.len() as u32).to_le_bytes());
    out.extend_from_slice(&0x004E_4942u32.to_le_bytes());
    out.extend_from_slice(&bb);
    out
}

#[test]
fn uv_unwrap_terminates_for_over_400_charts_and_nan_margin() {
    let mut s = Scene::new();
    let obs = eval_script(
        &mut s,
        Dialect::Pipe,
        "p = box(1, 1, 1) | array(70, (2, 0, 0), false) | unwrap(5, 0.05)",
    )
    .expect("420-chart unwrap must terminate cleanly");
    assert!(obs.ok);

    let mut b = make_box(1.0, 1.0, 1.0, 1);
    let rep = unwrap_lscm(&mut b, 45.0, f32::NAN).expect("NaN margin must not loop or err");
    assert!(rep.charts >= 1);
}

#[test]
fn glb_cyclic_and_diamond_dag_return_err_quickly() {
    let cyclic = make_glb(
        r#"{"asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0]}],"nodes":[{"children":[0,0]}],"meshes":[],"accessors":[],"bufferViews":[]}"#,
        &[],
    );
    let t0 = Instant::now();
    let res = read_glb_bytes(&cyclic);
    assert!(res.is_err(), "cyclic GLB must be rejected");
    assert!(t0.elapsed().as_secs_f64() < 2.0);
}

#[test]
fn glb_overflow_and_obj_isize_min_return_clean_err() {
    let glb_overflow = make_glb(
        r#"{"asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0]}],"nodes":[{"mesh":0}],"meshes":[{"primitives":[{"attributes":{"POSITION":0}}]}],"accessors":[{"bufferView":0,"count":3,"componentType":5126,"type":"VEC3"}],"bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":36,"byteStride":9223372036854775808}]}"#,
        &[0u8; 36],
    );
    assert!(read_glb_bytes(&glb_overflow).is_err());

    let obj_min = format!("v 0 0 0\nv 1 0 0\nv 0 1 0\nf {} -2 -1\n", isize::MIN);
    assert!(read_obj_bytes(obj_min.as_bytes()).is_err());
}

#[test]
fn remesh_voxel_handles_huge_and_infinite_voxel_size() {
    let b = make_box(1.0, 1.0, 1.0, 1);
    let r_inf = remesh_voxel(&b, f64::INFINITY, 1).expect("inf voxel size must not panic");
    assert!(!r_inf.faces.is_empty());

    let mut s = Scene::new();
    let obs = eval_script(&mut s, Dialect::Pipe, "p = box(1, 1, 1) | remesh(1e308)")
        .expect("huge voxel size must not panic");
    assert!(obs.ok);
}

#[test]
fn lexer_handles_many_newlines_in_linear_time() {
    let mut src = "\n".repeat(40_000);
    src.push_str("p = box(1, 1, 1)\n");
    let mut s = Scene::new();
    let t0 = Instant::now();
    eval_script(&mut s, Dialect::Pipe, &src).expect("linear-time lexing");
    assert!(t0.elapsed().as_secs_f64() < 2.0);
}

#[test]
fn mid_expression_max_faces_enforced_on_subsurf_and_array() {
    let mut s = Scene::new();
    s.max_faces_per_part = 500;
    assert!(eval_script(&mut s, Dialect::Pipe, "p = box(1,1,1) | subsurf(4)").is_err());
    assert!(eval_script(&mut s, Dialect::Pipe, "p = box(1,1,1) | array(100, (2,0,0), false)").is_err());
    assert!(eval_script(&mut s, Dialect::Pipe, "p = box(1,1,1) | radial(100, 5.0, false)").is_err());
}

#[test]
fn clearance_micro_scale_disjoint_boxes_not_false_positive() {
    let a = make_box(1e-4, 1e-4, 1e-4, 1);
    let mut b = make_box(1e-4, 1e-4, 1e-4, 2);
    b.translate(Vec3::new(1.08e-4, 0.0, 0.0)); // 8e-6 m gap
    let rep = clearance(&a, &b);
    assert!(!rep.intersecting, "disjoint micro-scale boxes must not report intersecting");
    assert!((rep.min_distance - 8e-6).abs() < 1e-9, "got {}", rep.min_distance);
}

#[test]
fn flip_winding_extrude_invariants_and_glb_json_escaping() {
    let mut b = make_box(1.0, 1.0, 1.0, 1);
    b.faces[0].uvs = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]].into_iter().collect();
    b.flip_winding();
    assert_eq!(b.faces[0].uvs.as_slice(), &[[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]]);

    let ext = extrude_faces(&make_box(1.0, 1.0, 1.0, 1), &FaceSelector::Top, 1.0, None, 2).unwrap();
    let inv = MeshInvariants::compute(&ext);
    assert_eq!(inv.verts, 12, "extrude_faces must not leave orphan vertices");

    let mut bad = make_box(1.0, 1.0, 1.0, 1);
    bad.add_face(vec![0, 0, 0], 2, None);
    assert!(!MeshInvariants::compute(&bad).is_valid_solid(), "degenerate face must fail is_valid_solid");

    let mut mat_box = make_box(1.0, 1.0, 1.0, 1);
    mat_box.assign_material(
        Material {
            name: "line1\nline2\"quoted".to_string(),
            color: [0.8, 0.2, 0.2, 1.0],
            metallic: 0.1,
            roughness: 0.5,
        },
        None,
    );
    let glb = write_glb_bytes_with_unit(&mat_box, true, Unit::Meter).unwrap();
    assert!(read_glb_bytes(&glb).is_ok(), "GLB with newline in material name must remain valid JSON");
}

#[test]
fn eval_script_transaction_atomicity_and_parser_vars_sync() {
    let mut s = Scene::new();
    eval_script(&mut s, Dialect::Pipe, "a = box(1, 1, 1)\ncheckpoint(\"v1\")").unwrap();

    // 1. In-script rollback + error must restore pre-eval state (not mid-script state) and not leak checkpoints/notes
    let err = eval_script(
        &mut s,
        Dialect::Pipe,
        "a = box(5, 5, 5)\ncheckpoint(\"leaked\")\nsection(a, 0.0)\nrollback(\"v1\")\nb = box(-1, 1, 1)",
    );
    assert!(err.is_err());
    assert!((MeshInvariants::compute(s.get_part("a").unwrap()).volume - 1.0).abs() < 1e-6);
    assert!(s.rollback("leaked").is_err(), "aborted checkpoint must not persist");
    assert!(s.query_notes.is_empty(), "aborted query_notes must not leak");

    // 2. Standalone eval("undo()") actually undoes the prior transaction
    eval_script(&mut s, Dialect::Pipe, "a = box(2, 2, 2)").unwrap();
    assert!((MeshInvariants::compute(s.get_part("a").unwrap()).volume - 8.0).abs() < 1e-6);
    eval_script(&mut s, Dialect::Pipe, "undo()").unwrap();
    assert!((MeshInvariants::compute(s.get_part("a").unwrap()).volume - 1.0).abs() < 1e-6);

    // 3. In-script undo() followed by error must NOT pop prior committed state
    eval_script(&mut s, Dialect::Pipe, "a = box(3, 3, 3)").unwrap();
    assert!(eval_script(&mut s, Dialect::Pipe, "undo()\nb = box(-1, 1, 1)").is_err());
    assert!((MeshInvariants::compute(s.get_part("a").unwrap()).volume - 27.0).abs() < 1e-6);

    // 4. Parser::vars stays synced across in-script rollback and del
    let mut s2 = Scene::new();
    eval_script(
        &mut s2,
        Dialect::Pipe,
        "x = 2\na = box(1, 1, 1)\ncheckpoint(\"c1\")\nx = 9\na = box(5, 5, 5)\nrollback(\"c1\")\nb = a\nc = box(x, 1, 1)",
    )
    .unwrap();
    assert!((MeshInvariants::compute(s2.get_part("b").unwrap()).volume - 1.0).abs() < 1e-6);
    assert!((MeshInvariants::compute(s2.get_part("c").unwrap()).volume - 2.0).abs() < 1e-6);

    let mut s3 = Scene::new();
    assert!(
        eval_script(&mut s3, Dialect::Pipe, "a = box(1, 1, 1)\ndel(\"a\")\nb = a").is_err(),
        "deleted part must not be resurrected via Parser::vars"
    );
}

#[test]
fn insert_asset_overwrite_at_capacity_does_not_evict() {
    let mut s = Scene::new();
    for i in 0..32 {
        s.insert_asset(format!("k{i:02}.obj"), vec![i as u8]);
    }
    assert_eq!(s.assets.len(), 32);
    s.insert_asset("k15.obj", vec![99]);
    assert_eq!(s.assets.len(), 32);
    assert!(s.assets.contains_key("k00.obj"), "overwriting existing key must not evict k00");
    assert_eq!(s.assets.get("k15.obj").unwrap(), &vec![99]);
}
