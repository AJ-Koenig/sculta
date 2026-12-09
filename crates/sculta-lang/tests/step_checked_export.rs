//! Checked STEP export: the analytic B-Rep is validated before it is written. A defect the check
//! localizes demotes only the faces involved to planar facets; any other failure writes the whole
//! solid faceted with a reason. The outcome is stamped into the file header (`sculta-check`).
//! Fixtures from sculta#358: a threaded hex nut (must lift), a 45° bent flange whose sliver face
//! is demoted, and a bent flange from the seeded STEP corpus (`p00027`) that must fall back.
use sculta_core::{Scene, StepMode, StepStamp};
use sculta_lang::{eval_script, Dialect};

const NUT: &str = r#"units("mm")
_cutter = thread(3.43325, 4.2, 1.25, 7.2) | move(0, 0, -1.25) | add(cyl(3.44325, 9, segs=64, z0=-1.25))
part = cyl(7.5, 6.5, segs=6, z0=0) | cut(_cutter)
"#;

const BEND: &str = r#"units("mm")
_base = box(80, 33.561, 1.5, z0=0) | move(40, 18.023, 0)
_front = extrude2d([(-0.02, 0), (0, 0), (0.392, 0.026), (0.776, 0.102), (1.148, 0.228), (1.5, 0.402), (1.826, 0.62), (2.121, 0.879), (11.849, 10.607), (10.789, 11.667), (1.061, 1.939), (0.913, 1.81), (0.75, 1.701), (0.574, 1.614), (0.388, 1.551), (0.196, 1.513), (0, 1.5), (-0.02, 1.5)], -80, 0) | rot(90, 0, 0) | rot(0, 0, 270) | move(0, 1.243, 0)
part = _base | add(_front)
"#;

/// Thread nuts from `bench/step_corpus.py` (seed 358, programs 42 and 58). Where the thread leaves
/// the faceted bore at the top or bottom face, its split points sit on polygon chords, inside the
/// exact bore circle; the bore/face edges ending there must still lift to analytic curves.
const CORPUS_NUTS: [&str; 2] = [
    r#"units("mm")
_cutter = thread(6.636, 7.476, 1.401, 5.578) | move(0, 0, -1.401) | add(cyl(6.646, 9.95, segs=32, z0=-1.401))
part = cyl(13.72, 5.746, segs=6, z0=0) | cut(_cutter)
"#,
    r#"units("mm")
_cutter = thread(4.625, 5.369, 1.239, 6.787) | move(0, 0, -1.239) | add(cyl(4.635, 10.91, segs=32, z0=-1.239))
part = cyl(8.725, 7.191, segs=6, z0=0) | cut(_cutter)
"#,
];

/// `bench/step_corpus.py --show 27`: an untagged facet is degenerate, which no face demotion can
/// repair, so the whole solid falls back.
const BEND_FALLBACK: &str = r#"units("mm")
_base = box(34.35, 38.33, 1.144, z0=0) | move(17.18, 20.8701, 0)
_front = extrude2d([(-0.0200, 0.0000), (0.0000, 0.0000), (0.1968, 0.0107), (0.3913, 0.0427), (0.5812, 0.0956), (0.7642, 0.1688), (0.9382, 0.2614), (17.7673, 10.4277), (17.1758, 11.4068), (0.3468, 1.2405), (0.2825, 1.2062), (0.2148, 1.1792), (0.1446, 1.1596), (0.0728, 1.1478), (0.0000, 1.1438), (-0.0200, 1.1438)], -34.35, 0) | rot(90, 0, 0) | rot(0, 0, 270) | move(0, 1.707, 0)
part = _base | add(_front)
"#;

fn run(src: &str) -> Scene {
    let mut s = Scene::new();
    eval_script(&mut s, Dialect::Pipe, src).expect("script evaluates");
    s
}

fn export_part(scene: &mut Scene, mode: StepMode) -> Result<Vec<u8>, String> {
    scene.export_settings.step = mode;
    let mesh = scene.merged_mesh(Some("part")).map_err(|e| e.to_string())?;
    scene.export_mesh_bytes(&mesh, "step")
}

fn stamp(bytes: &[u8]) -> StepStamp {
    StepStamp::parse(bytes).expect("STEP header carries a sculta-check stamp")
}

fn count(bytes: &[u8], entity: &str) -> usize {
    String::from_utf8_lossy(bytes).matches(entity).count()
}

#[test]
fn issue358_threaded_nut_lifts_to_checked_analytic_brep() {
    let mut scene = run(NUT);
    let bytes = export_part(&mut scene, StepMode::Auto).expect("auto export");
    let st = stamp(&bytes);
    assert_eq!(st.mode, "auto");
    assert_eq!((st.analytic_solids, st.solids, st.downgrades), (1, 1, 0), "{st:?}");
    assert!(st.fallback.is_none(), "{st:?}");
    assert_eq!(st.demoted, 0, "{st:?}");
    assert!(st.summary_line().is_none());
    assert!(st.analytic_faces >= 9, "bore and flats lift: {st:?}");
    assert!(count(&bytes, "CYLINDRICAL_SURFACE(") >= 1);
    // The B-Rep volume estimate agrees with the mesh within the stamped chord bound.
    assert!(
        (st.vol_brep - st.vol_mesh).abs() <= st.vol_bound,
        "brep {} mesh {} bound {}",
        st.vol_brep,
        st.vol_mesh,
        st.vol_bound
    );
}

#[test]
fn thread_nuts_with_bore_corners_on_chords_lift() {
    for src in CORPUS_NUTS {
        let mut scene = run(src);
        let bytes = export_part(&mut scene, StepMode::Auto).expect("auto export");
        let st = stamp(&bytes);
        assert_eq!((st.analytic_solids, st.solids, st.downgrades), (1, 1, 0), "{st:?}");
        assert!(st.fallback.is_none(), "{st:?}");
        assert_eq!(st.demoted, 0, "the bore edges lift without demoting a face: {st:?}");
        // The exact bore is wider than the mesh's inscribed polygon: the B-Rep holds less.
        assert!(st.vol_brep < st.vol_mesh && st.vol_mesh - st.vol_brep <= st.vol_bound, "{st:?}");
    }
}

#[test]
fn issue358_bent_flange_demotes_only_its_sliver_face() {
    // sculta#358: a 0.0005 mm sliver face collapsed when its corners snapped together. The check
    // localizes the defect to that one planar face, which is demoted to an untagged facet at its
    // exact mesh positions; every other face of the solid stays analytic.
    let mut scene = run(BEND);
    let bytes = export_part(&mut scene, StepMode::Auto).expect("auto export");
    let st = stamp(&bytes);
    assert_eq!((st.analytic_solids, st.solids, st.downgrades, st.demoted), (1, 1, 0, 1), "{st:?}");
    assert!(st.fallback.is_none(), "{st:?}");
    assert_eq!(st.analytic_faces + 1, st.faces, "only the bad face is a facet: {st:?}");
    assert!(st.analytic_faces >= 12, "{st:?}");
    // The bend's arcs are polygonal in the source, so its faces are all planes.
    assert!(count(&bytes, "PLANE(") >= st.faces);
    assert_eq!(
        st.summary_line().as_deref(),
        Some("step: 1 face demoted to planar facets; the rest is analytic B-Rep")
    );
    assert_eq!(count(&bytes, "MANIFOLD_SOLID_BREP("), 1);
    assert!(
        (st.vol_brep - st.vol_mesh).abs() <= st.vol_bound,
        "brep {} mesh {} bound {}",
        st.vol_brep,
        st.vol_mesh,
        st.vol_bound
    );
    assert!((st.vol_mesh - 5888.567).abs() < 0.06, "vol {}", st.vol_mesh);
}

#[test]
fn unlocalized_failure_falls_back_to_faceted_with_a_reason() {
    let mut scene = run(BEND_FALLBACK);
    let bytes = export_part(&mut scene, StepMode::Auto).expect("auto export never fails on a downgrade");
    let st = stamp(&bytes);
    assert_eq!((st.analytic_solids, st.solids, st.downgrades, st.demoted), (0, 1, 1, 0), "{st:?}");
    let reason = st.fallback.clone().expect("downgrade names its reason");
    // Single-part exports keep the historical solid name `sculta_solid`.
    assert!(reason.starts_with("sculta_solid: lift failed: "), "{reason}");
    let line = st.summary_line().expect("a downgrade produces a notice");
    assert!(line.contains("1 of 1 solids") && line.contains("faceted"), "{line}");
    // Faceted output is planar only, and its volume is the mesh volume.
    assert_eq!(count(&bytes, "CYLINDRICAL_SURFACE("), 0);
    assert_eq!(count(&bytes, "B_SPLINE_CURVE"), 0);
    assert_eq!(st.analytic_faces, 0);
    assert!((st.vol_brep - st.vol_mesh).abs() <= 1e-9 * st.vol_mesh.abs());
}

#[test]
fn strict_mode_refuses_a_downgrade_and_passes_a_clean_lift() {
    let mut fallback = run(BEND_FALLBACK);
    let err = export_part(&mut fallback, StepMode::Strict).expect_err("strict must not write a faceted fallback");
    assert!(err.contains("part"), "{err}");
    // Demoting a face is a partial fallback, so strict refuses it too.
    let mut bend = run(BEND);
    let err = export_part(&mut bend, StepMode::Strict).expect_err("strict must not demote faces");
    assert!(err.contains("check failed"), "{err}");

    let mut nut = run(NUT);
    let bytes = export_part(&mut nut, StepMode::Strict).expect("clean lift passes strict");
    assert_eq!(stamp(&bytes).mode, "strict");
}

#[test]
fn faceted_mode_is_requested_not_a_downgrade() {
    let mut scene = run(NUT);
    let bytes = export_part(&mut scene, StepMode::Faceted).expect("faceted export");
    let st = stamp(&bytes);
    assert_eq!(st.mode, "faceted");
    assert_eq!((st.analytic_solids, st.solids, st.downgrades), (0, 1, 0), "{st:?}");
    assert!(st.summary_line().is_none(), "a requested facet export is not reported as a fallback");
    assert_eq!(count(&bytes, "CYLINDRICAL_SURFACE("), 0);
}

#[test]
fn scene_export_falls_back_and_demotes_per_solid() {
    let body = |src: &str| src.trim_start_matches("units(\"mm\")\n").to_owned();
    let src = format!(
        "{NUT}nut = part\ndel(\"part\")\n{}flange = part\ndel(\"part\")\n{}bad = part\ndel(\"part\")\n",
        body(BEND),
        body(BEND_FALLBACK)
    );
    let scene = run(&src);
    let bytes = scene.export_scene_bytes("step").expect("scene export");
    let st = stamp(&bytes);
    assert_eq!((st.analytic_solids, st.solids, st.downgrades, st.demoted), (2, 3, 1, 1), "{st:?}");
    assert!(st.fallback.as_deref().is_some_and(|f| f.starts_with("bad: ")), "{st:?}");
    let line = st.summary_line().expect("notice");
    assert!(line.contains("1 of 3 solids") && line.ends_with("; 1 face demoted to planar facets"), "{line}");
    // The nut's analytic geometry survives the other parts' demotion and fallback.
    assert!(count(&bytes, "CYLINDRICAL_SURFACE(") >= 1);
    assert_eq!(count(&bytes, "MANIFOLD_SOLID_BREP("), 3);
}

#[test]
fn step_mode_does_not_touch_mesh_formats() {
    let mut scene = run(BEND);
    let mesh = scene.merged_mesh(Some("part")).expect("part");
    for ext in ["stl", "3mf", "obj"] {
        scene.export_settings.step = StepMode::Auto;
        let auto = scene.export_mesh_bytes(&mesh, ext).expect("export");
        scene.export_settings.step = StepMode::Strict;
        let strict = scene.export_mesh_bytes(&mesh, ext).expect("strict mode only affects STEP");
        assert_eq!(auto, strict, "{ext} bytes depend on the STEP mode");
    }
}
