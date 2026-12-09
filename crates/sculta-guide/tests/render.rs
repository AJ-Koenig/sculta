use sculta_core::primitives::make_box;
use sculta_core::{Material, PolyMesh};
use sculta_guide::{
    render_pass_rgba, render_png, render_rgba, Camera, GuideScene, GuideStyle, Pass,
};

const W: usize = 96;

/// An orthographic camera looking at the origin from (+x, -y, +z).
fn iso_camera(ortho_height: f64) -> Camera {
    Camera {
        eye: [3.0, -3.0, 3.0],
        target: [0.0, 0.0, 0.0],
        up: [0.0, 0.0, 1.0],
        width: W,
        height: W,
        ortho_height: Some(ortho_height),
        fov_y_degrees: None,
    }
}

fn front_camera() -> Camera {
    Camera {
        eye: [0.0, -5.0, 0.0],
        up: [0.0, 0.0, 1.0],
        ..iso_camera(3.0)
    }
}

fn boxed(size: [f64; 3], at: [f64; 3], name: &str, color: [f32; 3]) -> PolyMesh {
    let mut m = make_box(size[0], size[1], size[2], 0);
    for v in &mut m.verts {
        v.x += at[0];
        v.y += at[1];
        v.z += at[2];
    }
    let mat = Material {
        name: name.into(),
        color: [color[0], color[1], color[2], 1.0],
        ..Material::default()
    };
    m.assign_material(mat, None);
    m
}

fn px(img: &[u8], x: usize, y: usize) -> [u8; 4] {
    let i = (y * W + x) * 4;
    [img[i], img[i + 1], img[i + 2], img[i + 3]]
}

/// Opaque pixels darker than any band of a light-grey surface: line ink.
fn ink(img: &[u8]) -> usize {
    img.chunks_exact(4)
        .filter(|p| p[3] > 200 && p[0] < 60 && p[1] < 60 && p[2] < 60)
        .count()
}

#[test]
fn a_box_is_drawn_in_bands_with_outlines_on_a_transparent_film() {
    let scene = GuideScene::from_poly_mesh(&boxed([1.0; 3], [0.0; 3], "grey", [0.8, 0.8, 0.8]));
    let img = render_rgba(&scene, &iso_camera(2.5), &GuideStyle::default()).unwrap();
    assert_eq!(img.len(), W * W * 4);
    assert_eq!(px(&img, 2, 2)[3], 0, "the background is transparent");
    assert_eq!(px(&img, W / 2, W / 2)[3], 255, "the box is opaque");
    assert!(
        ink(&img) > 200,
        "silhouette and crease lines: {} px",
        ink(&img)
    );
    // three faces seen at different angles to the light: more than one band
    let mut colours: Vec<[u8; 4]> = img
        .chunks_exact(4)
        .filter(|p| p[3] == 255 && p[0] > 100)
        .map(|p| [p[0], p[1], p[2], p[3]])
        .collect();
    colours.sort_unstable();
    colours.dedup();
    assert!(colours.len() >= 2, "bands: {colours:?}");
}

#[test]
fn a_png_has_an_rgba_header() {
    let scene = GuideScene::from_poly_mesh(&boxed([1.0; 3], [0.0; 3], "grey", [0.8, 0.8, 0.8]));
    let png = render_png(&scene, &iso_camera(2.5), &GuideStyle::default()).unwrap();
    assert_eq!(&png[..8], &[137, 80, 78, 71, 13, 10, 26, 10]);
    assert_eq!(&png[12..16], b"IHDR");
    assert_eq!(
        u32::from_be_bytes([png[16], png[17], png[18], png[19]]),
        W as u32
    );
    assert_eq!(png[25], 6, "colour type RGBA");
}

#[test]
fn a_holdout_cuts_a_hole_and_hides_what_is_behind_it() {
    // a wide plate behind, a small box in front of its centre
    let mut mesh = boxed([2.0, 0.2, 2.0], [0.0, 1.0, 0.0], "plate", [0.8, 0.8, 0.8]);
    mesh.append_mesh(&boxed(
        [0.6, 0.2, 0.6],
        [0.0, 0.0, 0.0],
        "xray",
        [0.5, 0.5, 0.5],
    ));
    let scene = GuideScene::from_poly_mesh(&mesh);
    let cam = front_camera();
    let style = GuideStyle::default();
    let both = render_rgba(&scene, &cam, &style).unwrap();
    assert_eq!(px(&both, W / 2, W / 2)[3], 255);
    let pass = Pass {
        holdout: vec!["xray".into()],
        ..Pass::default()
    };
    let cut = render_pass_rgba(&scene, &cam, &style, &pass).unwrap();
    assert_eq!(
        px(&cut, W / 2, W / 2)[3],
        0,
        "the holdout leaves the film transparent"
    );
    assert_eq!(
        px(&cut, W / 2 + 25, W / 2)[3],
        255,
        "the plate around it is drawn"
    );
    // the box's outline (its left side, x = -0.3, about 9.6 px left of the centre) is drawn without the
    // holdout and left out with it
    let is_line =
        |img: &[u8], y: usize| px(img, W / 2 - 10, y)[3] > 200 && px(img, W / 2 - 10, y)[0] < 60;
    let rows = W / 2 - 6..W / 2 + 6;
    assert_eq!(
        rows.clone().filter(|&y| is_line(&both, y)).count(),
        12,
        "the box's outline"
    );
    assert_eq!(
        rows.filter(|&y| is_line(&cut, y)).count(),
        0,
        "no outline on the holdout"
    );
}

#[test]
fn passes_pick_objects_by_name_or_group() {
    let mut mesh = boxed([1.0; 3], [-1.0, 0.0, 0.0], "left", [0.8, 0.8, 0.8]);
    mesh.append_mesh(&boxed([1.0; 3], [1.0, 0.0, 0.0], "right", [0.8, 0.8, 0.8]));
    let mut scene = GuideScene::from_poly_mesh(&mesh);
    for o in &mut scene.objects {
        o.group = Some(if o.name == "left" {
            "parts".into()
        } else {
            "arrows".into()
        });
    }
    let cam = front_camera();
    let style = GuideStyle::default();
    let left_x = W / 2 - 32;
    let right_x = W / 2 + 32;
    let only_parts = Pass {
        include: Some(vec!["parts".into()]),
        ..Pass::default()
    };
    let img = render_pass_rgba(&scene, &cam, &style, &only_parts).unwrap();
    assert_eq!(px(&img, left_x, W / 2)[3], 255);
    assert_eq!(
        px(&img, right_x, W / 2)[3],
        0,
        "the other group is left out"
    );
    let by_name = Pass {
        include: Some(vec!["right".into()]),
        no_lines: vec!["right".into()],
        ..Pass::default()
    };
    let img = render_pass_rgba(&scene, &cam, &style, &by_name).unwrap();
    assert_eq!(px(&img, left_x, W / 2)[3], 0);
    assert_eq!(px(&img, right_x, W / 2)[3], 255);
    assert_eq!(ink(&img), 0, "no lines on an object in no_lines");
}

#[test]
fn a_scene_file_places_one_obj_mesh_many_times() {
    let dir = std::env::temp_dir().join(format!("sculta-guide-test-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    // a unit square in the xz plane facing -y, with corner normals
    let obj = "v -0.5 0 -0.5\nv 0.5 0 -0.5\nv 0.5 0 0.5\nv -0.5 0 0.5\nvn 0 -1 0\nf 1//1 2//1 3//1 4//1\n";
    std::fs::write(dir.join("square.obj"), obj).unwrap();
    let json = r#"{
        "meshes": ["square.obj"],
        "objects": [
            {"name": "a", "mesh": 0, "matrix": [1,0,0,-0.8, 0,1,0,0, 0,0,1,0, 0,0,0,1], "look": {"flat": [1, 0, 0]}},
            {"name": "b", "group": "g", "mesh": 0, "matrix": [1,0,0,0.8, 0,1,0,0, 0,0,1,0, 0,0,0,1]}
        ]
    }"#;
    std::fs::write(dir.join("scene.json"), json).unwrap();
    let scene = GuideScene::from_json_file(&dir.join("scene.json")).unwrap();
    std::fs::remove_dir_all(&dir).ok();
    assert_eq!(
        (scene.objects.len(), scene.tris.len(), scene.verts.len()),
        (2, 4, 8)
    );
    let img = render_rgba(&scene, &front_camera(), &GuideStyle::default()).unwrap();
    let a = px(&img, W / 2 - 26, W / 2);
    assert_eq!(a, [255, 0, 0, 255], "a flat look is drawn unshaded");
    assert_eq!(px(&img, W / 2 + 26, W / 2)[3], 255);
    assert_eq!(px(&img, W / 2, W / 2)[3], 0, "the squares are apart");
    // a square seen face-on has its border drawn
    assert!(ink(&img) > 100);
}

#[test]
fn faces_of_one_object_take_their_own_looks_and_images() {
    let dir = std::env::temp_dir().join(format!("sculta-guide-looks-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    // one square, its two triangles under two materials, with texture coordinates
    let obj = "v -0.5 0 -0.5\nv 0.5 0 -0.5\nv 0.5 0 0.5\nv -0.5 0 0.5\nvt 0 0\nvt 1 0\nvt 1 1\nvt 0 1\nvn 0 -1 0\n\
               usemtl s0\nf 1/1/1 2/2/1 3/3/1\nusemtl s1\nf 1/1/1 3/3/1 4/4/1\n";
    std::fs::write(dir.join("square.obj"), obj).unwrap();
    // a 2 x 1 image: red on the left, blue on the right
    std::fs::write(dir.join("rb.ppm"), b"P6 2 1 255\n\xff\x00\x00\x00\x00\xff").unwrap();
    let json = r#"{
        "meshes": ["square.obj"],
        "objects": [
            {"name": "two", "mesh": 0, "matrix": [1,0,0,-0.8, 0,1,0,0, 0,0,1,0, 0,0,0,1],
             "looks": {"s0": {"flat": [1, 0, 0]}, "s1": {"flat": [0, 0, 1]}}},
            {"name": "img", "mesh": 0, "matrix": [1,0,0,0.8, 0,1,0,0, 0,0,1,0, 0,0,0,1],
             "look": {"flat": [1, 1, 1], "texture": "rb.ppm"}}
        ]
    }"#;
    std::fs::write(dir.join("scene.json"), json).unwrap();
    let scene = GuideScene::from_json_file(&dir.join("scene.json")).unwrap();
    let bad =
        r#"{"meshes": ["square.obj"], "objects": [{"name": "x", "mesh": 0, "looks": {"s9": {}}}]}"#;
    let err = GuideScene::from_json_str(bad, &dir).err().unwrap();
    std::fs::remove_dir_all(&dir).ok();
    assert!(err.contains("s9"), "{err}");
    assert_eq!((scene.looks.len(), scene.textures.len()), (4, 1));
    let img = render_rgba(&scene, &front_camera(), &GuideStyle::default()).unwrap();
    // the left square: red below its diagonal, blue above, and no line between them
    let c = W / 2 - 26;
    assert_eq!(px(&img, c + 8, W / 2 + 8), [255, 0, 0, 255]);
    assert_eq!(px(&img, c - 8, W / 2 - 8), [0, 0, 255, 255]);
    for y in W / 2 - 10..W / 2 + 10 {
        for x in c - 10..c + 10 {
            let p = px(&img, x, y);
            assert!(
                p[0].max(p[2]) > 100,
                "no line inside the square: {p:?} at {x}, {y}"
            );
        }
    }
    // the right square: the image, red on the left, blue on the right
    let (l, r) = (
        px(&img, W / 2 + 26 - 8, W / 2),
        px(&img, W / 2 + 26 + 8, W / 2),
    );
    assert!(
        l[0] > l[2] + 40 && r[2] > r[0] + 40,
        "left {l:?}, right {r:?}"
    );
}

#[test]
fn styles_reject_unknown_fields_and_read_options() {
    let style: GuideStyle = serde_json::from_str(
        r#"{"line_ends": "tapered", "mitre_joins": false, "passes": [{"out": "a.png"}]}"#,
    )
    .unwrap();
    assert_eq!(style.line_ends, sculta_guide::LineEnds::Tapered);
    assert!(!style.mitre_joins && style.passes.len() == 1);
    assert!(serde_json::from_str::<GuideStyle>(r#"{"lines": 2}"#).is_err());
}

#[test]
fn line_end_options_change_only_line_ends() {
    let scene = GuideScene::from_poly_mesh(&boxed([1.0; 3], [0.0; 3], "grey", [0.8, 0.8, 0.8]));
    let cam = iso_camera(2.5);
    let base = render_rgba(&scene, &cam, &GuideStyle::default()).unwrap();
    for style in [
        GuideStyle {
            line_ends: sculta_guide::LineEnds::Tapered,
            ..GuideStyle::default()
        },
        GuideStyle {
            mitre_joins: false,
            ..GuideStyle::default()
        },
    ] {
        let img = render_rgba(&scene, &cam, &style).unwrap();
        let changed = base
            .chunks_exact(4)
            .zip(img.chunks_exact(4))
            .filter(|(a, b)| a != b)
            .count();
        assert!(changed < 150, "{changed} pixels changed");
    }
}

#[test]
fn bad_cameras_are_refused() {
    let scene = GuideScene::from_poly_mesh(&boxed([1.0; 3], [0.0; 3], "grey", [0.8, 0.8, 0.8]));
    let style = GuideStyle::default();
    assert!(render_rgba(
        &scene,
        &Camera {
            width: 0,
            ..iso_camera(2.0)
        },
        &style
    )
    .is_err());
    assert!(render_rgba(
        &scene,
        &Camera {
            ortho_height: None,
            ..iso_camera(2.0)
        },
        &style
    )
    .is_err());
    assert!(render_rgba(
        &scene,
        &Camera {
            up: [1.0, -1.0, 1.0],
            ..iso_camera(2.0)
        },
        &style
    )
    .is_err());
}
