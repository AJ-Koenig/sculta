//! Generates genuine 3D studio renders and UV1/benchmark data from `forma-gamedev`
//! into a target output directory for release visuals.
//!
//! Usage:
//! `cargo run --release -p forma-gamedev --example release_showcase -- <out_dir>`

use forma_core::render::render_view_png;
use forma_core::{Material, PolyMesh, Scene};
use forma_gamedev::{
    bake_pbr_maps, bake_vertex_colors, compile_game_scene, generate_colliders,
    generate_lightmap_uv1, generate_lod_chain, merge_parts_non_boolean, AoMode, BakeOptions,
    ColliderKind, CompileOptions, GameEngine, LodOptions, SocketSpec, Uv0Mode,
};
use forma_lang::{eval_script, Dialect};
use serde_json::json;
use std::path::PathBuf;

/// Colorize each face of a mesh with its average baked linear `COLOR_0` (converted back to display
/// sRGB) so the studio renderer displays the genuine raycast Ambient Occlusion & toon shading!
fn mesh_with_baked_face_colors(mesh: &PolyMesh, bake: &BakeOptions) -> PolyMesh {
    let face_cols = bake_vertex_colors(mesh, bake);
    let mut out = mesh.clone();
    out.materials.clear();
    let lin_to_srgb = |c: f32| -> f32 {
        let c = c.clamp(0.0, 1.0);
        if c <= 0.003_130_8 {
            c * 12.92
        } else {
            1.055 * c.powf(1.0 / 2.4) - 0.055
        }
    };

    for (fi, f) in out.faces.iter_mut().enumerate() {
        let cols = &face_cols[fi];
        let mut avg = [0.0_f32; 3];
        if !cols.is_empty() {
            for c in cols {
                avg[0] += c[0];
                avg[1] += c[1];
                avg[2] += c[2];
            }
            let inv = 1.0 / cols.len() as f32;
            avg[0] *= inv;
            avg[1] *= inv;
            avg[2] *= inv;
        }
        let mat_idx = out.materials.len() as u16;
        out.materials.push(Material {
            name: format!("ao_{fi}"),
            color: [
                lin_to_srgb(avg[0]),
                lin_to_srgb(avg[1]),
                lin_to_srgb(avg[2]),
                1.0,
            ],
            metallic: 0.05,
            roughness: 0.85,
            ..Material::default()
        });
        f.mat_id = mat_idx;
    }
    out
}

fn eval_merged(script: &str) -> (Scene, PolyMesh) {
    let mut scene = Scene::new();
    eval_script(&mut scene, Dialect::Pipe, script).expect("eval showcase script");
    let names = scene.part_names();
    let mut refs = Vec::with_capacity(names.len());
    for n in &names {
        refs.push(scene.get_part(n).expect("part").as_ref());
    }
    let merged = merge_parts_non_boolean(&refs);
    (scene, merged)
}

fn main() {
    let out_dir = std::env::args()
        .nth(1)
        .map_or_else(|| PathBuf::from("release_panels"), PathBuf::from);
    std::fs::create_dir_all(&out_dir).expect("create out_dir");

    // 1. Hero multi-material game asset: Sci-Fi Twin-Autocannon Mech Turret (facing -Y toward iso cam)
    let turret_script = r#"
        plinth = cyl(1.05, 0.22, 32) | move(0, 0, 0.11) | mat("base_dark", color=(0.18, 0.20, 0.24), metallic=0.85, roughness=0.35)
        ring = cyl(0.84, 0.28, 32) | move(0, 0, 0.36) | mat("gunmetal", color=(0.30, 0.34, 0.40), metallic=0.82, roughness=0.32)
        collar = torus(0.76, 0.06, 32) | move(0, 0, 0.50) | mat("brass", color=(0.88, 0.66, 0.24), metallic=0.92, roughness=0.22)
        hull = box(1.25, 1.45, 0.72) | bevel("all", 0.08) | move(0, 0.05, 0.86) | mat("armor_blue", color=(0.24, 0.42, 0.64), metallic=0.65, roughness=0.34)
        cheek_l = box(0.22, 1.05, 0.46) | bevel("all", 0.04) | move(-0.68, 0.08, 0.84) | mat("armor_slate", color=(0.48, 0.54, 0.62), metallic=0.72, roughness=0.32)
        cheek_r = box(0.22, 1.05, 0.46) | bevel("all", 0.04) | move(0.68, 0.08, 0.84) | mat("armor_slate", color=(0.48, 0.54, 0.62), metallic=0.72, roughness=0.32)
        visor = box(0.78, 0.14, 0.22) | move(0, -0.66, 0.96) | mat("visor_cyan", color=(0.10, 0.88, 0.96), emissive=(0.10, 0.88, 0.96), emissive_strength=2.5, roughness=0.12)
        barrel_l = cyl(0.10, 1.35, 20) | rot(90, 0, 0) | move(-0.30, -1.15, 0.74) | mat("barrel_steel", color=(0.20, 0.22, 0.26), metallic=0.94, roughness=0.20)
        barrel_r = cyl(0.10, 1.35, 20) | rot(90, 0, 0) | move(0.30, -1.15, 0.74) | mat("barrel_steel", color=(0.20, 0.22, 0.26), metallic=0.94, roughness=0.20)
        muzzle_l = cyl(0.135, 0.18, 20) | rot(90, 0, 0) | move(-0.30, -1.78, 0.74) | mat("brass", color=(0.88, 0.66, 0.24), metallic=0.92, roughness=0.22)
        muzzle_r = cyl(0.135, 0.18, 20) | rot(90, 0, 0) | move(0.30, -1.78, 0.74) | mat("brass", color=(0.88, 0.66, 0.24), metallic=0.92, roughness=0.22)
        antenna = cyl(0.03, 0.65, 12) | move(-0.42, 0.48, 1.52) | mat("brass", color=(0.88, 0.66, 0.24), metallic=0.92, roughness=0.22)
    "#;
    let (turret_scene, turret_merged) = eval_merged(turret_script);
    render_view_png(&turret_merged, &out_dir.join("hero_turret.png"), 1400, "iso")
        .expect("render hero turret");

    // Bake genuine 512x512 High-to-Low Albedo + Packed ORM + Tangent-Space Normal PNGs
    // transferring smooth LOD0 details onto LOD1 (50% tris)
    let turret_lods = generate_lod_chain(
        "mech_turret",
        &turret_merged,
        &LodOptions {
            ratios: vec![0.5],
            engine: GameEngine::Godot,
            max_vol_err_pct: Some(15.0),
        },
    )
    .expect("turret lods for bake");
    let turret_low = turret_lods
        .get(1)
        .map_or(&turret_merged, |lvl| &lvl.mesh);
    let (turret_atlas_uv, _turret_atlas_rep) = generate_lightmap_uv1(turret_low, 512, 4.0);
    let turret_maps =
        bake_pbr_maps(turret_low, &turret_atlas_uv, &turret_merged, 512).expect("bake turret maps");
    std::fs::write(out_dir.join("turret_albedo.png"), &turret_maps.albedo_png)
        .expect("write turret albedo");
    std::fs::write(out_dir.join("turret_orm.png"), &turret_maps.orm_png).expect("write turret orm");
    std::fs::write(out_dir.join("turret_normal.png"), &turret_maps.normal_png)
        .expect("write turret normal");

    // Compile the turret for Godot (quantized + 1-draw baked stats) and write real .glb
    let mut turret_opts = CompileOptions::for_engine(GameEngine::Godot, "mech_turret");
    turret_opts.lod_ratios = vec![0.5, 0.25];
    turret_opts.quantize = true;
    turret_opts.bake_vcolor = Some(BakeOptions::default());
    turret_opts.sockets.push(SocketSpec {
        name: "Muzzle_L".into(),
        position: [-0.30, 1.87, 0.76],
    });
    turret_opts.sockets.push(SocketSpec {
        name: "Muzzle_R".into(),
        position: [0.30, 1.87, 0.76],
    });
    let compiled_turret =
        compile_game_scene(&turret_scene, &turret_opts).expect("compile hero turret");
    std::fs::write(out_dir.join("mech_turret_godot.glb"), &compiled_turret.glb)
        .expect("write turret glb");

    let mut turret_baked_opts = turret_opts.clone();
    turret_baked_opts.uv0_mode = Uv0Mode::Atlas;
    turret_baked_opts.bake_maps_res = Some(256);
    let compiled_turret_baked =
        compile_game_scene(&turret_scene, &turret_baked_opts).expect("compile 1-draw turret");

    // 2. Concave Fortified Gatehouse Archway + Color-coded CoACD Convex Colliders
    let arch_script = r#"
        arch = box(3.2, 0.85, 3.0) | cut(box(1.85, 1.4, 2.25) | move(0, 0, -0.4)) | move(0, 0, 1.5) | mat("stone", color=(0.58, 0.62, 0.68), metallic=0.10, roughness=0.78)
        lintel = box(3.5, 1.05, 0.34) | bevel("all", 0.05) | move(0, 0, 3.16) | mat("trim", color=(0.28, 0.52, 0.78), metallic=0.45, roughness=0.42)
    "#;
    let (_arch_scene, arch_merged) = eval_merged(arch_script);
    render_view_png(&arch_merged, &out_dir.join("arch_visual.png"), 1000, "iso")
        .expect("render arch visual");

    let (arch_cols, arch_col_rep) = generate_colliders(
        "gatehouse",
        &arch_merged,
        ColliderKind::ConvexDecomp,
        GameEngine::Unreal,
        8,
        0.06,
    )
    .expect("arch colliders");
    let hull_palette: [[f32; 4]; 8] = [
        [0.18, 0.80, 0.72, 1.0],
        [0.95, 0.56, 0.22, 1.0],
        [0.36, 0.64, 0.96, 1.0],
        [0.88, 0.36, 0.58, 1.0],
        [0.64, 0.82, 0.28, 1.0],
        [0.66, 0.46, 0.94, 1.0],
        [0.95, 0.78, 0.24, 1.0],
        [0.28, 0.84, 0.50, 1.0],
    ];
    let mut colored_hulls: Vec<PolyMesh> = Vec::with_capacity(arch_cols.len());
    for (i, c) in arch_cols.iter().enumerate() {
        let mut hm = c.mesh.clone();
        hm.materials = vec![Material {
            name: c.name.clone(),
            color: hull_palette[i % hull_palette.len()],
            metallic: 0.15,
            roughness: 0.45,
            ..Material::default()
        }];
        for f in &mut hm.faces {
            f.mat_id = 0;
        }
        colored_hulls.push(hm);
    }
    let hull_refs: Vec<&PolyMesh> = colored_hulls.iter().collect();
    let combined_hulls = merge_parts_non_boolean(&hull_refs);
    render_view_png(
        &combined_hulls,
        &out_dir.join("arch_coacd_hulls.png"),
        1000,
        "iso",
    )
    .expect("render arch coacd hulls");

    // 3. Fast-SDF-AO + Stylized Toon Baked Vertex Color Preview (Raw vs Baked on recessed sci-fi crate)
    let ao_script = r#"
        crate = box(2.0, 2.0, 1.6)
          | cut(box(1.3, 1.3, 0.7) | move(0, 0, 0.65))
          | cut(box(1.2, 2.4, 0.65) | move(0, 0, 0.05))
          | cut(box(2.4, 1.2, 0.65) | move(0, 0, 0.05))
          | bevel("all", 0.04)
          | move(0, 0, 0.8)
    "#;
    let (_ao_scene, mut ao_mesh) = eval_merged(ao_script);
    // Render raw neutral base mesh before Fast-SDF-AO + Toon baking
    ao_mesh.materials = vec![Material {
        name: "raw_clay".into(),
        color: [0.76, 0.80, 0.86, 1.0],
        metallic: 0.05,
        roughness: 0.85,
        ..Material::default()
    }];
    for f in &mut ao_mesh.faces {
        f.mat_id = 0;
    }
    render_view_png(&ao_mesh, &out_dir.join("ao_raw_crate.png"), 1000, "iso")
        .expect("render raw crate");

    let ao_colored = mesh_with_baked_face_colors(
        &ao_mesh,
        &BakeOptions {
            ao_mode: AoMode::FastSdf,
            ao_strength: 0.90,
            gradient_strength: 0.42,
            bottom_tint_srgb: [0.22, 0.34, 0.56],
            top_tint_srgb: [0.96, 0.82, 0.52],
            light_strength: 0.42,
            toon_steps: Some(4),
            edge_wear_strength: 0.25,
            ..BakeOptions::default()
        },
    );
    render_view_png(&ao_colored, &out_dir.join("ao_toon_crate.png"), 1000, "iso")
        .expect("render ao crate");

    // 4. Watertight LOD0 -> LOD1 -> LOD2 progression on Sci-Fi Orbital Beacon
    let beacon_script = r#"
        dome = sphere(0.95, 32) | move(0, 0, 1.35) | mat("ceramic", color=(0.86, 0.88, 0.92), metallic=0.18, roughness=0.28)
        ring = torus(1.15, 0.18, 32) | move(0, 0, 1.35) | mat("cobalt", color=(0.20, 0.56, 0.94), metallic=0.82, roughness=0.24)
        base = cyl(0.82, 0.45, 32) | move(0, 0, 0.225) | mat("slate", color=(0.24, 0.27, 0.32), metallic=0.78, roughness=0.36)
    "#;
    let (_beacon_scene, beacon_merged) = eval_merged(beacon_script);
    let lods = generate_lod_chain(
        "orbital_beacon",
        &beacon_merged,
        &LodOptions {
            ratios: vec![0.5, 0.25],
            engine: GameEngine::Unity,
            max_vol_err_pct: Some(15.0),
        },
    )
    .expect("beacon lods");
    for lvl in &lods {
        let fname = format!("beacon_lod{}.png", lvl.summary.index);
        render_view_png(&lvl.mesh, &out_dir.join(fname), 800, "iso").expect("render beacon lod");
    }

    // 5. Real Lightmap UV1 atlas polygons from the recessed crate (clean readable chart layout!)
    let (uv1_faces, uv1_rep) = generate_lightmap_uv1(&ao_mesh, 512, 4.0);
    let summary = json!({
        "turret": compiled_turret.report,
        "turret_baked": compiled_turret_baked.report,
        "arch_collider": arch_col_rep,
        "beacon_lods": lods.iter().map(|l| &l.summary).collect::<Vec<_>>(),
        "uv1_report": uv1_rep,
        "uv1_polygons": uv1_faces
    });
    std::fs::write(
        out_dir.join("showcase_data.json"),
        serde_json::to_string_pretty(&summary).expect("serialize showcase"),
    )
    .expect("write showcase_data.json");

    println!("Rendered showcase panels to {}", out_dir.display());
}
