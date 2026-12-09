//! `sculta-guide`: draw assembly-manual pictures of a scene file or a Sculta script.

use sculta_guide::{render_passes, render_png, Camera, GuideScene, GuideStyle};
use std::path::{Path, PathBuf};
use std::process;
use std::time::Instant;

const HELP: &str = "sculta-guide: assembly-manual pictures (toon bands, Freestyle-style lines)

USAGE:
    sculta-guide <SCENE> --camera CAMERA.json [--style STYLE.json] [--out PICTURE.png] [--timing]

ARGS:
    <SCENE>          A scene file (.json: OBJ meshes and the objects that place them) or a
                     Sculta script (.sculta; one object per material)
    --camera FILE    Camera JSON: eye, target, up, width, height, and ortho_height or fov_y_degrees
    --style FILE     Style JSON (default: the built-in style). A style with `passes` writes each
                     pass to its own `out` file
    --out FILE       Output PNG: the picture of a style without passes, or of the one pass
                     without an `out`
    --timing         Print load and render times to stderr
    -h, --help       Show this help
";

struct Args {
    scene: PathBuf,
    camera: PathBuf,
    style: Option<PathBuf>,
    out: Option<PathBuf>,
    timing: bool,
}

fn parse_args() -> Result<Args, String> {
    let mut it = std::env::args().skip(1);
    let (mut scene, mut camera, mut style, mut out, mut timing) = (None, None, None, None, false);
    while let Some(a) = it.next() {
        let mut val = |name: &str| {
            it.next()
                .map(PathBuf::from)
                .ok_or_else(|| format!("{name} needs a file"))
        };
        match a.as_str() {
            "-h" | "--help" => {
                print!("{HELP}");
                process::exit(0);
            }
            "--camera" => camera = Some(val("--camera")?),
            "--style" => style = Some(val("--style")?),
            "--out" => out = Some(val("--out")?),
            "--timing" => timing = true,
            s if s.starts_with('-') => return Err(format!("unknown option {s}")),
            s if scene.is_none() => scene = Some(PathBuf::from(s)),
            s => return Err(format!("unexpected argument {s}")),
        }
    }
    Ok(Args {
        scene: scene.ok_or("missing <SCENE>")?,
        camera: camera.ok_or("missing --camera")?,
        style,
        out,
        timing,
    })
}

fn read_json<T: serde::de::DeserializeOwned>(path: &Path) -> Result<T, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    serde_json::from_slice(&bytes).map_err(|e| format!("{}: {e}", path.display()))
}

fn load_scene(path: &Path) -> Result<GuideScene, String> {
    if path
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("sculta"))
    {
        let src =
            std::fs::read_to_string(path).map_err(|e| format!("read {}: {e}", path.display()))?;
        let mut scene = sculta_core::Scene::default();
        scene.allow_fs_import = true;
        scene.strict_manifold = false;
        sculta_lang::eval_script(&mut scene, sculta_lang::Dialect::Pipe, &src)
            .map_err(|e| format!("{}: {e}", path.display()))?;
        let mesh = scene
            .merged_scene_mesh()
            .map_err(|e| format!("{}: {e}", path.display()))?;
        Ok(GuideScene::from_poly_mesh(&mesh))
    } else {
        GuideScene::from_json_file(path)
    }
}

fn write(path: &Path, bytes: &[u8]) -> Result<(), String> {
    std::fs::write(path, bytes).map_err(|e| format!("write {}: {e}", path.display()))
}

fn run(args: &Args) -> Result<(), String> {
    let t0 = Instant::now();
    let camera: Camera = read_json(&args.camera)?;
    let style: GuideStyle = match &args.style {
        Some(p) => read_json(p)?,
        None => GuideStyle::default(),
    };
    let scene = load_scene(&args.scene)?;
    let t1 = Instant::now();
    let pictures = if style.passes.is_empty() {
        let out = args
            .out
            .as_ref()
            .ok_or("--out is needed when the style has no passes")?;
        write(out, &render_png(&scene, &camera, &style)?)?;
        1
    } else {
        // a pass without its own `out` writes to --out
        match (
            style.passes.iter().filter(|p| p.out.is_empty()).count(),
            &args.out,
        ) {
            (0, Some(_)) => return Err("every pass names its own `out`; leave out --out".into()),
            (1, None) => return Err("a pass has no `out`: give --out".into()),
            (n, _) if n > 1 => return Err("only one pass may leave out `out`".into()),
            _ => {}
        }
        let pics = render_passes(&scene, &camera, &style)?;
        for (out, bytes) in &pics {
            let path = match (&args.out, out.is_empty()) {
                (Some(o), true) => o.as_path(),
                _ => Path::new(out),
            };
            write(path, bytes)?;
        }
        pics.len()
    };
    if args.timing {
        eprintln!(
            "load {:.3}s ({} triangles, {} objects), render {:.3}s ({pictures} pictures)",
            (t1 - t0).as_secs_f64(),
            scene.tris.len(),
            scene.objects.len(),
            t1.elapsed().as_secs_f64()
        );
    }
    Ok(())
}

fn main() {
    let args = match parse_args() {
        Ok(a) => a,
        Err(e) => {
            eprintln!("ERR: {e}\n\n{HELP}");
            process::exit(2);
        }
    };
    if let Err(e) = run(&args) {
        eprintln!("ERR: {e}");
        process::exit(1);
    }
}
