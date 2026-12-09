//! Rendering: shading bands, Freestyle-style lines and the film filter.
//!
//! A picture is drawn in strips of 32 output rows, in parallel. Each strip rasterises the triangles
//! (depth and triangle id per sample), walks every line through the samples where it shows, shades the
//! rest by band, and filters the samples down to pixels ([`crate::strip`]).
//!
//! Lines follow Freestyle's rules:
//! - vertices at exactly the same place are merged per object before edges are found, so seams in the
//!   mesh are not borders;
//! - **borders**: edges with one face (or more than two);
//! - **silhouettes**: edges between a front and a back face whose corner normals differ there, and,
//!   with `smooth_silhouettes`, the zero crossing of `N·V` across each triangle's interpolated normals;
//! - **creases**: edges whose faces meet at less than `crease_angle_deg`;
//! - visibility: a line shows unless a triangle lies in front of it, where a triangle that shares a
//!   non-boundary vertex with a smooth silhouette's triangle, or that holds a sharp edge in its plane, or
//!   that is seen edge-on, never hides it;
//! - chaining: where exactly two lines of one kind meet, the stroke runs on through a mitred join.

use crate::color::srgb_to_linear;
use crate::scene::GuideScene;
use crate::strip::{render_strip, StripCtx};
use crate::style::{GuideStyle, LineEnds, Look, Pass};
use crate::texture::Texture;
use sculta_core::math::Vec3;
use sculta_core::render::{encode_png_rgba, Camera};
use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

/// Output rows per strip.
pub(crate) const STRIP: usize = 32;
/// Rows rendered past each side of a strip, so lines and the filter can reach across its edge.
pub(crate) const MARGIN: usize = 5;

/// Kinds of line (Freestyle edge natures).
pub(crate) const BORDER: u8 = 1;
pub(crate) const SHARP_SILHOUETTE: u8 = 2;
pub(crate) const SMOOTH_SILHOUETTE: u8 = 3;
pub(crate) const CREASE: u8 = 4;

/// No triangle, or no neighbouring line.
pub(crate) const NONE: u32 = u32::MAX;

/// Render every object in `style`'s look; returns straight-alpha RGBA8 pixels (row-major).
pub fn render_rgba(
    scene: &GuideScene,
    camera: &Camera,
    style: &GuideStyle,
) -> Result<Vec<u8>, String> {
    check_camera(camera)?;
    render_sel(scene, camera, style, &Sel::all(scene.objects.len()))
}

/// Render every object; returns PNG bytes.
pub fn render_png(
    scene: &GuideScene,
    camera: &Camera,
    style: &GuideStyle,
) -> Result<Vec<u8>, String> {
    let rgba = render_rgba(scene, camera, style)?;
    Ok(encode_png_rgba(
        camera.width as u32,
        camera.height as u32,
        &rgba,
    ))
}

/// Render one picture of a multi-picture run; returns straight-alpha RGBA8 pixels.
pub fn render_pass_rgba(
    scene: &GuideScene,
    camera: &Camera,
    style: &GuideStyle,
    pass: &Pass,
) -> Result<Vec<u8>, String> {
    check_camera(camera)?;
    let mut st = style.clone();
    st.passes.clear();
    if let Some(v) = pass.line_px {
        st.line_px = v;
    }
    if let Some(v) = pass.crease_px {
        st.crease_px = v;
    }
    render_sel(scene, camera, &st, &Sel::of(scene, pass))
}

/// Render every picture of `style.passes`; returns each one's `out` path and PNG bytes.
pub fn render_passes(
    scene: &GuideScene,
    camera: &Camera,
    style: &GuideStyle,
) -> Result<Vec<(String, Vec<u8>)>, String> {
    style
        .passes
        .iter()
        .map(|p| {
            let rgba = render_pass_rgba(scene, camera, style, p)?;
            Ok((
                p.out.clone(),
                encode_png_rgba(camera.width as u32, camera.height as u32, &rgba),
            ))
        })
        .collect()
}

fn check_camera(camera: &Camera) -> Result<(), String> {
    let ok = |n: usize| (1..=16384).contains(&n);
    if ok(camera.width) && ok(camera.height) {
        Ok(())
    } else {
        Err("camera width and height must each be in 1..=16384".into())
    }
}

/// Which objects a picture draws, outlines and cuts out.
struct Sel {
    include: Vec<bool>,
    lines: Vec<bool>,
    holdout: Vec<bool>,
}

impl Sel {
    fn all(n: usize) -> Self {
        Sel {
            include: vec![true; n],
            lines: vec![true; n],
            holdout: vec![false; n],
        }
    }

    fn of(scene: &GuideScene, p: &Pass) -> Self {
        let mut s = Sel::all(scene.objects.len());
        for (i, o) in scene.objects.iter().enumerate() {
            let has = |list: &[String]| {
                list.iter()
                    .any(|x| *x == o.name || Some(x) == o.group.as_ref())
            };
            if let Some(inc) = &p.include {
                s.include[i] = has(inc);
            }
            s.holdout[i] = has(&p.holdout);
            s.lines[i] = !has(&p.no_lines) && !s.holdout[i];
        }
        s
    }
}

/// The camera, in sample space.
pub(crate) struct View {
    eye: Vec3,
    pub right: Vec3,
    pub up: Vec3,
    pub fwd: Vec3,
    pub persp: bool,
    scale: f64,
    cx: f64,
    cy: f64,
    ss: f64,
}

impl View {
    fn new(cam: &Camera, ss: usize) -> Result<Self, String> {
        let eye = Vec3::from_array(cam.eye);
        let fwd = (Vec3::from_array(cam.target) - eye).normalized();
        let right = fwd.cross(Vec3::from_array(cam.up)).normalized();
        // also refuses NaN from a degenerate frame
        if right.len_sq().partial_cmp(&0.5) != Some(std::cmp::Ordering::Greater) {
            return Err("eye, target and up must define a camera frame".into());
        }
        let up = right.cross(fwd).normalized();
        let h = cam.height as f64;
        let (scale, persp) = match (cam.ortho_height, cam.fov_y_degrees) {
            (Some(oh), None) if oh > 0.0 => (h / oh, false),
            (None, Some(a)) if a > 0.0 && a < 180.0 => {
                (h * 0.5 / libm::tan(a.to_radians() * 0.5), true)
            }
            _ => {
                return Err("supply one positive ortho_height or fov_y_degrees in (0, 180)".into())
            }
        };
        Ok(Self {
            eye,
            right,
            up,
            fwd,
            persp,
            scale,
            cx: cam.width as f64 * 0.5,
            cy: h * 0.5,
            ss: ss as f64,
        })
    }

    /// Sample-space x, y and view distance.
    pub fn project(&self, p: Vec3) -> [f64; 3] {
        let o = p - self.eye;
        let d = o.dot(self.fwd);
        let s = if self.persp {
            self.scale / d.max(1e-9)
        } else {
            self.scale
        };
        [
            (self.cx + o.dot(self.right) * s) * self.ss,
            (self.cy - o.dot(self.up) * s) * self.ss,
            d,
        ]
    }

    /// Unit vector from a point toward the viewer.
    pub fn to_eye(&self, p: Vec3) -> Vec3 {
        if self.persp {
            (self.eye - p).normalized()
        } else {
            -self.fwd
        }
    }

    /// The value that varies linearly across the screen with depth.
    pub fn zlin(&self, d: f64) -> f64 {
        if self.persp {
            1.0 / d.max(1e-12)
        } else {
            d
        }
    }

    /// Inverse of [`View::zlin`].
    pub fn dist(&self, z: f64) -> f64 {
        if self.persp {
            1.0 / z.max(1e-30)
        } else {
            z
        }
    }
}

/// A look, resolved.
pub(crate) struct Shade<'a> {
    pub flat: bool,
    /// Band colours, linear.
    pub bands: [[f32; 3]; 3],
    pub light: [f64; 3],
    pub band_edges: [f64; 2],
    /// An image multiplying the bands: `texel * scale + offset`.
    pub tex: Option<(&'a Texture, [f32; 3], [f32; 3])>,
}

/// A triangle of the picture.
pub(crate) struct Tri {
    pub v: [u32; 3],
    /// Corner normals.
    pub n: [[f32; 3]; 3],
    /// Shading normals (packed like the GPU's).
    pub ns: [[f32; 3]; 3],
    /// Corner texture coordinates (zero without them).
    pub uv: [[f32; 2]; 3],
    pub obj: u32,
    /// Index into the picture's shades.
    pub look: u32,
    pub front: bool,
}

/// A line segment in sample space.
#[derive(Clone, Copy)]
pub(crate) struct Seg {
    pub a: [f64; 3],
    pub b: [f64; 3],
    /// Half width, in samples.
    pub r: f64,
    /// The triangles the line lies on ([`NONE`]: none): they never hide it.
    pub own: [u32; 2],
    pub kind: u8,
    /// World-space ends (for the rule that an occluder holding a sharp edge in its plane does not hide it).
    pub wa: [f64; 3],
    pub wb: [f64; 3],
    /// Chain keys of the ends: a vertex, or the mesh edge a smooth silhouette ends on.
    ka: u64,
    kb: u64,
    /// Where exactly one other line of the same kind meets an end, the stroke runs on through it: that
    /// line's index ([`NONE`]: the chain ends here) and its far end.
    pub jn: [u32; 2],
    pub jf: [[f64; 2]; 2],
}

fn shade_of<'a>(
    look: &Look,
    style: &GuideStyle,
    textures: &'a BTreeMap<String, Texture>,
) -> Result<Shade<'a>, String> {
    let f32a = |c: [f64; 3]| c.map(|x| x as f32);
    let (flat, bands) = if let Some(c) = look.flat {
        (true, [f32a(c); 3])
    } else if let Some(b) = look.bands {
        (false, b.map(f32a))
    } else if let Some(c) = look.color {
        let mut bands = [[0f32; 3]; 3];
        for (bi, band) in bands.iter_mut().enumerate() {
            for k in 0..3 {
                let v =
                    (c[k].clamp(0.0, 1.0) * style.band_scale[bi] + style.band_lift[bi]).min(1.0);
                band[k] = srgb_to_linear(v) as f32;
            }
        }
        (false, bands)
    } else {
        (false, [[0.6; 3]; 3])
    };
    let tex = match &look.texture {
        None => None,
        Some(name) => Some((
            textures
                .get(name)
                .ok_or_else(|| format!("texture {name:?} is not loaded"))?,
            f32a(look.texture_scale.unwrap_or([1.0; 3])),
            f32a(look.texture_offset.unwrap_or([0.0; 3])),
        )),
    };
    let l = Vec3::from_array(look.light.unwrap_or(style.light)).normalized();
    Ok(Shade {
        flat,
        bands,
        light: l.to_array(),
        band_edges: look.band_edges.unwrap_or(style.band_edges),
        tex,
    })
}

/// Canonical key of an undirected edge between two vertex ids.
fn edge_key(a: u32, b: u32) -> u64 {
    let (lo, hi) = if a < b { (a, b) } else { (b, a) };
    ((lo as u64) << 32) | hi as u64
}

fn render_sel(
    scene: &GuideScene,
    camera: &Camera,
    style: &GuideStyle,
    sel: &Sel,
) -> Result<Vec<u8>, String> {
    let ss = style.supersample.clamp(1, 8);
    let view = View::new(camera, ss)?;
    let (w, h) = (camera.width, camera.height);
    let (ws, hs) = (w * ss, h * ss);
    let ssf = ss as f64;

    let shades: Vec<Shade> = scene
        .looks
        .iter()
        .map(|l| shade_of(l, style, &scene.textures))
        .collect::<Result<_, _>>()?;
    let proj: Vec<[f64; 3]> = scene.verts.iter().map(|&p| view.project(p)).collect();

    // ---- triangles with corner normals
    let qmax = if style.normal_bits >= 2 {
        ((1u64 << (style.normal_bits.min(24) - 1)) - 1) as f64
    } else {
        0.0
    };
    let mut tris: Vec<Tri> = Vec::with_capacity(scene.tris.len());
    let mut face_n: Vec<Vec3> = Vec::with_capacity(scene.tris.len());
    for st in &scene.tris {
        let obj = st.object;
        if !sel.include.get(obj as usize).copied().unwrap_or(false) {
            continue;
        }
        let [p0, p1, p2] = st.v.map(|i| scene.verts[i as usize]);
        let fnorm = (p1 - p0).cross(p2 - p0);
        if fnorm.len_sq() < 1e-40 {
            continue;
        }
        let fnorm = fnorm.normalized();
        let n = st.n.unwrap_or([fnorm.to_f32_array(); 3]);
        let front = fnorm.dot(view.to_eye(p0)) > 0.0;
        let ns = if qmax > 0.0 {
            n.map(|c| {
                c.map(|x| {
                    ((x as f64 * qmax).trunc().clamp(-qmax - 1.0, qmax) / qmax).max(-1.0) as f32
                })
            })
        } else {
            n
        };
        let look = st.look;
        let textured = shades.get(look as usize).ok_or_else(|| {
            format!("a triangle of object {obj} names look {look}, which the scene lacks")
        })?;
        if textured.tex.is_some() && st.uv.is_none() {
            return Err(format!(
                "object {:?}: a textured look on faces without texture coordinates",
                scene
                    .objects
                    .get(obj as usize)
                    .map(|o| o.name.as_str())
                    .unwrap_or("?")
            ));
        }
        tris.push(Tri {
            v: st.v,
            n,
            ns,
            uv: st.uv.unwrap_or_default(),
            obj,
            look,
            front,
        });
        face_n.push(fnorm);
    }
    if tris.is_empty() {
        return Ok(vec![0u8; w * h * 4]);
    }

    // ---- line segments, in sample space
    let r_line = style.line_px * 0.5 * ssf;
    let r_crease = style.crease_px * 0.5 * ssf;
    let cos_crease = libm::cos(std::f64::consts::PI - style.crease_angle_deg.to_radians());
    let mut segs: Vec<Seg> = Vec::new();
    let draws: Vec<bool> = tris.iter().map(|t| sel.lines[t.obj as usize]).collect();
    let push_seg = |segs: &mut Vec<Seg>,
                    pa: Vec3,
                    pb: Vec3,
                    r: f64,
                    own: [u32; 2],
                    kind: u8,
                    ka: u64,
                    kb: u64| {
        if !draws[own[0] as usize] {
            return;
        }
        let (a, b) = (view.project(pa), view.project(pb));
        if view.persp && (a[2] <= 0.0 || b[2] <= 0.0) {
            return;
        }
        let pad = r + 2.0 * ssf;
        if a[0].max(b[0]) < -pad
            || a[0].min(b[0]) > ws as f64 + pad
            || a[1].max(b[1]) < -pad
            || a[1].min(b[1]) > hs as f64 + pad
        {
            return;
        }
        let (wa, wb) = (pa.to_array(), pb.to_array());
        segs.push(Seg {
            a,
            b,
            r,
            own,
            kind,
            wa,
            wb,
            ka,
            kb,
            jn: [NONE; 2],
            jf: [[0.0; 2]; 2],
        });
    };
    // merge vertices at exactly the same place, per object
    let mut canon: Vec<u32> = vec![NONE; scene.verts.len()];
    {
        let mut by_pos: HashMap<(u32, [u64; 3]), u32> = HashMap::with_capacity(scene.verts.len());
        for t in &tris {
            for &v in &t.v {
                if canon[v as usize] == NONE {
                    let p = scene.verts[v as usize];
                    let key = (t.obj, [p.x.to_bits(), p.y.to_bits(), p.z.to_bits()]);
                    canon[v as usize] = *by_pos.entry(key).or_insert(v);
                }
            }
        }
    }
    let ctri: Vec<[u32; 3]> = tris
        .iter()
        .map(|t| t.v.map(|v| canon[v as usize]))
        .collect();
    let mut vbound = vec![false; scene.verts.len()];
    {
        let mut edges: Vec<(u64, u32)> = Vec::with_capacity(tris.len() * 3);
        for (ti, cv) in ctri.iter().enumerate() {
            for e in 0..3 {
                let (a, b) = (cv[e], cv[(e + 1) % 3]);
                if a != b {
                    edges.push((edge_key(a, b), ti as u32));
                }
            }
        }
        edges.sort_unstable_by_key(|e| e.0);
        let corner_n = |ti: usize, v: u32| -> [f32; 3] {
            let k = ctri[ti].iter().position(|&x| x == v).unwrap_or(0);
            tris[ti].n[k]
        };
        let mut i = 0;
        while i < edges.len() {
            let mut j = i + 1;
            while j < edges.len() && edges[j].0 == edges[i].0 {
                j += 1;
            }
            let key = edges[i].0;
            let (va, vb) = ((key >> 32) as u32, (key & 0xFFFF_FFFF) as u32);
            let (pa, pb) = (scene.verts[va as usize], scene.verts[vb as usize]);
            let (ka, kb) = (va as u64, vb as u64);
            if j - i == 2 {
                let (ta, tb) = (edges[i].1 as usize, edges[i + 1].1 as usize);
                let own = [ta as u32, tb as u32];
                if face_n[ta].dot(face_n[tb]) <= cos_crease {
                    push_seg(&mut segs, pa, pb, r_crease, own, CREASE, ka, kb);
                }
                if tris[ta].front != tris[tb].front {
                    let (ca, cb) = (corner_n(ta, va), corner_n(tb, va));
                    let differ = (0..3).any(|k| (ca[k] - cb[k]).abs() > 1e-6);
                    if differ || !style.smooth_silhouettes {
                        push_seg(&mut segs, pa, pb, r_line, own, SHARP_SILHOUETTE, ka, kb);
                    }
                }
            } else {
                // a border (one face) or a non-manifold edge
                vbound[va as usize] = true;
                vbound[vb as usize] = true;
                let own = [edges[i].1, if j - i > 1 { edges[i + 1].1 } else { NONE }];
                push_seg(&mut segs, pa, pb, r_line, own, BORDER, ka, kb);
            }
            i = j;
        }
    }
    if style.smooth_silhouettes {
        for (ti, t) in tris.iter().enumerate() {
            let p = t.v.map(|v| scene.verts[v as usize]);
            let mut d = [0f64; 3];
            for k in 0..3 {
                let n =
                    Vec3::new(t.n[k][0] as f64, t.n[k][1] as f64, t.n[k][2] as f64).normalized();
                d[k] = n.dot(view.to_eye(p[k]));
            }
            let pos = d.iter().filter(|&&x| x > 0.0).count();
            if pos == 0 || pos == 3 {
                continue;
            }
            let mut pts: Vec<Vec3> = Vec::with_capacity(2);
            let mut keys: Vec<u64> = Vec::with_capacity(2);
            for a in 0..3 {
                let b = (a + 1) % 3;
                if (d[a] > 0.0) != (d[b] > 0.0) {
                    let ta = d[a].abs() / (d[a].abs() + d[b].abs()).max(1e-30);
                    pts.push(p[a] + (p[b] - p[a]) * ta);
                    keys.push(edge_key(ctri[ti][a], ctri[ti][b]));
                }
            }
            if pts.len() == 2 {
                push_seg(
                    &mut segs,
                    pts[0],
                    pts[1],
                    r_line,
                    [ti as u32, NONE],
                    SMOOTH_SILHOUETTE,
                    keys[0],
                    keys[1],
                );
            }
        }
    }
    chain(&mut segs, ssf);

    // Freestyle ignores occluders seen nearly edge-on (|cos| <= 1e-4) and those whose ray-triangle
    // determinant (twice the area times |cos|) is at most 1e-8 scene units squared.
    let can_occlude: Vec<bool> = tris
        .iter()
        .zip(&face_n)
        .map(|(t, n)| {
            let p = t.v.map(|v| scene.verts[v as usize]);
            let dir = view.to_eye(p[0]);
            let det = (p[1] - p[0]).cross(p[2] - p[0]).dot(dir).abs();
            n.dot(dir).abs() > 1e-4 && det > 1e-8
        })
        .collect();

    // ---- bin triangles and lines by strip
    let n_strips = h.div_ceil(STRIP);
    let mut tri_bins: Vec<Vec<u32>> = vec![Vec::new(); n_strips];
    // keep triangles just outside the frame's sides: they still hide lines whose width reaches into it
    let side = (MARGIN * ss) as f64;
    for (ti, t) in tris.iter().enumerate() {
        let xs = t.v.map(|v| proj[v as usize][0]);
        let ys = t.v.map(|v| proj[v as usize][1]);
        if xs.iter().copied().fold(f64::MIN, f64::max) < -side
            || xs.iter().copied().fold(f64::MAX, f64::min) > ws as f64 + side
        {
            continue;
        }
        let (y0, y1) = (
            ys.iter().copied().fold(f64::MAX, f64::min),
            ys.iter().copied().fold(f64::MIN, f64::max),
        );
        bin_range(&mut tri_bins, ti as u32, y0 / ssf, y1 / ssf, h);
    }
    let mut seg_bins: Vec<Vec<u32>> = vec![Vec::new(); n_strips];
    for (si, s) in segs.iter().enumerate() {
        let y0 = (s.a[1].min(s.b[1]) - s.r) / ssf;
        let y1 = (s.a[1].max(s.b[1]) + s.r) / ssf;
        bin_range(&mut seg_bins, si as u32, y0, y1, h);
    }

    // ---- film filter kernel over samples, relative to a pixel's first sample
    let rad = style.filter_radius_px.max(0.01);
    let sigma = (style.filter_sigma * rad).max(1e-3);
    let kr = (rad * ssf).ceil() as i64;
    let kernel: Vec<(i64, f32)> = (-kr..ss as i64 + kr)
        .filter_map(|m| {
            let dpx = ((m as f64 + 0.5) - ssf * 0.5) / ssf;
            (dpx.abs() <= rad).then(|| (m, libm::exp(-0.5 * (dpx / sigma) * (dpx / sigma)) as f32))
        })
        .collect();
    let ksum: f32 = kernel.iter().map(|k| k.1).sum();

    let eps = if style.depth_eps >= 0.0 {
        style.depth_eps
    } else if view.persp {
        1e-5
    } else {
        0.0
    };
    let bg = if style.transparent {
        [0f32; 4]
    } else {
        let [r, g, b] = style.background.map(|c| srgb_to_linear(c) as f32);
        [r, g, b, 1.0]
    };
    let ctx = StripCtx {
        view: &view,
        proj: &proj,
        tris: &tris,
        ctri: &ctri,
        vbound: &vbound,
        can_occlude: &can_occlude,
        face_n: &face_n,
        verts: &scene.verts,
        shades: &shades,
        holdout: &sel.holdout,
        segs: &segs,
        ss,
        ws,
        w,
        h,
        eps,
        bg,
        line_col: style.line_color.map(|c| c as f32),
        ramp_table: style.ramp_table,
        kernel: &kernel,
        ksum,
        debug_lines: style.debug_lines,
        mitre_joins: style.mitre_joins,
        tapered: style.line_ends == LineEnds::Tapered,
    };

    // ---- strips, in parallel
    let mut out = vec![0u8; w * h * 4];
    let jobs = Mutex::new(
        out.chunks_mut(STRIP * w * 4)
            .enumerate()
            .collect::<Vec<_>>(),
    );
    let threads = if style.threads > 0 {
        style.threads
    } else {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
    };
    let failed = AtomicUsize::new(0);
    std::thread::scope(|scope| {
        for _ in 0..threads.min(n_strips).max(1) {
            scope.spawn(|| loop {
                let job = jobs.lock().ok().and_then(|mut j| j.pop());
                let Some((si, dst)) = job else { break };
                let (y0, y1) = (si * STRIP, ((si + 1) * STRIP).min(h));
                if render_strip(&ctx, y0, y1, &tri_bins[si], &seg_bins[si], dst).is_err() {
                    failed.fetch_add(1, Ordering::Relaxed);
                }
            });
        }
    });
    drop(jobs);
    if failed.load(Ordering::Relaxed) > 0 {
        return Err("a strip of the picture failed to render".into());
    }
    Ok(out)
}

/// Freestyle chains the lines of a line set: where exactly two lines of one kind meet, the stroke runs on
/// through a mitred join; every other end of a chain is capped.
fn chain(segs: &mut [Seg], ss: f64) {
    let mut ends: HashMap<(u8, u64), Vec<(usize, usize)>> = HashMap::with_capacity(segs.len() * 2);
    for (si, s) in segs.iter().enumerate() {
        ends.entry((s.kind, s.ka)).or_default().push((si, 0));
        ends.entry((s.kind, s.kb)).or_default().push((si, 1));
    }
    let end = |s: &Seg, e: usize| if e == 0 { s.a } else { s.b };
    for v in ends.values() {
        if v.len() != 2 || v[0].0 == v[1].0 {
            continue;
        }
        let ((s0, e0), (s1, e1)) = (v[0], v[1]);
        let (p0, p1) = (end(&segs[s0], e0), end(&segs[s1], e1));
        // a smooth silhouette runs on into the next face across their shared edge, even where the faces'
        // normals put the two crossings a little apart
        if (p0[0] - p1[0]).abs() > ss || (p0[1] - p1[1]).abs() > ss {
            continue;
        }
        let (f0, f1) = (end(&segs[s0], 1 - e0), end(&segs[s1], 1 - e1));
        segs[s0].jn[e0] = s1 as u32;
        segs[s0].jf[e0] = [f1[0], f1[1]];
        segs[s1].jn[e1] = s0 as u32;
        segs[s1].jf[e1] = [f0[0], f0[1]];
    }
}

/// Add `id` to every strip that rows `y0_px..=y1_px` (output pixels) reach, margins included.
fn bin_range(bins: &mut [Vec<u32>], id: u32, y0_px: f64, y1_px: f64, h: usize) {
    let lo = ((y0_px - MARGIN as f64) / STRIP as f64).floor().max(0.0) as usize;
    let hi = ((y1_px + MARGIN as f64) / STRIP as f64).floor();
    if hi < 0.0 || lo * STRIP >= h {
        return;
    }
    let hi = (hi as usize).min(bins.len() - 1);
    for b in &mut bins[lo..=hi] {
        b.push(id);
    }
}
