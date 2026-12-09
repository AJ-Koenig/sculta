//! The scene: triangles with corner normals, grouped into objects that each have a look.

use crate::color::srgb_to_linear;
use crate::style::Look;
use sculta_core::math::Vec3;
use sculta_core::{Material, PolyMesh};
use serde::Deserialize;
use std::path::Path;

/// Triangles in world space, each belonging to an object.
///
/// Every object keeps its own vertices: lines are found per object, as Freestyle finds them per mesh.
#[derive(Debug, Clone, Default)]
pub struct GuideScene {
    pub verts: Vec<Vec3>,
    pub tris: Vec<SceneTri>,
    pub objects: Vec<SceneObject>,
}

/// One triangle of a [`GuideScene`].
#[derive(Debug, Clone, Copy)]
pub struct SceneTri {
    /// Indices into [`GuideScene::verts`], counter-clockwise seen from the front.
    pub v: [u32; 3],
    /// Unit corner normals, which shade the triangle and give smooth silhouettes. `None`: the
    /// triangle's own normal (flat).
    pub n: Option<[[f32; 3]; 3]>,
    /// Index into [`GuideScene::objects`].
    pub object: u32,
}

/// An object: a name, an optional group, and a look.
#[derive(Debug, Clone, Default)]
pub struct SceneObject {
    pub name: String,
    pub group: Option<String>,
    pub look: Look,
}

/// The scene file: meshes (Wavefront OBJ) and the objects that place them.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SceneFile {
    /// OBJ paths, relative to the scene file.
    meshes: Vec<String>,
    objects: Vec<ObjectEntry>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ObjectEntry {
    name: String,
    #[serde(default)]
    group: Option<String>,
    /// Index into `meshes`.
    mesh: usize,
    /// Placement: a 4x4 matrix, row-major, applied to column vectors (Blender's `matrix_world`).
    #[serde(default)]
    matrix: Option<[f64; 16]>,
    #[serde(default)]
    look: Look,
}

/// A triangle of a parsed OBJ: its vertices, and its corner normals when every corner has one.
type ObjTri = ([u32; 3], Option<[[f32; 3]; 3]>);

/// A parsed OBJ.
struct ObjMesh {
    verts: Vec<Vec3>,
    tris: Vec<ObjTri>,
}

impl GuideScene {
    /// Read a scene file (JSON). Each mesh is parsed once, however many objects place it.
    pub fn from_json_file(path: &Path) -> Result<Self, String> {
        let text =
            std::fs::read_to_string(path).map_err(|e| format!("read {}: {e}", path.display()))?;
        let base = path.parent().unwrap_or(Path::new("."));
        Self::from_json_str(&text, base).map_err(|e| format!("{}: {e}", path.display()))
    }

    /// Parse a scene file's JSON; mesh paths are relative to `base_dir`.
    pub fn from_json_str(json: &str, base_dir: &Path) -> Result<Self, String> {
        let file: SceneFile = serde_json::from_str(json).map_err(|e| e.to_string())?;
        let mut meshes: Vec<Option<ObjMesh>> = file.meshes.iter().map(|_| None).collect();
        let mut scene = GuideScene::default();
        for (oi, o) in file.objects.into_iter().enumerate() {
            let slot = meshes.get_mut(o.mesh).ok_or_else(|| {
                format!("object {:?}: mesh {} is not in `meshes`", o.name, o.mesh)
            })?;
            if slot.is_none() {
                let path = base_dir.join(&file.meshes[o.mesh]);
                let bytes =
                    std::fs::read(&path).map_err(|e| format!("read {}: {e}", path.display()))?;
                *slot = Some(parse_obj(&bytes).map_err(|e| format!("{}: {e}", path.display()))?);
            }
            let Some(mesh) = slot.as_ref() else { continue };
            scene.place(mesh, o.matrix.as_ref(), oi as u32);
            scene.objects.push(SceneObject {
                name: o.name,
                group: o.group,
                look: o.look,
            });
        }
        Ok(scene)
    }

    /// A Sculta mesh, one object per material (named after it); faces without a material form an object
    /// named `default`. Looks come from the materials' colours.
    pub fn from_poly_mesh(mesh: &PolyMesh) -> Self {
        let mut scene = GuideScene {
            verts: mesh.verts.clone(),
            tris: Vec::with_capacity(mesh.faces.len()),
            objects: mesh
                .materials
                .iter()
                .map(|m| SceneObject {
                    name: m.name.clone(),
                    group: None,
                    look: look_of(m),
                })
                .collect(),
        };
        let default_obj = scene.objects.len() as u32;
        scene.objects.push(SceneObject {
            name: "default".into(),
            group: None,
            look: Look {
                color: Some([0.8; 3]),
                ..Look::default()
            },
        });
        for (fi, f) in mesh.faces.iter().enumerate() {
            let nv = f.verts.len();
            if nv < 3 {
                continue;
            }
            let object = if (f.mat_id as usize) < mesh.materials.len() {
                f.mat_id as u32
            } else {
                default_obj
            };
            // an n-gon is shaded flat by its own normal, not each fan triangle's
            let n = (nv > 3).then(|| [mesh.face_normal(fi).to_f32_array(); 3]);
            for k in 1..nv - 1 {
                let v = [f.verts[0] as u32, f.verts[k] as u32, f.verts[k + 1] as u32];
                scene.tris.push(SceneTri { v, n, object });
            }
        }
        scene
    }

    /// Append a mesh placed by `matrix`, as object `object`. Normals follow the inverse transpose; a
    /// mirroring matrix reverses each triangle's winding so it keeps facing the way its normals do.
    fn place(&mut self, mesh: &ObjMesh, matrix: Option<&[f64; 16]>, object: u32) {
        let base = self.verts.len() as u32;
        let m = matrix.copied().unwrap_or([
            1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1.,
        ]);
        self.verts.extend(mesh.verts.iter().map(|v| {
            Vec3::new(
                m[0] * v.x + m[1] * v.y + m[2] * v.z + m[3],
                m[4] * v.x + m[5] * v.y + m[6] * v.z + m[7],
                m[8] * v.x + m[9] * v.y + m[10] * v.z + m[11],
            )
        }));
        let a = [[m[0], m[1], m[2]], [m[4], m[5], m[6]], [m[8], m[9], m[10]]];
        // cofactor matrix: the inverse transpose up to the determinant's scale
        let cof = [
            [
                a[1][1] * a[2][2] - a[1][2] * a[2][1],
                a[1][2] * a[2][0] - a[1][0] * a[2][2],
                a[1][0] * a[2][1] - a[1][1] * a[2][0],
            ],
            [
                a[0][2] * a[2][1] - a[0][1] * a[2][2],
                a[0][0] * a[2][2] - a[0][2] * a[2][0],
                a[0][1] * a[2][0] - a[0][0] * a[2][1],
            ],
            [
                a[0][1] * a[1][2] - a[0][2] * a[1][1],
                a[0][2] * a[1][0] - a[0][0] * a[1][2],
                a[0][0] * a[1][1] - a[0][1] * a[1][0],
            ],
        ];
        let det = a[0][0] * cof[0][0] + a[0][1] * cof[0][1] + a[0][2] * cof[0][2];
        let s = if det < 0.0 { -1.0 } else { 1.0 };
        let xn = |n: [f32; 3]| -> [f32; 3] {
            let (x, y, z) = (n[0] as f64, n[1] as f64, n[2] as f64);
            let t = [
                s * (cof[0][0] * x + cof[0][1] * y + cof[0][2] * z),
                s * (cof[1][0] * x + cof[1][1] * y + cof[1][2] * z),
                s * (cof[2][0] * x + cof[2][1] * y + cof[2][2] * z),
            ];
            let l = (t[0] * t[0] + t[1] * t[1] + t[2] * t[2]).sqrt().max(1e-300);
            [(t[0] / l) as f32, (t[1] / l) as f32, (t[2] / l) as f32]
        };
        for &(v, n) in &mesh.tris {
            let mut v = v.map(|i| i + base);
            let mut n = n.map(|n| n.map(xn));
            if det < 0.0 {
                v.reverse();
                if let Some(n) = n.as_mut() {
                    n.reverse();
                }
            }
            self.tris.push(SceneTri { v, n, object });
        }
    }
}

/// A Sculta material's look: an unlit emissive material is drawn flat, anything else in bands of its colour.
fn look_of(m: &Material) -> Look {
    if m.has_emissive() && m.color[0].max(m.color[1]).max(m.color[2]) < 1e-3 {
        let e = m.emissive.map(|c| srgb_to_linear(c as f64));
        return Look {
            flat: Some(e),
            ..Look::default()
        };
    }
    Look {
        color: Some([m.color[0] as f64, m.color[1] as f64, m.color[2] as f64]),
        ..Look::default()
    }
}

/// Parse a Wavefront OBJ: `v`, `vn` and `f` (`v`, `v/vt`, `v//vn`, `v/vt/vn`, negative indices, n-gons
/// as fans). Vertices are kept as written, so open seams stay open.
fn parse_obj(bytes: &[u8]) -> Result<ObjMesh, String> {
    let text = std::str::from_utf8(bytes).map_err(|e| format!("not UTF-8: {e}"))?;
    let mut verts: Vec<Vec3> = Vec::new();
    let mut normals: Vec<[f32; 3]> = Vec::new();
    let mut tris = Vec::new();
    let resolve = |tok: &str, len: usize, what: &str, line: usize| -> Result<usize, String> {
        let i: i64 = tok
            .parse()
            .map_err(|e| format!("line {line}: {what} index {tok:?}: {e}"))?;
        let r = if i > 0 { i - 1 } else { len as i64 + i };
        if i == 0 || r < 0 || r >= len as i64 {
            return Err(format!("line {line}: {what} index {i} out of range"));
        }
        Ok(r as usize)
    };
    let mut corners: Vec<(u32, Option<usize>)> = Vec::new();
    for (ln, raw) in text.lines().enumerate() {
        let line = ln + 1;
        let mut parts = raw.split('#').next().unwrap_or("").split_whitespace();
        match parts.next() {
            Some("v") => {
                let mut c = [0f64; 3];
                for x in &mut c {
                    let t = parts
                        .next()
                        .ok_or_else(|| format!("line {line}: v needs 3 numbers"))?;
                    *x = t
                        .parse()
                        .map_err(|e| format!("line {line}: v {t:?}: {e}"))?;
                }
                verts.push(Vec3::new(c[0], c[1], c[2]));
            }
            Some("vn") => {
                let mut c = [0f32; 3];
                for x in &mut c {
                    let t = parts
                        .next()
                        .ok_or_else(|| format!("line {line}: vn needs 3 numbers"))?;
                    *x = t
                        .parse()
                        .map_err(|e| format!("line {line}: vn {t:?}: {e}"))?;
                }
                normals.push(c);
            }
            Some("f") => {
                corners.clear();
                for tok in parts {
                    let mut it = tok.split('/');
                    let vi = resolve(it.next().unwrap_or(""), verts.len(), "vertex", line)?;
                    let ni = match it.nth(1) {
                        Some(t) if !t.is_empty() => {
                            Some(resolve(t, normals.len(), "normal", line)?)
                        }
                        _ => None,
                    };
                    corners.push((vi as u32, ni));
                }
                if corners.len() < 3 {
                    return Err(format!("line {line}: a face needs 3 corners"));
                }
                let all_n = corners.iter().all(|c| c.1.is_some());
                for k in 1..corners.len() - 1 {
                    let c = [corners[0], corners[k], corners[k + 1]];
                    let n = all_n.then(|| c.map(|(_, ni)| normals[ni.unwrap_or(0)]));
                    tris.push((c.map(|(vi, _)| vi), n));
                }
            }
            _ => {}
        }
    }
    if tris.is_empty() {
        return Err("no faces".into());
    }
    Ok(ObjMesh { verts, tris })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn obj_keeps_seams_normals_and_negative_indices() {
        let obj = b"v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nv 0 0 0\nvn 0 0 1\nf 1//1 2//1 3//1\nf -5 -2 -1\n";
        let m = parse_obj(obj).unwrap();
        assert_eq!(m.verts.len(), 5, "vertices at the same place stay apart");
        assert_eq!(m.tris.len(), 2);
        assert_eq!(m.tris[0].1, Some([[0.0, 0.0, 1.0]; 3]));
        assert_eq!(m.tris[1], ([0, 3, 4], None));
    }

    #[test]
    fn obj_errors_name_the_line() {
        let e = parse_obj(b"v 0 0 0\nf 1 2 3\n").err().unwrap();
        assert!(e.contains("line 2"), "{e}");
    }

    #[test]
    fn a_mirroring_matrix_keeps_triangles_facing_their_normals() {
        let mesh = ObjMesh {
            verts: vec![
                Vec3::new(0.0, 0.0, 0.0),
                Vec3::new(1.0, 0.0, 0.0),
                Vec3::new(0.0, 1.0, 0.0),
            ],
            tris: vec![([0, 1, 2], Some([[0.0, 0.0, 1.0]; 3]))],
        };
        let mut s = GuideScene::default();
        // mirror x, then move by 2 along z
        s.place(
            &mesh,
            Some(&[
                -1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 2., 0., 0., 0., 1.,
            ]),
            0,
        );
        let t = s.tris[0];
        let p = t.v.map(|i| s.verts[i as usize]);
        let geo = (p[1] - p[0]).cross(p[2] - p[0]).normalized();
        let n = t.n.unwrap()[0];
        assert!(geo.z > 0.99 && n[2] > 0.99, "winding {geo:?}, normal {n:?}");
        assert_eq!(p[2], Vec3::new(0.0, 0.0, 2.0));
    }
}
