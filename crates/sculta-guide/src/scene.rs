//! The scene: triangles with corner normals, grouped into objects; every triangle has a look.

use crate::color::srgb_to_linear;
use crate::style::Look;
use crate::texture::Texture;
use sculta_core::math::Vec3;
use sculta_core::{Material, PolyMesh};
use serde::Deserialize;
use std::collections::BTreeMap;
use std::path::Path;

/// Triangles in world space, each belonging to an object and drawn in a look.
///
/// Every object keeps its own vertices: lines are found per object, as Freestyle finds them per mesh.
/// Faces of one object may have different looks (a part in several colours) without a line between them.
#[derive(Debug, Clone, Default)]
pub struct GuideScene {
    pub verts: Vec<Vec3>,
    pub tris: Vec<SceneTri>,
    pub objects: Vec<SceneObject>,
    /// The looks that triangles name.
    pub looks: Vec<Look>,
    /// The images that looks name in [`Look::texture`], by that name.
    pub textures: BTreeMap<String, Texture>,
}

/// One triangle of a [`GuideScene`].
#[derive(Debug, Clone, Copy)]
pub struct SceneTri {
    /// Indices into [`GuideScene::verts`], counter-clockwise seen from the front.
    pub v: [u32; 3],
    /// Unit corner normals, which shade the triangle and give smooth silhouettes. `None`: the
    /// triangle's own normal (flat).
    pub n: Option<[[f32; 3]; 3]>,
    /// Texture coordinates of the corners: u to the right, v up from the image's bottom edge.
    pub uv: Option<[[f32; 2]; 3]>,
    /// Index into [`GuideScene::objects`].
    pub object: u32,
    /// Index into [`GuideScene::looks`].
    pub look: u32,
}

/// An object: a name and an optional group, which passes pick objects by.
#[derive(Debug, Clone, Default)]
pub struct SceneObject {
    pub name: String,
    pub group: Option<String>,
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
    /// The look of every face that `looks` does not name.
    #[serde(default)]
    look: Look,
    /// Looks of the faces under these OBJ `usemtl` names.
    #[serde(default)]
    looks: BTreeMap<String, Look>,
}

/// A triangle of a parsed OBJ.
struct ObjTri {
    v: [u32; 3],
    /// Corner normals, when every corner has one.
    n: Option<[[f32; 3]; 3]>,
    /// Corner texture coordinates, when every corner has them.
    uv: Option<[[f32; 2]; 3]>,
    /// Index into [`ObjMesh::mtls`]: the `usemtl` the face follows.
    mtl: Option<u32>,
}

/// A parsed OBJ.
struct ObjMesh {
    verts: Vec<Vec3>,
    tris: Vec<ObjTri>,
    /// `usemtl` names, in the order they first appear.
    mtls: Vec<String>,
}

impl GuideScene {
    /// Read a scene file (JSON). Each mesh is parsed once, however many objects place it.
    pub fn from_json_file(path: &Path) -> Result<Self, String> {
        let text =
            std::fs::read_to_string(path).map_err(|e| format!("read {}: {e}", path.display()))?;
        let base = path.parent().unwrap_or(Path::new("."));
        Self::from_json_str(&text, base).map_err(|e| format!("{}: {e}", path.display()))
    }

    /// Parse a scene file's JSON; mesh and texture paths are relative to `base_dir`.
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
            if let Some(m) = o.looks.keys().find(|m| !mesh.mtls.contains(m)) {
                return Err(format!(
                    "object {:?}: `looks` names {m:?}, which its mesh's `usemtl` lines do not",
                    o.name
                ));
            }
            let own = scene.looks.len() as u32;
            scene.looks.push(o.look);
            let mut by_name = BTreeMap::new();
            for (m, look) in o.looks {
                by_name.insert(m, scene.looks.len() as u32);
                scene.looks.push(look);
            }
            let mtl_look: Vec<u32> = mesh
                .mtls
                .iter()
                .map(|m| by_name.get(m).copied().unwrap_or(own))
                .collect();
            scene.place(mesh, o.matrix.as_ref(), oi as u32, &mtl_look, own);
            scene.objects.push(SceneObject {
                name: o.name,
                group: o.group,
            });
        }
        for look in &scene.looks {
            let Some(name) = &look.texture else { continue };
            if scene.textures.contains_key(name) {
                continue;
            }
            let path = base_dir.join(name);
            let bytes =
                std::fs::read(&path).map_err(|e| format!("read {}: {e}", path.display()))?;
            let tex =
                Texture::from_netpbm(&bytes).map_err(|e| format!("{}: {e}", path.display()))?;
            scene.textures.insert(name.clone(), tex);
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
                })
                .collect(),
            looks: mesh.materials.iter().map(look_of).collect(),
            textures: BTreeMap::new(),
        };
        let default_obj = scene.objects.len() as u32;
        scene.objects.push(SceneObject {
            name: "default".into(),
            group: None,
        });
        scene.looks.push(Look {
            color: Some([0.8; 3]),
            ..Look::default()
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
                scene.tris.push(SceneTri {
                    v,
                    n,
                    uv: None,
                    object,
                    look: object,
                });
            }
        }
        scene
    }

    /// Append a mesh placed by `matrix`, as object `object`; a face takes the look `mtl_look` gives its
    /// `usemtl` (`own` without one). Normals follow the inverse transpose; a mirroring matrix reverses
    /// each triangle's winding so it keeps facing the way its normals do.
    fn place(
        &mut self,
        mesh: &ObjMesh,
        matrix: Option<&[f64; 16]>,
        object: u32,
        mtl_look: &[u32],
        own: u32,
    ) {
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
        for t in &mesh.tris {
            let mut v = t.v.map(|i| i + base);
            let mut n = t.n.map(|n| n.map(xn));
            let mut uv = t.uv;
            if det < 0.0 {
                v.reverse();
                if let Some(n) = n.as_mut() {
                    n.reverse();
                }
                if let Some(uv) = uv.as_mut() {
                    uv.reverse();
                }
            }
            let look = t
                .mtl
                .and_then(|m| mtl_look.get(m as usize).copied())
                .unwrap_or(own);
            self.tris.push(SceneTri {
                v,
                n,
                uv,
                object,
                look,
            });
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

/// Parse a Wavefront OBJ: `v`, `vt`, `vn`, `usemtl` and `f` (`v`, `v/vt`, `v//vn`, `v/vt/vn`, negative
/// indices, n-gons as fans). Vertices are kept as written, so open seams stay open.
fn parse_obj(bytes: &[u8]) -> Result<ObjMesh, String> {
    let text = std::str::from_utf8(bytes).map_err(|e| format!("not UTF-8: {e}"))?;
    let mut verts: Vec<Vec3> = Vec::new();
    let mut normals: Vec<[f32; 3]> = Vec::new();
    let mut uvs: Vec<[f32; 2]> = Vec::new();
    let mut mtls: Vec<String> = Vec::new();
    let mut mtl: Option<u32> = None;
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
    fn numbers<const N: usize, T>(
        parts: &mut std::str::SplitWhitespace,
        what: &str,
        line: usize,
    ) -> Result<[T; N], String>
    where
        T: std::str::FromStr + Copy + Default,
        T::Err: std::fmt::Display,
    {
        let mut c = [T::default(); N];
        for x in &mut c {
            let t = parts
                .next()
                .ok_or_else(|| format!("line {line}: {what} needs {N} numbers"))?;
            *x = t
                .parse()
                .map_err(|e| format!("line {line}: {what} {t:?}: {e}"))?;
        }
        Ok(c)
    }
    let mut corners: Vec<(u32, Option<usize>, Option<usize>)> = Vec::new();
    for (ln, raw) in text.lines().enumerate() {
        let line = ln + 1;
        let mut parts = raw.split('#').next().unwrap_or("").split_whitespace();
        match parts.next() {
            Some("v") => {
                let c: [f64; 3] = numbers(&mut parts, "v", line)?;
                verts.push(Vec3::new(c[0], c[1], c[2]));
            }
            Some("vn") => normals.push(numbers(&mut parts, "vn", line)?),
            Some("vt") => uvs.push(numbers(&mut parts, "vt", line)?),
            Some("usemtl") => {
                let name = parts.collect::<Vec<_>>().join(" ");
                let i = match mtls.iter().position(|m| *m == name) {
                    Some(i) => i,
                    None => {
                        mtls.push(name);
                        mtls.len() - 1
                    }
                };
                mtl = Some(i as u32);
            }
            Some("f") => {
                corners.clear();
                for tok in parts {
                    let mut it = tok.split('/');
                    let vi = resolve(it.next().unwrap_or(""), verts.len(), "vertex", line)?;
                    let ti = match it.next() {
                        Some(t) if !t.is_empty() => Some(resolve(t, uvs.len(), "texture", line)?),
                        _ => None,
                    };
                    let ni = match it.next() {
                        Some(t) if !t.is_empty() => {
                            Some(resolve(t, normals.len(), "normal", line)?)
                        }
                        _ => None,
                    };
                    corners.push((vi as u32, ti, ni));
                }
                if corners.len() < 3 {
                    return Err(format!("line {line}: a face needs 3 corners"));
                }
                let all_n = corners.iter().all(|c| c.2.is_some());
                let all_t = corners.iter().all(|c| c.1.is_some());
                for k in 1..corners.len() - 1 {
                    let c = [corners[0], corners[k], corners[k + 1]];
                    tris.push(ObjTri {
                        v: c.map(|(vi, _, _)| vi),
                        n: all_n.then(|| c.map(|(_, _, ni)| normals[ni.unwrap_or(0)])),
                        uv: all_t.then(|| c.map(|(_, ti, _)| uvs[ti.unwrap_or(0)])),
                        mtl,
                    });
                }
            }
            _ => {}
        }
    }
    if tris.is_empty() {
        return Err("no faces".into());
    }
    Ok(ObjMesh { verts, tris, mtls })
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
        assert_eq!(m.tris[0].n, Some([[0.0, 0.0, 1.0]; 3]));
        assert_eq!((m.tris[1].v, m.tris[1].n), ([0, 3, 4], None));
    }

    #[test]
    fn obj_reads_texture_coordinates_and_materials() {
        let obj = b"v 0 0 0\nv 1 0 0\nv 1 1 0\nvt 0 0\nvt 1 0\nvt 1 1\nf 1 2 3\nusemtl s1\nf 1/1 2/2 3/3\nusemtl s0\nf 1/1/ 2/2/ 3/3/\nusemtl s1\nf 3 2 1\n";
        let m = parse_obj(obj).unwrap();
        assert_eq!(m.mtls, ["s1", "s0"]);
        let mtl: Vec<_> = m.tris.iter().map(|t| t.mtl).collect();
        assert_eq!(mtl, [None, Some(0), Some(1), Some(0)]);
        assert_eq!(m.tris[0].uv, None);
        assert_eq!(m.tris[1].uv, Some([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]]));
        assert_eq!(m.tris[2].uv, m.tris[1].uv);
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
            tris: vec![ObjTri {
                v: [0, 1, 2],
                n: Some([[0.0, 0.0, 1.0]; 3]),
                uv: Some([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]),
                mtl: None,
            }],
            mtls: Vec::new(),
        };
        let mut s = GuideScene::default();
        // mirror x, then move by 2 along z
        s.place(
            &mesh,
            Some(&[
                -1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 2., 0., 0., 0., 1.,
            ]),
            0,
            &[],
            0,
        );
        let t = s.tris[0];
        let p = t.v.map(|i| s.verts[i as usize]);
        let geo = (p[1] - p[0]).cross(p[2] - p[0]).normalized();
        let n = t.n.unwrap()[0];
        assert!(geo.z > 0.99 && n[2] > 0.99, "winding {geo:?}, normal {n:?}");
        assert_eq!(p[2], Vec3::new(0.0, 0.0, 2.0));
        assert_eq!(
            t.uv.unwrap()[2],
            [0.0, 0.0],
            "texture coordinates follow their corners"
        );
    }
}
