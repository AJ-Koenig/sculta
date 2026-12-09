# `sculta-guide`: assembly-manual pictures, drawn like Blender's EEVEE and Freestyle

`sculta-guide` is an opt-in companion crate and command for Sculta. It draws a scene as a technical
illustration, in the style of an assembly manual. It stays **out of `workspace.default-members`**, so
core `sculta`, `sculta-mcp` and `sculta.wasm` gain no size or tokens.

The renderer follows a common Blender setup for such pictures closely:

- **Shading:** an emission-only toon material. Each face has three constant bands of `(N·L + 1) / 2`
  against a camera-space light, as from a ColorRamp, or one flat colour. Either can be multiplied by an
  image (a sticker). It also matches the GPU's details:
  - shading normals packed to 10-bit signed components;
  - the ramp read through Blender's 257-entry table;
  - images filtered like EEVEE's "Cubic" interpolation.
- **Lines:** Freestyle's visible lines, with Freestyle's own selection and visibility rules:
  - borders;
  - sharp and smooth silhouettes;
  - creases sharper than the crease angle.

  Lines are chained and mitred like Freestyle strokes, with round or tapered ends.
- **Film:** 4 x 4 supersampling reconstructed with EEVEE's Gaussian film filter. The background is
  transparent (straight alpha) and the output is sRGB "Standard".

One run can write several pictures of a scene (**passes**), each with its own objects. Objects can be
drawn without lines, or cut out as holdouts. Typical passes are the parts, an x-ray layer, the parts in
front of it, and the arrows, composited later.

A picture depends only on its scene, camera and style. The platform, the thread count and the order the
strips finish in make no difference: transcendental functions come from `libm`, so every platform rounds
alike.

## Build and run

```bash
cargo build --release -p sculta-guide

# a scene file: OBJ meshes and the objects that place them
sculta-guide scene.json --camera camera.json --style style.json --out picture.png

# a Sculta script: one object per material, looks from the material colours
sculta-guide model.sculta --camera camera.json --out picture.png
```

`--style` is optional; the built-in style is used without it. A style with `passes` writes each pass to
its own `out` file. A pass with no `out` writes to `--out`. `--timing` prints load and render times.

The library has the same entry points: `GuideScene::from_json_file`, `GuideScene::from_poly_mesh`,
`render_rgba`, `render_png`, `render_pass_rgba` and `render_passes`.

## Scene file

```json
{
  "meshes": ["meshes/bracket.obj"],
  "objects": [
    {
      "name": "bracket.01", "group": "parts", "mesh": 0,
      "matrix": [1,0,0,0.3, 0,1,0,0, 0,0,1,0.01, 0,0,0,1],
      "look": {"bands": [[0.28,0.28,0.28], [0.46,0.46,0.46], [0.79,0.79,0.79]], "band_edges": [0.52, 0.78]}
    },
    {
      "name": "servo.01", "mesh": 1,
      "looks": {"s0": {"color": [0.1, 0.1, 0.1]},
                "s1": {"bands": [[0.7,0.7,0.7], [0.87,0.87,0.87], [1,1,1]], "texture": "textures/sticker.pam"}}
    }
  ]
}
```

- `meshes`: Wavefront OBJ files, relative to the scene file. Each is parsed once, however many objects
  place it. The reader handles `v`, `vt`, `vn`, `usemtl` and `f` faces in any of the forms `v`,
  `v/vt`, `v//vn` and `v/vt/vn`. Negative indices work, and n-gons are split into fans.
  - Vertices are kept as written. Lines are found after merging vertices that share a position within
    each object, as Freestyle does.
  - Corner normals (`vn`) shade the triangles and give smooth silhouettes. A face without them is
    flat.
- `matrix`: optional, 16 numbers, row-major, applied to column vectors (Blender's `matrix_world`).
  Normals follow the inverse transpose. A mirroring matrix keeps faces pointing the way their normals do.
- `group`: optional. Passes pick objects by name or by group.
- `look`: optional. Any one of these sets the colour:
  - `bands`: three linear RGB colours, darkest first;
  - `flat`: one linear RGB colour, unshaded;
  - `color`: a display sRGB colour; the style's `band_scale` and `band_lift` turn it into bands.

  `light` and `band_edges` override the style's. With no `look`, the object is grey.

  `texture` multiplies the colour by an image: a binary PPM (`P6`) or PAM (`P7`, RGB or RGB_ALPHA) path
  relative to the scene file, 8-bit display sRGB. Each band becomes `band * (texel * texture_scale +
  texture_offset)`. Texels are linear and premultiplied by alpha (as Blender's GPU textures hold a
  straight-alpha image whose alpha output is unused), repeat, and are filtered by a cubic B-spline (EEVEE's
  "Cubic"). The faces need texture coordinates (`vt`).
- `looks`: optional, looks of the faces under OBJ `usemtl` names, for an object in several colours. Faces
  under other names, or none, take `look`. Lines are found across the whole object, so colours meet
  without a line between them.

The camera is Sculta's camera JSON: `eye`, `target`, `up`, `width`, `height`, and `ortho_height` or
`fov_y_degrees`.

## Style file

Every field is optional; `{}` is the built-in style.

| Field | Default | Meaning |
|---|---|---|
| `light` | `[-0.38, 0.55, 0.74]` | Light direction in camera space (x right, y up, z into the scene) |
| `band_edges` | `[0.52, 0.78]` | Band thresholds on `(N·L + 1) / 2` |
| `band_scale`, `band_lift` | `[0.7, 0.87, 1]`, `[0, 0, 0.09]` | Bands from a `color` look: `min(1, color * scale + lift)` |
| `line_px`, `crease_px` | `4`, `1.8` | Line widths in output pixels (silhouettes and borders; creases) |
| `line_color` | `[0.02, 0.02, 0.02]` | Line colour, linear RGB |
| `crease_angle_deg` | `140` | Freestyle's crease angle |
| `smooth_silhouettes` | `true` | Silhouettes across interpolated normals (Freestyle's face smoothness) |
| `mitre_joins` | `true` | Mitre a chain of lines where it turns; otherwise round |
| `line_ends` | `"round"` | `"round"`, or `"tapered"` (Blender 5.2's `RoundCapShader`) |
| `supersample` | `4` | Samples per pixel along each axis (1 to 8) |
| `filter_radius_px`, `filter_sigma` | `1.5`, `0.284` | EEVEE's film filter: radius, and sigma as a fraction of it |
| `transparent`, `background` | `true`, `[1, 1, 1]` | Transparent film, or this display sRGB background |
| `normal_bits` | `10` | Shading normal precision (16: Blender's "High Quality Normals"; 0: full) |
| `ramp_table` | `257` | Blender's baked ColorRamp table size (0: exact band edges) |
| `depth_eps` | `0` | How much nearer an occluder must be to hide a line (negative: automatic) |
| `threads` | `0` | Worker threads (0: one per core) |
| `debug_lines` | `false` | Colour lines by kind: border red, sharp silhouette green, smooth blue, crease magenta |
| `passes` | `[]` | Pictures to write (below) |

Each pass is `{"out", "include", "no_lines", "holdout", "line_px", "crease_px"}`. The lists hold
object names or groups:

- `include`: the objects drawn (default: all).
- `no_lines`: objects drawn, and hiding lines, but drawing none of their own.
- `holdout`: objects drawn as holes. They hide what is behind them, leave the film transparent there,
  and draw no lines (Blender's Holdout shader).

For example, an x-ray picture and the parts in front of it:

```json
{"passes": [
  {"out": "xray.png", "include": ["xray"]},
  {"out": "front.png", "include": ["parts", "xray"], "holdout": ["xray"]}
]}
```

## From Blender

`tools/blender_export.py` writes a scene file, camera and style from a `.blend`:

```bash
blender -b scene.blend --python crates/sculta-guide/tools/blender_export.py -- out \
    [--scene NAME] [--camera NAME] [--collection NAME ...]
sculta-guide out/scene.json --camera out/camera.json --style out/style.json --out picture.png
```

It exports:

- each mesh once, in local coordinates, as Blender triangulates it, with its corner normals and texture
  coordinates, and `usemtl s<slot>` where its faces use several material slots;
- each object's placement, its group (its first collection) and a look per material slot it uses:
  - a ColorRamp toon material becomes bands, with the material's stops and light, times its image if it
    has one;
  - an Emission shader becomes a flat colour;
  - any other material becomes bands of its base colour;
- the camera;
- the Freestyle crease angle, line widths and film filter size;
- the first line set's collection exclusion, as `no_lines`.

## How close it is

Checked against a 112-picture assembly manual rendered by Blender 5.2: 176 pass images (parts, x-ray,
front and arrows) at up to 2240 x 2700. Every picture used the same exported meshes and cameras.

The differences are measured over foreground pixels, out of 255:

| Pass | Images | Mean difference | Pixels > 32 | Pixels > 96 |
|---|---|---|---|---|
| parts | 112 | 0.69 | 0.155% | 0.017% |
| arrows | 38 | 1.86 | 0.063% | 0.002% |
| x-ray | 13 | 0.55 | 0.092% | 0.002% |
| front | 13 | 1.14 | 0.45% | 0.11% |

Laid out as pages, 0.037% of pixels differ by more than 32 levels once a one-pixel shift is allowed.

On a 10-core Apple M5, Blender's render of the manual (five processes) took 70 s; `sculta-guide` took
15 s, five scenes at a time.

What still differs:

- **Visibility per view edge.** Freestyle decides a line's visibility once per view edge, by a
  majority of its pieces between points where it crosses other lines on screen. `sculta-guide` tests
  every half sample. Where parts touch or pass into each other, Blender can keep or drop a whole piece
  that `sculta-guide` cuts exactly.
- **Sharp turns.** Freestyle narrows the stroke to a point at turns sharper than 120°;
  `sculta-guide` leaves them round.
- **Images.** EEVEE picks a mipmap level for each pixel and filters with the GPU's limited precision;
  `sculta-guide` filters the full image at every sample.
- **Blender's own noise.** Its dither, float32 coin flips on flush faces, and EEVEE z-fighting.
