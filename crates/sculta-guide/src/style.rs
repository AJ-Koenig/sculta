//! The style file: how pictures are drawn, and which pictures one run writes.

use serde::Deserialize;

/// How pictures are drawn. Every field has a default, so `{}` is a complete style.
///
/// The defaults reproduce a Blender scene with an emission-only toon material (three constant bands of
/// `(N·L + 1) / 2`), Freestyle lines (silhouettes, borders and creases, visible lines only) and EEVEE's
/// film filter on a transparent background.
#[derive(Debug, Clone, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct GuideStyle {
    /// Light direction in camera space, as Blender's Vector Transform node gives it (x right, y up,
    /// z forward into the scene). An object's [`Look::light`] overrides it.
    pub light: [f64; 3],
    /// The two band thresholds on `(N·L + 1) / 2`. An object's [`Look::band_edges`] overrides them.
    pub band_edges: [f64; 2],
    /// For a [`Look::color`], each band's colour is `min(1, color * scale + lift)` (display sRGB).
    pub band_scale: [f64; 3],
    /// See [`GuideStyle::band_scale`].
    pub band_lift: [f64; 3],
    /// Silhouette and border lines: full width in output pixels.
    pub line_px: f64,
    /// Crease lines: full width in output pixels.
    pub crease_px: f64,
    /// Line colour, linear RGB.
    pub line_color: [f64; 3],
    /// Edges whose faces meet at less than this angle are creases (Freestyle's crease angle).
    pub crease_angle_deg: f64,
    /// Draw silhouettes across smooth (interpolated) normals, as Freestyle's face smoothness does.
    pub smooth_silhouettes: bool,
    /// Where a chain of lines turns at a vertex, join the strokes with a mitre (Freestyle's strip);
    /// otherwise every run of a line ends round.
    pub mitre_joins: bool,
    /// The ends of a chain of lines.
    pub line_ends: LineEnds,
    /// Samples per pixel along each axis (1 to 8).
    pub supersample: usize,
    /// Film filter radius in pixels (EEVEE's "Filter Size").
    pub filter_radius_px: f64,
    /// Gaussian sigma as a fraction of the filter radius (EEVEE: 0.284).
    pub filter_sigma: f64,
    /// Transparent background (straight alpha). Otherwise [`GuideStyle::background`].
    pub transparent: bool,
    /// Background colour, display sRGB, when not transparent.
    pub background: [f64; 3],
    /// Shading normals are packed like Blender's GPU normals: signed components of this many bits,
    /// truncated toward zero (10 is Blender's default, 16 its "High Quality Normals"; 0 keeps full
    /// precision). Lines always use the full normals.
    pub normal_bits: u32,
    /// Blender bakes a ColorRamp of more than two stops into a table of this many entries and reads it at
    /// `floor(fac * (n - 1))`, which moves each band edge up to the next step. 0 or 1: exact edges.
    pub ramp_table: usize,
    /// An occluder must be nearer than a line by more than this (scene units) to hide it. Freestyle uses
    /// 0. A negative value picks 0 for orthographic cameras and 1e-5 for perspective ones.
    pub depth_eps: f64,
    /// Worker threads (0: one per core).
    pub threads: usize,
    /// Draw each kind of line in its own colour (border red, sharp silhouette green, smooth silhouette
    /// blue, crease magenta), to check which edges become lines.
    pub debug_lines: bool,
    /// Several pictures of the scene in one run. Empty: one picture of every object.
    pub passes: Vec<Pass>,
}

impl Default for GuideStyle {
    fn default() -> Self {
        Self {
            light: [-0.38, 0.55, 0.74],
            band_edges: [0.52, 0.78],
            band_scale: [0.7, 0.87, 1.0],
            band_lift: [0.0, 0.0, 0.09],
            line_px: 4.0,
            crease_px: 1.8,
            line_color: [0.02, 0.02, 0.02],
            crease_angle_deg: 140.0,
            smooth_silhouettes: true,
            mitre_joins: true,
            line_ends: LineEnds::Round,
            supersample: 4,
            filter_radius_px: 1.5,
            filter_sigma: 0.284,
            transparent: true,
            background: [1.0, 1.0, 1.0],
            normal_bits: 10,
            ramp_table: 257,
            depth_eps: 0.0,
            threads: 0,
            debug_lines: false,
            passes: Vec::new(),
        }
    }
}

/// The ends of a chain of lines.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum LineEnds {
    /// A half disc.
    #[default]
    Round,
    /// Blender 5.2's `RoundCapShader`: the stroke runs on one line width past its end, narrowing to a
    /// point in `max(5, width)` steps.
    Tapered,
}

/// A face's look: toon bands, a flat colour, or bands derived from one colour, optionally times an image.
///
/// With none of `bands`, `flat` and `color`, the face is drawn in grey bands.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Look {
    /// The three band colours, darkest first, linear RGB (a Blender ColorRamp's stop colours).
    pub bands: Option<[[f64; 3]; 3]>,
    /// One colour with no shading, linear RGB (an emission shader).
    pub flat: Option<[f64; 3]>,
    /// A base colour, display sRGB; the bands follow [`GuideStyle::band_scale`] and
    /// [`GuideStyle::band_lift`].
    pub color: Option<[f64; 3]>,
    /// The light, camera space (default: the style's).
    pub light: Option<[f64; 3]>,
    /// The band thresholds (default: the style's).
    pub band_edges: Option<[f64; 2]>,
    /// An image multiplying the colour (a sticker): each band becomes `band * (texel * texture_scale +
    /// texture_offset)`. In a scene file, a binary PPM or PAM path relative to the file, 8-bit display
    /// sRGB; texels are linear and premultiplied by alpha, repeat, and are filtered like Blender's "Cubic"
    /// interpolation. Faces need texture coordinates.
    pub texture: Option<String>,
    /// See [`Look::texture`] (default: 1).
    pub texture_scale: Option<[f64; 3]>,
    /// See [`Look::texture`] (default: 0), linear RGB.
    pub texture_offset: Option<[f64; 3]>,
}

/// One picture of a multi-picture run.
///
/// Objects are picked by name or by group: an entry matches an object whose `name` or `group` it equals.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Pass {
    /// Output PNG path. The command writes a pass without one to its `--out`.
    pub out: String,
    /// Objects drawn in this picture (absent: all).
    pub include: Option<Vec<String>>,
    /// Objects drawn and hiding lines, but drawing no lines of their own.
    pub no_lines: Vec<String>,
    /// Objects drawn as depth-tested holes (Blender's Holdout shader): they hide what is behind them,
    /// leave the picture transparent there and draw no lines.
    pub holdout: Vec<String>,
    /// This picture's [`GuideStyle::line_px`].
    pub line_px: Option<f64>,
    /// This picture's [`GuideStyle::crease_px`].
    pub crease_px: Option<f64>,
}
