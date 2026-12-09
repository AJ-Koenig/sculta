//! sculta-guide: assembly-manual pictures, drawn the way Blender's EEVEE and Freestyle draw them.
//!
//! An opt-in Sculta crate (not in the default workspace members) with a library and a `sculta-guide`
//! command. It draws a scene as a technical illustration:
//! - **shading**: three constant bands of `(N·L + 1) / 2` per face (an emission-only toon material
//!   driven by a ColorRamp), or a flat colour, optionally times an image (a sticker);
//! - **lines**: silhouettes (sharp and smooth), borders and creases, visible lines only, chained and
//!   mitred like Freestyle's strokes;
//! - **film**: supersampled and reconstructed with EEVEE's Gaussian film filter, transparent background,
//!   sRGB "Standard" output.
//!
//! A style can ask for several pictures of one scene in one run ([`Pass`]): some objects only, some
//! drawn without lines, some cut out as holdouts (an x-ray layer, the parts in front of it, the arrows).
//!
//! Scenes come from a scene file (Wavefront OBJ meshes placed by matrices, see [`GuideScene`]), from a
//! Sculta mesh ([`GuideScene::from_poly_mesh`]), or are built directly.
//!
//! A picture depends only on its scene, camera and style: not on the platform, the thread count or the
//! order strips finish. Transcendental functions come from `libm`, so every platform rounds alike.

mod color;
mod render;
mod scene;
mod strip;
mod style;
mod texture;

pub use render::{render_pass_rgba, render_passes, render_png, render_rgba};
pub use scene::{GuideScene, SceneObject, SceneTri};
pub use sculta_core::render::Camera;
pub use style::{GuideStyle, LineEnds, Look, Pass};
pub use texture::Texture;
