//! Images on faces ([`crate::Look::texture`]), sampled like Blender's "Cubic" image interpolation.

use crate::color::srgb_to_linear;

/// An image: linear RGB premultiplied by alpha, as Blender's GPU textures hold an 8-bit sRGB image with
/// straight alpha whose alpha output is not used.
#[derive(Debug, Clone, Default)]
pub struct Texture {
    pub width: usize,
    pub height: usize,
    /// Row-major, the top row first.
    pub texels: Vec<[f32; 3]>,
}

impl Texture {
    /// Read a binary PPM (`P6`) or PAM (`P7`, `RGB` or `RGB_ALPHA`) with 8-bit display sRGB colours.
    pub fn from_netpbm(bytes: &[u8]) -> Result<Self, String> {
        let mut pos = 0usize;
        // header tokens up to the binary data
        let token = |pos: &mut usize| -> Option<String> {
            loop {
                while *pos < bytes.len() && bytes[*pos].is_ascii_whitespace() {
                    *pos += 1;
                }
                if *pos < bytes.len() && bytes[*pos] == b'#' {
                    while *pos < bytes.len() && bytes[*pos] != b'\n' {
                        *pos += 1;
                    }
                    continue;
                }
                break;
            }
            let start = *pos;
            while *pos < bytes.len() && !bytes[*pos].is_ascii_whitespace() {
                *pos += 1;
            }
            (*pos > start).then(|| String::from_utf8_lossy(&bytes[start..*pos]).into_owned())
        };
        let num = |t: Option<String>, what: &str| -> Result<usize, String> {
            t.ok_or_else(|| format!("missing {what}"))?
                .parse()
                .map_err(|e| format!("{what}: {e}"))
        };
        let (w, h, depth, maxval) = match token(&mut pos).as_deref() {
            Some("P6") => {
                let w = num(token(&mut pos), "width")?;
                let h = num(token(&mut pos), "height")?;
                let m = num(token(&mut pos), "maxval")?;
                (w, h, 3, m)
            }
            Some("P7") => {
                let (mut w, mut h, mut d, mut m) = (0, 0, 0, 0);
                loop {
                    match token(&mut pos).as_deref() {
                        Some("WIDTH") => w = num(token(&mut pos), "WIDTH")?,
                        Some("HEIGHT") => h = num(token(&mut pos), "HEIGHT")?,
                        Some("DEPTH") => d = num(token(&mut pos), "DEPTH")?,
                        Some("MAXVAL") => m = num(token(&mut pos), "MAXVAL")?,
                        Some("TUPLTYPE") => {
                            token(&mut pos);
                        }
                        Some("ENDHDR") => break,
                        Some(t) => return Err(format!("unknown PAM header field {t:?}")),
                        None => return Err("PAM header has no ENDHDR".into()),
                    }
                }
                (w, h, d, m)
            }
            _ => return Err("not a binary PPM (P6) or PAM (P7) image".into()),
        };
        if maxval != 255 || !(depth == 3 || depth == 4) {
            return Err(format!(
                "only 8-bit RGB or RGBA images are read (depth {depth}, maxval {maxval})"
            ));
        }
        if w == 0 || h == 0 || w > 1 << 15 || h > 1 << 15 {
            return Err(format!("bad image size {w} x {h}"));
        }
        pos += 1; // the single whitespace byte before the data
        let data = bytes
            .get(pos..pos + w * h * depth)
            .ok_or("the image data is shorter than its header says")?;
        let lin: Vec<f32> = (0..256)
            .map(|b| srgb_to_linear(b as f64 / 255.0) as f32)
            .collect();
        let texels = data
            .chunks_exact(depth)
            .map(|p| {
                let a = if depth == 4 { p[3] as f32 / 255.0 } else { 1.0 };
                [
                    lin[p[0] as usize] * a,
                    lin[p[1] as usize] * a,
                    lin[p[2] as usize] * a,
                ]
            })
            .collect();
        Ok(Texture {
            width: w,
            height: h,
            texels,
        })
    }

    /// The image at texture coordinates (u, v) (v up from the bottom edge), repeating, filtered by a
    /// cubic B-spline over 4 x 4 texels: EEVEE's "Cubic" interpolation.
    pub(crate) fn sample(&self, u: f64, v: f64) -> [f32; 3] {
        let (w, h) = (self.width as i64, self.height as i64);
        let x = u * w as f64 - 0.5;
        let y = v * h as f64 - 0.5;
        let (x0, y0) = (x.floor(), y.floor());
        let (wx, wy) = (bspline(x - x0), bspline(y - y0));
        let (x0, y0) = (x0 as i64, y0 as i64);
        let mut acc = [0f64; 3];
        for (j, wyj) in wy.iter().enumerate() {
            // rows counted from the bottom, stored from the top
            let row = (h - 1 - (y0 - 1 + j as i64).rem_euclid(h)) as usize;
            for (i, wxi) in wx.iter().enumerate() {
                let col = (x0 - 1 + i as i64).rem_euclid(w) as usize;
                let t = self.texels[row * self.width + col];
                let k = wxi * wyj;
                for (a, c) in acc.iter_mut().zip(t) {
                    *a += k * c as f64;
                }
            }
        }
        acc.map(|a| a as f32)
    }
}

/// Uniform cubic B-spline weights of the four texels around a sample `f` (0..1) past the second.
fn bspline(f: f64) -> [f64; 4] {
    let f2 = f * f;
    let f3 = f2 * f;
    let w3 = f3 / 6.0;
    let w0 = -w3 + f2 * 0.5 - f * 0.5 + 1.0 / 6.0;
    let w1 = f3 * 0.5 - f2 + 2.0 / 3.0;
    let w2 = 1.0 - w0 - w1 - w3;
    [w0, w1, w2, w3]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn netpbm_images_become_linear_premultiplied_texels() {
        let ppm = b"P6\n# a comment\n2 1\n255\n\xff\x00\x00\x00\x00\xff";
        let t = Texture::from_netpbm(ppm).unwrap();
        assert_eq!((t.width, t.height), (2, 1));
        assert_eq!(t.texels, [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]);
        let pam = b"P7\nWIDTH 1\nHEIGHT 1\nDEPTH 4\nMAXVAL 255\nTUPLTYPE RGB_ALPHA\nENDHDR\n\xff\xff\xff\x00";
        let t = Texture::from_netpbm(pam).unwrap();
        assert_eq!(t.texels, [[0.0; 3]], "colour is premultiplied by alpha");
        assert!(Texture::from_netpbm(b"P6\n2 2\n255\n\x00").is_err());
    }

    #[test]
    fn cubic_sampling_repeats_and_keeps_flat_areas_flat() {
        let t = Texture {
            width: 4,
            height: 2,
            texels: vec![[0.5; 3]; 8],
        };
        let c = t.sample(0.3, -1.7);
        assert!((c[0] - 0.5).abs() < 1e-6, "{c:?}");
        // the bottom row is v = 0
        let mut t = Texture {
            width: 1,
            height: 2,
            texels: vec![[1.0; 3], [0.0; 3]],
        };
        let bottom = t.sample(0.5, 0.25)[0];
        let top = t.sample(0.5, 0.75)[0];
        assert!(top > bottom, "top {top}, bottom {bottom}");
        t.texels.swap(0, 1);
        assert!(t.sample(0.5, 0.25)[0] > t.sample(0.5, 0.75)[0]);
    }
}
