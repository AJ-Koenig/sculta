//! What a STEP export did for each solid: written as analytic B-Rep after passing
//! [`crate::brep_check`] (possibly with a few faces demoted to planar facets), or written as
//! faceted STEP and why.
//!
//! The scene-level summary is stamped into the file's `FILE_DESCRIPTION`, so every STEP file
//! carries its own check result. [`StepStamp::parse`] reads it back, which lets the CLI, MCP
//! server, and WASM bindings report fallbacks without changing any export signature.

use crate::step_brep::Fallback;

/// Marker that starts the check stamp inside `FILE_DESCRIPTION`.
pub const STAMP_PREFIX: &str = "sculta-check v1";

/// How STEP export treats analytic lifting.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum StepMode {
    /// Write checked analytic B-Rep. A failure localized to a face, edge, or vertex demotes only
    /// the faces involved to planar facets; any other failure falls back to faceted STEP for the
    /// whole solid.
    #[default]
    Auto,
    /// Always write faceted (planar-face) STEP.
    Faceted,
    /// Like `Auto`, but fail the export instead of falling back or demoting faces.
    Strict,
}

impl StepMode {
    /// Parse `auto`, `faceted`, or `strict` (case-insensitive).
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "" | "auto" => Ok(Self::Auto),
            "faceted" => Ok(Self::Faceted),
            "strict" => Ok(Self::Strict),
            other => Err(format!("unknown STEP mode '{other}' (expected auto|faceted|strict)")),
        }
    }

    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Faceted => "faceted",
            Self::Strict => "strict",
        }
    }
}

/// Outcome for one exported part.
#[derive(Clone, Debug, PartialEq)]
pub struct SolidReport {
    pub part: String,
    /// `None` when the part was written as checked analytic B-Rep.
    pub fallback: Option<Fallback>,
    pub faces: usize,
    pub analytic_faces: usize,
    pub vol_mesh: f64,
    pub vol_brep: f64,
    pub vol_bound: f64,
    /// Analytic faces written as planar facets after a localized lift or check failure (the
    /// solid itself stays analytic).
    pub demoted_faces: usize,
}

/// Outcome for a whole STEP export.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct StepReport {
    pub mode: StepMode,
    pub solids: Vec<SolidReport>,
}

impl StepReport {
    /// Scene-level summary, as stamped into the file header.
    #[must_use]
    pub fn stamp(&self) -> StepStamp {
        let mut st = StepStamp {
            mode: self.mode.label().to_owned(),
            solids: self.solids.len(),
            ..StepStamp::default()
        };
        for s in &self.solids {
            if s.fallback.is_none() {
                st.analytic_solids += 1;
            }
            st.faces += s.faces;
            st.analytic_faces += s.analytic_faces;
            st.vol_mesh += s.vol_mesh;
            st.vol_brep += s.vol_brep;
            st.vol_bound += s.vol_bound;
            st.demoted += s.demoted_faces;
            if let Some(fb) = s.fallback.as_ref().filter(|fb| fb.is_downgrade()) {
                st.downgrades += 1;
                if st.fallback.is_none() {
                    st.fallback = Some(format!("{}: {fb}", s.part));
                }
            }
        }
        st
    }

    /// First downgraded part, if any.
    #[must_use]
    pub fn first_downgrade(&self) -> Option<(&str, &Fallback)> {
        self.solids.iter().find_map(|s| {
            s.fallback
                .as_ref()
                .filter(|fb| fb.is_downgrade())
                .map(|fb| (s.part.as_str(), fb))
        })
    }
}

/// Scene-level check summary carried in a STEP file's header.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct StepStamp {
    pub mode: String,
    pub solids: usize,
    pub analytic_solids: usize,
    pub faces: usize,
    pub analytic_faces: usize,
    /// Signed mesh volume, in model units cubed.
    pub vol_mesh: f64,
    /// Estimated analytic B-Rep volume (equals `vol_mesh` for faceted solids).
    pub vol_brep: f64,
    pub vol_bound: f64,
    /// Parts whose analytic export was attempted and rejected.
    pub downgrades: usize,
    /// Analytic faces demoted to planar facets inside otherwise analytic solids.
    pub demoted: usize,
    /// First downgrade as `part: reason`.
    pub fallback: Option<String>,
}

impl StepStamp {
    /// One ASCII line for `FILE_DESCRIPTION`. The free-text fallback reason comes last.
    #[must_use]
    pub fn to_header(&self) -> String {
        let fallback = self
            .fallback
            .as_deref()
            .map(sanitize)
            .unwrap_or_else(|| "none".to_owned());
        format!(
            "{STAMP_PREFIX} mode={} solids={}/{} faces={}/{} vol_mesh={:.9e} vol_brep={:.9e} vol_bound={:.3e} downgrades={} demoted={} fallback={fallback}",
            self.mode,
            self.analytic_solids,
            self.solids,
            self.analytic_faces,
            self.faces,
            self.vol_mesh,
            self.vol_brep,
            self.vol_bound,
            self.downgrades,
            self.demoted,
        )
    }

    /// Read the stamp back from STEP bytes (only the header is scanned).
    #[must_use]
    pub fn parse(bytes: &[u8]) -> Option<Self> {
        let head = &bytes[..bytes.len().min(8192)];
        let text = std::str::from_utf8(head).ok().or_else(|| {
            // A truncated multi-byte char at the cut: retry on the valid prefix.
            let end = std::str::from_utf8(head).err()?.valid_up_to();
            std::str::from_utf8(&head[..end]).ok()
        })?;
        let start = text.find(STAMP_PREFIX)? + STAMP_PREFIX.len();
        let rest = &text[start..];
        let line = &rest[..rest.find('\'')?];
        let (fields, fallback) = match line.find(" fallback=") {
            Some(i) => (&line[..i], Some(line[i + " fallback=".len()..].to_owned())),
            None => (line, None),
        };
        let mut st = Self {
            fallback: fallback.filter(|f| f != "none"),
            ..Self::default()
        };
        let ratio = |v: &str| -> Option<(usize, usize)> {
            let (a, b) = v.split_once('/')?;
            Some((a.parse().ok()?, b.parse().ok()?))
        };
        for kv in fields.split_whitespace() {
            let (k, v) = kv.split_once('=')?;
            match k {
                "mode" => st.mode = v.to_owned(),
                "solids" => (st.analytic_solids, st.solids) = ratio(v)?,
                "faces" => (st.analytic_faces, st.faces) = ratio(v)?,
                "vol_mesh" => st.vol_mesh = v.parse().ok()?,
                "vol_brep" => st.vol_brep = v.parse().ok()?,
                "vol_bound" => st.vol_bound = v.parse().ok()?,
                "downgrades" => st.downgrades = v.parse().ok()?,
                "demoted" => st.demoted = v.parse().ok()?,
                _ => {}
            }
        }
        Some(st)
    }

    /// A one-line notice when any part fell back to faceted STEP or had faces demoted to
    /// facets; `None` when nothing was downgraded (the common case costs zero output).
    #[must_use]
    pub fn summary_line(&self) -> Option<String> {
        let demoted = (self.demoted > 0).then(|| {
            let s = if self.demoted == 1 { "" } else { "s" };
            format!("{} face{s} demoted to planar facets", self.demoted)
        });
        if self.downgrades == 0 {
            return demoted.map(|d| format!("step: {d}; the rest is analytic B-Rep"));
        }
        let why = self.fallback.as_deref().unwrap_or("unknown reason");
        let mut line = format!(
            "step: {} of {} solids written as faceted fallback ({why})",
            self.downgrades, self.solids
        );
        if let Some(d) = demoted {
            line.push_str("; ");
            line.push_str(&d);
        }
        Some(line)
    }
}

/// Keep header text to printable ASCII without STEP string delimiters, capped in length.
fn sanitize(s: &str) -> String {
    let mut out: String = s
        .chars()
        .map(|c| if c.is_ascii_graphic() && c != '\'' && c != '\\' || c == ' ' { c } else { '_' })
        .collect();
    if out.len() > 200 {
        out.truncate(197);
        out.push_str("...");
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::brep_check::Defect;

    #[test]
    fn stamp_round_trips_through_header() {
        let report = StepReport {
            mode: StepMode::Auto,
            solids: vec![
                SolidReport {
                    part: "nut".into(),
                    fallback: None,
                    faces: 10,
                    analytic_faces: 8,
                    vol_mesh: 660.188,
                    vol_brep: 659.8,
                    vol_bound: 0.12,
                    demoted_faces: 2,
                },
                SolidReport {
                    part: "plate's".into(),
                    fallback: Some(Fallback::Check(Defect::LoopCrossing { face: 3 })),
                    faces: 4,
                    analytic_faces: 0,
                    vol_mesh: 1.5,
                    vol_brep: 1.5,
                    vol_bound: 0.0,
                    demoted_faces: 0,
                },
            ],
        };
        let st = report.stamp();
        assert_eq!((st.analytic_solids, st.solids, st.downgrades), (1, 2, 1));
        let header = format!("FILE_DESCRIPTION(('x','{}'),'2;1');", st.to_header());
        let back = StepStamp::parse(header.as_bytes()).unwrap();
        assert_eq!(back.faces, 14);
        assert_eq!(back.analytic_faces, 8);
        assert!((back.vol_brep - 661.3).abs() < 1e-6);
        assert_eq!(
            back.fallback.as_deref(),
            Some("plate_s: check failed: face 3 has crossing or overlapping loops")
        );
        assert_eq!(back.demoted, 2);
        let line = back.summary_line().unwrap();
        assert!(line.starts_with("step: 1 of 2 solids"), "{line}");
        assert!(line.ends_with("; 2 faces demoted to planar facets"), "{line}");
    }

    #[test]
    fn demoted_faces_alone_are_reported() {
        let st = StepStamp {
            mode: "auto".into(),
            solids: 1,
            analytic_solids: 1,
            demoted: 1,
            ..StepStamp::default()
        };
        let back = StepStamp::parse(format!("('{}')", st.to_header()).as_bytes()).unwrap();
        assert_eq!((back.downgrades, back.demoted), (0, 1));
        assert_eq!(
            back.summary_line().as_deref(),
            Some("step: 1 face demoted to planar facets; the rest is analytic B-Rep")
        );
        // Stamps written before demotion existed parse with zero demoted faces.
        let old = "('sculta-check v1 mode=auto solids=1/1 faces=6/6 vol_mesh=1 vol_brep=1 vol_bound=0 downgrades=0 fallback=none')";
        assert_eq!(StepStamp::parse(old.as_bytes()).unwrap().demoted, 0);
    }

    #[test]
    fn clean_and_requested_exports_say_nothing() {
        for fb in [None, Some(Fallback::Requested), Some(Fallback::NoAnalyticSurfaces)] {
            let r = StepReport {
                mode: StepMode::Auto,
                solids: vec![SolidReport {
                    part: "p".into(),
                    fallback: fb,
                    faces: 6,
                    analytic_faces: 6,
                    vol_mesh: 1.0,
                    vol_brep: 1.0,
                    vol_bound: 0.0,
                    demoted_faces: 0,
                }],
            };
            assert_eq!(r.stamp().summary_line(), None);
        }
    }

    #[test]
    fn mode_parses() {
        assert_eq!(StepMode::parse("Faceted").unwrap(), StepMode::Faceted);
        assert_eq!(StepMode::parse("").unwrap(), StepMode::Auto);
        assert!(StepMode::parse("nurbs").is_err());
    }
}
