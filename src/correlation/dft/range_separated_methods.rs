//! Named range-separated recipes shared by input dispatch and capability checks.
//! A dispersion suffix selects a published electronic functional AND its
//! correction; it must never silently mean "the uncorrected LibXC component".
use super::rks::RksOptions;
use crate::dispersion::{
    dft_d3::{D3Config, D3Damping},
    dft_d4::D4Config,
    MolecularCorrectionOptions,
};
use anyhow::{ensure, Result};

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Correction {
    Chg,
    None,
    D3Zero,
    D3Bj,
    D4,
}

#[derive(Clone, Copy, Debug)]
pub struct RangeSeparatedMethod {
    pub keyword: &'static str,
    pub libxc: &'static str,
    pub correction: Correction,
    pub dispersion_name: &'static str,
}

/// Canonical complete recipes. The D3(BJ)/D4 variants replace VV10 in the
/// V electronic functional; original wB97X-D3 has its own refitted functional.
pub const METHODS: &[RangeSeparatedMethod] = &[
    RangeSeparatedMethod {
        keyword: "wb97x-d",
        libxc: "hyb_gga_xc_wb97x_d",
        correction: Correction::Chg,
        dispersion_name: "",
    },
    RangeSeparatedMethod {
        keyword: "wb97",
        libxc: "hyb_gga_xc_wb97",
        correction: Correction::None,
        dispersion_name: "",
    },
    RangeSeparatedMethod {
        keyword: "wb97x",
        libxc: "hyb_gga_xc_wb97x",
        correction: Correction::None,
        dispersion_name: "",
    },
    RangeSeparatedMethod {
        keyword: "wb97x-v",
        libxc: "hyb_gga_xc_wb97x_v",
        correction: Correction::None,
        dispersion_name: "",
    },
    RangeSeparatedMethod {
        keyword: "wb97m-v",
        libxc: "hyb_mgga_xc_wb97m_v",
        correction: Correction::None,
        dispersion_name: "",
    },
    RangeSeparatedMethod {
        keyword: "wb97x-d3",
        libxc: "hyb_gga_xc_wb97x_d3",
        correction: Correction::D3Zero,
        dispersion_name: "wb97x",
    },
    RangeSeparatedMethod {
        keyword: "wb97x-d3bj",
        libxc: "hyb_gga_xc_wb97x_v",
        correction: Correction::D3Bj,
        dispersion_name: "wb97x",
    },
    RangeSeparatedMethod {
        keyword: "wb97m-d3bj",
        libxc: "hyb_mgga_xc_wb97m_v",
        correction: Correction::D3Bj,
        dispersion_name: "wb97m",
    },
    RangeSeparatedMethod {
        keyword: "wb97x-d4",
        libxc: "hyb_gga_xc_wb97x_v",
        correction: Correction::D4,
        dispersion_name: "wb97x",
    },
    RangeSeparatedMethod {
        keyword: "wb97m-d4",
        libxc: "hyb_mgga_xc_wb97m_v",
        correction: Correction::D4,
        dispersion_name: "wb97m",
    },
    RangeSeparatedMethod {
        keyword: "cam-b3lyp",
        libxc: "hyb_gga_xc_cam_b3lyp",
        correction: Correction::None,
        dispersion_name: "",
    },
    RangeSeparatedMethod {
        keyword: "lc-wpbe",
        libxc: "hyb_gga_xc_lc_wpbe",
        correction: Correction::None,
        dispersion_name: "",
    },
    RangeSeparatedMethod {
        keyword: "lc-blyp",
        libxc: "hyb_gga_xc_lc_blyp",
        correction: Correction::None,
        dispersion_name: "",
    },
    RangeSeparatedMethod {
        keyword: "lrc-wpbe",
        libxc: "hyb_gga_xc_lrc_wpbe",
        correction: Correction::None,
        dispersion_name: "",
    },
    RangeSeparatedMethod {
        keyword: "lrc-wpbeh",
        libxc: "hyb_gga_xc_lrc_wpbeh",
        correction: Correction::None,
        dispersion_name: "",
    },
    RangeSeparatedMethod {
        keyword: "hse03",
        libxc: "hyb_gga_xc_hse03",
        correction: Correction::None,
        dispersion_name: "",
    },
    RangeSeparatedMethod {
        keyword: "hse06",
        libxc: "hyb_gga_xc_hse06",
        correction: Correction::None,
        dispersion_name: "",
    },
    RangeSeparatedMethod {
        keyword: "hse12",
        libxc: "hyb_gga_xc_hse12",
        correction: Correction::None,
        dispersion_name: "",
    },
    RangeSeparatedMethod {
        keyword: "hse12s",
        libxc: "hyb_gga_xc_hse12s",
        correction: Correction::None,
        dispersion_name: "",
    },
    RangeSeparatedMethod {
        keyword: "hsesol",
        libxc: "hyb_gga_xc_hse_sol",
        correction: Correction::None,
        dispersion_name: "",
    },
    RangeSeparatedMethod {
        keyword: "cam-qtp-00",
        libxc: "hyb_gga_xc_cam_qtp_00",
        correction: Correction::None,
        dispersion_name: "",
    },
    RangeSeparatedMethod {
        keyword: "cam-qtp-01",
        libxc: "hyb_gga_xc_cam_qtp_01",
        correction: Correction::None,
        dispersion_name: "",
    },
    RangeSeparatedMethod {
        keyword: "cam-qtp-02",
        libxc: "hyb_gga_xc_cam_qtp_02",
        correction: Correction::None,
        dispersion_name: "",
    },
    RangeSeparatedMethod {
        keyword: "lc-qtp",
        libxc: "hyb_gga_xc_lc_qtp",
        correction: Correction::None,
        dispersion_name: "",
    },
    // Keep exchange and correlation together when LibXC provides the
    // range-separated τ-meta-GGA in two separate components.
    RangeSeparatedMethod {
        keyword: "m11",
        libxc: "hyb_mgga_x_m11+mgga_c_m11",
        correction: Correction::None,
        dispersion_name: "",
    },
    RangeSeparatedMethod {
        keyword: "revm11",
        libxc: "hyb_mgga_x_revm11+mgga_c_revm11",
        correction: Correction::None,
        dispersion_name: "",
    },
    RangeSeparatedMethod {
        keyword: "mn12-sx",
        libxc: "hyb_mgga_x_mn12_sx+mgga_c_mn12_sx",
        correction: Correction::None,
        dispersion_name: "",
    },
    RangeSeparatedMethod {
        keyword: "m06-sx",
        libxc: "hyb_mgga_x_m06_sx+mgga_c_m06_sx",
        correction: Correction::None,
        dispersion_name: "",
    },
    RangeSeparatedMethod {
        keyword: "wr2scan",
        libxc: "hyb_mgga_x_wr2scan+mgga_c_r2scan",
        correction: Correction::None,
        dispersion_name: "",
    },
    RangeSeparatedMethod {
        keyword: "lc-tmlyp",
        libxc: "hyb_mgga_xc_lc_tmlyp",
        correction: Correction::None,
        dispersion_name: "",
    },
];

/// Accept literature punctuation, case, and the Greek omega used in papers.
pub fn normalize(name: &str) -> String {
    name.replace(['ω', 'Ω'], "w")
        .to_ascii_lowercase()
        .chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .collect()
}

/// Resolve named recipes first. A raw LibXC V identifier retains VV10; it is
/// never interpreted as an implicit D3 replacement sharing that identifier.
pub fn resolve(name: &str) -> Option<&'static RangeSeparatedMethod> {
    let key = normalize(name);
    METHODS
        .iter()
        .find(|m| normalize(m.keyword) == key)
        .or_else(|| {
            let lower = name.to_ascii_lowercase();
            let raw = lower.strip_prefix("libxc:").unwrap_or(&lower);
            METHODS.iter().find(|m| m.libxc == raw)
        })
}

impl RangeSeparatedMethod {
    /// Apply geometry-only dispersion exactly once. Reject a conflicting
    /// correction rather than silently computing a different named method.
    pub fn apply_corrections(&self, options: &mut MolecularCorrectionOptions) -> Result<()> {
        ensure!(
            !options.chg || self.correction == Correction::Chg,
            "conflicting CHG dispersion recipe"
        );
        match self.correction {
            Correction::Chg => {
                ensure!(
                    options.d3.is_none() && options.d4.is_none(),
                    "wB97X-D defines CHG dispersion; D3/D4 would double count it"
                );
                options.chg = true;
            }
            Correction::None => {}
            Correction::D3Zero | Correction::D3Bj => {
                ensure!(
                    options.d4.is_none(),
                    "{} already defines D3, so D4 would double count dispersion",
                    self.keyword
                );
                let damping = if self.correction == Correction::D3Zero {
                    D3Damping::Zero
                } else {
                    D3Damping::Rational
                };
                if let Some(old) = &options.d3 {
                    ensure!(
                        old.damping == damping
                            && normalize(&old.functional) == normalize(self.dispersion_name)
                            && !old.three_body,
                        "conflicting dispersion recipe for {}",
                        self.keyword
                    );
                } else {
                    options.d3 = Some(D3Config::new(self.dispersion_name, damping));
                }
            }
            Correction::D4 => {
                ensure!(
                    options.d3.is_none(),
                    "{} already defines D4, so D3 would double count dispersion",
                    self.keyword
                );
                if let Some(old) = &options.d4 {
                    ensure!(
                        normalize(&old.functional) == normalize(self.dispersion_name)
                            && old.three_body,
                        "conflicting dispersion recipe for {}",
                        self.keyword
                    );
                } else {
                    options.d4 = Some(D4Config::new(self.dispersion_name).with_three_body(true));
                }
            }
        }
        Ok(())
    }

    /// The published D3/D4 recipes replace, rather than supplement, VV10.
    pub fn configure(&self, options: &mut RksOptions) -> Result<()> {
        self.apply_corrections(&mut options.molecular_corrections)?;
        if self.correction != Correction::None {
            options.nonlocal.enabled = false;
        }
        if self.keyword.ends_with("-v") {
            ensure!(
                options.nonlocal.enabled,
                "{} requires self-consistent VV10",
                self.keyword
            );
            ensure!(
                options.molecular_corrections.d3.is_none()
                    && options.molecular_corrections.d4.is_none(),
                "{} already includes VV10; select a D3/D4 replacement recipe instead",
                self.keyword
            );
        }
        Ok(())
    }
}
