//! Public electronic methods and their user-facing spellings.

use crate::correlation::dft::named_libxc_method;
use crate::correlation::double_hybrid::DoubleHybridMethod;
use anyhow::{bail, Result};
use std::str::FromStr;

/// Electronic model for a single job. The spin reference and the type of
/// quantity requested are chosen independently. The fit in the correlated
/// methods is a correlation fit, independent of the SCF Coulomb/exchange fit.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Method {
    HartreeFock,
    Hf3c,
    Dft(String),
    DoubleHybrid(DoubleHybridMethod),
    Mp2 { fitted: bool },
    Ccsd { fitted: bool, triples: bool },
    DirectRpa,
    Gfn1Xtb,
}

impl Method {
    /// Resolve a functional, including composite recipes and explicit LibXC
    /// exchange + correlation pairs. Unknown names must never select a fallback.
    pub fn functional(name: &str) -> Result<Self> {
        let name = name.trim();
        if let Some(method) = DoubleHybridMethod::resolve(name) {
            return Ok(Self::DoubleHybrid(method));
        }
        let lower = name.to_ascii_lowercase();
        let name = match lower.as_str() {
            "lda" | "svwn" | "svwn5" => "lda_x+lda_c_vwn",
            "pbe1pbe" => "pbe0",
            "hf3c" | "hf-3c" => return Ok(Self::Hf3c),
            _ => lower.as_str(),
        };
        if named_libxc_method(name).is_some()
            || matches!(
                normalize(name).as_str(),
                "pbeh3c" | "r2scan3c" | "b973c" | "b3lyp3c"
            )
            || ["lda_", "gga_", "hyb_gga_", "mgga_", "hyb_mgga_"]
                .iter()
                .any(|prefix| name.starts_with(prefix))
        {
            return Ok(Self::Dft(name.to_string()));
        }
        bail!("unknown functional '{name}'. Use --list func for named functionals")
    }

    /// Short menu with molecular regression targets for both spin treatments.
    /// Use [Self::named_functionals] for the full selection of named methods.
    /// Additional IDs and combinations are resolved by LibXC at validation.
    pub fn common_functionals() -> Vec<&'static str> {
        let mut names: Vec<_> = [
            "svwn5",
            "pbe",
            "pbesol",
            "revpbe",
            "bp86",
            "blyp",
            "pw91",
            "b3lyp",
            "b3lyp5",
            "pbe0",
            "bhlyp",
            "tpss",
            "tpssh",
            "scan",
            "r2scan",
            "r2scan0",
            "m06-l",
            "m06-2x",
            "pbeh-3c",
            "b97-3c",
            "r2scan-3c",
            "b3lyp-3c",
            "cam-b3lyp",
            "lc-wpbe",
            "hse06",
            "B2PLYP",
            "B2GP-PLYP",
            "ωB2PLYP",
            "ωB2GP-PLYP",
            "B2K-PLYP",
            "B2T-PLYP",
            "B2NC-PLYP",
            "mPW2PLYP",
            "mPW2K-PLYP",
            "mPW2NC-PLYP",
            "PBE0-DH",
            "PBE-QIDH",
            "SOS1-PBE-QIDH",
            "PBE0-2",
            "SOS0-PBE0-2",
            "LS1DH-PBE",
            "B2PI-PLYP",
            "DSD-BLYP-D3(BJ)",
            "DSD-PBEP86-D3(BJ)",
            "revDSD-PBEP86-D4",
            "revDOD-PBEP86-D4",
        ]
        .into_iter()
        .chain(
            crate::correlation::dft::range_separated_methods::METHODS
                .iter()
                .map(|m| m.keyword),
        )
        .filter(|s| Self::functional(s).is_ok())
        .collect();
        names.sort_unstable_by_key(|s| s.to_ascii_lowercase());
        names.dedup_by(|a, b| a.eq_ignore_ascii_case(b));
        names
    }

    /// Discover named recipes accepted by [Self::functional]. Includes the
    /// common menu, the range-separated catalogue, composites and ASCII
    /// spellings of double hybrids. Raw LibXC pairs are not enumerated.
    pub fn named_functionals() -> Vec<&'static str> {
        let mut names = Self::common_functionals();
        names.extend([
            "rpbe",
            "olyp",
            "am05",
            "pbeint",
            "xlyp",
            "hcth93",
            "hcth120",
            "hcth147",
            "hcth407",
            "mpwlyp1w",
            "sogga11",
            "n12",
            "gam",
            "mohlyp",
            "th1",
            "th2",
            "edf1",
            "vv10",
            "kt2",
            "b3lyp3",
            "revb3lyp",
            "b3lyps",
            "mb3lyp-rc04",
            "b3lyp-mcm1",
            "b3lyp-mcm2",
            "b5050lyp",
            "b3pw91",
            "b3p86",
            "mpw1pw91",
            "mpw1pbe",
            "mpw1lyp",
            "mpw1k",
            "x3lyp",
            "pbe0-1/3",
            "pbe38",
            "pbe50",
            "pbe-2x",
            "b97",
            "b97-1",
            "b97-2",
            "b97-3",
            "b1lyp",
            "b1pw91",
            "scan0",
            "revtpss",
            "b1b95",
            "pw6b95",
            "revtpssh",
            "tpss0",
            "r2scanh",
            "r2scan50",
            "m05",
            "m05-2x",
            "m06",
            "m06-hf",
            "m08-hx",
            "m08-so",
            "revm06",
            "mn15",
            "hf-3c",
            "wb2plyp",
            "wb2gp-plyp",
            "dsd-blyp-d3bj",
            "dsd-pbep86-d3bj",
        ]);
        names.sort_unstable_by_key(|s| s.to_ascii_lowercase());
        names.dedup_by(|a, b| a.eq_ignore_ascii_case(b));
        names
    }

    /// Canonical summary label. The result also records the resolved spin,
    /// orbital basis and two-electron model so the calculation can be reproduced.
    pub fn name(&self) -> &str {
        match self {
            Self::HartreeFock => "HF",
            Self::Hf3c => "HF-3c",
            Self::Dft(name) => name,
            Self::DoubleHybrid(method) => method.name(),
            Self::Mp2 { fitted: false } => "MP2",
            Self::Mp2 { fitted: true } => "RI-MP2",
            Self::Ccsd {
                fitted: false,
                triples: false,
            } => "CCSD",
            Self::Ccsd {
                fitted: true,
                triples: false,
            } => "RI-CCSD",
            Self::Ccsd {
                fitted: false,
                triples: true,
            } => "CCSD(T)",
            Self::Ccsd {
                fitted: true,
                triples: true,
            } => "RI-CCSD(T)",
            Self::DirectRpa => "dRPA@HF",
            Self::Gfn1Xtb => "GFN1-xTB",
        }
    }

    /// Return the fixed orbital basis of a composite model if applicable.
    pub(crate) fn fixed_basis(&self) -> Option<&'static str> {
        match normalize(self.name()).as_str() {
            "hf3c" => Some("minix"),
            "pbeh3c" | "b3lyp3c" => Some("def2-msvp-pbeh3c"),
            "b973c" => Some("def2-mtzvp-b973c"),
            "r2scan3c" => Some("def2-mtzvpp-r2scan3c"),
            _ => None,
        }
    }

    /// Whether the SCF is a Kohn-Sham reference.
    pub(crate) fn uses_dft(&self) -> bool {
        matches!(self, Self::Dft(_) | Self::DoubleHybrid(_))
    }
}

/// Normalize method aliases while keeping parentheses, which distinguish
/// perturbative triples and other method variants.
pub(super) fn normalize(name: &str) -> String {
    name.trim()
        .to_ascii_lowercase()
        .replace(['-', '_', ' '], "")
}

impl FromStr for Method {
    type Err = anyhow::Error;
    fn from_str(name: &str) -> Result<Self> {
        Ok(match normalize(name).as_str() {
            "hf" | "rhf" | "uhf" | "rohf" => Self::HartreeFock,
            "hf3c" => Self::Hf3c,
            "mp2" | "rmp2" | "ump2" => Self::Mp2 { fitted: false },
            "rimp2" | "riump2" | "dfmp2" => Self::Mp2 { fitted: true },
            "ccsd" | "uccsd" | "rccsd" => Self::Ccsd {
                fitted: false,
                triples: false,
            },
            "riccsd" | "riuccsd" | "dfccsd" => Self::Ccsd {
                fitted: true,
                triples: false,
            },
            "ccsd(t)" | "uccsd(t)" | "rccsd(t)" => Self::Ccsd {
                fitted: false,
                triples: true,
            },
            "riccsd(t)" | "riuccsd(t)" | "dfccsd(t)" => Self::Ccsd {
                fitted: true,
                triples: true,
            },
            "drpa" | "drpa@hf" => Self::DirectRpa,
            "xtb" | "gfn1xtb" | "gfn1" => Self::Gfn1Xtb,
            _ => Self::functional(name)?,
        })
    }
}
