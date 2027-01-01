//! Geometry-only corrections for complete published double-hybrid recipes.
//! The damping fit is part of the method: exchanging it for another fit, or
//! adding it twice, does not define the named double hybrid.
use super::DoubleHybridMethod;
use crate::dispersion::{dft_d3::D3Config, dft_d4::D4Config, MolecularCorrectionOptions};
use anyhow::{ensure, Result};

impl DoubleHybridMethod {
    /// Identify the complete fit and ATM convention in output/documentation.
    /// Publication years distinguish parametrizations, not file creation dates.
    pub fn dispersion_description(self) -> Option<&'static str> {
        match self {
            Self::DsdBlypD3Bj | Self::DsdPbeP86D3Bj => Some("D3(BJ), 2013 fit, no ATM"),
            Self::RevDsdPbeP86D4 | Self::RevDodPbeP86D4 => Some("D4-EEQ-ATM, 2019 fit"),
            _ => None,
        }
    }

    /// Select the matching native D3/D4 table, without changing its defaults
    /// globally. Original DSD-D3(BJ) has s9=0; original revDSD/revDOD-D4 uses
    /// s9=1 and neutral-reference C6 in ATM, with EEQ charges in the pair term.
    /// A named complete recipe refuses extra dispersion or gCP. Plain methods
    /// retain the existing explicitly requested geometry-correction interface.
    /// Evaluation occurs outside SCF: no geometry correction enters the KS
    /// potential, orbital energies, or PT2 denominators.
    pub(super) fn corrections(
        self,
        requested: &MolecularCorrectionOptions,
    ) -> Result<MolecularCorrectionOptions> {
        if self.dispersion_description().is_none() {
            ensure!(
                requested.d3.is_none() || requested.d4.is_none(),
                "double hybrids cannot combine D3 and D4 corrections"
            );
            return Ok(requested.clone());
        }
        ensure!(
            !requested.chg
                && requested.d3.is_none()
                && requested.d4.is_none()
                && requested.gcp.is_none(),
            "{} already defines its dispersion; remove separate dispersion/gCP requests",
            self.name()
        );
        let mut options = MolecularCorrectionOptions::default();
        match self {
            Self::DsdBlypD3Bj => options.d3 = Some(D3Config::d3_bj("dsdblyp_2013")),
            Self::DsdPbeP86D3Bj => options.d3 = Some(D3Config::d3_bj("dsdpbep86")),
            Self::RevDsdPbeP86D4 => {
                options.d4 = Some(D4Config::new("revdsdpbep86").with_three_body(true));
            }
            Self::RevDodPbeP86D4 => {
                options.d4 = Some(D4Config::new("revdodpbep86").with_three_body(true));
            }
            _ => unreachable!("complete correction recipes are matched above"),
        }
        Ok(options)
    }
}
