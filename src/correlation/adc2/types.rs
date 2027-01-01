//! ADC(2) parameter sets. See Tajti, Tulipán and Szalay, JCTC 16,
//! 468 (2020), Sec. 2.2, DOI 10.1021/acs.jctc.9b01065.
use super::Adc2ResponseOptions;

/// Choose a spin-component partition for the MP2 reference correction
/// and for *all* terms of second order in the fluctuation potential.
/// No empirical scaling is applied to CIS or to the orbital energies.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Adc2Scaling {
    #[default]
    Standard,
    Scs,
    Sos,
}

impl Adc2Scaling {
    /// Dimensionless (same-spin, opposite-spin) weights in this order.
    /// These are the ADC(2) factors, including the 1.3 SOS coefficient.
    pub fn coefficients(self) -> (f64, f64) {
        match self {
            Self::Standard => (1., 1.),
            Self::Scs => (1. / 3., 6. / 5.),
            Self::Sos => (0., 1.3),
        }
    }

    /// Canonical input/output label, including explicit correlation fitting.
    pub fn name(self, fitted: bool) -> &'static str {
        match (self, fitted) {
            (Self::Standard, false) => "ADC(2)",
            (Self::Scs, false) => "SCS-ADC(2)",
            (Self::Sos, false) => "SOS-ADC(2)",
            (Self::Standard, true) => "RI-ADC(2)",
            (Self::Scs, true) => "RI-SCS-ADC(2)",
            (Self::Sos, true) => "RI-SOS-ADC(2)",
        }
    }
}

/// Neutral excitation options on canonical RHF. Select a fitted model
/// with response.auxiliary_basis, set response.roots for a spectrum,
/// and use response.state = Some(i) for zero-based state i within its
/// spin sector. None selects the corresponding (scaled) MP2 ground state.
/// The residual and pole tolerances are in hartree.
#[derive(Clone, Debug, Default)]
pub struct Adc2Options {
    pub scaling: Adc2Scaling,
    pub response: Adc2ResponseOptions,
}
