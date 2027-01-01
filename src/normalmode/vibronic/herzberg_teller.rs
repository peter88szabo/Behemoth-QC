//! Herzberg-Teller activity: intensity that does not come from displacement.
//!
//! The Franck-Condon analysis next door assumes the Condon approximation --
//! that the transition dipole does not depend on the nuclear coordinates. Under
//! that assumption a mode is resonance-Raman active only if the excited state
//! is *displaced* along it, and a mode with `delta_k = 0` is silent.
//!
//! That is often wrong, and wrong in a way that matters. Relaxing it,
//!
//! ```text
//! mu(q) = mu_0 + sum_k (d mu / d q_k) q_k + ...
//! ```
//!
//! gives a second source of intensity. The linear term couples the state to
//! others through nuclear motion, and it needs **no displacement at all**: a
//! mode with `delta_k` exactly zero can still scatter, provided the transition
//! dipole changes as the molecule moves along it. This is how
//! non-totally-symmetric modes acquire resonance-Raman intensity, and how a
//! weakly allowed or formally forbidden transition gets a spectrum.
//!
//! In Albrecht's language the two are the **A term** (Franck-Condon, needs
//! displacement) and the **B term** (Herzberg-Teller, needs a dipole
//! derivative).
//!
//! # What is computed, and what is not
//!
//! Both terms are reported **separately**, on a common scale, along with the
//! sign of their interference. They are deliberately not summed into one
//! number.
//!
//! The reason is that their relative weight is not determined by the
//! short-time approximation. The A and B amplitudes carry different dependences
//! on the detuning from resonance and on the excited state's damping, so
//! combining them requires a resonance model this analysis does not have and
//! cannot invent. Reporting `A`, `B`, and the interference sign is the honest
//! decomposition; a single blended intensity would be a guess wearing a
//! number's clothes.
//!
//! What the pair does say, and says usefully: which modes are
//! displacement-driven, which are coupling-driven, and where the two reinforce
//! or oppose.
//!
//! # The dimensionless derivative
//!
//! With `Q_k` the mass-weighted normal coordinate and `q_k = sqrt(w_k) Q_k`
//! its dimensionless form,
//!
//! ```text
//! d mu / d Q_k = sum_i (d mu / d x_i) L_ik        the same projection the gradient uses
//! d mu / d q_k = (d mu / d Q_k) / sqrt(w_k)
//! ```
//!
//! The mass weighting cancels exactly as it does for the energy gradient.

use anyhow::{ensure, Result};
use ndarray::Array2;

use super::{FranckCondonAnalysis, CM1_TO_AU};

/// One mode's Herzberg-Teller activity, beside its Franck-Condon activity.
#[derive(Debug, Clone, PartialEq)]
pub struct HerzbergTellerActivity {
    /// Index into the ground state's mode list.
    pub index: usize,
    pub frequency_cm1: f64,
    /// `d mu / d q_k`, in atomic units: how the transition dipole changes per
    /// unit dimensionless displacement along this mode.
    pub dipole_derivative: [f64; 3],
    /// `|mu_0|^2 delta_k^2 w_k^2`: the Franck-Condon (A-term) intensity, with
    /// the transition dipole included so it is comparable with the B term.
    pub franck_condon: f64,
    /// `|d mu / d q_k|^2 w_k^2`: the Herzberg-Teller (B-term) intensity.
    ///
    /// Independent of `delta_k`. A mode with no displacement still has one.
    pub herzberg_teller: f64,
    /// `2 (mu_0 . d mu / d q_k) delta_k w_k^2`: the interference between the
    /// two terms, on the same scale.
    ///
    /// Its **sign** is meaningful and its magnitude sets how much the two can
    /// reinforce or cancel; the weight it actually carries depends on the
    /// resonance condition. Positive means the two add.
    pub interference: f64,
}

impl HerzbergTellerActivity {
    /// How much of this mode's activity is coupling rather than displacement,
    /// as `B / (A + B)`.
    ///
    /// Zero is a purely Franck-Condon mode; one is purely Herzberg-Teller,
    /// which is what a non-displaced but vibronically coupled mode looks like.
    pub fn coupling_fraction(&self) -> f64 {
        let total = self.franck_condon + self.herzberg_teller;
        if total > 0.0 {
            self.herzberg_teller / total
        } else {
            0.0
        }
    }
}

/// Herzberg-Teller activity for the modes of a Franck-Condon analysis.
///
/// `analysis` supplies the displacements, so the two terms are built from the
/// same modes and the same convention. `transition_dipole` is the transition
/// dipole at the ground-state geometry in atomic units, and
/// `dipole_derivatives_cart` its Cartesian derivative, `3N` rows by three
/// columns, `d mu_alpha / d x_i`.
pub fn herzberg_teller_activity(
    analysis: &FranckCondonAnalysis,
    modes: &Array2<f64>,
    transition_dipole: [f64; 3],
    dipole_derivatives_cart: &Array2<f64>,
) -> Result<Vec<HerzbergTellerActivity>> {
    let (dimensions, _) = modes.dim();
    ensure!(
        dipole_derivatives_cart.dim() == (dimensions, 3),
        "the transition-dipole derivative is {:?} but the modes have {dimensions} coordinates; \
         one row per Cartesian coordinate and one column per dipole component is required",
        dipole_derivatives_cart.dim()
    );
    ensure!(
        dipole_derivatives_cart
            .iter()
            .all(|value| value.is_finite()),
        "the transition-dipole derivative contains a non-finite component"
    );
    ensure!(
        transition_dipole.iter().all(|value| value.is_finite()),
        "the transition dipole contains a non-finite component"
    );

    let dipole_squared: f64 = transition_dipole.iter().map(|v| v * v).sum();
    let mut out = Vec::with_capacity(analysis.modes.len());
    for mode in &analysis.modes {
        ensure!(
            mode.index < modes.ncols()
                && mode.frequency_cm1 > 0.0
                && mode.frequency_cm1.is_finite()
                && mode.displacement.is_finite()
                && modes.column(mode.index).iter().all(|x| x.is_finite()),
            "invalid Herzberg-Teller mode {}",
            mode.index
        );
        let frequency_au = mode.frequency_cm1 * CM1_TO_AU;
        // The same projection the energy gradient uses, then scaled to the
        // dimensionless coordinate.
        let dipole_derivative: [f64; 3] = std::array::from_fn(|axis| {
            let along_q: f64 = (0..dimensions)
                .map(|i| modes[(i, mode.index)] * dipole_derivatives_cart[(i, axis)])
                .sum();
            along_q / frequency_au.sqrt()
        });
        let derivative_squared: f64 = dipole_derivative.iter().map(|v| v * v).sum();
        let overlap: f64 = (0..3)
            .map(|axis| transition_dipole[axis] * dipole_derivative[axis])
            .sum();
        let omega_squared = frequency_au * frequency_au;

        out.push(HerzbergTellerActivity {
            index: mode.index,
            frequency_cm1: mode.frequency_cm1,
            dipole_derivative,
            franck_condon: dipole_squared * mode.displacement * mode.displacement * omega_squared,
            herzberg_teller: derivative_squared * omega_squared,
            interference: 2.0 * overlap * mode.displacement * omega_squared,
        });
    }
    Ok(out)
}
