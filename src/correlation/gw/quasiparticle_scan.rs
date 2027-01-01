//! Finding *every* solution of the quasiparticle equation, and picking the
//! one that carries the spectral weight.
//!
//! # Why a scan rather than a root finder
//!
//! Newton's method returns *a* solution of
//!
//! ```text
//! w = eps_p + [Sig_x(p) - v_xc(p)] + Sig_c(p, w)
//! ```
//!
//! and which one depends entirely on where it starts. That is harmless while
//! `Sig_c` is nearly flat, which is the case for valence states: there is one
//! crossing and every code finds it. It stops being harmless when
//! `dSig_c/dw` becomes large and negative, because the line `w - eps - shift`
//! then cuts the self-energy several times.
//!
//! On water/STO-3G at PBE the oxygen 1s has `dSig_c/dw = -7.9` and at least
//! two real solutions, 28.8 eV apart. QuAcK's Newton solve (from the
//! linearised value) reaches one; PySCF's `scipy.optimize.newton` reaches the
//! other. Both satisfy the equation. Neither code says anything is unusual.
//!
//! # What MolGW does, and what this file copies
//!
//! MolGW (`m_selfenergy_tools.f90`, `find_fixed_point` and
//! `find_qp_energy_graphical`) samples `Sig_c` on a frequency grid, collects
//! every sign change, and:
//!
//! 1. computes `Z = 1/(1 - dSig_c/dw)` at each crossing from a finite
//!    difference;
//! 2. **discards crossings with `Z` below a floor** -- those are poles of
//!    `Sig_c`, not solutions, and a pole is crossed downwards while a
//!    solution is crossed upwards;
//! 3. keeps the few largest-`Z` roots, sorted;
//! 4. reports the largest-`Z` one as *the* quasiparticle, and prints the rest
//!    with their weights.
//!
//! That is the right answer to the question "which root?", because `Z` *is*
//! the fraction of spectral weight in that peak. This file implements it.
//!
//! # Where this deliberately differs from MolGW
//!
//! **The default window is wider.** MolGW's defaults are `nomega_sigma = 51`
//! and `step_sigma = 0.01` Ha, giving `eps_p +/- 0.25` Ha = `+/-6.8` eV. For
//! the water O 1s above, both known roots lie 32 and 54 eV outside that
//! window, so MolGW's default would find nothing, warn, and fall back. A
//! window that cannot reach the answer is not a safe default, so the one here
//! is six times wider. [`SpectralScanOptions::molgw_defaults`] reproduces
//! MolGW's exactly, for comparison.
//!
//! **Roots are polished.** MolGW takes the linear interpolation between the
//! two bracketing grid points as the answer, which carries an error of order
//! `step^2` times the curvature. A few Newton steps from that bracket cost
//! nothing next to the scan itself and remove the step-size dependence, so
//! the reported root is a root rather than an estimate of one.

use anyhow::{ensure, Result};

use super::self_energy::FrequencyDependentSelfEnergy;

/// One solution of the quasiparticle equation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QuasiparticleRoot {
    /// The frequency at which the equation is satisfied.
    pub energy: f64,
    /// `Z = 1/(1 - dSig_c/dw)`: the fraction of spectral weight in this peak.
    pub weight: f64,
}

/// Controls for the scan.
#[derive(Clone, Copy, Debug)]
pub struct SpectralScanOptions {
    /// Half-width of the window around the mean-field energy, in Hartree.
    pub half_width: f64,
    /// Spacing between sampled frequencies, in Hartree.
    pub step: f64,
    /// Crossings weaker than this are poles of `Sig_c` rather than solutions.
    ///
    /// MolGW's value is `1e-5`. A genuine solution has `dSig_c/dw < 1`, hence
    /// `Z > 0`; a pole crossing has an enormous negative slope and a `Z`
    /// indistinguishable from zero or negative.
    pub minimum_weight: f64,
    /// How many roots to keep, ranked by weight. MolGW keeps four.
    pub maximum_roots: usize,
    /// Refine each bracketed root by Newton iteration.
    pub polish: bool,
}

impl Default for SpectralScanOptions {
    fn default() -> Self {
        Self {
            // Six times MolGW's window: see the module documentation for the
            // core-state case that motivates it.
            half_width: 1.5,
            step: 0.01,
            minimum_weight: 1.0e-5,
            maximum_roots: 4,
            polish: true,
        }
    }
}

impl SpectralScanOptions {
    /// MolGW's own defaults: `nomega_sigma = 51`, `step_sigma = 0.01` Ha.
    ///
    /// For reproducing MolGW numbers exactly, including its failures.
    pub fn molgw_defaults() -> Self {
        Self {
            half_width: 0.25,
            step: 0.01,
            minimum_weight: 1.0e-5,
            maximum_roots: 4,
            polish: false,
        }
    }

    fn validate(&self) -> Result<()> {
        ensure!(
            self.step > 0.0,
            "the quasiparticle scan step must be positive, got {}",
            self.step
        );
        ensure!(
            self.half_width > self.step,
            "the quasiparticle scan window ({}) must be wider than one step ({})",
            self.half_width,
            self.step
        );
        ensure!(
            self.maximum_roots > 0,
            "the quasiparticle scan must be allowed to keep at least one root"
        );
        Ok(())
    }
}

/// Scans for every solution of the quasiparticle equation for one orbital.
///
/// Returns the roots sorted by descending weight, at most
/// [`SpectralScanOptions::maximum_roots`] of them. An empty result means no
/// solution lies in the window.
pub fn scan_for_quasiparticle_roots(
    self_energy: &dyn FrequencyDependentSelfEnergy,
    orbital: usize,
    static_shift: f64,
    options: &SpectralScanOptions,
) -> Result<Vec<QuasiparticleRoot>> {
    options.validate()?;
    let centre = self_energy.mean_field_energy(orbital);
    let inhomogeneity = centre + static_shift;

    // `residual(w) = w - eps - shift - Sig_c(w)`. A solution is a zero; a pole
    // of `Sig_c` is also a sign change, but in the opposite direction.
    let residual = |frequency: f64| {
        frequency - inhomogeneity - self_energy.correlation(orbital, frequency)
    };

    let points = (options.half_width / options.step).ceil() as i64;
    let mut found: Vec<QuasiparticleRoot> = Vec::new();

    let mut previous_frequency = centre - points as f64 * options.step;
    let mut previous_residual = residual(previous_frequency);
    for index in (-points + 1)..=points {
        let frequency = centre + index as f64 * options.step;
        let current_residual = residual(frequency);

        if previous_residual.is_finite()
            && current_residual.is_finite()
            && previous_residual < 0.0
            && current_residual > 0.0
        {
            // An upward crossing. A pole is crossed downwards, because
            // `Sig_c` runs from -inf to +inf through it and the residual
            // carries `-Sig_c`. Both the direction test here and the weight
            // floor below reject poles; keeping both means a pole that lands
            // exactly on a grid point cannot slip through.
            let slope = (current_residual - previous_residual)
                / (frequency - previous_frequency);
            let weight = 1.0 / slope;
            if weight >= options.minimum_weight {
                let interpolated =
                    previous_frequency - previous_residual / slope;
                let root = if options.polish {
                    polish_root(
                        self_energy,
                        orbital,
                        inhomogeneity,
                        interpolated,
                        previous_frequency,
                        frequency,
                    )
                } else {
                    interpolated
                };
                let exact_weight = 1.0
                    / (1.0 - self_energy.correlation_derivative(orbital, root));
                found.push(QuasiparticleRoot {
                    energy: root,
                    weight: if options.polish { exact_weight } else { weight },
                });
            }
        }

        previous_frequency = frequency;
        previous_residual = current_residual;
    }

    // Descending weight: the quasiparticle is the first entry.
    found.sort_by(|left, right| {
        right
            .weight
            .partial_cmp(&left.weight)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    found.truncate(options.maximum_roots);
    Ok(found)
}

/// Newton from the interpolated point, kept inside the bracket.
///
/// The bracket is what makes this safe: a Newton step that leaves it is
/// replaced by a bisection step, so the iteration cannot escape to the root
/// the scan was trying to distinguish this one from.
fn polish_root(
    self_energy: &dyn FrequencyDependentSelfEnergy,
    orbital: usize,
    inhomogeneity: f64,
    start: f64,
    mut lower: f64,
    mut upper: f64,
) -> f64 {
    let residual = |frequency: f64| {
        frequency - inhomogeneity - self_energy.correlation(orbital, frequency)
    };
    let mut frequency = start;
    for _ in 0..32 {
        let value = residual(frequency);
        if !value.is_finite() {
            return start;
        }
        if value.abs() < 1.0e-12 {
            break;
        }
        if value < 0.0 {
            lower = frequency;
        } else {
            upper = frequency;
        }
        let slope = 1.0 - self_energy.correlation_derivative(orbital, frequency);
        let mut next = frequency - value / slope;
        if !next.is_finite() || next <= lower || next >= upper {
            next = 0.5 * (lower + upper);
        }
        if (next - frequency).abs() < 1.0e-14 {
            frequency = next;
            break;
        }
        frequency = next;
    }
    frequency
}
