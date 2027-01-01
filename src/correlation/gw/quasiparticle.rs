//! Solving the quasiparticle equation.
//!
//! ```text
//! e^QP_p = eps_p + [Sig_x(p) - v_xc(p)] + Sig_c(p, e^QP_p)
//! ```
//!
//! The bracket is zero for a Hartree-Fock reference, where the mean-field
//! exchange is already the exact exchange self-energy. For a Kohn-Sham
//! reference it is not, and leaving it out shifts every quasiparticle energy
//! by several electronvolts -- which reads as a physical result rather than as
//! a bug. It is carried here as an explicit argument so that omitting it has
//! to be a decision rather than an oversight.
//!
//! # Two solvers
//!
//! **Linearised.** Expand `Sig_c` to first order about `eps_p`:
//!
//! ```text
//! e^QP,lin_p = eps_p + Z_p [ shift_p + Sig_c(p, eps_p) ],
//! Z_p = 1 / (1 - dSig_c/dw|_{eps_p})
//! ```
//!
//! One evaluation, no iteration, and the standard choice when the
//! quasiparticle peak is well separated from the satellites.
//!
//! **Newton.** Solve the equation itself, starting from the linearised value.
//! QuAcK calls this the "QP graph" solution. It is the default there and here,
//! because the linearisation quietly fails exactly where GW is interesting:
//! near a satellite, `Sig_c` is strongly curved and the first-order estimate
//! can land on the wrong solution branch.
//!
//! # What happens when Newton does not converge
//!
//! QuAcK falls back to the linearised value and prints `Cvg Failed!`. The same
//! fallback happens here, but the failure is *returned* rather than printed:
//! a caller assembling a spectrum needs to know which orbitals it can trust,
//! and a line of console output is not something a driver can act on.
//!
//! # Frequency dependence is the only thing this file knows
//!
//! It takes a [`FrequencyDependentSelfEnergy`] and never asks where the
//! numbers come from. Stage 2's contour-deformation self-energy substitutes
//! here without a line changing.

use anyhow::{ensure, Result};

use super::quasiparticle_scan::{
    scan_for_quasiparticle_roots, QuasiparticleRoot, SpectralScanOptions,
};
use super::self_energy::FrequencyDependentSelfEnergy;

/// How the quasiparticle equation is solved.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum QuasiparticleSolver {
    /// First-order expansion about the mean-field energy.
    Linearised,
    /// Newton iteration on the equation itself; QuAcK's default, and this
    /// module's, because it is by far the cheapest of the three.
    #[default]
    Newton,
    /// Scan for every solution and take the one carrying the most spectral
    /// weight; MolGW's strategy.
    ///
    /// The only one of the three that can *notice* a second solution. Costs a
    /// self-energy evaluation per grid point per orbital, so it is
    /// substantially more expensive than Newton -- worth it whenever `Z` is
    /// small, which is exactly when Newton's answer is arbitrary.
    SpectralScan,
}

/// Convergence controls for the Newton solve.
#[derive(Clone, Copy, Debug)]
pub struct QuasiparticleOptions {
    pub solver: QuasiparticleSolver,
    /// Residual `|w - eps - shift - Sig_c(w)|` at which to stop.
    pub tolerance: f64,
    pub max_iterations: usize,
    /// Only read by [`QuasiparticleSolver::SpectralScan`].
    pub scan: SpectralScanOptions,
}

impl Default for QuasiparticleOptions {
    fn default() -> Self {
        // QuAcK's `thresh = 1d-6`, `maxIt = 64`.
        Self {
            solver: QuasiparticleSolver::default(),
            tolerance: 1.0e-6,
            max_iterations: 64,
            scan: SpectralScanOptions::default(),
        }
    }
}

/// The solved quasiparticle spectrum, one entry per active orbital.
#[derive(Clone, Debug)]
pub struct QuasiparticleEnergies {
    /// `e^QP`, the value to report.
    pub energies: Vec<f64>,
    /// `e^QP,lin`, kept even when Newton was used: the gap between the two is
    /// the cheapest diagnostic for how non-linear the self-energy is.
    pub linearised: Vec<f64>,
    /// `Z`, the spectral weight of the quasiparticle peak.
    pub renormalisation: Vec<f64>,
    /// Newton iterations taken; zero for the linearised solver.
    pub iterations: Vec<usize>,
    /// Whether the solve converged. All true for the linearised solver; for
    /// the scan, whether any root was found in the window.
    pub converged: Vec<bool>,
    /// Every solution found, descending by spectral weight.
    ///
    /// Populated only by [`QuasiparticleSolver::SpectralScan`]; empty for the
    /// other two, which find one root and cannot tell whether it is the only
    /// one. A second entry here is the signal that the quasiparticle picture
    /// is breaking down for that orbital.
    pub roots: Vec<Vec<QuasiparticleRoot>>,
}

impl QuasiparticleEnergies {
    /// Orbitals whose spectral weight is low enough that the reported
    /// quasiparticle energy should not be trusted without inspection.
    ///
    /// `Z` is the fraction of spectral weight in the peak. Below roughly a
    /// half, the state is not a well-defined quasiparticle: the answer
    /// depends on which solution the solver reached, and for the Newton and
    /// linearised solvers that is not a physical criterion. Core states at a
    /// semilocal reference routinely land here.
    pub fn poorly_defined(&self, weight_floor: f64) -> Vec<usize> {
        self.renormalisation
            .iter()
            .enumerate()
            .filter(|(_, weight)| **weight < weight_floor)
            .map(|(orbital, _)| orbital)
            .collect()
    }

    /// Orbitals for which more than one solution was found.
    ///
    /// Always empty unless the scan solver was used.
    pub fn with_multiple_solutions(&self) -> Vec<usize> {
        self.roots
            .iter()
            .enumerate()
            .filter(|(_, roots)| roots.len() > 1)
            .map(|(orbital, _)| orbital)
            .collect()
    }

    /// The orbitals whose quasiparticle energy fell back to the linearised
    /// value.
    pub fn unconverged(&self) -> Vec<usize> {
        self.converged
            .iter()
            .enumerate()
            .filter(|(_, converged)| !**converged)
            .map(|(orbital, _)| orbital)
            .collect()
    }
}

/// Solves the quasiparticle equation for every active orbital.
///
/// `static_shift` is `Sig_x - v_xc` per active orbital: zeros for a
/// Hartree-Fock reference.
pub fn solve_quasiparticle_equation(
    self_energy: &dyn FrequencyDependentSelfEnergy,
    static_shift: &[f64],
    options: &QuasiparticleOptions,
) -> Result<QuasiparticleEnergies> {
    solve_quasiparticle_equation_seeded(self_energy, static_shift, options, None)
}

/// [`solve_quasiparticle_equation`] with an explicit Newton starting point.
///
/// # Why self-consistency needs this
///
/// Newton's starting point is normally the linearised estimate taken at the
/// mean-field energy. That is the right guess for one-shot GW, where there is
/// nothing better to go on.
///
/// In `evGW` it is actively harmful. Every cycle restarts the search from the
/// *reference* energy, so an orbital whose quasiparticle equation has several
/// solutions can land on a different one each cycle -- and because those
/// energies build `W`, the whole spectrum inherits the wobble. Seeding from
/// the previous cycle's root instead keeps the search on the same solution,
/// since between cycles the energies move by millielectronvolts.
///
/// That is what QuAcK does: `evRGW` passes `eOld` as the starting guess. It
/// makes the expensive spectral scan unnecessary during the iteration, which
/// on the acryloyl radical was 82% of the runtime.
pub fn solve_quasiparticle_equation_seeded(
    self_energy: &dyn FrequencyDependentSelfEnergy,
    static_shift: &[f64],
    options: &QuasiparticleOptions,
    seed: Option<&[f64]>,
) -> Result<QuasiparticleEnergies> {
    check_shift(self_energy, static_shift)?;
    if let Some(values) = seed {
        ensure!(
            values.len() == self_energy.orbitals(),
            "the quasiparticle seed covers {} orbitals but the window has {}",
            values.len(),
            self_energy.orbitals()
        );
    }
    ensure!(
        options.tolerance > 0.0,
        "the quasiparticle tolerance must be positive, got {}",
        options.tolerance
    );
    ensure!(
        options.max_iterations > 0,
        "the quasiparticle solve needs at least one iteration"
    );

    let orbitals = self_energy.orbitals();
    let mut energies = Vec::with_capacity(orbitals);
    let mut linearised = Vec::with_capacity(orbitals);
    let mut renormalisation = Vec::with_capacity(orbitals);
    let mut iterations = Vec::with_capacity(orbitals);
    let mut converged = Vec::with_capacity(orbitals);
    let mut all_roots: Vec<Vec<QuasiparticleRoot>> = Vec::with_capacity(orbitals);

    for orbital in 0..orbitals {
        let mean_field = self_energy.mean_field_energy(orbital);
        let shift = static_shift[orbital];

        // The linearised estimate is always computed: it is the Newton
        // starting point, the fallback, and the diagnostic.
        let weight_at_mean_field =
            1.0 / (1.0 - self_energy.correlation_derivative(orbital, mean_field));
        let estimate = mean_field
            + weight_at_mean_field * (shift + self_energy.correlation(orbital, mean_field));
        linearised.push(estimate);

        match options.solver {
            QuasiparticleSolver::Linearised => {
                energies.push(estimate);
                renormalisation.push(weight_at_mean_field);
                iterations.push(0);
                converged.push(true);
                all_roots.push(Vec::new());
            }
            QuasiparticleSolver::SpectralScan => {
                let roots = scan_for_quasiparticle_roots(
                    self_energy,
                    orbital,
                    shift,
                    &options.scan,
                )?;
                match roots.first() {
                    Some(best) => {
                        energies.push(best.energy);
                        renormalisation.push(best.weight);
                        converged.push(true);
                    }
                    None => {
                        // MolGW's fallback: the once-evaluated self-energy,
                        // without iterating. Not the linearised value, which
                        // would multiply a self-energy nothing has validated
                        // by a `Z` from the same place.
                        energies.push(
                            mean_field + shift + self_energy.correlation(orbital, mean_field),
                        );
                        renormalisation.push(weight_at_mean_field);
                        converged.push(false);
                    }
                }
                iterations.push(roots.len());
                all_roots.push(roots);
            }
            QuasiparticleSolver::Newton => {
                // The seed, when self-consistency supplies one; otherwise the
                // linearised estimate, which is all one-shot GW has.
                let mut frequency = seed.map_or(estimate, |values| values[orbital]);
                let mut taken = 0usize;
                let mut solved = false;

                while taken < options.max_iterations {
                    let residual = frequency
                        - mean_field
                        - shift
                        - self_energy.correlation(orbital, frequency);
                    if residual.abs() <= options.tolerance {
                        solved = true;
                        break;
                    }
                    // A pole reached exactly, or an iterate that has run off
                    // to infinity: there is nothing to step from, so stop and
                    // let the fallback report it rather than propagating NaN
                    // into a spectrum.
                    if !residual.is_finite() || !frequency.is_finite() {
                        break;
                    }
                    taken += 1;
                    let step = 1.0
                        / (1.0 - self_energy.correlation_derivative(orbital, frequency));
                    frequency -= step * residual;
                }

                if solved {
                    energies.push(frequency);
                    // Evaluated at the converged frequency rather than at the
                    // last iterate: `Z` is the spectral weight of the peak
                    // that was found, and the two differ only within the
                    // tolerance anyway.
                    renormalisation.push(
                        1.0 / (1.0 - self_energy.correlation_derivative(orbital, frequency)),
                    );
                } else {
                    energies.push(estimate);
                    renormalisation.push(weight_at_mean_field);
                }
                iterations.push(taken);
                converged.push(solved);
                all_roots.push(Vec::new());
            }
        }
    }

    Ok(QuasiparticleEnergies {
        energies,
        linearised,
        renormalisation,
        iterations,
        converged,
        roots: all_roots,
    })
}

/// The static shift for a Hartree-Fock reference: nothing.
pub fn no_static_shift(orbitals: usize) -> Vec<f64> {
    vec![0.0; orbitals]
}

/// Validates the shift against the self-energy it will be added to.
pub(super) fn check_shift(
    self_energy: &dyn FrequencyDependentSelfEnergy,
    static_shift: &[f64],
) -> Result<()> {
    ensure!(
        static_shift.len() == self_energy.orbitals(),
        "the static shift covers {} orbitals but the self-energy has {}",
        static_shift.len(),
        self_energy.orbitals()
    );
    Ok(())
}
