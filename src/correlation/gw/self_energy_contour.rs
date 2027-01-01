//! The correlation self-energy by contour deformation.
//!
//! ```text
//! Sig_c(m,w) = -(1/pi) sum_q int_0^inf dw' D_q W~_q(i w') / (D_q^2 + w'^2)
//!            +  residues of the poles the contour crosses,     D_q = w - eps_q
//! ```
//!
//! The same object Stage 1 builds as a sum over the particle-hole spectrum,
//! obtained without ever forming that spectrum. `W` is needed at a few dozen
//! imaginary frequencies, where it is smooth, plus at the handful of real
//! frequencies where a pole of `G` is crossed.
//!
//! # What this costs, and what it does not
//!
//! Stage 1 stores `rho(p,q,m)`, which is `n^2 nS` numbers, and diagonalises an
//! `nS x nS` matrix. Neither appears here. The largest object is the
//! three-index tensor `B^Q_pq`, `n^2 N_aux`, and the work per frequency is one
//! `N_aux x N_aux` inverse.
//!
//! # The residues
//!
//! Deforming the frequency integral onto the imaginary axis sweeps past the
//! poles of `G` that lie between the real axis and the contour. Which ones
//! those are depends on `w`:
//!
//! * an occupied `q` contributes when `eps_q > w`, with a minus sign;
//! * an unoccupied `q` contributes when `eps_q < w`, with a plus sign.
//!
//! Each contributes `W~_q` evaluated at the *real* frequency `|eps_q - w|`.
//! This is the part that makes contour deformation exact rather than an
//! imaginary-axis approximation, and the part most easily got wrong: dropping
//! it entirely still produces a smooth, plausible self-energy.
//!
//! A pole landing exactly on the contour gets half its residue, which is the
//! principal-value prescription and matches MolGW.
//!
//! # Cost of the residues
//!
//! Each needs `W` at its own real frequency, so each is an `N_aux x N_aux`
//! inverse. MolGW avoids repeating them by interpolating a precomputed real
//! grid. This does not, because correctness is easier to establish without
//! an interpolation in the way, and because the count is one per occupied or
//! virtual orbital rather than one per particle-hole pair. It is the obvious
//! thing to optimise if the residues ever dominate.

use anyhow::{ensure, Result};
use ndarray::{s, Array2};

use super::imaginary_quadrature::ImaginaryQuadrature;
use super::orbital_window::OrbitalWindow;
use super::screening_imaginary::{ImaginaryAxisScreening, ScreenedInteraction};
use super::self_energy::FrequencyDependentSelfEnergy;

/// How close to the contour a pole must be to count as sitting on it.
///
/// A pole exactly at the evaluation frequency takes half its residue, which is
/// the principal-value prescription. That case is not exotic: evaluating
/// `Sig_c(p, eps_p)` -- which is what the linearised solver and the Newton
/// starting point both do -- puts the `q = p` pole precisely on the contour
/// every time.
///
/// Testing `|crossing| < broadening` alone therefore fails at the default
/// `broadening = 0`, where the condition can never hold, and the full residue
/// is taken instead of half. The single-pole algebra makes the consequence
/// exact: the term comes out at `2A/Om` where it should be `A/Om`.
const ON_CONTOUR: f64 = 1.0e-10;

/// The Stage 2 self-energy of one spin channel.
pub struct ContourDeformationSelfEnergy<'a> {
    screening: &'a ImaginaryAxisScreening,
    quadrature: &'a ImaginaryQuadrature,
    orbital_energies: &'a [f64],
    window: &'a OrbitalWindow,
    broadening: f64,
    /// `B^Q_{qm}` for every target orbital `m`, laid out so that the rows for
    /// one `m` are contiguous: row `m * orbitals + q`.
    pair_factors: Array2<f64>,
    /// Everything each quadrature point yielded, cached because the
    /// quasiparticle solvers evaluate the self-energy many times at different
    /// `w`, and `W` does not depend on `w` at all.
    ///
    /// Caching the whole [`ScreenedInteraction`] rather than only `W~` is what
    /// makes the RPA correlation energy free on this path: the logarithms it
    /// needs were produced by the same Cholesky that produced `W~`, so
    /// [`Self::rpa_correlation_energy`] is a weighted sum with no linear
    /// algebra at all.
    screened: Vec<ScreenedInteraction>,
    /// `Wc(i0)`, the static screened interaction, subtracted from the
    /// imaginary-axis integrand and added back analytically.
    static_correlation: Array2<f64>,
}

impl<'a> ContourDeformationSelfEnergy<'a> {
    /// `pair_factors` is the whitened three-index block over active orbital
    /// pairs, rows ordered with the second index fastest.
    pub fn new(
        screening: &'a ImaginaryAxisScreening,
        quadrature: &'a ImaginaryQuadrature,
        orbital_energies: &'a [f64],
        window: &'a OrbitalWindow,
        pair_factors: Array2<f64>,
        broadening: f64,
    ) -> Result<Self> {
        let orbitals = window.active_orbital_count();
        ensure!(
            pair_factors.nrows() == orbitals * orbitals,
            "the pair factors have {} rows but there are {orbitals}^2 active orbital pairs",
            pair_factors.nrows()
        );
        ensure!(
            pair_factors.ncols() == screening.auxiliaries(),
            "the pair factors have {} auxiliary columns but the screening has {}",
            pair_factors.ncols(),
            screening.auxiliaries()
        );
        ensure!(
            orbital_energies.len() == window.total_orbitals(),
            "the contour self-energy was given {} orbital energies for {} orbitals",
            orbital_energies.len(),
            window.total_orbitals()
        );
        ensure!(broadening >= 0.0, "the broadening must not be negative");

        let screened = quadrature
            .frequencies
            .iter()
            .map(|frequency| screening.at_frequency(*frequency))
            .collect::<Result<Vec<_>>>()?;
        let static_correlation = screening.at_frequency(0.0)?.correlation;

        Ok(Self {
            screening,
            quadrature,
            orbital_energies,
            window,
            broadening,
            pair_factors,
            screened,
            static_correlation,
        })
    }

    fn energy(&self, local: usize) -> f64 {
        self.orbital_energies[self.window.active_orbitals().start + local]
    }

    fn occupied(&self) -> usize {
        self.window.active_occupied_count()
    }

    /// The rows `B^Q_{qm}` for one target orbital `m`.
    fn factors_for(&self, orbital: usize) -> ndarray::ArrayView2<'_, f64> {
        let orbitals = self.window.active_orbital_count();
        let start = orbital * orbitals;
        self.pair_factors.slice(s![start..start + orbitals, ..])
    }

    /// `W~_q` for every `q`, given an already-built `W~` matrix.
    fn quadratic_form(&self, orbital: usize, screened: &Array2<f64>) -> Vec<f64> {
        let factors = self.factors_for(orbital);
        let contracted = factors.dot(screened);
        (0..factors.nrows())
            .map(|q| contracted.row(q).dot(&factors.row(q)))
            .collect()
    }

    /// The imaginary-axis part alone; separated because it is the piece that
    /// can be checked against a quadrature refinement.
    ///
    /// # Static subtraction
    ///
    /// ```text
    /// -(1/pi) int_0^inf dv W~(iv) D/(D^2+v^2)
    ///   = -(1/pi) int_0^inf dv [W~(iv) - W~(0)] D/(D^2+v^2) - sgn(D) W~(0)/2
    /// ```
    ///
    /// The unsubtracted integral is a smoothed step in `D = w - eps_q` that a
    /// finite quadrature cannot resolve near `D = 0`, while the residue it
    /// should cancel jumps there by `W~(0)`. Without the subtraction the
    /// self-energy therefore has a quadrature-induced near-discontinuity at
    /// every orbital energy, and Newton can converge onto it (water/cc-pVDZ
    /// with 48 points: HOMO 45 mEh off, Z < 0). With it, the jump cancels
    /// analytically and the remaining integrand vanishes as `v -> 0`
    /// (Holzer; Gao, Zhang, Xu; the BSE-gradient notes, Eq. cd).
    pub fn integral_part(&self, orbital: usize, frequency: f64) -> f64 {
        let orbitals = self.window.active_orbital_count();
        let gaps: Vec<f64> = (0..orbitals)
            .map(|q| frequency - self.energy(q))
            .collect();
        let statics = self.quadratic_form(orbital, &self.static_correlation);

        let mut sigma = 0.0;
        for (point, screened) in self.screened.iter().enumerate() {
            let imaginary = self.quadrature.frequencies[point];
            let weight = self.quadrature.weights[point];
            let values = self.quadratic_form(orbital, &screened.correlation);
            for (q, gap) in gaps.iter().enumerate() {
                sigma -= weight * gap * (values[q] - statics[q])
                    / (std::f64::consts::PI * (gap * gap + imaginary * imaginary));
            }
        }
        for (q, gap) in gaps.iter().enumerate() {
            let sign = if *gap > 0.0 {
                1.0
            } else if *gap < 0.0 {
                -1.0
            } else {
                0.0
            };
            sigma -= 0.5 * sign * statics[q];
        }
        sigma
    }

    /// The direct-RPA correlation energy, from the cached quadrature points.
    ///
    /// No matrices are formed and no factorisation is performed: the
    /// logarithms were a by-product of building `W`. This is the sense in
    /// which the ACFD correlation energy is free inside a contour-deformation
    /// calculation, exactly as the plasmon formula is free inside a spectral
    /// one.
    pub fn rpa_correlation_energy(&self) -> Result<f64> {
        ImaginaryAxisScreening::correlation_energy_from_cache(&self.screened, self.quadrature)
    }

    /// The exact derivative of the imaginary-axis part.
    ///
    /// ```text
    /// d/dw  D/(D^2 + w'^2)  =  (w'^2 - D^2) / (D^2 + w'^2)^2
    /// ```
    ///
    /// Worth having analytically rather than by finite difference. The
    /// quadrature places nodes at very large `w'`, where the weight is huge
    /// and the integrand tiny; the product is accurate enough for the value
    /// but carries cancellation noise, and a finite difference with a step of
    /// `1e-4` amplifies that noise by `1e4`. The result is a derivative good
    /// enough to look plausible and bad enough to send a Newton iteration to a
    /// different root -- which is exactly what a 256-point rule was observed to
    /// do while the self-energy itself stayed correct to every digit.
    pub fn integral_part_derivative(&self, orbital: usize, frequency: f64) -> f64 {
        let orbitals = self.window.active_orbital_count();
        let gaps: Vec<f64> = (0..orbitals)
            .map(|q| frequency - self.energy(q))
            .collect();

        let statics = self.quadratic_form(orbital, &self.static_correlation);
        let mut derivative = 0.0;
        for (point, screened) in self.screened.iter().enumerate() {
            let imaginary = self.quadrature.frequencies[point];
            let weight = self.quadrature.weights[point];
            let values = self.quadratic_form(orbital, &screened.correlation);
            for (q, gap) in gaps.iter().enumerate() {
                let denominator = gap * gap + imaginary * imaginary;
                derivative -= weight * (values[q] - statics[q]) * (imaginary * imaginary - gap * gap)
                    / (std::f64::consts::PI * denominator * denominator);
            }
        }
        // The static term -sgn(D) W~(0)/2 is flat away from D = 0.
        derivative
    }

    /// The residues of the poles the deformed contour crosses.
    pub fn residue_part(&self, orbital: usize, frequency: f64) -> Result<f64> {
        let orbitals = self.window.active_orbital_count();
        let occupied = self.occupied();
        let mut sigma = 0.0;
        for q in 0..orbitals {
            let energy = self.energy(q);
            // Occupied poles lie in the first quadrant when eps_q > w;
            // unoccupied ones in the third when eps_q < w.
            let crossing = if q < occupied {
                energy - frequency
            } else {
                frequency - energy
            };
            let tolerance = self.broadening.max(ON_CONTOUR);
            if crossing < -tolerance {
                continue;
            }
            let screened = self.screening.screened_interaction_real(crossing.abs())?;
            let value = self.quadratic_form(orbital, &screened)[q];
            // A pole exactly on the contour contributes half its residue.
            let share = if crossing.abs() <= tolerance { 0.5 } else { 1.0 };
            if q < occupied {
                sigma -= value * share;
            } else {
                sigma += value * share;
            }
        }
        Ok(sigma)
    }

    /// Both parts. Fallible, unlike the trait method, because a crossed pole
    /// can coincide with an excitation energy.
    pub fn try_correlation(&self, orbital: usize, frequency: f64) -> Result<f64> {
        Ok(self.integral_part(orbital, frequency) + self.residue_part(orbital, frequency)?)
    }

    /// `Sig_c` and `Z` on the mean-field energies.
    ///
    /// No Galitskii-Migdal energy: it has an imaginary-axis form of its own
    /// but not one this file computes, and returning a number that was not
    /// calculated would be worse than not offering it.
    pub fn diagonal(&self) -> Result<(Vec<f64>, Vec<f64>)> {
        let orbitals = self.window.active_orbital_count();
        let mut correlation = Vec::with_capacity(orbitals);
        let mut renormalisation = Vec::with_capacity(orbitals);
        for orbital in 0..orbitals {
            let frequency = self.energy(orbital);
            let value = self.try_correlation(orbital, frequency)?;
            ensure!(
                value.is_finite(),
                "the contour-deformation self-energy of active orbital {orbital} is not finite"
            );
            correlation.push(value);
            let derivative = self.correlation_derivative(orbital, frequency);
            renormalisation.push(1.0 / (1.0 - derivative));
        }
        Ok((correlation, renormalisation))
    }
}

impl FrequencyDependentSelfEnergy for ContourDeformationSelfEnergy<'_> {
    fn correlation(&self, orbital: usize, frequency: f64) -> f64 {
        // The trait is infallible because the quasiparticle solvers evaluate
        // it inside their iterations. A pole landing on the contour therefore
        // surfaces as a NaN, which `ensure_finite` reports with the orbital
        // named, exactly as the spectral self-energy does.
        self.try_correlation(orbital, frequency)
            .unwrap_or(f64::NAN)
    }

    fn correlation_derivative(&self, orbital: usize, frequency: f64) -> f64 {
        // The imaginary-axis part is differentiated exactly; only the residues
        // are not, because their dependence on `w` runs through the real
        // frequency at which `W` is evaluated, and through *which* poles are
        // crossed at all.
        //
        // The step for that remaining piece is shrunk so that it cannot span
        // an orbital energy. Crossing one changes the set of poles included,
        // and a central difference across such a boundary measures that jump
        // rather than a derivative.
        const STEP: f64 = 1.0e-4;
        let orbitals = self.window.active_orbital_count();
        let nearest = (0..orbitals)
            .map(|q| (frequency - self.energy(q)).abs())
            .filter(|distance| *distance > 0.0)
            .fold(f64::INFINITY, f64::min);
        let step = STEP.min(0.4 * nearest).max(1.0e-8);

        let forward = self.residue_part(orbital, frequency + step);
        let backward = self.residue_part(orbital, frequency - step);
        let residue_derivative = match (forward, backward) {
            (Ok(forward), Ok(backward)) => (forward - backward) / (2.0 * step),
            _ => return f64::NAN,
        };
        self.integral_part_derivative(orbital, frequency) + residue_derivative
    }

    fn mean_field_energy(&self, orbital: usize) -> f64 {
        self.energy(orbital)
    }

    fn orbitals(&self) -> usize {
        self.window.active_orbital_count()
    }
}
