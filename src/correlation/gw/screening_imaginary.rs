//! The screened interaction on the imaginary frequency axis.
//!
//! Stage 1 obtains `W` by diagonalising the particle-hole problem, which costs
//! `nS^2` in storage and `nS^3` in time. For anything past a few dozen atoms
//! that is the binding constraint: `nS` is the product of the occupied and
//! virtual counts, so it grows as `N^2` and its square as `N^4`.
//!
//! Contour deformation never forms that spectrum. It needs `W` only at a
//! handful of *imaginary* frequencies, where it is a sequence of
//! `N_aux x N_aux` operations built directly from the three-index tensor:
//!
//! ```text
//! chi0_PQ(i w) = -4 sum_ia B^P_ia B^Q_ia  D_ia / (D_ia^2 + w^2),   D_ia = eps_a - eps_i
//! W~(i w)      = (1 - chi0(i w))^-1 - 1
//! ```
//!
//! Storage becomes `O(N_aux N^2)` and the `nS x nS` object disappears. That is
//! the whole reason Stage 2 exists.
//!
//! # Why this is finite where the real axis is not
//!
//! On the real axis `W` has a pole at every neutral excitation. On the
//! imaginary axis the same expression has `D^2 + w^2` in the denominator,
//! which never vanishes for `D != 0`. `chi0` is then smooth and decays like
//! `1/w^2`, so a modest quadrature integrates it accurately -- a few dozen
//! points where the real axis would need to resolve every pole.
//!
//! # Signs
//!
//! `chi0` is defined so that `1 - chi0` is the dielectric function: positive
//! definite and larger than one, screening *reducing* the bare interaction. It
//! follows that `W~` is negative semi-definite, which is what makes the
//! correlation self-energy negative. The factor of four is two for the spin
//! sum and two for the `+D` and `-D` poles together; the unrestricted builder
//! carries two and sums the spins explicitly.
//!
//! These conventions are not asserted here -- they are pinned by a test that
//! rebuilds `W~` from Stage 1's excitation energies and densities and requires
//! the two to agree.

use anyhow::{anyhow, ensure, Result};
use ndarray::{Array2, Array3, Axis};
use rayon::prelude::*;

use super::orbital_window::OrbitalWindow;
use super::reference::GwReference;
use crate::correlation::ri_mp2::factors::transform_three_center_block;
use crate::integrals::ri_jk::InCoreRiJk;
use crate::numeric::linalg::{threaded_product, Backend, LinAlg};
use crate::numeric::memory::default_max_memory_mb;

/// Everything one imaginary frequency yields, from a single factorisation.
#[derive(Clone, Debug)]
pub struct ScreenedInteraction {
    /// `W~(i w) = (1 - chi0)^-1 - 1`.
    pub correlation: Array2<f64>,
    /// `ln det(1 - chi0(i w))`, the ACFD integrand's logarithm.
    pub log_determinant: f64,
    /// `tr chi0(i w)`, the term that removes the first-order contribution
    /// already contained in the reference's exchange energy.
    pub polarisability_trace: f64,
}

/// Whitened three-index factors and the gaps that go with them.
pub struct ImaginaryAxisScreening {
    /// `B^Q_ia` per spin, shape `(n_pairs, n_auxiliaries)`.
    occupied_virtual: [Array2<f64>; 2],
    /// `eps_a - eps_i` per spin, matching the rows above.
    gaps: [Vec<f64>; 2],
    auxiliaries: usize,
    /// True when the two channels are identical and only one is stored.
    restricted: bool,
}

impl ImaginaryAxisScreening {
    /// Builds the factors from a fitting domain and a reference.
    pub fn new(
        provider: &InCoreRiJk,
        reference: &GwReference,
        windows: &[OrbitalWindow; 2],
    ) -> Result<Self> {
        Self::with_memory_budget(provider, reference, windows, default_max_memory_mb())
    }

    pub fn with_memory_budget(
        provider: &InCoreRiJk,
        reference: &GwReference,
        windows: &[OrbitalWindow; 2],
        max_memory_mb: usize,
    ) -> Result<Self> {
        let restricted = reference.spin == super::reference::GwSpin::Restricted;
        let channels = if restricted { 1 } else { 2 };
        let auxiliaries = provider.metric_rank();

        let mut occupied_virtual = [Array2::<f64>::zeros((0, 0)), Array2::<f64>::zeros((0, 0))];
        let mut gaps = [Vec::new(), Vec::new()];
        for spin in 0..channels {
            let window = &windows[spin];
            let occupied: Vec<usize> = window.active_occupied().collect();
            let virtuals: Vec<usize> = window.active_virtual().collect();
            let raw = transform_three_center_block(
                &provider.three_center,
                &reference.coefficients[spin],
                &occupied,
                &virtuals,
                max_memory_mb,
            )?;
            occupied_virtual[spin] = provider.metric.whiten_rows(&raw)?;
            ensure!(
                occupied_virtual[spin].ncols() == auxiliaries,
                "the whitened three-index factors have {} auxiliary columns, expected {auxiliaries}",
                occupied_virtual[spin].ncols()
            );

            let energies = &reference.orbital_energies[spin];
            let mut channel_gaps = Vec::with_capacity(occupied.len() * virtuals.len());
            for i in &occupied {
                for a in &virtuals {
                    channel_gaps.push(energies[*a] - energies[*i]);
                }
            }
            ensure!(
                channel_gaps.len() == occupied_virtual[spin].nrows(),
                "the three-index factors have {} rows but there are {} particle-hole pairs",
                occupied_virtual[spin].nrows(),
                channel_gaps.len()
            );
            gaps[spin] = channel_gaps;
        }

        Ok(Self {
            occupied_virtual,
            gaps,
            auxiliaries,
            restricted,
        })
    }

    pub fn auxiliaries(&self) -> usize {
        self.auxiliaries
    }

    /// The irreducible polarisability at imaginary frequency `i w`, in the
    /// Coulomb-whitened auxiliary basis.
    ///
    /// `w` is the magnitude of the imaginary frequency, a real number.
    pub fn polarisability(&self, frequency: f64) -> Array2<f64> {
        let channels = if self.restricted { 1 } else { 2 };
        // Two for the pair of poles at +D and -D; two more for the spin sum
        // when only one channel is stored.
        let prefactor = if self.restricted { -4.0 } else { -2.0 };

        let mut chi = Array2::<f64>::zeros((self.auxiliaries, self.auxiliaries));
        for spin in 0..channels {
            let factors = &self.occupied_virtual[spin];
            // Row-scale by the Lorentzian weight, then one symmetric product.
            let mut weighted = Array2::<f64>::zeros(factors.dim());
            weighted
                .axis_iter_mut(Axis(0))
                .into_par_iter()
                .zip(factors.axis_iter(Axis(0)))
                .zip(&self.gaps[spin])
                .for_each(|((mut row, factor), gap)| {
                    let weight = prefactor * gap / (gap * gap + frequency * frequency);
                    row.zip_mut_with(&factor, |target, value| *target = weight * value);
                });
            chi = chi + threaded_product(factors.t(), weighted.view());
        }
        chi
    }

    /// The irreducible polarisability at a **real** frequency.
    ///
    /// The same expression with `D^2 - w^2` in place of `D^2 + w^2`, which is
    /// where the poles of `W` live. Contour deformation needs this only at the
    /// handful of frequencies where a pole of `G` is crossed, and those are
    /// generally far from an excitation energy -- but not always, and when
    /// they coincide the divergence is real rather than numerical, so it is
    /// reported instead of regularised.
    pub fn polarisability_real(&self, frequency: f64) -> Result<Array2<f64>> {
        let channels = if self.restricted { 1 } else { 2 };
        let prefactor = if self.restricted { -4.0 } else { -2.0 };

        let mut chi = Array2::<f64>::zeros((self.auxiliaries, self.auxiliaries));
        for spin in 0..channels {
            let factors = &self.occupied_virtual[spin];
            let mut weighted = factors.clone();
            for (pair, gap) in self.gaps[spin].iter().enumerate() {
                let denominator = gap * gap - frequency * frequency;
                ensure!(
                    denominator.abs() > 1.0e-10,
                    "the screened interaction was asked for at {frequency:.6} Eh, which \
                     coincides with the particle-hole gap {gap:.6} Eh of spin channel {spin}. \
                     That is a genuine pole of W, not a numerical accident; give the \
                     self-energy a non-zero broadening to move off it"
                );
                let weight = prefactor * gap / denominator;
                let mut row = weighted.row_mut(pair);
                row *= weight;
            }
            chi = chi + threaded_product(factors.t(), weighted.view());
        }
        Ok(chi)
    }

    /// `W~(w) = (1 - chi0(w))^-1 - 1` at a real frequency.
    pub fn screened_interaction_real(&self, frequency: f64) -> Result<Array2<f64>> {
        let mut dielectric = -self.polarisability_real(frequency)?;
        for index in 0..self.auxiliaries {
            dielectric[(index, index)] += 1.0;
        }
        let linalg = LinAlg::new(Backend::Auto)?;
        let mut inverse = linalg.inv(&dielectric)?;
        for index in 0..self.auxiliaries {
            inverse[(index, index)] -= 1.0;
        }
        Ok(inverse)
    }

    /// Everything one frequency has to offer, from **one** Cholesky.
    ///
    /// `1 - chi0(i w)` is symmetric positive definite -- that is exactly the
    /// stability condition on the reference -- so a single factorisation
    /// `L L^T = 1 - chi0` supplies all three quantities a calculation wants:
    ///
    /// * `W~ = (L L^T)^-1 - 1`, by two triangular solves against the identity;
    /// * `ln det(1 - chi0) = 2 sum_P ln L_PP`, from the diagonal of the same
    ///   factor;
    /// * the positive-definiteness check itself, because Cholesky fails
    ///   precisely when the reference has a particle-hole instability.
    ///
    /// Computing these separately -- a general inverse for the first and a
    /// symmetric eigendecomposition for the second -- costs two
    /// `O(N_aux^3)` factorisations instead of one, and, worse, rebuilds
    /// `chi0` twice. `chi0` is the dominant cost at
    /// `O(N_aux^2 n_S)`, so duplicating it roughly doubles the price of a
    /// frequency point. This routine exists so that neither happens.
    pub fn at_frequency(&self, frequency: f64) -> Result<ScreenedInteraction> {
        let polarisability = self.polarisability(frequency);
        let trace: f64 = (0..self.auxiliaries)
            .map(|index| polarisability[(index, index)])
            .sum();

        let mut dielectric = -polarisability;
        for index in 0..self.auxiliaries {
            dielectric[(index, index)] += 1.0;
        }

        let linalg = LinAlg::new(Backend::Auto)?;
        let lower = linalg.cholesky_lower(&dielectric).map_err(|error| {
            anyhow!(
                "the dielectric function is not positive definite at imaginary frequency \
                 {frequency:.6} Eh, so the reference has a particle-hole instability and \
                 neither the screened interaction nor the correlation energy is defined \
                 ({error})"
            )
        })?;

        // ln det(L L^T) = 2 sum_P ln L_PP.
        let log_determinant: f64 =
            2.0 * (0..self.auxiliaries).map(|index| lower[(index, index)].ln()).sum::<f64>();

        // (L L^T)^-1 by two triangular solves, then subtract the identity.
        let identity = Array2::<f64>::eye(self.auxiliaries);
        let half = linalg.solve_lower_matrix(&lower, &identity)?;
        let mut correlation = linalg.solve_upper_matrix(&lower.t().to_owned(), &half)?;
        for index in 0..self.auxiliaries {
            correlation[(index, index)] -= 1.0;
        }

        Ok(ScreenedInteraction {
            correlation,
            log_determinant,
            polarisability_trace: trace,
        })
    }

    /// `W~(i w) = (1 - chi0)^-1 - 1`, the correlation part of the screened
    /// interaction.
    pub fn screened_interaction(&self, frequency: f64) -> Result<Array2<f64>> {
        Ok(self.at_frequency(frequency)?.correlation)
    }

    /// `W~_q(i w) = sum_PQ B^P_qm W~_PQ B^Q_qm` for every orbital `q`.
    ///
    /// `pair_factors` holds `B^Q_qm` for the fixed target orbital `m`, one row
    /// per `q`. This is the only quantity the contour-deformation self-energy
    /// needs from `W`, and it is a quadratic form rather than a matrix, so no
    /// `nS`-sized object is ever built.
    pub fn diagonal_in_pairs(
        &self,
        pair_factors: &Array2<f64>,
        frequency: f64,
    ) -> Result<Vec<f64>> {
        ensure!(
            pair_factors.ncols() == self.auxiliaries,
            "the pair factors have {} auxiliary columns, expected {}",
            pair_factors.ncols(),
            self.auxiliaries
        );
        let screened = self.screened_interaction(frequency)?;
        let contracted = pair_factors.dot(&screened);
        Ok((0..pair_factors.nrows())
            .map(|row| contracted.row(row).dot(&pair_factors.row(row)))
            .collect())
    }
}

impl ImaginaryAxisScreening {
    /// The whitened factors `B^Q_ia` of one spin channel, `(n_pairs, n_auxiliaries)`.
    pub fn pair_factors(&self, spin: usize) -> &Array2<f64> {
        &self.occupied_virtual[if self.restricted { 0 } else { spin }]
    }

    /// `eps_a - eps_i` of one spin channel, matching the rows of the factors.
    pub fn pair_gaps(&self, spin: usize) -> &[f64] {
        &self.gaps[if self.restricted { 0 } else { spin }]
    }

    /// The direct-RPA correlation energy, by the adiabatic-connection
    /// fluctuation-dissipation formula.
    ///
    /// ```text
    /// Ec = (1 / 2 pi) int_0^inf dw  [ ln det(1 - chi0(i w)) + tr chi0(i w) ]
    /// ```
    ///
    /// The imaginary axis gives this essentially for free: the integrand is
    /// built entirely from [`ImaginaryAxisScreening::at_frequency`], the same
    /// call the screened interaction comes from, so a GW calculation that has
    /// already visited these frequencies has already done the work.
    ///
    /// Stage 1 gets the same number from the plasmon formula
    /// `(sum Om - tr A)/2`, which requires the full particle-hole spectrum --
    /// so on this path the correlation energy costs nothing extra, whereas on
    /// that one it is the whole calculation.
    pub fn correlation_energy(
        &self,
        quadrature: &super::imaginary_quadrature::ImaginaryQuadrature,
    ) -> Result<f64> {
        let mut total = 0.0;
        for (frequency, weight) in quadrature.frequencies.iter().zip(&quadrature.weights) {
            let point = self.at_frequency(*frequency)?;
            total += weight * (point.log_determinant + point.polarisability_trace);
        }
        Ok(total / (2.0 * std::f64::consts::PI))
    }

    /// The correlation energy from values already cached at each frequency.
    ///
    /// Used by the contour-deformation self-energy, which has visited exactly
    /// these frequencies to build `W`. At that point the correlation energy is
    /// a weighted sum of numbers already in hand: no matrices, no
    /// factorisations, no second pass.
    pub fn correlation_energy_from_cache(
        points: &[ScreenedInteraction],
        quadrature: &super::imaginary_quadrature::ImaginaryQuadrature,
    ) -> Result<f64> {
        ensure!(
            points.len() == quadrature.len(),
            "the cached screening covers {} frequencies but the quadrature has {}",
            points.len(),
            quadrature.len()
        );
        Ok(points
            .iter()
            .zip(&quadrature.weights)
            .map(|(point, weight)| weight * (point.log_determinant + point.polarisability_trace))
            .sum::<f64>()
            / (2.0 * std::f64::consts::PI))
    }
}

/// The whitened three-index block over every active orbital pair.
///
/// Rows are ordered with the second index fastest, so the rows belonging to
/// one target orbital are contiguous -- which is what lets the
/// contour-deformation self-energy take a slice rather than a gather.
pub fn active_pair_factors(
    provider: &InCoreRiJk,
    coefficients: &Array2<f64>,
    window: &OrbitalWindow,
    max_memory_mb: usize,
) -> Result<Array2<f64>> {
    let orbitals: Vec<usize> = window.active_orbitals().collect();
    let raw = transform_three_center_block(
        &provider.three_center,
        coefficients,
        &orbitals,
        &orbitals,
        max_memory_mb,
    )?;
    provider.metric.whiten_rows(&raw)
}

/// Rebuilds `W~_q` from a Stage 1 spectrum, for validation only.
///
/// ```text
/// W~_q(i w) = sum_m 2 rho(q,m)^2 * (-2 Om_m) / (Om_m^2 + w^2)
/// ```
///
/// The leading two is the same spin factor the restricted self-energy carries.
/// It is easy to leave out -- the expression looks complete without it -- and
/// doing so makes this disagree with the auxiliary-basis construction by
/// exactly a factor of two, which is how it was caught.
///
/// The spectral representation of the same object. Comparing the two is what
/// pins every factor in [`ImaginaryAxisScreening`], and it is the only
/// independent check available: both routes start from the same reference and
/// must agree wherever Stage 1 is affordable.
pub fn spectral_diagonal_in_pairs(
    density: &Array3<f64>,
    excitations: &[f64],
    orbital: usize,
    frequency: f64,
) -> Vec<f64> {
    let orbitals = density.dim().0;
    (0..orbitals)
        .map(|q| {
            excitations
                .iter()
                .enumerate()
                .map(|(m, excitation)| {
                    let amplitude = density[(orbital, q, m)];
                    2.0 * amplitude * amplitude * (-2.0 * excitation)
                        / (excitation * excitation + frequency * frequency)
                })
                .sum()
        })
        .collect()
}
