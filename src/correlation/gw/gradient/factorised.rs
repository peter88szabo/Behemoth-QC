//! Three-index (RI or pivoted-Cholesky) integrals for the GW gradient.
//!
//! # One representation for both
//!
//! Both factorisations are `(pq|rs) = sum_{PQ} T_pq,P [V^-1]_PQ T_rs,Q`:
//!
//! * **RI**: `T = (pq|P)` with Gaussian auxiliary functions, `V = (P|Q)`.
//! * **Cholesky** with a fixed pivot set: the auxiliaries are the pivot AO pair
//!   products, `T = (pq|K)` and `V = (J|K)` are ordinary four-centre integrals
//!   (Aquilante, Lindh, Pedersen, J. Chem. Phys. 129, 034106 (2008)).  With the
//!   stored vectors `B = T L^-T` and `B_P = L` (rows at the pivots):
//!   `T = B B_P^T`, `V = B_P B_P^T`, `T V^-1 = B B_P^-1`.
//!
//! The gradient therefore needs, for either, the adjoints
//!
//! ```text
//! Tbar = (Ibar + Ibar^T) T V^-1,        Vbar = -(T V^-1)^T Ibar (T V^-1)
//! ```
//!
//! and differs only in the last contraction: RI uses three-centre and
//! two-centre derivative integrals, Cholesky four-centre ones restricted to
//! quartets that touch a pivot pair.  The Cholesky threshold controls the error
//! of energy and gradient alike.

use anyhow::{anyhow, bail, ensure, Result};
use ndarray::{linalg::general_mat_mul, s, Array2, Array3, Array4, ArrayView2, Axis};
use std::ops::Range;

use crate::correlation::ri_mp2::factors::transform_three_center_block;
use crate::hamiltonian::hartree_fock::{RhfBasisRepresentation, RhfEriAlgorithm};
use crate::integrals::cholesky_eri::{ao_pair_index, CholeskyFactors};
use crate::integrals::ri_jk::InCoreRiJk;
use crate::integrals::ri_three_center_gradient::contract_ri_coulomb_derivatives;
use crate::molecule::Molecule;
use crate::molecule_integrals::CanonicalEriDerivativeDensity;

use super::super::integrals::GwIntegrals;
use super::super::orbital_windows::GwOrbitalWindows;
use super::GwGradientOptions;

#[cfg(test)]
mod tests;

/// Where the three-index factors come from.
#[derive(Clone, Copy)]
pub enum ThreeIndexSource<'a> {
    /// Density fitting; the metric must be full rank (Cholesky-factored).
    Ri(&'a InCoreRiJk),
    /// Pivoted Cholesky vectors of the AO integrals.
    Cholesky(&'a CholeskyFactors),
}

/// MO-basis factors over every orbital pair, `[p, q, P]`.
pub(crate) struct MoFactors {
    /// `T_pq,P`.
    pub raw: Array3<f64>,
    /// `(T V^-1)_pq,P`.
    pub fitted: Array3<f64>,
    /// `B_pq,P` with `B B^T = T V^-1 T^T`.
    pub whitened: Array3<f64>,
}

/// Raw and inverse-metric MO factors for real orbitals. Differentiate
/// the equation U V = T rather than the metric square root. V must have
/// full rank. The static BSE reverse pass needs T and U, never a third
/// whitened copy. As elsewhere the integral transform budget is in MiB.
pub(super) fn ri_reverse_factors(
    provider: &InCoreRiJk,
    coefficients: &Array2<f64>,
    max_memory_mb: usize,
) -> Result<(Array3<f64>, Array3<f64>)> {
    let n = coefficients.ncols();
    let raw = ri_raw(provider, coefficients, max_memory_mb)?;
    let rank = raw.ncols();
    let fitted = provider.metric.apply_inverse_right(&raw)?;
    Ok((into_pair_tensor(raw, n, rank)?, into_pair_tensor(fitted,n,rank)?))
}

/// Transform every MO pair to the full-rank Coulomb fitting basis.
/// The forward-only RI backend also supports rank truncation, which
/// cannot be silently applied to the inverse-metric derivative here.
fn ri_raw(
    provider: &InCoreRiJk,
    coefficients: &Array2<f64>,
    max_memory_mb: usize,
) -> Result<Array2<f64>> {
    ensure!(
        provider.metric.rank() == provider.metric.dimension(),
        "the RI metric is rank deficient ({} of {}); the GW gradient needs a \
         full-rank auxiliary metric",
        provider.metric.rank(),
        provider.metric.dimension()
    );
    let n = coefficients.ncols();
    let all: Vec<usize> = (0..n).collect();
    transform_three_center_block(
        &provider.three_center, coefficients, &all, &all, max_memory_mb,
    )
}

impl ThreeIndexSource<'_> {
    pub(crate) fn mo_factors(
        &self,
        coefficients: &Array2<f64>,
        max_memory_mb: usize,
    ) -> Result<MoFactors> {
        let orbitals = coefficients.ncols();
        match self {
            ThreeIndexSource::Ri(provider) => {
                let raw = ri_raw(provider, coefficients, max_memory_mb)?;
                let fitted = provider.metric.apply_inverse_right(&raw)?;
                let whitened = provider.metric.whiten_rows(&raw)?;
                let rank = raw.ncols();
                Ok(MoFactors {
                    raw: into_pair_tensor(raw, orbitals, rank)?,
                    fitted: into_pair_tensor(fitted, orbitals, rank)?,
                    whitened: into_pair_tensor(whitened, orbitals, rank)?,
                })
            }
            ThreeIndexSource::Cholesky(factors) => {
                let rank = factors.rank();
                ensure!(
                    factors.auxiliary_basis.is_none() && factors.pivots.len() == rank,
                    "the GW gradient needs genuine pivoted Cholesky vectors (one per pivot)"
                );
                ensure!(
                    factors.number_of_aos == coefficients.nrows(),
                    "the Cholesky vectors cover {} AOs but the orbitals {}",
                    factors.number_of_aos,
                    coefficients.nrows()
                );
                let whitened = transform_pair_factors(&factors.vectors, coefficients)?;
                let pivot_block = factors.vectors.select(Axis(0), &factors.pivots); // L
                let flat = whitened
                    .view()
                    .into_shape((orbitals * orbitals, rank))
                    .map_err(|error| anyhow!("Cholesky factor reshape: {error}"))?;
                let raw = flat.dot(&pivot_block.t());
                // B L^-1: solve X L = B, i.e. L^T X^T = B^T.
                let fitted = solve_right_lower(&flat, &pivot_block)?;
                Ok(MoFactors {
                    raw: into_pair_tensor(raw, orbitals, rank)?,
                    fitted: into_pair_tensor(fitted, orbitals, rank)?,
                    whitened,
                })
            }
        }
    }

    /// Contracts `dF/d T_mu nu,P` (packed AO pairs) and `dF/dV` with the
    /// derivative integrals of this factorisation.
    pub(crate) fn derivative(
        &self,
        molecule: &mut Molecule,
        representation: RhfBasisRepresentation,
        three_center_bar: &Array2<f64>,
        metric_bar: &Array2<f64>,
        options: &GwGradientOptions,
    ) -> Result<Vec<[f64; 3]>> {
        match self {
            ThreeIndexSource::Ri(provider) => {
                let parts = contract_ri_coulomb_derivatives(
                    molecule,
                    &provider.auxiliary_basis,
                    representation,
                    three_center_bar,
                    metric_bar,
                )?;
                Ok(parts
                    .three_center
                    .iter()
                    .zip(&parts.metric)
                    .map(|(a, b)| [a[0] + b[0], a[1] + b[1], a[2] + b[2]])
                    .collect())
            }
            ThreeIndexSource::Cholesky(factors) => {
                let mut pivot_of = vec![usize::MAX; factors.number_of_pairs()];
                for (index, &pair) in factors.pivots.iter().enumerate() {
                    pivot_of[pair] = index;
                }
                let density = PivotDerivativeDensity {
                    pivot_of: &pivot_of,
                    three_center_bar,
                    metric_bar,
                };
                let mut engine = match options.eri_algorithm {
                    RhfEriAlgorithm::ObaraSaika => molecule.prepare_obara_saika_integrals(
                        options.eri_screening_tolerance,
                        options.eri_shell_screening,
                    ),
                    RhfEriAlgorithm::McMurchieDavidson | RhfEriAlgorithm::HybridObaraSaika => {
                        molecule.prepare_hybrid_obara_saika_integrals(
                            options.eri_screening_tolerance,
                            options.eri_shell_screening,
                        )
                    }
                };
                let atoms = molecule.atom.len();
                if representation == RhfBasisRepresentation::Spherical {
                    engine.build_direct_two_electron_gradient_spherical_with_density(&density, atoms)
                } else {
                    engine.build_direct_two_electron_gradient_with_density(&density, atoms)
                }
            }
        }
    }
}

/// `[pairs, rank]` with pair `p * n + q` into `[p, q, rank]`.
fn into_pair_tensor(matrix: Array2<f64>, orbitals: usize, rank: usize) -> Result<Array3<f64>> {
    // A standard row-major transform can transfer its allocation unchanged.
    let rows = if matrix.is_standard_layout() {
        matrix
    } else {
        matrix.as_standard_layout().into_owned()
    };
    rows.into_shape((orbitals, orbitals, rank))
        .map_err(|error| anyhow!("pair-factor reshape: {error}"))
}

/// `B_pq,Q = sum C_mu p C_nu q B[pair(mu nu), Q]`.
fn transform_pair_factors(vectors: &Array2<f64>, coefficients: &Array2<f64>) -> Result<Array3<f64>> {
    let (aos, orbitals) = coefficients.dim();
    let rank = vectors.ncols();
    let mut out = Array3::<f64>::zeros((orbitals, orbitals, rank));
    let mut ao = Array2::<f64>::zeros((aos, aos));
    for q in 0..rank {
        for mu in 0..aos {
            for nu in 0..=mu {
                let value = vectors[(ao_pair_index(mu, nu), q)];
                ao[(mu, nu)] = value;
                ao[(nu, mu)] = value;
            }
        }
        let mo = coefficients.t().dot(&ao).dot(coefficients);
        out.slice_mut(s![.., .., q]).assign(&mo);
    }
    Ok(out)
}

/// `X = B L^-1` for lower-triangular `L` (forward substitution on columns).
fn solve_right_lower(b: &ArrayView2<f64>, lower: &Array2<f64>) -> Result<Array2<f64>> {
    let rank = lower.nrows();
    ensure!(lower.ncols() == rank && b.ncols() == rank, "pivot block shape");
    for k in 0..rank {
        for j in k + 1..rank {
            if lower[(k, j)].abs() > 1.0e-12 * lower[(k, k)].abs().max(1.0) {
                bail!("the Cholesky pivot block is not lower triangular in pivot order");
            }
        }
        if lower[(k, k)] <= 0.0 {
            bail!("non-positive Cholesky pivot");
        }
    }
    // X L = B  =>  for k from last to first: X_k = (B_k - sum_{j>k} X_j L_jk) / L_kk.
    let mut x = b.to_owned();
    for k in (0..rank).rev() {
        for j in k + 1..rank {
            let factor = lower[(j, k)];
            if factor != 0.0 {
                let column = x.column(j).to_owned();
                x.column_mut(k).scaled_add(-factor, &column);
            }
        }
        let pivot = lower[(k, k)];
        x.column_mut(k).mapv_inplace(|value| value / pivot);
    }
    Ok(x)
}

/// GW integral blocks from whitened MO factors held in memory.
pub(crate) struct WhitenedFactorIntegrals<'a> {
    pub whitened: &'a Array3<f64>,
    pub windows: GwOrbitalWindows,
}

impl WhitenedFactorIntegrals<'_> {
    fn rows(&self, first: Range<usize>, second: Range<usize>) -> Array2<f64> {
        let rank = self.whitened.dim().2;
        let mut out = Array2::<f64>::zeros((first.len() * second.len(), rank));
        for (a, p) in first.clone().enumerate() {
            for (b, q) in second.clone().enumerate() {
                out.row_mut(a * second.len() + b)
                    .assign(&self.whitened.slice(s![p, q, ..]));
            }
        }
        out
    }

    fn block(
        &self,
        first: Range<usize>,
        second: Range<usize>,
        third: Range<usize>,
        fourth: Range<usize>,
    ) -> Result<Array4<f64>> {
        let shape = (first.len(), second.len(), third.len(), fourth.len());
        let product = self.rows(first, second).dot(&self.rows(third, fourth).t());
        Array4::from_shape_vec(shape, product.into_raw_vec())
            .map_err(|error| anyhow!("factor block reshape: {error}"))
    }
}

impl GwIntegrals for WhitenedFactorIntegrals<'_> {
    fn occupied_virtual_pairs(&self, _: usize, _: usize) -> Result<Array4<f64>> {
        let w = self.windows.screening();
        self.block(w.active_occupied(), w.active_virtual(), w.active_occupied(), w.active_virtual())
    }

    fn orbital_pair_occupied_virtual(&self, a: usize, b: usize) -> Result<Array4<f64>> {
        let rows = self.windows.green().active_orbital_count();
        self.orbital_pair_occupied_virtual_rows(a, b, 0..rows)
    }

    fn orbital_pair_occupied_virtual_rows(
        &self,
        _: usize,
        _: usize,
        rows: Range<usize>,
    ) -> Result<Array4<f64>> {
        let g = self.windows.green().active_orbitals();
        let w = self.windows.screening();
        let p = (g.start + rows.start)..(g.start + rows.end);
        self.block(p, g, w.active_occupied(), w.active_virtual())
    }

    fn occupied_occupied_virtual_virtual(&self, _: usize, _: usize) -> Result<Array4<f64>> {
        let w = self.windows.screening();
        self.block(w.active_occupied(), w.active_occupied(), w.active_virtual(), w.active_virtual())
    }

    fn intermediate_bytes_per_orbital_row(&self, _: usize) -> usize {
        0
    }

    fn backend_name(&self) -> &'static str {
        "three-index factors"
    }
}

/// Accumulates `Tbar` and `Vbar` from four-index block adjoints.
pub(crate) struct FactorAdjointAccumulator<'a> {
    fitted: &'a Array3<f64>,
    pub three_center: Array3<f64>,
    pub metric: Array2<f64>,
}

impl<'a> FactorAdjointAccumulator<'a> {
    pub(crate) fn new(factors: &'a MoFactors) -> Self {
        Self::from_fitted(&factors.fitted)
    }

    /// Build the derivative accumulator from U = T V^-1. T and the
    /// whitened factors need not be held by the reverse contraction.
    pub(super) fn from_fitted(fitted: &'a Array3<f64>) -> Self {
        let (n, _, rank) = fitted.dim();
        Self {
            fitted,
            three_center: Array3::zeros((n, n, rank)),
            metric: Array2::zeros((rank, rank)),
        }
    }

    fn gather(&self, pairs: &[(usize, usize)]) -> Array2<f64> {
        let rank = self.fitted.dim().2;
        let mut out = Array2::<f64>::zeros((pairs.len(), rank));
        for (row, &(p, q)) in pairs.iter().enumerate() {
            out.row_mut(row).assign(&self.fitted.slice(s![p, q, ..]));
        }
        out
    }

    fn scatter(&mut self, pairs: &[(usize, usize)], values: &Array2<f64>) {
        for (row, &(p, q)) in pairs.iter().enumerate() {
            let mut target = self.three_center.slice_mut(s![p, q, ..]);
            target += &values.row(row);
        }
    }

    /// Adds `sum Ibar_{(pq),(rs)} d(pq|rs)` for one block, `adjoint` shaped
    /// `[left pairs, right pairs]`.
    pub(crate) fn add_block(
        &mut self,
        adjoint: &ArrayView2<f64>,
        left: &[(usize, usize)],
        right: &[(usize, usize)],
    ) {
        // A = dE/dG, C = T V^-1. For G = T_L V^-1 T_R^T,
        // Tbar_L = A C_R, Tbar_R = A^T C_L and Vbar = -C_L^T A C_R.
        // Keep only the shorter side resident. If transposed, restore the
        // original orientation of Vbar before it reaches the metric code.
        // Repeated MO pairs on either side contribute additively.
        let transpose = left.len() < right.len();
        let (long, short, a) = if transpose {
            (right, left, adjoint.t())
        } else {
            (left, right, adjoint.view())
        };
        let rank = self.fitted.dim().2;
        let c = self.gather(short);
        let mut bar = Array2::zeros(c.raw_dim());
        // Each long-side panel holds at most 2 MiB or one auxiliary row.
        let rows = ((256 * 1024) / rank.max(1)).max(1);
        for start in (0..long.len()).step_by(rows) {
            let end = (start + rows).min(long.len());
            let panel = a.slice(s![start..end, ..]);
            let pairs = &long[start..end];
            self.scatter(pairs, &panel.dot(&c));
            general_mat_mul(1., &panel.t(), &self.gather(pairs), 1., &mut bar);
        }
        if transpose {
            general_mat_mul(-1., &c.t(), &bar, 1., &mut self.metric);
        } else {
            general_mat_mul(-1., &bar.t(), &c, 1., &mut self.metric);
        }
        self.scatter(short, &bar);
    }
}

/// Every `(p, q)` with `p` in `first`, `q` in `second`, `q` fastest.
pub(crate) fn pair_list(first: Range<usize>, second: Range<usize>) -> Vec<(usize, usize)> {
    first
        .flat_map(|p| second.clone().map(move |q| (p, q)))
        .collect()
}

/// Four-centre derivative coefficients of a Cholesky representation:
/// `(pair|K)` for every pivot `K` and `(J|K)` for pivot pairs.
struct PivotDerivativeDensity<'a> {
    pivot_of: &'a [usize],
    three_center_bar: &'a Array2<f64>,
    metric_bar: &'a Array2<f64>,
}

impl CanonicalEriDerivativeDensity for PivotDerivativeDensity<'_> {
    fn canonical_coefficient(&self, mu: usize, nu: usize, lambda: usize, sigma: usize) -> f64 {
        let first = ao_pair_index(mu, nu);
        let second = ao_pair_index(lambda, sigma);
        let first_pivot = self.pivot_of[first];
        let second_pivot = self.pivot_of[second];
        let mut value = 0.0;
        if second_pivot != usize::MAX {
            value += self.three_center_bar[(first, second_pivot)];
        }
        if first != second && first_pivot != usize::MAX {
            value += self.three_center_bar[(second, first_pivot)];
        }
        if first_pivot != usize::MAX && second_pivot != usize::MAX {
            value += if first_pivot == second_pivot {
                self.metric_bar[(first_pivot, first_pivot)]
            } else {
                self.metric_bar[(first_pivot, second_pivot)]
                    + self.metric_bar[(second_pivot, first_pivot)]
            };
        }
        value
    }

    fn canonical_coefficient_with_pair_indices(
        &self,
        _pair_ab: usize,
        _pair_cd: usize,
        mu: usize,
        nu: usize,
        lambda: usize,
        sigma: usize,
    ) -> f64 {
        self.canonical_coefficient(mu, nu, lambda, sigma)
    }
}
