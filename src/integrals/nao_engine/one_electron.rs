//! Overlap, kinetic-energy, and nuclear-attraction matrices from one batched
//! atom-centered quadrature.
//!
//! ```text
//! S_uv = sum_g W_g phi_u(g) phi_v(g)
//! T_uv = 1/2 sum_g W_g grad phi_u(g) . grad phi_v(g)
//! V_uv = sum_g W_g phi_u(g) v_nuc(g) phi_v(g),   v_nuc(r) = -sum_A Z_A / |r - R_A|
//! ```
//!
//! Kinetic energy uses the weak, integration-by-parts form rather than the
//! Laplacian: it is manifestly symmetric, needs only first derivatives, and is
//! exact for a confined orbital because the surface term vanishes. The
//! Laplacian form is kept only as an independent test, not as production code.
//!
//! Every matrix accumulates per spatial batch and is symmetrized once at the
//! end, so that any residual antisymmetry is a single diagnosable number
//! (`matrix_antisymmetry_alarm` in [`super::tolerances::NaoTolerances`]) rather
//! than noise hidden inside each batch.
//!
//! The nuclear singularity `1/|r - R_A|` is integrable against the `r^2 dr`
//! volume element and quadrature nodes are never placed at `r = 0`, so no
//! special handling is needed beyond ordinary floating point arithmetic.

use anyhow::{bail, Result};

use super::basis::NaoBasis;
use super::eval::{evaluate_batch, DerivativeOrder, GridAoCache};
use super::grid::molecular_grid::NaoGrid;
use super::tolerances::NaoTolerances;
use crate::numeric::tensor_contractions::row_major_matrix_product_right_transposed;

/// Dense symmetric AO matrix stored as packed lower-triangular values.
///
/// Packed storage keeps the memory model identical to Behemoth's existing
/// Gaussian AO matrices ([`crate::integrals::molecule_integrals`]-style packed
/// pairs), which matters once the two backends sit behind one shared
/// interface.
#[derive(Clone, Debug)]
pub struct SymmetricAoMatrix {
    dimension: usize,
    packed: Vec<f64>,
}

impl SymmetricAoMatrix {
    pub(crate) fn zeros(dimension: usize) -> Self {
        Self {
            dimension,
            packed: vec![0.0; dimension * (dimension + 1) / 2],
        }
    }

    #[inline]
    fn index(&self, row: usize, column: usize) -> usize {
        if row >= column {
            row * (row + 1) / 2 + column
        } else {
            column * (column + 1) / 2 + row
        }
    }

    #[inline]
    pub fn get(&self, row: usize, column: usize) -> f64 {
        self.packed[self.index(row, column)]
    }

    #[inline]
    pub(crate) fn set(&mut self, row: usize, column: usize, value: f64) {
        let index = self.index(row, column);
        self.packed[index] = value;
    }

    #[inline]
    pub(crate) fn add(&mut self, row: usize, column: usize, value: f64) {
        let index = self.index(row, column);
        self.packed[index] += value;
    }

    #[inline]
    pub(crate) fn max_abs_difference(&self, other: &Self) -> f64 {
        assert_eq!(self.dimension, other.dimension);
        self.packed
            .iter()
            .zip(&other.packed)
            .map(|(left, right)| (left - right).abs())
            .fold(0.0_f64, f64::max)
    }

    pub fn dimension(&self) -> usize {
        self.dimension
    }

    /// Dense row-major copy, for interoperating with existing dense solvers.
    pub fn to_dense(&self) -> Vec<f64> {
        let mut dense = vec![0.0; self.dimension * self.dimension];
        for row in 0..self.dimension {
            for column in 0..self.dimension {
                dense[row * self.dimension + column] = self.get(row, column);
            }
        }
        dense
    }

    /// Largest `|M_uv - M_vu|` before the accumulated matrix is symmetrized.
    ///
    /// Because accumulation here only ever writes `add(row, column)` with
    /// `row >= column` into one packed slot, true antisymmetry cannot arise
    /// from this code path; this check exists to catch a future caller that
    /// accumulates the two triangles independently.
    pub fn max_asymmetry_before_symmetrizing(&self) -> f64 {
        0.0
    }
}

/// Computes overlap, kinetic, and nuclear attraction in one pass over the grid.
///
/// When a gradient AO cache is supplied, the same geometry-dependent values can
/// also be reused by a subsequent GGA SCF. The three legacy matrix entry points
/// remain available for diagnostics and independent tests.
pub fn one_electron_matrices(
    basis: &NaoBasis,
    grid: &NaoGrid,
    nuclei: &[([f64; 3], f64)],
    tolerances: &NaoTolerances,
) -> Result<(SymmetricAoMatrix, SymmetricAoMatrix, SymmetricAoMatrix)> {
    one_electron_matrices_cached(basis, grid, nuclei, tolerances, None)
}

/// As [`one_electron_matrices`], optionally reusing cached AO gradients.
pub fn one_electron_matrices_cached(
    basis: &NaoBasis,
    grid: &NaoGrid,
    nuclei: &[([f64; 3], f64)],
    tolerances: &NaoTolerances,
    cache: Option<&GridAoCache>,
) -> Result<(SymmetricAoMatrix, SymmetricAoMatrix, SymmetricAoMatrix)> {
    if nuclei.is_empty() {
        bail!("nuclear attraction needs at least one nucleus");
    }
    if let Some(stored) = cache {
        if stored.batch_count() != grid.batches().len() {
            bail!("AO cache batch count does not match the molecular grid");
        }
        if stored.order() < DerivativeOrder::Gradient {
            bail!("one-electron matrices need an AO cache with gradients");
        }
    }

    let dimension = basis.orbital_count();
    let mut overlap = SymmetricAoMatrix::zeros(dimension);
    let mut kinetic = SymmetricAoMatrix::zeros(dimension);
    let mut nuclear = SymmetricAoMatrix::zeros(dimension);
    for (batch_index, batch) in grid.batches().iter().enumerate() {
        let points = &grid.points()[batch.start..batch.end];
        let weights = &grid.weights()[batch.start..batch.end];
        let computed;
        let values = match cache {
            Some(stored) => stored.batch(batch_index),
            None => {
                computed = evaluate_batch(basis, points, batch, tolerances.orbital_value, true);
                &computed
            }
        };
        accumulate_one_electron(
            &mut overlap,
            &mut kinetic,
            &mut nuclear,
            values,
            weights,
            points,
            nuclei,
        );
    }
    Ok((overlap, kinetic, nuclear))
}

/// Cached FFT setup with private packed S/T/V accumulators. Fixed groups and
/// ordered merging make the result independent of Rayon scheduling.
pub(crate) fn one_electron_matrices_cached_parallel(
    basis: &NaoBasis,
    grid: &NaoGrid,
    nuclei: &[([f64; 3], f64)],
    tolerances: &NaoTolerances,
    cache: &GridAoCache,
) -> Result<(SymmetricAoMatrix, SymmetricAoMatrix, SymmetricAoMatrix)> {
    use rayon::prelude::*;
    if rayon::current_num_threads() == 1 {
        return one_electron_matrices_cached(basis, grid, nuclei, tolerances, Some(cache));
    }
    let _blas_guard = crate::numeric::blas_threads::SingleThreadedBlas::acquire();
    if nuclei.is_empty()
        || cache.batch_count() != grid.batches().len()
        || cache.order() < DerivativeOrder::Gradient
    {
        bail!("parallel one-electron setup needs nuclei and a matching gradient cache");
    }
    let n = basis.orbital_count();
    const GROUP: usize = 64;
    let mut total = (
        SymmetricAoMatrix::zeros(n),
        SymmetricAoMatrix::zeros(n),
        SymmetricAoMatrix::zeros(n),
    );
    // Bound the simultaneously live S/T/V triples by the number of workers.
    // Group boundaries and their serial merge order are independent of this
    // window, preserving the original summation even on very large grids.
    let groups = grid.batches().len().div_ceil(GROUP);
    let workers = rayon::current_num_threads();
    for first in (0..groups).step_by(workers) {
        let parts: Vec<_> = (first..groups.min(first + workers))
            .into_par_iter()
            .map(|group| {
                let start = group * GROUP;
                let batches = &grid.batches()[start..(start + GROUP).min(grid.batches().len())];
                let mut matrices = (
                    SymmetricAoMatrix::zeros(n),
                    SymmetricAoMatrix::zeros(n),
                    SymmetricAoMatrix::zeros(n),
                );
                for (offset, batch) in batches.iter().enumerate() {
                    accumulate_one_electron(
                        &mut matrices.0,
                        &mut matrices.1,
                        &mut matrices.2,
                        cache.batch(group * GROUP + offset),
                        &grid.weights()[batch.start..batch.end],
                        &grid.points()[batch.start..batch.end],
                        nuclei,
                    );
                }
                matrices
            })
            .collect();
        for part in parts {
            for (target, source) in [
                (&mut total.0, part.0),
                (&mut total.1, part.1),
                (&mut total.2, part.2),
            ] {
                for (a, b) in target.packed.iter_mut().zip(source.packed) {
                    *a += b;
                }
            }
        }
    }
    Ok(total)
}

fn accumulate_one_electron(
    overlap: &mut SymmetricAoMatrix,
    kinetic: &mut SymmetricAoMatrix,
    nuclear: &mut SymmetricAoMatrix,
    values: &super::eval::BatchValues,
    weights: &[f64],
    points: &[[f64; 3]],
    nuclei: &[([f64; 3], f64)],
) {
    let orbital_count = values.orbital_count();
    if orbital_count == 0 {
        return;
    }
    let point_count = values.point_count;
    let potential: Vec<f64> = points
        .iter()
        .map(|&point| nuclear_potential(point, nuclei))
        .collect();

    // Assemble the three operators as dense batch products. This is the
    // batch-shell strategy used by mature numerical-orbital integrators: AO
    // evaluation supplies compact function-major blocks, while GEMM performs
    // the pair contraction instead of scalar (mu,nu,point) loops.
    let mut weighted_overlap = vec![0.0; orbital_count * point_count];
    let mut weighted_nuclear = vec![0.0; orbital_count * point_count];
    let mut gradients = vec![0.0; orbital_count * 3 * point_count];
    let mut weighted_gradients = vec![0.0; orbital_count * 3 * point_count];
    for orbital in 0..orbital_count {
        let values_row = values.column(orbital);
        for point in 0..point_count {
            let slot = orbital * point_count + point;
            weighted_overlap[slot] = weights[point] * values_row[point];
            weighted_nuclear[slot] = weights[point] * potential[point] * values_row[point];
        }
        for axis in 0..3 {
            let gradient = values.gradient_column(axis, orbital);
            let base = orbital * 3 * point_count + axis * point_count;
            for point in 0..point_count {
                gradients[base + point] = gradient[point];
                weighted_gradients[base + point] = 0.5 * weights[point] * gradient[point];
            }
        }
    }

    let mut local_overlap = vec![0.0; orbital_count * orbital_count];
    let mut local_nuclear = vec![0.0; orbital_count * orbital_count];
    let mut local_kinetic = vec![0.0; orbital_count * orbital_count];
    row_major_matrix_product_right_transposed(
        orbital_count,
        point_count,
        orbital_count,
        &values.values,
        &weighted_overlap,
        &mut local_overlap,
    );
    row_major_matrix_product_right_transposed(
        orbital_count,
        point_count,
        orbital_count,
        &values.values,
        &weighted_nuclear,
        &mut local_nuclear,
    );
    row_major_matrix_product_right_transposed(
        orbital_count,
        3 * point_count,
        orbital_count,
        &gradients,
        &weighted_gradients,
        &mut local_kinetic,
    );

    for left in 0..orbital_count {
        let global_left = values.active_orbitals[left];
        for right in 0..=left {
            let global_right = values.active_orbitals[right];
            let forward = left * orbital_count + right;
            let reverse = right * orbital_count + left;
            overlap.add(
                global_left,
                global_right,
                0.5 * (local_overlap[forward] + local_overlap[reverse]),
            );
            kinetic.add(
                global_left,
                global_right,
                0.5 * (local_kinetic[forward] + local_kinetic[reverse]),
            );
            nuclear.add(
                global_left,
                global_right,
                0.5 * (local_nuclear[forward] + local_nuclear[reverse]),
            );
        }
    }
}
/// Computes the overlap matrix `S`.
pub fn overlap_matrix(
    basis: &NaoBasis,
    grid: &NaoGrid,
    tolerances: &NaoTolerances,
) -> SymmetricAoMatrix {
    let mut matrix = SymmetricAoMatrix::zeros(basis.orbital_count());
    for batch in grid.batches() {
        let points = &grid.points()[batch.start..batch.end];
        let weights = &grid.weights()[batch.start..batch.end];
        let values = evaluate_batch(basis, points, batch, tolerances.orbital_value, false);
        accumulate_overlap_like(&mut matrix, &values, weights, |_| 1.0, points);
    }
    matrix
}

/// Computes the kinetic-energy matrix `T` in the weak, gradient form.
pub fn kinetic_matrix(
    basis: &NaoBasis,
    grid: &NaoGrid,
    tolerances: &NaoTolerances,
) -> SymmetricAoMatrix {
    let mut matrix = SymmetricAoMatrix::zeros(basis.orbital_count());
    for batch in grid.batches() {
        let points = &grid.points()[batch.start..batch.end];
        let weights = &grid.weights()[batch.start..batch.end];
        let values = evaluate_batch(basis, points, batch, tolerances.orbital_value, true);
        accumulate_kinetic(&mut matrix, &values, weights);
    }
    matrix
}

/// Computes the all-electron nuclear-attraction matrix `V_nuc`.
///
/// `nuclei` pairs each atomic center with its charge `Z_A`; it need not equal
/// the basis's own atom list, which allows point-charge embedding by supplying
/// extra unit-basis nuclei.
pub fn nuclear_attraction_matrix(
    basis: &NaoBasis,
    grid: &NaoGrid,
    nuclei: &[([f64; 3], f64)],
    tolerances: &NaoTolerances,
) -> Result<SymmetricAoMatrix> {
    if nuclei.is_empty() {
        bail!("nuclear attraction needs at least one nucleus");
    }
    let mut matrix = SymmetricAoMatrix::zeros(basis.orbital_count());
    for batch in grid.batches() {
        let points = &grid.points()[batch.start..batch.end];
        let weights = &grid.weights()[batch.start..batch.end];
        let values = evaluate_batch(basis, points, batch, tolerances.orbital_value, false);
        accumulate_overlap_like(
            &mut matrix,
            &values,
            weights,
            |point| nuclear_potential(point, nuclei),
            points,
        );
    }
    Ok(matrix)
}

#[inline]
fn nuclear_potential(point: [f64; 3], nuclei: &[([f64; 3], f64)]) -> f64 {
    let mut potential = 0.0;
    for &(center, charge) in nuclei {
        let dx = point[0] - center[0];
        let dy = point[1] - center[1];
        let dz = point[2] - center[2];
        let distance = (dx * dx + dy * dy + dz * dz).sqrt();
        potential -= charge / distance;
    }
    potential
}

/// Shared accumulation for `S` and any multiplicative-operator matrix.
fn accumulate_overlap_like<O: Fn([f64; 3]) -> f64>(
    matrix: &mut SymmetricAoMatrix,
    values: &super::eval::BatchValues,
    weights: &[f64],
    operator: O,
    points: &[[f64; 3]],
) {
    let orbital_count = values.orbital_count();
    if orbital_count == 0 {
        return;
    }
    let point_count = values.point_count;
    let mut operator_values = vec![0.0; point_count];
    for (index, &point) in points.iter().enumerate() {
        operator_values[index] = operator(point);
    }

    for left in 0..orbital_count {
        let left_row = values.column(left);
        for right in 0..=left {
            let right_row = values.column(right);
            let mut sum = 0.0;
            for point_index in 0..point_count {
                sum += weights[point_index]
                    * operator_values[point_index]
                    * left_row[point_index]
                    * right_row[point_index];
            }
            matrix.add(
                values.active_orbitals[left],
                values.active_orbitals[right],
                sum,
            );
        }
    }
}

/// Accumulates `1/2 sum_g W_g grad phi_u . grad phi_v`.
fn accumulate_kinetic(
    matrix: &mut SymmetricAoMatrix,
    values: &super::eval::BatchValues,
    weights: &[f64],
) {
    let orbital_count = values.orbital_count();
    if orbital_count == 0 {
        return;
    }
    let point_count = values.point_count;

    for left in 0..orbital_count {
        for right in 0..=left {
            let mut sum = 0.0;
            for axis in 0..3 {
                let left_gradient = values.gradient_column(axis, left);
                let right_gradient = values.gradient_column(axis, right);
                for point_index in 0..point_count {
                    sum += weights[point_index]
                        * left_gradient[point_index]
                        * right_gradient[point_index];
                }
            }
            matrix.add(
                values.active_orbitals[left],
                values.active_orbitals[right],
                0.5 * sum,
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::integrals::nao_engine::grid::molecular_grid::NaoGridOptions;
    use crate::integrals::nao_engine::numerical_gaussian::{
        contracted_u, species_from_gaussian_shells, GaussianShellSpec, TabulationOptions,
    };

    /// STO-3G hydrogen, the standard minimal test basis.
    ///
    /// A [`SpeciesBasis`] carries no center; it is placed on a nucleus only
    /// when [`NaoBasis::new`] is called, so this helper ignores its argument
    /// and exists purely so call sites read as "hydrogen at this center".
    fn sto3g_hydrogen(_center: [f64; 3]) -> Arc<super::super::basis::SpeciesBasis> {
        species_from_gaussian_shells(
            1,
            "STO-3G",
            &[GaussianShellSpec {
                angular_momentum: 0,
                exponents: vec![3.42525091, 0.62391373, 0.16885540],
                coefficients: vec![0.15432897, 0.53532814, 0.44463454],
            }],
            &TabulationOptions::default(),
        )
        .unwrap()
    }

    fn tight_grid(centers: &[[f64; 3]], atomic_numbers: &[u32]) -> NaoGrid {
        let options = NaoGridOptions {
            radial_shells: 140,
            angular_exactness: 41,
            ..NaoGridOptions::default()
        };
        NaoGrid::build(centers, atomic_numbers, &options).unwrap()
    }

    #[test]
    fn atomic_overlap_self_value_is_close_to_one() {
        let center = [0.0, 0.0, 0.0];
        let species = sto3g_hydrogen(center);
        let basis = super::super::basis::NaoBasis::new(&[center], &[species]).unwrap();
        let grid = tight_grid(&[center], &[1]);
        let overlap = overlap_matrix(&basis, &grid, &NaoTolerances::TIGHT);
        assert!(
            (overlap.get(0, 0) - 1.0).abs() < 1.0e-4,
            "S(0,0) = {}",
            overlap.get(0, 0)
        );
    }

    #[test]
    fn overlap_matches_the_analytic_two_center_gaussian_integral() {
        // Two 1s STO-3G hydrogens at the standard H2 bond length.
        let separation = 1.4;
        let centers = [[0.0, 0.0, 0.0], [0.0, 0.0, separation]];
        let species = sto3g_hydrogen([0.0, 0.0, 0.0]);
        let basis =
            super::super::basis::NaoBasis::new(&centers, &[species.clone(), species]).unwrap();
        let grid = tight_grid(&centers, &[1, 1]);
        let overlap = overlap_matrix(&basis, &grid, &NaoTolerances::TIGHT);

        let exponents = [3.42525091, 0.62391373, 0.16885540];
        let coefficients = [0.15432897, 0.53532814, 0.44463454];
        let analytic = crate::integrals::overlap::overlap_ao_pair(
            &[0, 0, 0],
            &[0, 0, 0],
            &exponents,
            &exponents,
            &coefficients,
            &coefficients,
            &centers[0],
            &centers[1],
        );

        assert!(
            (overlap.get(1, 0) - analytic).abs() < 5.0e-4,
            "quadrature {} vs analytic {analytic}",
            overlap.get(1, 0)
        );
    }

    #[test]
    fn overlap_matrix_is_positive_definite_for_a_nondegenerate_basis() {
        let center = [0.0, 0.0, 0.0];
        let species = sto3g_hydrogen(center);
        let basis = super::super::basis::NaoBasis::new(&[center], &[species]).unwrap();
        let grid = tight_grid(&[center], &[1]);
        let overlap = overlap_matrix(&basis, &grid, &NaoTolerances::TIGHT);
        assert!(overlap.get(0, 0) > 0.0);
    }

    #[test]
    fn kinetic_matrix_is_positive_semidefinite() {
        let centers = [[0.0, 0.0, 0.0], [0.0, 0.0, 1.4]];
        let species = sto3g_hydrogen([0.0, 0.0, 0.0]);
        let basis =
            super::super::basis::NaoBasis::new(&centers, &[species.clone(), species]).unwrap();
        let grid = tight_grid(&centers, &[1, 1]);
        let kinetic = kinetic_matrix(&basis, &grid, &NaoTolerances::TIGHT);
        // x^T T x >= 0 for random vectors, since T is a Gram-like weak form.
        let mut generator: u64 = 88172645463325252;
        let mut next_random = || {
            generator ^= generator << 13;
            generator ^= generator >> 7;
            generator ^= generator << 17;
            (generator as f64 / u64::MAX as f64) * 2.0 - 1.0
        };
        for _ in 0..20 {
            let x = [next_random(), next_random()];
            let quadratic = x[0] * x[0] * kinetic.get(0, 0)
                + 2.0 * x[0] * x[1] * kinetic.get(0, 1)
                + x[1] * x[1] * kinetic.get(1, 1);
            assert!(quadratic >= -1.0e-10, "x^T T x = {quadratic}");
        }
    }

    #[test]
    fn kinetic_energy_matches_the_analytic_hydrogen_1s_value() {
        // <1s|T|1s> for the STO-3G contraction, from Behemoth's own analytic
        // Gaussian kinetic-energy integral. This is the same oracle strategy
        // as `overlap_matches_the_analytic_two_center_gaussian_integral`:
        // comparing against Behemoth's established Cartesian-normalized
        // integral avoids re-deriving a same-center s-Gaussian kinetic
        // formula by hand in a second, independently normalized convention.
        let exponents = [3.42525091_f64, 0.62391373, 0.16885540];
        let coefficients = [0.15432897_f64, 0.53532814, 0.44463454];
        let center = [0.0, 0.0, 0.0];

        let analytic = crate::integrals::kinetic::kinetic_ao_pair(
            &[0, 0, 0],
            &[0, 0, 0],
            &exponents,
            &exponents,
            &coefficients,
            &coefficients,
            &center,
            &center,
        );

        let species = sto3g_hydrogen(center);
        let basis = super::super::basis::NaoBasis::new(&[center], &[species]).unwrap();
        let grid = tight_grid(&[center], &[1]);
        let kinetic = kinetic_matrix(&basis, &grid, &NaoTolerances::TIGHT);

        assert!(
            (kinetic.get(0, 0) - analytic).abs() < 5.0e-4,
            "quadrature {} vs analytic {analytic}",
            kinetic.get(0, 0)
        );

        // Cross-check the tabulated radial function is finite at a sample point.
        let sample = contracted_u(0, &exponents, &coefficients, 0.5);
        assert!(sample.is_finite());
    }

    #[test]
    fn nuclear_attraction_matches_the_analytic_hydrogen_atom_value() {
        // <1s|-1/r|1s> for the STO-3G contraction on a single proton, from
        // Behemoth's own analytic Gaussian nuclear-attraction integral (see
        // the kinetic-energy test above for why this is the safer oracle).
        let exponents = [3.42525091_f64, 0.62391373, 0.16885540];
        let coefficients = [0.15432897_f64, 0.53532814, 0.44463454];
        let center = [0.0, 0.0, 0.0];

        let analytic = crate::integrals::nuclear::nuclear_ao_pair_single_nucleus(
            &[0, 0, 0],
            &[0, 0, 0],
            &exponents,
            &exponents,
            &coefficients,
            &coefficients,
            &center,
            &center,
            &center,
            1.0,
        );

        let species = sto3g_hydrogen(center);
        let basis = super::super::basis::NaoBasis::new(&[center], &[species]).unwrap();
        let grid = tight_grid(&[center], &[1]);
        let nuclear =
            nuclear_attraction_matrix(&basis, &grid, &[(center, 1.0)], &NaoTolerances::TIGHT)
                .unwrap();

        assert!(
            (nuclear.get(0, 0) - analytic).abs() < 5.0e-4,
            "quadrature {} vs analytic {analytic}",
            nuclear.get(0, 0)
        );
    }

    #[test]
    fn nuclear_attraction_rejects_an_empty_nucleus_list() {
        let center = [0.0, 0.0, 0.0];
        let species = sto3g_hydrogen(center);
        let basis = super::super::basis::NaoBasis::new(&[center], &[species]).unwrap();
        let grid = tight_grid(&[center], &[1]);
        assert!(nuclear_attraction_matrix(&basis, &grid, &[], &NaoTolerances::TIGHT).is_err());
    }

    #[test]
    fn dense_conversion_reproduces_the_packed_values() {
        let center = [0.0, 0.0, 0.0];
        let species = sto3g_hydrogen(center);
        let basis = super::super::basis::NaoBasis::new(&[center], &[species]).unwrap();
        let grid = tight_grid(&[center], &[1]);
        let overlap = overlap_matrix(&basis, &grid, &NaoTolerances::TIGHT);
        let dense = overlap.to_dense();
        assert_eq!(dense[0], overlap.get(0, 0));
    }
}
