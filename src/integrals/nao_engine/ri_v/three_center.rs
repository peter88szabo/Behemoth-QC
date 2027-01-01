//! The three-centre tensor and its Coulomb whitening.
//!
//! ```text
//! B_(mu nu),P = (mu nu|P) = integral phi_mu phi_nu Q_P d^3r
//!             ~= sum_g W_g phi_mu(g) phi_nu(g) Q_P(g)
//! B_bar_(mu nu)^Q = sum_P B_(mu nu),P X_PQ
//! ```
//!
//! `B_bar` is the object Behemoth should consume. Reconstructing
//! `(mu nu|lambda sigma)` from it is available only as a small-system
//! diagnostic: materializing the four-index tensor is exactly what RI exists
//! to avoid.
//!
//! AO pairs are stored in the global packed convention `mu >= nu`, so pair
//! indices agree with the rest of the engine.

use anyhow::{bail, Result};
use ndarray::{s, Array2, ArrayView2};
use rayon::prelude::*;
use std::sync::Arc;

use crate::integrals::nao_engine::auxiliary_basis::{
    evaluate_auxiliary_grid_batch, AuxiliaryQuantity, MolecularAuxiliary,
};
use crate::integrals::nao_engine::basis::NaoBasis;
use crate::integrals::nao_engine::conventions::{symmetric_pair_count, symmetric_pair_index};
use crate::integrals::nao_engine::eval::{evaluate_batch, GridAoCache};
use crate::integrals::nao_engine::grid::molecular_grid::NaoGrid;
use crate::integrals::nao_engine::ri_lvl::LocalRiGradientCache;
use crate::integrals::nao_engine::tolerances::NaoTolerances;
use crate::numeric::tensor_contractions::row_major_matrix_product_right_transposed_f32;

use super::metric::CoulombMetric;

/// Grid batches accumulated per parallel chunk.
///
/// Fixed rather than derived from the thread count so that the summation
/// order, and hence the exact floating-point result, does not depend on how
/// many threads happen to be available.
const BATCHES_PER_CHUNK: usize = 16;

/// The whitened three-centre tensor `B_bar`.
#[derive(Clone, Debug)]
pub struct ThreeCenterTensor {
    orbital_count: usize,
    pair_count: usize,
    rank: usize,
    /// Row-major `pair_count x rank`.
    whitened: Array2<f64>,
    /// Pair-local RI-LVL coefficients, retained for analytic derivatives.
    local_coefficients: Option<Array2<f64>>,
    /// Compact two-centre pair tables reused by an RI-LVL gradient.
    local_gradient_cache: Option<Arc<LocalRiGradientCache>>,
}

impl ThreeCenterTensor {
    /// Builds `B` on the grid and immediately whitens it with `X`.
    ///
    /// The unwhitened tensor is not retained: nothing downstream needs it, and
    /// keeping it would double the largest allocation in the engine.
    /// Builds the tensor without a precomputed AO grid cache.
    pub fn build(
        basis: &NaoBasis,
        auxiliary: &MolecularAuxiliary,
        grid: &NaoGrid,
        metric: &CoulombMetric,
        tolerances: &NaoTolerances,
    ) -> Result<Self> {
        Self::build_cached(basis, auxiliary, grid, metric, tolerances, None)
    }

    /// Builds the tensor, reusing geometry-dependent AO values when supplied.
    pub fn build_cached(
        basis: &NaoBasis,
        auxiliary: &MolecularAuxiliary,
        grid: &NaoGrid,
        metric: &CoulombMetric,
        tolerances: &NaoTolerances,
        orbital_cache: Option<&GridAoCache>,
    ) -> Result<Self> {
        Self::build_cached_with_partial_limit(
            basis, auxiliary, grid, metric, tolerances, orbital_cache, None,
        )
    }

    /// Opt-in bounded accumulator partition for FFT-J/RI-K setup.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn build_cached_with_partial_limit(
        basis: &NaoBasis,
        auxiliary: &MolecularAuxiliary,
        grid: &NaoGrid,
        metric: &CoulombMetric,
        tolerances: &NaoTolerances,
        orbital_cache: Option<&GridAoCache>,
        max_partials: Option<usize>,
    ) -> Result<Self> {
        if max_partials == Some(0) {
            bail!("RI tensor partial limit must be positive");
        }
        let orbital_count = basis.orbital_count();
        let pair_count = symmetric_pair_count(orbital_count);
        let auxiliary_count = auxiliary.function_count();
        if metric.dimension() != auxiliary_count {
            bail!(
                "metric dimension {} does not match {auxiliary_count} auxiliary functions",
                metric.dimension()
            );
        }

        // Batches are split into contiguous chunks of a *fixed* size, not one
        // chunk per worker. Sizing chunks by the thread count would change the
        // summation grouping, and therefore the last bits of the result, when
        // the thread count changes; a fixed size makes the partition and the
        // final in-order sum identical on any number of threads.
        let batches = grid.batches();
        if let Some(cache) = orbital_cache {
            if cache.batch_count() != batches.len() {
                bail!(
                    "AO cache has {} batches but the tensor grid has {}",
                    cache.batch_count(),
                    batches.len()
                );
            }
        }
        let chunk_size = if let Some(limit) = max_partials {
            batches.len().div_ceil(limit).max(1)
        } else if rayon::current_num_threads() == 1 {
            batches.len().max(1)
        } else {
            BATCHES_PER_CHUNK
        };
        let profile_enabled = std::env::var_os("BEHEMOTH_NAO_PROFILE").is_some();
        let mixed_gemm = std::env::var_os("BEHEMOTH_NAO_MIXED_GEMM").is_some();
        let weighted_pair_screen = std::env::var("BEHEMOTH_NAO_WEIGHTED_PAIR_SCREEN")
            .ok()
            .and_then(|value| value.parse::<f64>().ok())
            .unwrap_or(0.0);

        let partials: Vec<(Array2<f64>, [f64; 10])> = batches
            .par_chunks(chunk_size)
            .enumerate()
            .map(|(chunk_index, chunk)| {
                let mut local = Array2::<f64>::zeros((pair_count, auxiliary_count));
                let mut timings = [0.0; 10];
                let mut pair_single = Vec::<f32>::new();
                let mut potential_single = Vec::<f32>::new();
                let mut block_single = Vec::<f32>::new();
                for (batch_offset, batch) in chunk.iter().enumerate() {
                    let batch_index = chunk_index * chunk_size + batch_offset;
                    let points = &grid.points()[batch.start..batch.end];
                    let weights = &grid.weights()[batch.start..batch.end];

                    let orbital_start = profile_enabled.then(std::time::Instant::now);
                    let computed_orbitals = orbital_cache.is_none().then(|| {
                        evaluate_batch(basis, points, batch, tolerances.orbital_value, false)
                    });
                    let orbitals = match orbital_cache {
                        Some(cache) => cache.batch(batch_index),
                        None => computed_orbitals
                            .as_ref()
                            .expect("uncached tensor build must evaluate its AO batch"),
                    };
                    if let Some(start) = orbital_start {
                        timings[0] += start.elapsed().as_secs_f64();
                    }
                    if orbitals.orbital_count() == 0 {
                        continue;
                    }
                    let auxiliary_start = profile_enabled.then(std::time::Instant::now);
                    let potentials = evaluate_auxiliary_grid_batch(
                        auxiliary,
                        points,
                        batch,
                        AuxiliaryQuantity::Potential,
                        tolerances.orbital_value,
                    );
                    if let Some(start) = auxiliary_start {
                        timings[1] += start.elapsed().as_secs_f64();
                    }
                    if potentials.function_count() == 0 {
                        continue;
                    }

                    let point_count = orbitals.point_count;
                    let active_orbitals = orbitals.orbital_count();
                    let max_pairs = active_orbitals * (active_orbitals + 1) / 2;
                    let active_aux = potentials.function_count();

                    // R holds the weight-scaled AO pair products, U the
                    // auxiliary potentials, so one dense product per batch
                    // replaces the triple index loop: B_block = R^T U.
                    let pair_start = profile_enabled.then(std::time::Instant::now);
                    let mut r = Array2::<f64>::zeros((max_pairs, point_count));
                    let mut local_pair = Vec::with_capacity(max_pairs);
                    let mut row = 0usize;
                    for left in 0..active_orbitals {
                        let left_values = orbitals.column(left);
                        let left_index = orbitals.active_orbitals[left];
                        for right in 0..=left {
                            let right_values = orbitals.column(right);
                            let right_index = orbitals.active_orbitals[right];
                            let mut max_product: f64 = 0.0;
                            let mut max_weighted_product: f64 = 0.0;
                            for point in 0..point_count {
                                let product = left_values[point] * right_values[point];
                                max_product = max_product.max(product.abs());
                                max_weighted_product =
                                    max_weighted_product.max((weights[point] * product).abs());
                                r[(row, point)] = weights[point] * product;
                            }
                            if max_product > tolerances.orbital_product
                                && max_weighted_product > weighted_pair_screen
                            {
                                local_pair.push(symmetric_pair_index(left_index, right_index));
                                row += 1;
                            }
                        }
                    }
                    let active_pairs = row;
                    if active_pairs == 0 {
                        continue;
                    }
                    if profile_enabled {
                        timings[5] += 1.0;
                        timings[6] += active_orbitals as f64;
                        timings[7] += active_pairs as f64;
                        timings[8] += active_aux as f64;
                        timings[9] +=
                            2.0 * active_pairs as f64 * active_aux as f64 * point_count as f64;
                    }
                    if let Some(start) = pair_start {
                        timings[2] += start.elapsed().as_secs_f64();
                    }

                    // Auxiliary values are already function-major. View that
                    // storage directly instead of copying and transposing it
                    // into a temporary point-major matrix for every batch.
                    let gemm_start = profile_enabled.then(std::time::Instant::now);
                    if mixed_gemm {
                        let pair_values = r
                            .as_slice_memory_order()
                            .expect("three-centre AO-pair block must be contiguous");
                        pair_single.resize(active_pairs * point_count, 0.0);
                        for (target, &value) in pair_single
                            .iter_mut()
                            .zip(&pair_values[..active_pairs * point_count])
                        {
                            *target = value as f32;
                        }
                        potential_single.resize(active_aux * point_count, 0.0);
                        for (target, &value) in
                            potential_single.iter_mut().zip(potentials.values.iter())
                        {
                            *target = value as f32;
                        }
                        block_single.resize(active_pairs * active_aux, 0.0);
                        row_major_matrix_product_right_transposed_f32(
                            active_pairs,
                            point_count,
                            active_aux,
                            &pair_single,
                            &potential_single,
                            &mut block_single,
                        );
                        if let Some(start) = gemm_start {
                            timings[3] += start.elapsed().as_secs_f64();
                        }
                        let scatter_start = profile_enabled.then(std::time::Instant::now);
                        for (local_index, &pair) in local_pair.iter().enumerate() {
                            let block_start = local_index * active_aux;
                            let mut output_row = local.row_mut(pair);
                            let output = output_row
                                .as_slice_mut()
                                .expect("three-centre tensor row must be contiguous");
                            for (aux_local, &aux_index) in
                                potentials.active_functions.iter().enumerate()
                            {
                                output[aux_index] +=
                                    f64::from(block_single[block_start + aux_local]);
                            }
                        }
                        if let Some(start) = scatter_start {
                            timings[4] += start.elapsed().as_secs_f64();
                        }
                    } else {
                        let potential_values = ArrayView2::from_shape(
                            (active_aux, point_count),
                            potentials.values.as_slice(),
                        )
                        .expect("auxiliary batch storage must be rectangular");
                        let block = r.slice(s![..active_pairs, ..]).dot(&potential_values.t());
                        if let Some(start) = gemm_start {
                            timings[3] += start.elapsed().as_secs_f64();
                        }
                        let scatter_start = profile_enabled.then(std::time::Instant::now);
                        for (local_index, &pair) in local_pair.iter().enumerate() {
                            let block_row = block.row(local_index);
                            let block_values = block_row
                                .as_slice()
                                .expect("three-centre block row must be contiguous");
                            let mut output_row = local.row_mut(pair);
                            let output = output_row
                                .as_slice_mut()
                                .expect("three-centre tensor row must be contiguous");
                            for (aux_local, &aux_index) in
                                potentials.active_functions.iter().enumerate()
                            {
                                output[aux_index] += block_values[aux_local];
                            }
                        }
                        if let Some(start) = scatter_start {
                            timings[4] += start.elapsed().as_secs_f64();
                        }
                    }
                }
                (local, timings)
            })
            .collect();

        let mut raw = Array2::<f64>::zeros((pair_count, auxiliary_count));
        for (partial, _) in &partials {
            raw += partial;
        }
        if profile_enabled {
            let mut total = [0.0; 10];
            for (_, timings) in &partials {
                for stage in 0..total.len() {
                    total[stage] += timings[stage];
                }
            }
            eprintln!(
                "NAO three-centre profile: AO {:.3}s aux {:.3}s pairs {:.3}s GEMM {:.3}s scatter {:.3}s",
                total[0], total[1], total[2], total[3], total[4]
            );
            eprintln!(
                "NAO three-centre work: {} batches, mean AO {:.1}, pairs {:.1}, aux {:.1}, {:.1} GFLOP",
                total[5] as usize,
                total[6] / total[5],
                total[7] / total[5],
                total[8] / total[5],
                total[9] * 1.0e-9,
            );
        }

        drop(partials);
        let rank = metric.retained_rank();
        let whitened = raw.dot(metric.whitening());

        Ok(Self {
            orbital_count,
            pair_count,
            rank,
            whitened,
            local_coefficients: None,
            local_gradient_cache: None,
        })
    }

    /// Constructs a tensor from a pre-factorized pair-by-rank matrix.
    ///
    /// RI-LVL uses this after pair-local fitting and multiplication by a
    /// square root of the global Coulomb metric. Keeping the constructor here
    /// lets all downstream J/K contractions share the validated tensor API.
    pub(crate) fn from_local_factorized(
        orbital_count: usize,
        factorized: Array2<f64>,
        local_coefficients: Array2<f64>,
        local_gradient_cache: Arc<LocalRiGradientCache>,
    ) -> Result<Self> {
        let pair_count = symmetric_pair_count(orbital_count);
        if factorized.nrows() != pair_count {
            bail!(
                "factorized RI tensor has {} pair rows but {pair_count} are required",
                factorized.nrows()
            );
        }
        if local_coefficients.nrows() != pair_count || local_coefficients.ncols() == 0 {
            bail!(
                "local RI coefficients have shape {:?}, expected {pair_count} nonempty rows",
                local_coefficients.dim()
            );
        }
        let rank = factorized.ncols();
        if rank == 0 {
            bail!("factorized RI tensor has zero rank");
        }
        Ok(Self {
            orbital_count,
            pair_count,
            rank,
            whitened: factorized,
            local_coefficients: Some(local_coefficients),
            local_gradient_cache: Some(local_gradient_cache),
        })
    }

    /// Pair-local coefficients retained by the RI-LVL builder.
    #[inline]
    pub(crate) fn local_coefficients(&self) -> Option<&Array2<f64>> {
        self.local_coefficients.as_ref()
    }

    /// Pair tables retained by the RI-LVL energy build.
    #[inline]
    pub(crate) fn local_gradient_cache(&self) -> Option<&LocalRiGradientCache> {
        self.local_gradient_cache.as_deref()
    }

    #[inline]
    pub fn orbital_count(&self) -> usize {
        self.orbital_count
    }

    #[inline]
    pub fn pair_count(&self) -> usize {
        self.pair_count
    }

    #[inline]
    pub fn rank(&self) -> usize {
        self.rank
    }

    /// `B_bar` for one packed AO pair.
    pub fn pair_row(&self, pair: usize) -> ndarray::ArrayView1<'_, f64> {
        self.whitened.row(pair)
    }

    /// Whitened fit vector `gamma_Q = sum_(mu nu) D_(mu nu) B_bar^Q_(mu nu)`.
    ///
    /// This is the same quantity [`crate::integrals::nao_engine::ri_v::
    /// ThreeCenterTensor::coulomb_matrix`] forms internally; exposing it lets
    /// the force code recover the unwhitened fitting coefficients without
    /// rebuilding the tensor.
    pub fn fit_vector(&self, density: &ndarray::ArrayView2<'_, f64>) -> ndarray::Array1<f64> {
        let n = self.orbital_count();
        let mut gamma = ndarray::Array1::<f64>::zeros(self.rank());
        for lambda in 0..n {
            for sigma in 0..=lambda {
                let weight = if lambda == sigma { 1.0 } else { 2.0 };
                let scaled = weight * density[(lambda, sigma)];
                if scaled == 0.0 {
                    continue;
                }
                let row = self.pair_row(symmetric_pair_index(lambda, sigma));
                for q in 0..self.rank() {
                    gamma[q] += scaled * row[q];
                }
            }
        }
        gamma
    }

    /// One RI-V electron-repulsion integral in chemists' notation.
    ///
    /// This is a diagnostic entry point. Production code should stream
    /// `B_bar` into `J`, `K`, or an AO-to-MO transform rather than
    /// reconstructing integrals one at a time.
    pub fn electron_repulsion(&self, mu: usize, nu: usize, lambda: usize, sigma: usize) -> f64 {
        let left = symmetric_pair_index(mu, nu);
        let right = symmetric_pair_index(lambda, sigma);
        let mut sum = 0.0;
        for q in 0..self.rank {
            sum += self.whitened[(left, q)] * self.whitened[(right, q)];
        }
        sum
    }

    /// Fitted Coulomb norm of one AO product, `sum_Q (B_bar_p^Q)^2`.
    ///
    /// Comparing this against an exact `(p|p)` gives the nonnegative RI
    /// residual norm, which is the sharpest per-product accuracy diagnostic.
    pub fn fitted_coulomb_norm(&self, mu: usize, nu: usize) -> f64 {
        self.electron_repulsion(mu, nu, mu, nu)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::integrals::nao_engine::auxiliary::{generate_species_auxiliary, AuxiliaryOptions};
    use crate::integrals::nao_engine::auxiliary_basis::MolecularAuxiliary;
    use crate::integrals::nao_engine::grid::molecular_grid::NaoGridOptions;
    use crate::integrals::nao_engine::numerical_gaussian::{
        species_from_gaussian_shells, GaussianShellSpec, TabulationOptions,
    };
    use crate::integrals::nao_engine::ri_v::metric::MetricOptions;

    /// Whole RI-V chain on H2 with a deliberately small grid, so the
    /// invariants below are exercised without a slow test.
    struct Fixture {
        metric: CoulombMetric,
        tensor: ThreeCenterTensor,
    }

    fn build_fixture() -> Fixture {
        let orbital = species_from_gaussian_shells(
            1,
            "test-H",
            &[GaussianShellSpec {
                angular_momentum: 0,
                exponents: vec![3.42525091, 0.62391373, 0.16885540],
                coefficients: vec![0.15432897, 0.53532814, 0.44463454],
            }],
            &TabulationOptions::default(),
        )
        .unwrap();
        let auxiliary_species =
            Arc::new(generate_species_auxiliary(&orbital, &AuxiliaryOptions::default()).unwrap());

        let centers = [[0.0, 0.0, 0.0], [0.0, 0.0, 1.4]];
        let basis = NaoBasis::new(&centers, &[Arc::clone(&orbital), Arc::clone(&orbital)]).unwrap();
        let auxiliary = MolecularAuxiliary::new(
            &centers,
            &[Arc::clone(&auxiliary_species), auxiliary_species],
        )
        .unwrap();

        let cutoffs: Vec<f64> = basis
            .shells()
            .iter()
            .map(|shell| shell.r_cut())
            .chain(auxiliary.placed().iter().map(|p| p.channel.r_cut()))
            .collect();
        let grid = NaoGrid::build(
            &centers,
            &[1, 1],
            &NaoGridOptions {
                radial_shells: 50,
                angular_exactness: 17,
                ..NaoGridOptions::default()
            }
            .covering(cutoffs),
        )
        .unwrap();

        let metric = CoulombMetric::build(&auxiliary, &grid, &MetricOptions::default()).unwrap();
        let tensor =
            ThreeCenterTensor::build(&basis, &auxiliary, &grid, &metric, &NaoTolerances::NORMAL)
                .unwrap();
        Fixture { metric, tensor }
    }

    #[test]
    fn a_grid_that_does_not_cover_the_auxiliaries_is_refused() {
        // Regression: an uncovered auxiliary tail silently destroys the
        // metric's positive semidefiniteness, so it must be an error.
        let orbital = species_from_gaussian_shells(
            1,
            "test-H",
            &[GaussianShellSpec {
                angular_momentum: 0,
                exponents: vec![0.05],
                coefficients: vec![1.0],
            }],
            &TabulationOptions::default(),
        )
        .unwrap();
        let auxiliary_species =
            Arc::new(generate_species_auxiliary(&orbital, &AuxiliaryOptions::default()).unwrap());
        let centers = [[0.0, 0.0, 0.0]];
        let auxiliary = MolecularAuxiliary::new(&centers, &[auxiliary_species]).unwrap();
        // Deliberately short grid.
        let grid = NaoGrid::build(
            &centers,
            &[1],
            &NaoGridOptions {
                radial_shells: 30,
                angular_exactness: 11,
                ..NaoGridOptions::default()
            },
        )
        .unwrap();
        let error = CoulombMetric::build(&auxiliary, &grid, &MetricOptions::default())
            .expect_err("an uncovered auxiliary must be refused");
        assert!(
            error.to_string().contains("exceeds the grid"),
            "unexpected error: {error}"
        );
    }

    #[test]
    fn whitening_makes_the_metric_the_identity() {
        let fixture = build_fixture();
        let whitened = fixture.metric.whitened_metric();
        let rank = fixture.metric.retained_rank();
        assert!(rank > 0);
        for row in 0..rank {
            for column in 0..rank {
                let expected = if row == column { 1.0 } else { 0.0 };
                assert!(
                    (whitened[(row, column)] - expected).abs() < 1.0e-8,
                    "X^T V X deviates at ({row},{column}): {}",
                    whitened[(row, column)]
                );
            }
        }
    }

    #[test]
    fn the_metric_is_positive_semidefinite_and_nearly_symmetric() {
        let fixture = build_fixture();
        // A Gram matrix in the Coulomb inner product cannot have a
        // meaningfully negative eigenvalue; a large one would signal a bad
        // grid or a convention error rather than something to clamp away.
        assert!(
            fixture.metric.negative_eigenvalue_norm() < 1.0e-10,
            "negative eigenvalue norm {}",
            fixture.metric.negative_eigenvalue_norm()
        );
        assert!(
            fixture.metric.max_asymmetry_before_symmetrizing() < 1.0e-6,
            "asymmetry {}",
            fixture.metric.max_asymmetry_before_symmetrizing()
        );
    }

    #[test]
    fn reconstructed_integrals_obey_the_exact_permutation_symmetries() {
        let fixture = build_fixture();
        let n = fixture.tensor.orbital_count();
        for mu in 0..n {
            for nu in 0..n {
                for lambda in 0..n {
                    for sigma in 0..n {
                        let base = fixture.tensor.electron_repulsion(mu, nu, lambda, sigma);
                        for candidate in [
                            fixture.tensor.electron_repulsion(nu, mu, lambda, sigma),
                            fixture.tensor.electron_repulsion(mu, nu, sigma, lambda),
                            fixture.tensor.electron_repulsion(lambda, sigma, mu, nu),
                        ] {
                            assert!(
                                (base - candidate).abs() < 1.0e-14,
                                "permutation symmetry broken at ({mu}{nu}|{lambda}{sigma})"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn the_reconstructed_gram_matrix_is_positive_semidefinite() {
        // G_pq = sum_Q B_bar_p^Q B_bar_q^Q is a Gram matrix by construction,
        // so every diagonal entry and every 2x2 minor must be nonnegative.
        let fixture = build_fixture();
        let pairs = fixture.tensor.pair_count();
        for p in 0..pairs {
            let diagonal: f64 = fixture
                .tensor
                .pair_row(p)
                .iter()
                .map(|value| value * value)
                .sum();
            assert!(diagonal >= -1.0e-14, "negative fitted norm at pair {p}");
            for q in 0..pairs {
                let cross: f64 = fixture
                    .tensor
                    .pair_row(p)
                    .iter()
                    .zip(fixture.tensor.pair_row(q).iter())
                    .map(|(a, b)| a * b)
                    .sum();
                let other: f64 = fixture
                    .tensor
                    .pair_row(q)
                    .iter()
                    .map(|value| value * value)
                    .sum();
                assert!(
                    cross * cross <= diagonal * other + 1.0e-12,
                    "Cauchy-Schwarz violated for pairs {p},{q}"
                );
            }
        }
    }

    #[test]
    fn tensor_dimensions_follow_the_packed_pair_convention() {
        let fixture = build_fixture();
        let n = fixture.tensor.orbital_count();
        assert_eq!(fixture.tensor.pair_count(), n * (n + 1) / 2);
        assert_eq!(fixture.tensor.rank(), fixture.metric.retained_rank());
    }
}
