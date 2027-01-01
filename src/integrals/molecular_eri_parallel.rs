//! Rayon execution layer for molecular electron-repulsion integrals.
//!
//! Primitive and shell-block kernels remain serial and allocation-reusing.
//! Parallelism is introduced at symmetry-unique shell quartets. Every worker
//! owns its recurrence engine and scratch buffers. Packed storage receives only
//! disjoint canonical writes. Fock matrices and gradients use private
//! accumulators followed by ordered reduction.
//!
//! A one-thread Rayon pool always selects the original serial implementations
//! in molecule_integrals.rs. One-core loop ordering, scratch reuse, numerical
//! results, and hot-loop performance therefore remain unchanged.

use std::marker::PhantomData;

use ndarray::Array2;
use rayon::prelude::*;

use crate::integrals::eri_mcmurchie::{EriEngine, PreparedEriPair};
use crate::integrals::eri_obara_saika::{hybrid, n_cart, n_cart_cum, OsEngine};
use crate::integrals::eri_obara_saika_and_grad::EriGradientEngine;
use crate::numeric::parallel::{
    deterministic_cost_balanced_rows, deterministic_reduction_task_count,
};

use super::direct_fock_digestion::{digest_distinct_block, BlockLayout, ExchangeChannel};
use super::{
    accumulate_open_shell_fock_quartet, canonical_rhf_eri_energy_coefficient, packed_eri_index,
    shell_pair_index, symmetrize_direct_fock, CanonicalEriDerivativeDensity, OsScreeningStatistics,
    PackedAoEri, PreparedMolecularOsIntegrals,
};

/// More than one current Rayon worker is the sole parallel-path condition.
pub(super) fn rayon_parallelism_is_active() -> bool {
    rayon::current_num_threads() > 1
}

struct EnergyWorker {
    engine: OsEngine,
    shell_block: Vec<f64>,
}

impl EnergyWorker {
    fn new() -> Self {
        Self {
            engine: OsEngine::new(),
            shell_block: Vec::new(),
        }
    }
}

struct GradientWorker {
    engine: EriGradientEngine,
}

impl GradientWorker {
    fn new() -> Self {
        Self {
            engine: EriGradientEngine::new(),
        }
    }
}

struct FockPartial {
    matrix: Array2<f64>,
    statistics: OsScreeningStatistics,
}

struct GradientPartial {
    gradient: Vec<[f64; 3]>,
    statistics: OsScreeningStatistics,
}

/// Exclusive packed storage exposed as disjoint scalar writes.
///
/// Canonical traversal evaluates each AO symmetry class once, so every write
/// targets a distinct element. The slice stays exclusively borrowed until all
/// tasks join and no reads occur concurrently. This avoids atomics and a second
/// packed tensor.
struct ParallelPackedWriter<'a> {
    pointer: *mut f64,
    length: usize,
    exclusive_borrow: PhantomData<&'a mut [f64]>,
}

impl<'a> ParallelPackedWriter<'a> {
    fn new(values: &'a mut [f64]) -> Self {
        Self {
            pointer: values.as_mut_ptr(),
            length: values.len(),
            exclusive_borrow: PhantomData,
        }
    }

    #[inline(always)]
    fn write_canonical(&self, mu: usize, nu: usize, lambda: usize, sigma: usize, value: f64) {
        let index = packed_eri_index(mu, nu, lambda, sigma);
        debug_assert!(index < self.length);
        // Safety follows from the exclusive borrow and unique-index invariant
        // documented for ParallelPackedWriter.
        unsafe {
            self.pointer.add(index).write(value);
        }
    }
}

// The documented disjoint-write invariant supplies the thread-safety guarantee
// that a raw pointer cannot express in its type.
unsafe impl Sync for ParallelPackedWriter<'_> {}
unsafe impl Send for ParallelPackedWriter<'_> {}

/// Canonical triangular pairs in the order used by shell_pair_index.
fn canonical_pairs(item_count: usize) -> Vec<[usize; 2]> {
    let mut pairs = Vec::with_capacity(item_count * (item_count + 1) / 2);
    for first in 0..item_count {
        for second in 0..=first {
            pairs.push([first, second]);
        }
    }
    pairs
}

#[inline]
fn merge_statistics(total: &mut OsScreeningStatistics, part: OsScreeningStatistics) {
    total.considered_shell_quartets += part.considered_shell_quartets;
    total.schwarz_screened_shell_quartets += part.schwarz_screened_shell_quartets;
    total.csam_screened_shell_quartets += part.csam_screened_shell_quartets;
    total.density_screened_shell_quartets += part.density_screened_shell_quartets;
    total.evaluated_shell_quartets += part.evaluated_shell_quartets;
}

#[inline]
fn record_shell_screening(statistics: &mut OsScreeningStatistics, csam_tighter: bool) {
    if csam_tighter {
        statistics.csam_screened_shell_quartets += 1;
    } else {
        statistics.schwarz_screened_shell_quartets += 1;
    }
}

/// True if (ab|cd) has a != b, c != d and (ab) != (cd), so that every integral
/// of the block is symmetry-unique with unit weight. Pairs are canonical.
fn distinct_shells([a, b, c, d]: [usize; 4]) -> bool {
    a != b && c != d && (a, b) != (c, d)
}

impl PreparedMolecularOsIntegrals {
    /// Builds a deterministic cost-balanced schedule for derivative shell rows.
    ///
    /// The estimate counts primitive quartets, vertical-recurrence state volume,
    /// horizontal-recurrence output, and the optional Cartesian-to-spherical
    /// transformation. It is used only to distribute work; screening and every
    /// floating-point operation remain inside the established quartet loop.
    pub(super) fn cost_balanced_gradient_tasks(
        &self,
        shell_pairs: &[[usize; 2]],
        spherical: bool,
    ) -> Vec<Vec<usize>> {
        self.cost_balanced_gradient_tasks_impl(shell_pairs, spherical, None)
    }

    /// Cost-balanced derivative schedule after applying the exact pure-J
    /// shell-density bound used by the quartet loop itself.
    pub(super) fn cost_balanced_coulomb_gradient_tasks(
        &self,
        shell_pairs: &[[usize; 2]],
        spherical: bool,
        density_bounds: &[f64],
    ) -> Vec<Vec<usize>> {
        self.cost_balanced_restricted_gradient_tasks(shell_pairs, spherical, density_bounds, 0.0)
    }

    pub(super) fn cost_balanced_restricted_gradient_tasks(
        &self,
        shell_pairs: &[[usize; 2]],
        spherical: bool,
        density_bounds: &[f64],
        exact_exchange_fraction: f64,
    ) -> Vec<Vec<usize>> {
        self.cost_balanced_gradient_tasks_impl(
            shell_pairs,
            spherical,
            Some((density_bounds, exact_exchange_fraction)),
        )
    }

    fn cost_balanced_gradient_tasks_impl(
        &self,
        shell_pairs: &[[usize; 2]],
        spherical: bool,
        restricted_density_bounds: Option<(&[f64], f64)>,
    ) -> Vec<Vec<usize>> {
        let row_costs = (0..shell_pairs.len())
            .map(|pair_ab| {
                let [shell_a, shell_b] = shell_pairs[pair_ab];
                let mut row_cost = 1_u64;
                for pair_cd in 0..=pair_ab {
                    let [shell_c, shell_d] = shell_pairs[pair_cd];
                    let original = [shell_a, shell_b, shell_c, shell_d];
                    let (bound, _) = self.shell_quartet_bound(shell_a, shell_b, shell_c, shell_d);
                    if self.integral_tolerance > 0.0 && bound <= self.integral_tolerance {
                        continue;
                    }
                    if let Some((density_bounds, exact_exchange_fraction)) =
                        restricted_density_bounds
                    {
                        let density_bound = self.restricted_gradient_density_bound(
                            original,
                            density_bounds,
                            exact_exchange_fraction,
                        );
                        if density_bound == 0.0
                            || (self.integral_tolerance > 0.0
                                && bound * density_bound <= self.integral_tolerance)
                        {
                            continue;
                        }
                    }
                    row_cost = row_cost
                        .saturating_add(self.estimated_gradient_quartet_work(original, spherical));
                }
                row_cost
            })
            .collect::<Vec<_>>();
        deterministic_cost_balanced_rows(&row_costs)
    }

    fn estimated_gradient_quartet_work(&self, original_shells: [usize; 4], spherical: bool) -> u64 {
        let order = self.recurrence_order(original_shells);
        let evaluated = order.map(|position| original_shells[position]);
        let angular = evaluated.map(|shell| self.shells[shell].shell.l);
        let bra_angular = angular[0] + angular[1];
        let ket_angular = angular[2] + angular[3];
        let total_angular = bra_angular + ket_angular;

        let shell_count = self.shells.len();
        let bra_pair = evaluated[0] * shell_count + evaluated[1];
        let ket_pair = evaluated[2] * shell_count + evaluated[3];
        let primitive_quartets = self.prepared_ordered_pairs[bra_pair]
            .primitive_pair_count()
            .saturating_mul(self.prepared_ordered_pairs[ket_pair].primitive_pair_count())
            as u64;

        let auxiliary_orders = (total_angular + 1) as u64;
        let bra_states = n_cart_cum(total_angular) as u64 * auxiliary_orders;
        let ket_states =
            n_cart_cum(bra_angular) as u64 * n_cart_cum(ket_angular) as u64 * auxiliary_orders;
        let cartesian_block = angular.iter().map(|&l| n_cart(l) as u64).product::<u64>();
        let explicit_hybrid = self.use_hybrid
            && matches!(
                (angular[0], angular[1], angular[2], angular[3]),
                (0, 0, 0, 0)
                    | (1, 0, 0, 0)
                    | (1, 1, 0, 0)
                    | (1, 0, 1, 0)
                    | (2, 0, 0, 0)
                    | (2, 0, 1, 0)
                    | (2, 0, 2, 0)
                    | (1, 1, 1, 0)
                    | (2, 1, 0, 0)
                    | (2, 1, 1, 0)
                    | (2, 0, 1, 1)
                    | (2, 1, 2, 0)
            );
        let recurrence_work = if explicit_hybrid {
            cartesian_block.saturating_mul((total_angular + 2) as u64)
        } else {
            bra_states.saturating_add(ket_states)
        };
        let hrr_work = cartesian_block.saturating_mul((angular[1] + angular[3] + 1) as u64);
        let spherical_work = if spherical {
            cartesian_block.saturating_mul((total_angular + 1) as u64)
        } else {
            0
        };

        // Recurrence and HRR arithmetic acts on one value plus nine derivative
        // components. The adjoint spherical transformation acts only on scalar
        // density coefficients and therefore must not receive this factor.
        let jet_work = primitive_quartets
            .saturating_mul(recurrence_work)
            .saturating_add(hrr_work)
            .saturating_mul(10);
        jet_work.saturating_add(spherical_work).max(1)
    }
    /// Evaluates one scalar shell block using worker-private mutable data.
    fn evaluate_value_quartet_parallel(
        &self,
        worker: &mut EnergyWorker,
        original_shells: [usize; 4],
        primitive_tolerance: f64,
    ) -> ([usize; 4], usize) {
        let order = self.recurrence_order(original_shells);
        let evaluated_shells = [
            original_shells[order[0]],
            original_shells[order[1]],
            original_shells[order[2]],
            original_shells[order[3]],
        ];
        let [a_index, b_index, c_index, d_index] = evaluated_shells;
        let a = &self.shells[a_index].shell;
        let b = &self.shells[b_index].shell;
        let c = &self.shells[c_index].shell;
        let d = &self.shells[d_index].shell;
        let block_length = n_cart(a.l) * n_cart(b.l) * n_cart(c.l) * n_cart(d.l);
        if worker.shell_block.len() < block_length {
            worker.shell_block.resize(block_length, 0.0);
        }

        let shell_count = self.shells.len();
        let bra_pair = a_index * shell_count + b_index;
        let ket_pair = c_index * shell_count + d_index;
        let angular = [a.l, b.l, c.l, d.l];
        let coverage_start = hybrid::energy_kernel_coverage_enabled().then(std::time::Instant::now);
        let handled_by_hybrid = self.use_hybrid
            && hybrid::try_eri_shell_block_prepared_screened(
                a,
                b,
                c,
                d,
                &self.prepared_ordered_pairs[bra_pair],
                &self.prepared_ordered_pairs[ket_pair],
                primitive_tolerance,
                &mut worker.shell_block[..block_length],
            );
        if !handled_by_hybrid {
            worker.engine.eri_shell_block_prepared_screened(
                a,
                b,
                c,
                d,
                &self.prepared_ordered_pairs[bra_pair],
                &self.prepared_ordered_pairs[ket_pair],
                primitive_tolerance,
                &mut worker.shell_block[..block_length],
            );
        }
        if let Some(start) = coverage_start {
            let elapsed = start.elapsed().as_nanos().min(u64::MAX as u128) as u64;
            let primitive_quartets = self.prepared_ordered_pairs[bra_pair].primitive_pair_count()
                * self.prepared_ordered_pairs[ket_pair].primitive_pair_count();
            hybrid::record_energy_kernel_measurement(angular, primitive_quartets, elapsed);
        }
        (order, block_length)
    }

    /// Evaluates one fused value-and-gradient block with private recurrence data.
    fn evaluate_gradient_quartet_parallel(
        &self,
        worker: &mut GradientWorker,
        original_shells: [usize; 4],
        primitive_tolerance: f64,
    ) -> ([usize; 4], usize) {
        let order = self.recurrence_order(original_shells);
        let evaluated_shells = [
            original_shells[order[0]],
            original_shells[order[1]],
            original_shells[order[2]],
            original_shells[order[3]],
        ];
        let [a_index, b_index, c_index, d_index] = evaluated_shells;
        let shell_count = self.shells.len();
        let bra_pair = a_index * shell_count + b_index;
        let ket_pair = c_index * shell_count + d_index;
        let a = &self.shells[a_index].shell;
        let b = &self.shells[b_index].shell;
        let c = &self.shells[c_index].shell;
        let d = &self.shells[d_index].shell;
        let block_length = n_cart(a.l) * n_cart(b.l) * n_cart(c.l) * n_cart(d.l);
        let gradient_bra_pairs = self
            .prepared_gradient_bra_pairs
            .as_ref()
            .expect("gradient bra pairs are prepared");
        let gradient_ket_pairs = self
            .prepared_gradient_ket_pairs
            .as_ref()
            .expect("gradient ket pairs are prepared");
        worker.engine.evaluate_prepared_gradient_jets(
            a,
            b,
            c,
            d,
            &gradient_bra_pairs[bra_pair],
            &gradient_ket_pairs[ket_pair],
            primitive_tolerance,
            self.use_hybrid,
        );
        (order, block_length)
    }

    /// Flat-block strides for components in original shell order.
    fn block_layout(&self, original_shells: [usize; 4], order: [usize; 4]) -> BlockLayout {
        BlockLayout {
            first: original_shells.map(|shell| self.shells[shell].first_ao),
            components: original_shells.map(|shell| n_cart(self.shells[shell].shell.l)),
            strides: self.original_block_strides(original_shells, order),
        }
    }

    fn original_block_strides(&self, original_shells: [usize; 4], order: [usize; 4]) -> [usize; 4] {
        let dimensions =
            order.map(|position| n_cart(self.shells[original_shells[position]].shell.l));
        let evaluated_strides = [
            dimensions[1] * dimensions[2] * dimensions[3],
            dimensions[2] * dimensions[3],
            dimensions[3],
            1,
        ];
        let mut original_strides = [0usize; 4];
        for position in 0..4 {
            original_strides[order[position]] = evaluated_strides[position];
        }
        original_strides
    }

    #[inline(always)]
    fn value_from_parallel_block(
        &self,
        block: &[f64],
        original_shells: [usize; 4],
        components: [usize; 4],
        order: [usize; 4],
    ) -> f64 {
        let strides = self.original_block_strides(original_shells, order);
        block[components[0] * strides[0]
            + components[1] * strides[1]
            + components[2] * strides[2]
            + components[3] * strides[3]]
    }

    /// Builds packed OS or hybrid ERIs directly in final storage.
    pub(super) fn build_packed_eri_parallel(&self) -> (PackedAoEri, OsScreeningStatistics) {
        let shell_pairs = canonical_pairs(self.shells.len());
        let mut integrals = PackedAoEri::zeros(self.number_of_aos);
        let partial_statistics = {
            let writer = ParallelPackedWriter::new(&mut integrals.values);
            (0..shell_pairs.len())
                .into_par_iter()
                .map_init(EnergyWorker::new, |worker, pair_ab| {
                    let [shell_a, shell_b] = shell_pairs[pair_ab];
                    let mut statistics = OsScreeningStatistics::default();
                    for pair_cd in 0..=pair_ab {
                        let [shell_c, shell_d] = shell_pairs[pair_cd];
                        statistics.considered_shell_quartets += 1;
                        let (quartet_bound, csam_tighter) =
                            self.shell_quartet_bound(shell_a, shell_b, shell_c, shell_d);
                        if self.integral_tolerance > 0.0 && quartet_bound <= self.integral_tolerance
                        {
                            record_shell_screening(&mut statistics, csam_tighter);
                            continue;
                        }
                        let original_shells = [shell_a, shell_b, shell_c, shell_d];
                        let tolerance = self.primitive_tolerance(original_shells, 1.0);
                        let (order, length) = self.evaluate_value_quartet_parallel(
                            worker,
                            original_shells,
                            tolerance,
                        );
                        statistics.evaluated_shell_quartets += 1;
                        self.write_unique_parallel_block(
                            original_shells,
                            order,
                            pair_ab,
                            pair_cd,
                            &worker.shell_block[..length],
                            &writer,
                        );
                    }
                    statistics
                })
                .collect::<Vec<_>>()
        };

        let mut statistics = OsScreeningStatistics::default();
        for part in partial_statistics {
            merge_statistics(&mut statistics, part);
        }
        (integrals, statistics)
    }

    /// Writes one shell block to unique canonical AO-pair positions.
    #[allow(clippy::too_many_arguments)]
    fn write_unique_parallel_block(
        &self,
        original_shells: [usize; 4],
        order: [usize; 4],
        pair_ab: usize,
        pair_cd: usize,
        block: &[f64],
        writer: &ParallelPackedWriter<'_>,
    ) {
        let [shell_a, shell_b, shell_c, shell_d] = original_shells;
        let dimensions = original_shells.map(|shell| n_cart(self.shells[shell].shell.l));
        let first_aos = original_shells.map(|shell| self.shells[shell].first_ao);
        let strides = self.original_block_strides(original_shells, order);
        for ia in 0..dimensions[0] {
            for ib in 0..dimensions[1] {
                if shell_a == shell_b && ib > ia {
                    continue;
                }
                let mu = first_aos[0] + ia;
                let nu = first_aos[1] + ib;
                let ao_pair_ab = shell_pair_index(mu, nu);
                let outer = ia * strides[0] + ib * strides[1];
                for ic in 0..dimensions[2] {
                    let lambda = first_aos[2] + ic;
                    let inner = outer + ic * strides[2];
                    for id in 0..dimensions[3] {
                        if shell_c == shell_d && id > ic {
                            continue;
                        }
                        let sigma = first_aos[3] + id;
                        let ao_pair_cd = shell_pair_index(lambda, sigma);
                        if pair_ab == pair_cd && ao_pair_cd > ao_pair_ab {
                            continue;
                        }
                        writer.write_canonical(
                            mu,
                            nu,
                            lambda,
                            sigma,
                            block[inner + id * strides[3]],
                        );
                    }
                }
            }
        }
    }

    /// Builds a direct Fock matrix from worker-private matrices.
    ///
    /// Partials are collected and reduced by task index. Scheduling cannot
    /// change repeated multi-thread results, and the hot loop needs no locks.
    pub(super) fn build_direct_fock_parallel(
        &self,
        core_hamiltonian: &Array2<f64>,
        density: &Array2<f64>,
        density_bounds: &[f64],
        exchange_fraction: f64,
    ) -> (Array2<f64>, OsScreeningStatistics) {
        let shell_pairs = canonical_pairs(self.shells.len());
        let task_count = deterministic_reduction_task_count(shell_pairs.len());
        let partials = (0..task_count)
            .into_par_iter()
            .map(|task| {
                let mut worker = EnergyWorker::new();
                let mut matrix = Array2::<f64>::zeros((self.number_of_aos, self.number_of_aos));
                let mut coulomb = vec![0.0; matrix.len()];
                let mut statistics = OsScreeningStatistics::default();
                for pair_ab in (task..shell_pairs.len()).step_by(task_count) {
                    let [shell_a, shell_b] = shell_pairs[pair_ab];
                    for pair_cd in 0..=pair_ab {
                        let [shell_c, shell_d] = shell_pairs[pair_cd];
                        statistics.considered_shell_quartets += 1;
                        let original_shells = [shell_a, shell_b, shell_c, shell_d];
                        let (quartet_bound, csam_tighter) =
                            self.shell_quartet_bound(shell_a, shell_b, shell_c, shell_d);
                        if self.integral_tolerance > 0.0 && quartet_bound <= self.integral_tolerance
                        {
                            record_shell_screening(&mut statistics, csam_tighter);
                            continue;
                        }
                        let density_bound =
                            self.quartet_density_bound_scaled(original_shells, density_bounds, exchange_fraction);
                        if density_bound == 0.0
                            || (self.integral_tolerance > 0.0
                                && quartet_bound * density_bound <= self.fock_tolerance())
                        {
                            statistics.density_screened_shell_quartets += 1;
                            continue;
                        }
                        let tolerance = self.fock_primitive_tolerance(original_shells, density_bound);
                        let (order, length) = self.evaluate_value_quartet_parallel(
                            &mut worker,
                            original_shells,
                            tolerance,
                        );
                        statistics.evaluated_shell_quartets += 1;
                        if distinct_shells(original_shells) {
                            if let (Some(p), Some(fock)) = (density.as_slice(), matrix.as_slice_mut()) {
                                let mut exchange = [ExchangeChannel {
                                    density: p,
                                    fock,
                                    factor: exchange_fraction,
                                }];
                                let channels = usize::from(exchange_fraction != 0.0);
                                if digest_distinct_block(
                                    self.number_of_aos,
                                    &self.block_layout(original_shells, order),
                                    &worker.shell_block[..length],
                                    p,
                                    &mut coulomb,
                                    &mut exchange[..channels],
                                ) {
                                    continue;
                                }
                            }
                        }
                        self.accumulate_parallel_fock_block(
                            original_shells,
                            order,
                            pair_ab,
                            pair_cd,
                            &worker.shell_block[..length],
                            density,
                            exchange_fraction,
                            &mut matrix,
                        );
                    }
                }
                matrix.iter_mut().zip(&coulomb).for_each(|(f, j)| *f += j);
                FockPartial { matrix, statistics }
            })
            .collect::<Vec<_>>();

        let mut fock = core_hamiltonian.clone();
        let mut statistics = OsScreeningStatistics::default();
        for part in partials {
            for (target, contribution) in fock.iter_mut().zip(part.matrix.iter()) {
                *target += *contribution;
            }
            merge_statistics(&mut statistics, part.statistics);
        }
        for row in 0..self.number_of_aos {
            for column in 0..row {
                let value = 0.5 * (fock[(row, column)] + fock[(column, row)]);
                fock[(row, column)] = value;
                fock[(column, row)] = value;
            }
        }
        (fock, statistics)
    }

    /// Builds direct alpha and beta Focks with worker-private accumulators.
    pub(super) fn build_direct_open_shell_focks_parallel(
        &self,
        core_hamiltonian: &Array2<f64>,
        alpha_density: &Array2<f64>,
        beta_density: &Array2<f64>,
        total_density: &Array2<f64>,
        density_bounds: &[f64],
        exchange_fraction: f64,
    ) -> ((Array2<f64>, Array2<f64>), OsScreeningStatistics) {
        let shell_pairs = canonical_pairs(self.shells.len());
        let task_count = deterministic_reduction_task_count(shell_pairs.len());
        // An empty spin channel receives the Coulomb matrix only.
        let has_exchange = [alpha_density, beta_density]
            .map(|d| exchange_fraction != 0.0 && d.iter().any(|&x| x != 0.0));
        let partials = (0..task_count)
            .into_par_iter()
            .map(|task| {
                let mut worker = EnergyWorker::new();
                let mut alpha = Array2::<f64>::zeros((self.number_of_aos, self.number_of_aos));
                let mut beta = Array2::<f64>::zeros((self.number_of_aos, self.number_of_aos));
                let mut coulomb = vec![0.0; alpha.len()];
                let mut statistics = OsScreeningStatistics::default();
                for pair_ab in (task..shell_pairs.len()).step_by(task_count) {
                    let [shell_a, shell_b] = shell_pairs[pair_ab];
                    for pair_cd in 0..=pair_ab {
                        let [shell_c, shell_d] = shell_pairs[pair_cd];
                        statistics.considered_shell_quartets += 1;
                        let original = [shell_a, shell_b, shell_c, shell_d];
                        let (bound, csam_tighter) =
                            self.shell_quartet_bound(shell_a, shell_b, shell_c, shell_d);
                        if self.integral_tolerance > 0.0 && bound <= self.integral_tolerance {
                            record_shell_screening(&mut statistics, csam_tighter);
                            continue;
                        }
                        let density_bound = self.quartet_density_bound_scaled(original, density_bounds, exchange_fraction);
                        if density_bound == 0.0
                            || (self.integral_tolerance > 0.0
                                && bound * density_bound <= self.fock_tolerance())
                        {
                            statistics.density_screened_shell_quartets += 1;
                            continue;
                        }
                        let (order, length) = self.evaluate_value_quartet_parallel(
                            &mut worker,
                            original,
                            self.fock_primitive_tolerance(original, density_bound),
                        );
                        statistics.evaluated_shell_quartets += 1;
                        if distinct_shells(original) {
                            if let (Some(total), Some(pa), Some(pb), Some(fa), Some(fb)) = (
                                total_density.as_slice(),
                                alpha_density.as_slice(),
                                beta_density.as_slice(),
                                alpha.as_slice_mut(),
                                beta.as_slice_mut(),
                            ) {
                                let factor = 2.0 * exchange_fraction;
                                let mut exchange = [
                                    ExchangeChannel { density: pa, fock: fa, factor },
                                    ExchangeChannel { density: pb, fock: fb, factor },
                                ];
                                let channels = match has_exchange {
                                    [true, true] => &mut exchange[..],
                                    [true, false] => &mut exchange[..1],
                                    [false, true] => &mut exchange[1..],
                                    [false, false] => &mut exchange[..0],
                                };
                                if digest_distinct_block(
                                    self.number_of_aos,
                                    &self.block_layout(original, order),
                                    &worker.shell_block[..length],
                                    total,
                                    &mut coulomb,
                                    channels,
                                ) {
                                    continue;
                                }
                            }
                        }
                        self.for_each_parallel_unique_ao_quartet(
                            original,
                            order,
                            pair_ab,
                            pair_cd,
                            &worker.shell_block[..length],
                            |mu, nu, lambda, sigma, value| {
                                accumulate_open_shell_fock_quartet(
                                    &mut alpha,
                                    &mut beta,
                                    alpha_density,
                                    beta_density,
                                    total_density,
                                    mu,
                                    nu,
                                    lambda,
                                    sigma,
                                    value,
                                    exchange_fraction,
                                );
                            },
                        );
                    }
                }
                for fock in [&mut alpha, &mut beta] {
                    fock.iter_mut().zip(&coulomb).for_each(|(f, j)| *f += j);
                }
                (alpha, beta, statistics)
            })
            .collect::<Vec<_>>();

        let mut alpha = core_hamiltonian.clone();
        let mut beta = core_hamiltonian.clone();
        let mut statistics = OsScreeningStatistics::default();
        for (alpha_part, beta_part, part_statistics) in partials {
            for (target, value) in alpha.iter_mut().zip(alpha_part.iter()) {
                *target += value;
            }
            for (target, value) in beta.iter_mut().zip(beta_part.iter()) {
                *target += value;
            }
            merge_statistics(&mut statistics, part_statistics);
        }
        symmetrize_direct_fock(&mut alpha);
        symmetrize_direct_fock(&mut beta);
        ((alpha, beta), statistics)
    }

    #[allow(clippy::too_many_arguments)]
    fn accumulate_parallel_fock_block(
        &self,
        original_shells: [usize; 4],
        order: [usize; 4],
        pair_ab: usize,
        pair_cd: usize,
        block: &[f64],
        density: &Array2<f64>,
        exchange_fraction: f64,
        fock: &mut Array2<f64>,
    ) {
        self.for_each_parallel_unique_ao_quartet(
            original_shells,
            order,
            pair_ab,
            pair_cd,
            block,
            |mu, nu, lambda, sigma, value| {
                let mut weighted = value;
                if mu == nu {
                    weighted *= 0.5;
                }
                if lambda == sigma {
                    weighted *= 0.5;
                }
                if mu == lambda && nu == sigma {
                    weighted *= 0.5;
                }
                if exchange_fraction != 0.0 {
                    let exchange = exchange_fraction * weighted;
                    fock[(mu, lambda)] -= density[(nu, sigma)] * exchange;
                    fock[(nu, sigma)] -= density[(mu, lambda)] * exchange;
                    fock[(mu, sigma)] -= density[(nu, lambda)] * exchange;
                    fock[(nu, lambda)] -= density[(mu, sigma)] * exchange;
                }
                let coulomb_weighted = 4.0 * weighted;
                fock[(mu, nu)] += density[(lambda, sigma)] * coulomb_weighted;
                fock[(lambda, sigma)] += density[(mu, nu)] * coulomb_weighted;
            },
        );
    }

    /// Visits canonical AO quartets from one supplied worker block.
    #[allow(clippy::too_many_arguments)]
    fn for_each_parallel_unique_ao_quartet<F>(
        &self,
        original_shells: [usize; 4],
        order: [usize; 4],
        pair_ab: usize,
        pair_cd: usize,
        block: &[f64],
        mut consume: F,
    ) where
        F: FnMut(usize, usize, usize, usize, f64),
    {
        let [shell_a, shell_b, shell_c, shell_d] = original_shells;
        let dimensions = original_shells.map(|shell| n_cart(self.shells[shell].shell.l));
        let first_aos = original_shells.map(|shell| self.shells[shell].first_ao);
        let strides = self.original_block_strides(original_shells, order);
        for ia in 0..dimensions[0] {
            for ib in 0..dimensions[1] {
                if shell_a == shell_b && ib > ia {
                    continue;
                }
                let mu = first_aos[0] + ia;
                let nu = first_aos[1] + ib;
                let ao_pair_ab = shell_pair_index(mu, nu);
                let outer = ia * strides[0] + ib * strides[1];
                for ic in 0..dimensions[2] {
                    let lambda = first_aos[2] + ic;
                    let inner = outer + ic * strides[2];
                    for id in 0..dimensions[3] {
                        if shell_c == shell_d && id > ic {
                            continue;
                        }
                        let sigma = first_aos[3] + id;
                        let ao_pair_cd = shell_pair_index(lambda, sigma);
                        if pair_ab == pair_cd && ao_pair_cd > ao_pair_ab {
                            continue;
                        }
                        consume(mu, nu, lambda, sigma, block[inner + id * strides[3]]);
                    }
                }
            }
        }
    }

    /// Builds the fused two-electron gradient with private vectors.
    pub(super) fn build_direct_two_electron_gradient_parallel(
        &self,
        density: &Array2<f64>,
        number_of_atoms: usize,
        density_bounds: &[f64],
    ) -> (Vec<[f64; 3]>, OsScreeningStatistics) {
        let shell_pairs = canonical_pairs(self.shells.len());
        let tasks = self.cost_balanced_gradient_tasks(&shell_pairs, false);
        let partials = (0..tasks.len())
            .into_par_iter()
            .map(|task| {
                let mut worker = GradientWorker::new();
                let mut gradient = vec![[0.0; 3]; number_of_atoms];
                let mut statistics = OsScreeningStatistics::default();
                for &pair_ab in &tasks[task] {
                    let [shell_a, shell_b] = shell_pairs[pair_ab];
                    for pair_cd in 0..=pair_ab {
                        let [shell_c, shell_d] = shell_pairs[pair_cd];
                        statistics.considered_shell_quartets += 1;
                        let original_shells = [shell_a, shell_b, shell_c, shell_d];
                        let (quartet_bound, csam_tighter) =
                            self.shell_quartet_bound(shell_a, shell_b, shell_c, shell_d);
                        if self.integral_tolerance > 0.0 && quartet_bound <= self.integral_tolerance
                        {
                            record_shell_screening(&mut statistics, csam_tighter);
                            continue;
                        }
                        let density_bound = self
                            .two_electron_gradient_density_bound(original_shells, density_bounds);
                        if density_bound == 0.0
                            || (self.integral_tolerance > 0.0
                                && quartet_bound * density_bound <= self.integral_tolerance)
                        {
                            statistics.density_screened_shell_quartets += 1;
                            continue;
                        }
                        let tolerance =
                            0.1 * self.primitive_tolerance(original_shells, density_bound);
                        let (order, length) = self.evaluate_gradient_quartet_parallel(
                            &mut worker,
                            original_shells,
                            tolerance,
                        );
                        statistics.evaluated_shell_quartets += 1;
                        self.record_gradient_kernel(original_shells, order);
                        let block = worker.engine.current_jets(length);
                        self.accumulate_parallel_gradient_block(
                            original_shells,
                            order,
                            pair_ab,
                            pair_cd,
                            block,
                            density,
                            &mut gradient,
                        );
                    }
                }
                GradientPartial {
                    gradient,
                    statistics,
                }
            })
            .collect::<Vec<_>>();

        let mut gradient = vec![[0.0; 3]; number_of_atoms];
        let mut statistics = OsScreeningStatistics::default();
        for part in partials {
            for (target, contribution) in gradient.iter_mut().zip(part.gradient) {
                for axis in 0..3 {
                    target[axis] += contribution[axis];
                }
            }
            merge_statistics(&mut statistics, part.statistics);
        }
        (gradient, statistics)
    }

    /// Builds a correlated two-electron gradient from a general canonical
    /// derivative density using worker-private recurrence engines and vectors.
    ///
    /// General correlated providers retain integral-only screening. Exact
    /// pure-Coulomb providers may expose their one-particle density and use the
    /// dedicated shell-density bound and density-aware task schedule.
    pub(super) fn build_direct_two_electron_gradient_with_density_parallel<D>(
        &self,
        density: &D,
        number_of_atoms: usize,
        density_bounds: Option<&[f64]>,
        exact_exchange_fraction: Option<f64>,
    ) -> (Vec<[f64; 3]>, OsScreeningStatistics)
    where
        D: CanonicalEriDerivativeDensity + Sync,
    {
        let shell_pairs = canonical_pairs(self.shells.len());
        let tasks =
            if let (Some(bounds), Some(fraction)) = (density_bounds, exact_exchange_fraction) {
                self.cost_balanced_restricted_gradient_tasks(&shell_pairs, false, bounds, fraction)
            } else {
                self.cost_balanced_gradient_tasks(&shell_pairs, false)
            };
        let partials = (0..tasks.len())
            .into_par_iter()
            .map(|task| {
                let mut worker = GradientWorker::new();
                let mut gradient = vec![[0.0; 3]; number_of_atoms];
                let mut statistics = OsScreeningStatistics::default();
                for &pair_ab in &tasks[task] {
                    let [shell_a, shell_b] = shell_pairs[pair_ab];
                    for pair_cd in 0..=pair_ab {
                        let [shell_c, shell_d] = shell_pairs[pair_cd];
                        statistics.considered_shell_quartets += 1;
                        let (quartet_bound, csam_tighter) =
                            self.shell_quartet_bound(shell_a, shell_b, shell_c, shell_d);
                        if self.integral_tolerance > 0.0 && quartet_bound <= self.integral_tolerance
                        {
                            record_shell_screening(&mut statistics, csam_tighter);
                            continue;
                        }

                        let original_shells = [shell_a, shell_b, shell_c, shell_d];
                        let density_bound = density_bounds
                            .map(|bounds| {
                                self.restricted_gradient_density_bound(
                                    original_shells,
                                    bounds,
                                    exact_exchange_fraction.unwrap_or(0.0),
                                )
                            })
                            .unwrap_or(1.0);
                        if density_bounds.is_some()
                            && (density_bound == 0.0
                                || (self.integral_tolerance > 0.0
                                    && quartet_bound * density_bound <= self.integral_tolerance))
                        {
                            statistics.density_screened_shell_quartets += 1;
                            continue;
                        }
                        let tolerance =
                            0.1 * self.primitive_tolerance(original_shells, density_bound);
                        let (order, length) = self.evaluate_gradient_quartet_parallel(
                            &mut worker,
                            original_shells,
                            tolerance,
                        );
                        statistics.evaluated_shell_quartets += 1;
                        self.record_gradient_kernel(original_shells, order);
                        let block = worker.engine.current_jets(length);
                        self.accumulate_parallel_general_gradient_block(
                            original_shells,
                            order,
                            pair_ab,
                            pair_cd,
                            block,
                            density,
                            &mut gradient,
                        );
                    }
                }
                GradientPartial {
                    gradient,
                    statistics,
                }
            })
            .collect::<Vec<_>>();

        let mut gradient = vec![[0.0; 3]; number_of_atoms];
        let mut statistics = OsScreeningStatistics::default();
        for part in partials {
            for (target, contribution) in gradient.iter_mut().zip(part.gradient) {
                for axis in 0..3 {
                    target[axis] += contribution[axis];
                }
            }
            merge_statistics(&mut statistics, part.statistics);
        }
        (gradient, statistics)
    }

    #[allow(clippy::too_many_arguments)]
    fn accumulate_parallel_general_gradient_block<D>(
        &self,
        original_shells: [usize; 4],
        order: [usize; 4],
        pair_ab: usize,
        pair_cd: usize,
        block: &[crate::integrals::eri_gradient::EriJet],
        density: &D,
        gradient: &mut [[f64; 3]],
    ) where
        D: CanonicalEriDerivativeDensity,
    {
        let [shell_a, shell_b, shell_c, shell_d] = original_shells;
        let dimensions = original_shells.map(|shell| n_cart(self.shells[shell].shell.l));
        let first_aos = original_shells.map(|shell| self.shells[shell].first_ao);
        let strides = self.original_block_strides(original_shells, order);
        let evaluated_atoms =
            order.map(|position| self.shells[original_shells[position]].atom_index);
        for ia in 0..dimensions[0] {
            for ib in 0..dimensions[1] {
                if shell_a == shell_b && ib > ia {
                    continue;
                }
                let mu = first_aos[0] + ia;
                let nu = first_aos[1] + ib;
                let ao_pair_ab = shell_pair_index(mu, nu);
                let outer = ia * strides[0] + ib * strides[1];
                for ic in 0..dimensions[2] {
                    let lambda = first_aos[2] + ic;
                    let inner = outer + ic * strides[2];
                    for id in 0..dimensions[3] {
                        if shell_c == shell_d && id > ic {
                            continue;
                        }
                        let sigma = first_aos[3] + id;
                        let ao_pair_cd = shell_pair_index(lambda, sigma);
                        if pair_ab == pair_cd && ao_pair_cd > ao_pair_ab {
                            continue;
                        }
                        let coefficient = density.canonical_coefficient_with_pair_indices(
                            ao_pair_ab, ao_pair_cd, mu, nu, lambda, sigma,
                        );
                        if coefficient == 0.0 {
                            continue;
                        }
                        let integral = block[inner + id * strides[3]];
                        for center in 0..3 {
                            let atom = evaluated_atoms[center];
                            for axis in 0..3 {
                                gradient[atom][axis] +=
                                    coefficient * integral.derivative[3 * center + axis];
                            }
                        }
                        let atom = evaluated_atoms[3];
                        for axis in 0..3 {
                            gradient[atom][axis] += coefficient
                                * (-integral.derivative[axis]
                                    - integral.derivative[3 + axis]
                                    - integral.derivative[6 + axis]);
                        }
                    }
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn accumulate_parallel_gradient_block(
        &self,
        original_shells: [usize; 4],
        order: [usize; 4],
        pair_ab: usize,
        pair_cd: usize,
        block: &[crate::integrals::eri_gradient::EriJet],
        density: &Array2<f64>,
        gradient: &mut [[f64; 3]],
    ) {
        let [shell_a, shell_b, shell_c, shell_d] = original_shells;
        let dimensions = original_shells.map(|shell| n_cart(self.shells[shell].shell.l));
        let first_aos = original_shells.map(|shell| self.shells[shell].first_ao);
        let strides = self.original_block_strides(original_shells, order);
        let evaluated_atoms =
            order.map(|position| self.shells[original_shells[position]].atom_index);
        for ia in 0..dimensions[0] {
            for ib in 0..dimensions[1] {
                if shell_a == shell_b && ib > ia {
                    continue;
                }
                let mu = first_aos[0] + ia;
                let nu = first_aos[1] + ib;
                let ao_pair_ab = shell_pair_index(mu, nu);
                let outer = ia * strides[0] + ib * strides[1];
                for ic in 0..dimensions[2] {
                    let lambda = first_aos[2] + ic;
                    let inner = outer + ic * strides[2];
                    for id in 0..dimensions[3] {
                        if shell_c == shell_d && id > ic {
                            continue;
                        }
                        let sigma = first_aos[3] + id;
                        let ao_pair_cd = shell_pair_index(lambda, sigma);
                        if pair_ab == pair_cd && ao_pair_cd > ao_pair_ab {
                            continue;
                        }
                        let coefficient =
                            canonical_rhf_eri_energy_coefficient(density, mu, nu, lambda, sigma);
                        if coefficient == 0.0 {
                            continue;
                        }
                        let integral = block[inner + id * strides[3]];
                        for center in 0..3 {
                            let atom = evaluated_atoms[center];
                            for axis in 0..3 {
                                gradient[atom][axis] +=
                                    coefficient * integral.derivative[3 * center + axis];
                            }
                        }
                        let atom = evaluated_atoms[3];
                        for axis in 0..3 {
                            let derivative = -integral.derivative[axis]
                                - integral.derivative[3 + axis]
                                - integral.derivative[6 + axis];
                            gradient[atom][axis] += coefficient * derivative;
                        }
                    }
                }
            }
        }
    }

    /// Computes Schwarz bounds in parallel during integral preparation.
    pub(super) fn compute_schwarz_bounds_parallel(&self) -> Vec<f64> {
        let shell_pairs = canonical_pairs(self.shells.len());
        (0..shell_pairs.len())
            .into_par_iter()
            .map_init(EnergyWorker::new, |worker, pair| {
                let [shell_a, shell_b] = shell_pairs[pair];
                let original_shells = [shell_a, shell_b, shell_a, shell_b];
                let (order, length) =
                    self.evaluate_value_quartet_parallel(worker, original_shells, 0.0);
                let block = &worker.shell_block[..length];
                let na = n_cart(self.shells[shell_a].shell.l);
                let nb = n_cart(self.shells[shell_b].shell.l);
                let mut maximum = 0.0_f64;
                for ia in 0..na {
                    for ib in 0..nb {
                        maximum = maximum.max(
                            self.value_from_parallel_block(
                                block,
                                original_shells,
                                [ia, ib, ia, ib],
                                order,
                            )
                            .abs(),
                        );
                    }
                }
                maximum.sqrt()
            })
            .collect()
    }

    /// Computes optional CSAM factors after Schwarz preparation.
    pub(super) fn compute_csam_factors_parallel(&self) -> Vec<f64> {
        let shell_pairs = canonical_pairs(self.shells.len());
        (0..shell_pairs.len())
            .into_par_iter()
            .map_init(EnergyWorker::new, |worker, pair| {
                let [shell_a, shell_c] = shell_pairs[pair];
                let q_aa = self.schwarz_bounds[shell_pair_index(shell_a, shell_a)];
                let q_cc = self.schwarz_bounds[shell_pair_index(shell_c, shell_c)];
                let denominator = (q_aa * q_cc).sqrt();
                if denominator == 0.0 {
                    return 0.0;
                }
                let original_shells = [shell_a, shell_a, shell_c, shell_c];
                let (order, length) =
                    self.evaluate_value_quartet_parallel(worker, original_shells, 0.0);
                let block = &worker.shell_block[..length];
                let na = n_cart(self.shells[shell_a].shell.l);
                let nc = n_cart(self.shells[shell_c].shell.l);
                let mut maximum = 0.0_f64;
                for ia in 0..na {
                    for ic in 0..nc {
                        maximum = maximum.max(
                            self.value_from_parallel_block(
                                block,
                                original_shells,
                                [ia, ia, ic, ic],
                                order,
                            )
                            .abs(),
                        );
                    }
                }
                (maximum.sqrt() / denominator).min(1.0)
            })
            .collect()
    }
}

/// McMurchie-Davidson uses one scratch engine per worker and the same unique
/// packed writer. Its one-worker path remains the original serial loop.
pub(super) fn build_mcmurchie_packed_eri_parallel(
    number_of_aos: usize,
    prepared_pairs: &[PreparedEriPair],
) -> PackedAoEri {
    let ao_pairs = canonical_pairs(number_of_aos);
    let mut integrals = PackedAoEri::zeros(number_of_aos);
    {
        let writer = ParallelPackedWriter::new(&mut integrals.values);
        (0..ao_pairs.len())
            .into_par_iter()
            .for_each_init(EriEngine::new, |engine, pair_ab| {
                let [mu, nu] = ao_pairs[pair_ab];
                for pair_cd in 0..=pair_ab {
                    let [lambda, sigma] = ao_pairs[pair_cd];
                    let value = engine.eri_prepared_pair_quartet(
                        &prepared_pairs[pair_ab],
                        &prepared_pairs[pair_cd],
                    );
                    writer.write_canonical(mu, nu, lambda, sigma, value);
                }
            });
    }
    integrals
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::molecule::Molecule;
    use rayon::ThreadPoolBuilder;

    const WATER: &str = "3
water
O 0.00000 0.00000 0.12008
H 0.00000 0.71604 -0.48061
H 0.00000 -0.71604 -0.48061
";

    struct ThreadedResults {
        hybrid_packed: PackedAoEri,
        mcmurchie_packed: PackedAoEri,
        fock: Array2<f64>,
        gradient: Vec<[f64; 3]>,
        packed_statistics: OsScreeningStatistics,
        fock_statistics: OsScreeningStatistics,
        gradient_statistics: OsScreeningStatistics,
    }

    fn calculate_with_threads(thread_count: usize) -> ThreadedResults {
        ThreadPoolBuilder::new()
            .num_threads(thread_count)
            .build()
            .expect("test Rayon pool must be constructible")
            .install(|| {
                let mut molecule = Molecule::new(WATER).basis("sto-3g");
                let mut prepared = PreparedMolecularOsIntegrals::new_hybrid(
                    &mut molecule,
                    0.0,
                    super::super::EriShellScreening::Schwarz,
                );
                let hybrid_packed = prepared.build_packed_eri();
                let packed_statistics = prepared.statistics();

                let nao = hybrid_packed.number_of_aos();
                let mut density = Array2::<f64>::zeros((nao, nao));
                for row in 0..nao {
                    for column in 0..=row {
                        let value = if row == column {
                            0.2 + 0.03 * row as f64
                        } else {
                            0.01 * (row + column + 1) as f64
                        };
                        density[(row, column)] = value;
                        density[(column, row)] = value;
                    }
                }
                let core = Array2::<f64>::zeros((nao, nao));
                let fock = prepared
                    .build_direct_fock(&core, &density)
                    .expect("test Fock build must succeed");
                let fock_statistics = prepared.statistics();
                let gradient = prepared
                    .build_direct_two_electron_gradient(&density, 3)
                    .expect("test gradient build must succeed");
                let gradient_statistics = prepared.statistics();

                let mut md_molecule = Molecule::new(WATER).basis("sto-3g");
                let mcmurchie_packed = md_molecule.build_packed_eri();
                ThreadedResults {
                    hybrid_packed,
                    mcmurchie_packed,
                    fock,
                    gradient,
                    packed_statistics,
                    fock_statistics,
                    gradient_statistics,
                }
            })
    }

    fn assert_same_statistics(serial: OsScreeningStatistics, parallel: OsScreeningStatistics) {
        assert_eq!(
            serial.considered_shell_quartets,
            parallel.considered_shell_quartets
        );
        assert_eq!(
            serial.schwarz_screened_shell_quartets,
            parallel.schwarz_screened_shell_quartets
        );
        assert_eq!(
            serial.csam_screened_shell_quartets,
            parallel.csam_screened_shell_quartets
        );
        assert_eq!(
            serial.density_screened_shell_quartets,
            parallel.density_screened_shell_quartets
        );
        assert_eq!(
            serial.evaluated_shell_quartets,
            parallel.evaluated_shell_quartets
        );
    }

    #[test]
    fn one_worker_and_four_workers_agree_for_eri_fock_and_gradient() {
        let serial = calculate_with_threads(1);
        let parallel = calculate_with_threads(4);

        // Packed integral classes do not undergo a reduction, so every value
        // must be bit-for-bit identical across the serial and parallel paths.
        assert_eq!(serial.hybrid_packed.values, parallel.hybrid_packed.values);
        assert_eq!(
            serial.mcmurchie_packed.values,
            parallel.mcmurchie_packed.values
        );

        // Fock and gradient builds reduce worker-private accumulators. Their
        // summation order differs from the serial path only when threads exceed
        // one, so agreement is checked at roundoff scale.
        for (&serial_value, &parallel_value) in serial.fock.iter().zip(parallel.fock.iter()) {
            assert!((serial_value - parallel_value).abs() < 2.0e-12);
        }
        for (serial_atom, parallel_atom) in serial.gradient.iter().zip(&parallel.gradient) {
            for axis in 0..3 {
                assert!((serial_atom[axis] - parallel_atom[axis]).abs() < 2.0e-11);
            }
        }
        assert_same_statistics(serial.packed_statistics, parallel.packed_statistics);
        assert_same_statistics(serial.fock_statistics, parallel.fock_statistics);
        assert_same_statistics(serial.gradient_statistics, parallel.gradient_statistics);
    }
}
