//! Molecular packed ERIs and contracted gradients in a pure spherical basis.
//!
//! This layer is intentionally separate from the established Cartesian
//! molecular builders. It traverses the same symmetry-unique shell quartets,
//! reuses their prepared primitive pairs and screening data, transforms each
//! completed shell block, and writes directly into spherical packed storage.

use std::marker::PhantomData;

use anyhow::Result;
use ndarray::Array2;
use rayon::prelude::*;

use crate::integrals::cartesian_to_spherical::{
    n_spherical, transform_four_index_adaptive, transform_four_index_adjoint_scalar,
    AdaptiveSphericalScratch, FourIndexSphericalScratch,
};
use crate::integrals::eri_gradient::EriJet;
use crate::integrals::eri_obara_saika::{hybrid, n_cart};
use crate::integrals::eri_obara_saika_and_grad::EriGradientEngine;
use crate::integrals::eri_spherical::{
    spherical_eri_block_len, SphericalEriAlgorithm, SphericalEriEngine,
};
use crate::integrals::eri_z_transform::{OsZEngine, OsZVariant};

use super::{
    canonical_rhf_eri_energy_coefficient, packed_eri_index, shell_pair_index,
    CanonicalEriDerivativeDensity, OsScreeningStatistics, PackedAoEri,
    PreparedMolecularOsIntegrals,
};

/// Worker-private scalar engine and transformed shell block.
pub(super) struct SphericalEnergyWorker {
    engine: SphericalEriEngine,
    z_engine: Option<Box<OsZEngine>>,
    pub(super) block: Vec<f64>,
}

impl SphericalEnergyWorker {
    pub(super) fn new() -> Self {
        Self {
            engine: SphericalEriEngine::new(),
            z_engine: None,
            block: Vec::new(),
        }
    }
}

/// Worker-private Cartesian derivative engine and both exact spherical routes.
///
/// Keeping both workspaces makes it possible to choose the cheaper direction
/// for each shell class without allocating inside the quartet traversal.
struct SphericalGradientWorker {
    engine: EriGradientEngine,
    spherical_jets: Vec<EriJet>,
    forward_scratch: AdaptiveSphericalScratch<EriJet>,
    spherical_coefficients: Vec<f64>,
    cartesian_coefficients: Vec<f64>,
    adjoint_scratch: FourIndexSphericalScratch<f64>,
    force_adjoint: bool,
}

impl SphericalGradientWorker {
    fn new() -> Self {
        Self {
            engine: EriGradientEngine::new(),
            spherical_jets: Vec::new(),
            forward_scratch: AdaptiveSphericalScratch::default(),
            spherical_coefficients: Vec::new(),
            cartesian_coefficients: Vec::new(),
            adjoint_scratch: FourIndexSphericalScratch::default(),
            force_adjoint: std::env::var_os("BEHEMOTH_FORCE_ADJOINT_GRADIENT").is_some(),
        }
    }
}

/// Exclusive packed output shared by quartet workers.
///
/// Canonical shell and AO traversal assigns every scalar destination exactly
/// once. The raw pointer only expresses those disjoint writes without atomics.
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
    fn write(&self, mu: usize, nu: usize, lambda: usize, sigma: usize, value: f64) {
        let index = packed_eri_index(mu, nu, lambda, sigma);
        debug_assert!(index < self.length);
        unsafe {
            self.pointer.add(index).write(value);
        }
    }
}

unsafe impl Sync for ParallelPackedWriter<'_> {}
unsafe impl Send for ParallelPackedWriter<'_> {}

pub(super) fn canonical_pairs(count: usize) -> Vec<[usize; 2]> {
    let mut pairs = Vec::with_capacity(count * (count + 1) / 2);
    for first in 0..count {
        for second in 0..=first {
            pairs.push([first, second]);
        }
    }
    pairs
}

/// Canonical AO-pair addresses reused across all partner shell pairs.
struct SphericalPackedPair {
    components: [usize; 2],
    rank: usize,
    triangle: usize,
}

fn spherical_packed_pairs(
    offsets: [usize; 2],
    dimensions: [usize; 2],
    same_shell: bool,
) -> Vec<SphericalPackedPair> {
    let mut pairs = Vec::with_capacity(dimensions[0] * dimensions[1]);
    for first in 0..dimensions[0] {
        let second_count = if same_shell { first + 1 } else { dimensions[1] };
        for second in 0..second_count {
            let rank = shell_pair_index(offsets[0] + first, offsets[1] + second);
            pairs.push(SphericalPackedPair {
                components: [first, second],
                rank,
                triangle: rank * (rank + 1) / 2,
            });
        }
    }
    pairs
}

fn store_spherical_packed_block(
    bra: &[SphericalPackedPair],
    ket: &[SphericalPackedPair],
    same_pair: bool,
    strides: [usize; 4],
    block: &[f64],
    packed: &mut [f64],
) {
    for (position, ab) in bra.iter().enumerate() {
        let outer = ab.components[0] * strides[0] + ab.components[1] * strides[1];
        // Canonical shell pairs enumerate AO pairs in increasing packed rank.
        let ket = if same_pair { &ket[..=position] } else { ket };
        for cd in ket {
            let source = outer + cd.components[0] * strides[2] + cd.components[1] * strides[3];
            let destination = if ab.rank >= cd.rank {
                ab.triangle + cd.rank
            } else {
                cd.triangle + ab.rank
            };
            packed[destination] = block[source];
        }
    }
}

fn merge_statistics(total: &mut OsScreeningStatistics, part: OsScreeningStatistics) {
    total.considered_shell_quartets += part.considered_shell_quartets;
    total.schwarz_screened_shell_quartets += part.schwarz_screened_shell_quartets;
    total.csam_screened_shell_quartets += part.csam_screened_shell_quartets;
    total.density_screened_shell_quartets += part.density_screened_shell_quartets;
    total.evaluated_shell_quartets += part.evaluated_shell_quartets;
}

fn record_screened(statistics: &mut OsScreeningStatistics, csam_tighter: bool) {
    if csam_tighter {
        statistics.csam_screened_shell_quartets += 1;
    } else {
        statistics.schwarz_screened_shell_quartets += 1;
    }
}

impl PreparedMolecularOsIntegrals {
    /// Number of pure functions represented by all molecular shells.
    pub(crate) fn spherical_number_of_aos(&self) -> usize {
        self.shells
            .iter()
            .map(|shell| n_spherical(shell.shell.l))
            .sum()
    }

    /// Contracts spherical derivative ERIs with a general effective density.
    ///
    /// A one-worker pool retains the established serial traversal exactly.
    /// Larger pools distribute symmetry-unique shell-pair rows among fixed
    /// logical tasks, each with private recurrence storage and a private
    /// molecular gradient. Task-index reduction makes repeated runs
    /// deterministic without locks in the shell-quartet hot loop.
    pub(crate) fn build_direct_two_electron_gradient_spherical_with_density<D>(
        &mut self,
        density: &D,
        number_of_atoms: usize,
    ) -> Result<Vec<[f64; 3]>>
    where
        D: CanonicalEriDerivativeDensity + Sync,
    {
        self.ensure_gradient_ordered_pairs();
        let offsets = self.spherical_shell_offsets();
        let restricted_density = density.restricted_hybrid_density();
        let density_bounds = if let Some((restricted_density, _)) = restricted_density {
            let spherical_nao = self.spherical_number_of_aos();
            if restricted_density.dim() != (spherical_nao, spherical_nao) {
                anyhow::bail!(
                    "restricted ERI-gradient density does not match the spherical AO dimension"
                );
            }
            Some(self.spherical_density_shell_pair_maxima(restricted_density, &offsets))
        } else {
            None
        };
        let exact_exchange_fraction = restricted_density.map(|(_, fraction)| fraction);
        let shell_pairs = canonical_pairs(self.shells.len());
        self.statistics = OsScreeningStatistics::default();

        if rayon::current_num_threads() > 1 {
            let tasks = if let (Some(bounds), Some(fraction)) =
                (density_bounds.as_deref(), exact_exchange_fraction)
            {
                self.cost_balanced_restricted_gradient_tasks(&shell_pairs, true, bounds, fraction)
            } else {
                self.cost_balanced_gradient_tasks(&shell_pairs, true)
            };
            let partials = (0..tasks.len())
                .into_par_iter()
                .map(|task| {
                    let mut worker = SphericalGradientWorker::new();
                    let mut gradient = vec![[0.0; 3]; number_of_atoms];
                    let mut statistics = OsScreeningStatistics::default();
                    for &pair_ab in &tasks[task] {
                        let [shell_a, shell_b] = shell_pairs[pair_ab];
                        for pair_cd in 0..=pair_ab {
                            let [shell_c, shell_d] = shell_pairs[pair_cd];
                            statistics.considered_shell_quartets += 1;
                            let (bound, csam_tighter) =
                                self.shell_quartet_bound(shell_a, shell_b, shell_c, shell_d);
                            if self.integral_tolerance > 0.0 && bound <= self.integral_tolerance {
                                record_screened(&mut statistics, csam_tighter);
                                continue;
                            }
                            let original = [shell_a, shell_b, shell_c, shell_d];
                            let density_bound = density_bounds
                                .as_deref()
                                .map(|bounds| {
                                    self.restricted_gradient_density_bound(
                                        original,
                                        bounds,
                                        exact_exchange_fraction.unwrap_or(0.0),
                                    )
                                })
                                .unwrap_or(1.0);
                            if density_bounds.is_some()
                                && (density_bound == 0.0
                                    || (self.integral_tolerance > 0.0
                                        && bound * density_bound <= self.integral_tolerance))
                            {
                                statistics.density_screened_shell_quartets += 1;
                                continue;
                            }
                            let tolerance = 0.1 * self.primitive_tolerance(original, density_bound);
                            self.accumulate_spherical_gradient_block_adjoint(
                                &mut worker,
                                original,
                                pair_ab,
                                pair_cd,
                                &offsets,
                                tolerance,
                                &mut gradient,
                                |ao_pair_ab, ao_pair_cd, mu, nu, lambda, sigma| {
                                    density.canonical_coefficient_with_pair_indices(
                                        ao_pair_ab, ao_pair_cd, mu, nu, lambda, sigma,
                                    )
                                },
                            );
                            statistics.evaluated_shell_quartets += 1;
                        }
                    }
                    (gradient, statistics)
                })
                .collect::<Vec<_>>();

            let mut gradient = vec![[0.0; 3]; number_of_atoms];
            for (part_gradient, part_statistics) in partials {
                for (target, contribution) in gradient.iter_mut().zip(part_gradient) {
                    for axis in 0..3 {
                        target[axis] += contribution[axis];
                    }
                }
                merge_statistics(&mut self.statistics, part_statistics);
            }
            return Ok(gradient);
        }

        let mut worker = SphericalGradientWorker::new();
        let mut gradient = vec![[0.0; 3]; number_of_atoms];
        for pair_ab in 0..shell_pairs.len() {
            let [shell_a, shell_b] = shell_pairs[pair_ab];
            for pair_cd in 0..=pair_ab {
                let [shell_c, shell_d] = shell_pairs[pair_cd];
                self.statistics.considered_shell_quartets += 1;
                let (bound, csam_tighter) =
                    self.shell_quartet_bound(shell_a, shell_b, shell_c, shell_d);
                if self.integral_tolerance > 0.0 && bound <= self.integral_tolerance {
                    record_screened(&mut self.statistics, csam_tighter);
                    continue;
                }
                let original = [shell_a, shell_b, shell_c, shell_d];
                let density_bound = density_bounds
                    .as_deref()
                    .map(|bounds| {
                        self.restricted_gradient_density_bound(
                            original,
                            bounds,
                            exact_exchange_fraction.unwrap_or(0.0),
                        )
                    })
                    .unwrap_or(1.0);
                if density_bounds.is_some()
                    && (density_bound == 0.0
                        || (self.integral_tolerance > 0.0
                            && bound * density_bound <= self.integral_tolerance))
                {
                    self.statistics.density_screened_shell_quartets += 1;
                    continue;
                }
                let tolerance = 0.1 * self.primitive_tolerance(original, density_bound);
                self.accumulate_spherical_gradient_block_adjoint(
                    &mut worker,
                    original,
                    pair_ab,
                    pair_cd,
                    &offsets,
                    tolerance,
                    &mut gradient,
                    |ao_pair_ab, ao_pair_cd, mu, nu, lambda, sigma| {
                        density.canonical_coefficient_with_pair_indices(
                            ao_pair_ab, ao_pair_cd, mu, nu, lambda, sigma,
                        )
                    },
                );
                self.statistics.evaluated_shell_quartets += 1;
            }
        }
        Ok(gradient)
    }

    /// Evaluates one Cartesian fused derivative block in recurrence-cost order.
    ///
    /// The caller transforms scalar contraction coefficients with the adjoint
    /// spherical transformation, so the ten-component ERI jets never pass
    /// through the rank-four Cartesian-to-spherical machinery.
    fn evaluate_cartesian_gradient_quartet<'a>(
        &self,
        engine: &'a mut EriGradientEngine,
        original: [usize; 4],
        order: [usize; 4],
        primitive_tolerance: f64,
    ) -> &'a [EriJet] {
        let evaluated = order.map(|position| original[position]);
        let [a_index, b_index, c_index, d_index] = evaluated;
        let shell_count = self.shells.len();
        let bra_pair = a_index * shell_count + b_index;
        let ket_pair = c_index * shell_count + d_index;
        let bra_pairs = self
            .prepared_gradient_bra_pairs
            .as_ref()
            .expect("spherical gradient bra pairs are prepared");
        let ket_pairs = self
            .prepared_gradient_ket_pairs
            .as_ref()
            .expect("spherical gradient ket pairs are prepared");
        engine.evaluate_prepared_gradient_jets(
            &self.shells[a_index].shell,
            &self.shells[b_index].shell,
            &self.shells[c_index].shell,
            &self.shells[d_index].shell,
            &bra_pairs[bra_pair],
            &ket_pairs[ket_pair],
            primitive_tolerance,
            self.use_hybrid,
        )
    }

    /// Builds the unique spherical coefficient block and applies its adjoint
    /// transformation into the Cartesian recurrence ordering.
    #[allow(clippy::too_many_arguments)]
    fn prepare_adjoint_spherical_coefficients<F>(
        &self,
        worker: &mut SphericalGradientWorker,
        original: [usize; 4],
        order: [usize; 4],
        pair_ab: usize,
        pair_cd: usize,
        offsets: &[usize],
        mut coefficient: F,
    ) where
        F: FnMut(usize, usize, usize, usize, usize, usize) -> f64,
    {
        let evaluated = order.map(|position| original[position]);
        let angular = evaluated.map(|shell| self.shells[shell].shell.l);
        let spherical_length = angular.map(n_spherical).iter().product();
        let cartesian_length = angular.map(n_cart).iter().product();
        if worker.spherical_coefficients.len() < spherical_length {
            worker.spherical_coefficients.resize(spherical_length, 0.0);
        }
        if worker.cartesian_coefficients.len() < cartesian_length {
            worker.cartesian_coefficients.resize(cartesian_length, 0.0);
        }
        let spherical = &mut worker.spherical_coefficients[..spherical_length];
        spherical.fill(0.0);

        let [shell_a, shell_b, shell_c, shell_d] = original;
        let dimensions = original.map(|shell| n_spherical(self.shells[shell].shell.l));
        let first_aos = original.map(|shell| offsets[shell]);
        let strides = self.spherical_original_strides(original, order);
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
                        spherical[inner + id * strides[3]] =
                            coefficient(ao_pair_ab, ao_pair_cd, mu, nu, lambda, sigma);
                    }
                }
            }
        }

        transform_four_index_adjoint_scalar(
            angular,
            spherical,
            &mut worker.adjoint_scratch,
            &mut worker.cartesian_coefficients[..cartesian_length],
        );
    }

    /// Contracts only symmetry-unique spherical jets from the retained forward
    /// transform. The nine components remain shell-local until the block is
    /// complete, matching the adjoint route's low-write accumulation.
    #[allow(clippy::too_many_arguments)]
    fn contract_forward_spherical_gradient<F>(
        &self,
        original: [usize; 4],
        order: [usize; 4],
        pair_ab: usize,
        pair_cd: usize,
        offsets: &[usize],
        block: &[EriJet],
        mut coefficient: F,
        gradient: &mut [[f64; 3]],
    ) where
        F: FnMut(usize, usize, usize, usize, usize, usize) -> f64,
    {
        let [shell_a, shell_b, shell_c, shell_d] = original;
        let dimensions = original.map(|shell| n_spherical(self.shells[shell].shell.l));
        let first_aos = original.map(|shell| offsets[shell]);
        let strides = self.spherical_original_strides(original, order);
        let mut contracted = [0.0; 9];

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
                        let weight = coefficient(ao_pair_ab, ao_pair_cd, mu, nu, lambda, sigma);
                        if weight == 0.0 {
                            continue;
                        }
                        let integral = block[inner + id * strides[3]];
                        for component in 0..9 {
                            contracted[component] += weight * integral.derivative[component];
                        }
                    }
                }
            }
        }

        let evaluated_atoms = order.map(|position| self.shells[original[position]].atom_index);
        for center in 0..3 {
            let atom = evaluated_atoms[center];
            for axis in 0..3 {
                gradient[atom][axis] += contracted[3 * center + axis];
            }
        }
        let atom = evaluated_atoms[3];
        for axis in 0..3 {
            gradient[atom][axis] -= contracted[axis] + contracted[3 + axis] + contracted[6 + axis];
        }
    }
    /// Contracts Cartesian ERI jets with already transformed scalar weights.
    fn contract_adjoint_cartesian_gradient(
        &self,
        original: [usize; 4],
        order: [usize; 4],
        jets: &[EriJet],
        coefficients: &[f64],
        gradient: &mut [[f64; 3]],
    ) {
        assert_eq!(jets.len(), coefficients.len());
        let evaluated_atoms = order.map(|position| self.shells[original[position]].atom_index);

        // Contract one shell quartet into nine worker-local scalars. Updating
        // molecular atom storage only after the Cartesian block is complete
        // removes twelve dependent memory writes from every ERI in the block.
        let mut contracted = [0.0; 9];
        for (&integral, &coefficient) in jets.iter().zip(coefficients) {
            if coefficient == 0.0 {
                continue;
            }
            for component in 0..9 {
                contracted[component] += coefficient * integral.derivative[component];
            }
        }

        for center in 0..3 {
            let atom = evaluated_atoms[center];
            for axis in 0..3 {
                gradient[atom][axis] += contracted[3 * center + axis];
            }
        }
        let atom = evaluated_atoms[3];
        for axis in 0..3 {
            gradient[atom][axis] -= contracted[axis] + contracted[3 + axis] + contracted[6 + axis];
        }
    }

    /// Moves the spherical transformation onto scalar density coefficients and
    /// immediately contracts them with the untransformed Cartesian ERI jets.
    #[allow(clippy::too_many_arguments)]
    fn accumulate_spherical_gradient_block_adjoint<F>(
        &self,
        worker: &mut SphericalGradientWorker,
        original: [usize; 4],
        pair_ab: usize,
        pair_cd: usize,
        offsets: &[usize],
        primitive_tolerance: f64,
        gradient: &mut [[f64; 3]],
        coefficient: F,
    ) where
        F: FnMut(usize, usize, usize, usize, usize, usize) -> f64,
    {
        let order = self.recurrence_order(original);
        if worker.force_adjoint {
            self.prepare_adjoint_spherical_coefficients(
                worker,
                original,
                order,
                pair_ab,
                pair_cd,
                offsets,
                coefficient,
            );
            let SphericalGradientWorker {
                engine,
                cartesian_coefficients,
                ..
            } = worker;
            let jets = self.evaluate_cartesian_gradient_quartet(
                engine,
                original,
                order,
                primitive_tolerance,
            );
            self.contract_adjoint_cartesian_gradient(
                original,
                order,
                jets,
                &cartesian_coefficients[..jets.len()],
                gradient,
            );
        } else {
            let evaluated = order.map(|position| original[position]);
            let angular = evaluated.map(|shell| self.shells[shell].shell.l);
            let spherical_length = spherical_eri_block_len(angular);
            let SphericalGradientWorker {
                engine,
                spherical_jets,
                forward_scratch,
                ..
            } = worker;
            if spherical_jets.len() < spherical_length {
                spherical_jets.resize(spherical_length, EriJet::ZERO);
            }
            let cartesian = self.evaluate_cartesian_gradient_quartet(
                engine,
                original,
                order,
                primitive_tolerance,
            );
            transform_four_index_adaptive(
                angular,
                cartesian,
                forward_scratch,
                &mut spherical_jets[..spherical_length],
            );
            self.contract_forward_spherical_gradient(
                original,
                order,
                pair_ab,
                pair_cd,
                offsets,
                &spherical_jets[..spherical_length],
                coefficient,
                gradient,
            );
        }
    }

    /// First pure AO occupied by every shell.
    pub(super) fn spherical_shell_offsets(&self) -> Vec<usize> {
        let mut offsets = Vec::with_capacity(self.shells.len());
        let mut next = 0usize;
        for shell in &self.shells {
            offsets.push(next);
            next += n_spherical(shell.shell.l);
        }
        offsets
    }

    fn spherical_algorithm(&self) -> SphericalEriAlgorithm {
        if self.use_hybrid {
            SphericalEriAlgorithm::HybridObaraSaika
        } else {
            SphericalEriAlgorithm::ObaraSaika
        }
    }

    /// Evaluates one transformed scalar shell block in recurrence-cost order.
    pub(super) fn evaluate_spherical_value_block(
        &self,
        worker: &mut SphericalEnergyWorker,
        original_shells: [usize; 4],
        primitive_tolerance: f64,
    ) -> [usize; 4] {
        let order = self.recurrence_order(original_shells);
        let evaluated = order.map(|position| original_shells[position]);
        let [a_index, b_index, c_index, d_index] = evaluated;
        let a = &self.shells[a_index].shell;
        let b = &self.shells[b_index].shell;
        let c = &self.shells[c_index].shell;
        let d = &self.shells[d_index].shell;
        let length = spherical_eri_block_len([a.l, b.l, c.l, d.l]);
        if worker.block.len() < length {
            worker.block.resize(length, 0.0);
        }
        let shell_count = self.shells.len();
        let bra_pair = a_index * shell_count + b_index;
        let ket_pair = c_index * shell_count + d_index;
        if let Some(engine) = &mut worker.z_engine {
            engine.spherical_prepared(
                a,
                b,
                c,
                d,
                &self.prepared_ordered_pairs[bra_pair],
                &self.prepared_ordered_pairs[ket_pair],
                primitive_tolerance,
                &mut worker.block[..length],
            );
        } else {
            worker.engine.eri_shell_block_prepared(
                a,
                b,
                c,
                d,
                &self.prepared_ordered_pairs[bra_pair],
                &self.prepared_ordered_pairs[ket_pair],
                primitive_tolerance,
                self.spherical_algorithm(),
                &mut worker.block[..length],
            );
        }
        order
    }

    pub(super) fn spherical_original_strides(
        &self,
        original_shells: [usize; 4],
        order: [usize; 4],
    ) -> [usize; 4] {
        let evaluated_dimensions =
            order.map(|position| n_spherical(self.shells[original_shells[position]].shell.l));
        let evaluated_strides = [
            evaluated_dimensions[1] * evaluated_dimensions[2] * evaluated_dimensions[3],
            evaluated_dimensions[2] * evaluated_dimensions[3],
            evaluated_dimensions[3],
            1,
        ];
        let mut original_strides = [0usize; 4];
        for evaluated_position in 0..4 {
            original_strides[order[evaluated_position]] = evaluated_strides[evaluated_position];
        }
        original_strides
    }

    #[allow(clippy::too_many_arguments)]
    fn for_each_unique_spherical_ao_quartet<F>(
        &self,
        original_shells: [usize; 4],
        order: [usize; 4],
        pair_ab: usize,
        pair_cd: usize,
        offsets: &[usize],
        block: &[f64],
        mut consume: F,
    ) where
        F: FnMut(usize, usize, usize, usize, f64),
    {
        let [shell_a, shell_b, shell_c, shell_d] = original_shells;
        let dimensions = original_shells.map(|shell| n_spherical(self.shells[shell].shell.l));
        let first_aos = original_shells.map(|shell| offsets[shell]);
        let strides = self.spherical_original_strides(original_shells, order);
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

    /// Builds symmetry-packed pure spherical AO ERIs for RHF and MP2.
    pub(crate) fn build_packed_eri_spherical(&mut self) -> PackedAoEri {
        self.build_packed_eri_spherical_energy(None)
    }

    /// Explicit experimental energy entry; ordinary/gradient callers never select it.
    pub(crate) fn build_packed_eri_spherical_z(&mut self, variant: OsZVariant) -> PackedAoEri {
        self.build_packed_eri_spherical_energy(Some(variant))
    }

    fn build_packed_eri_spherical_energy(&mut self, variant: Option<OsZVariant>) -> PackedAoEri {
        let new_worker = || {
            let mut worker = SphericalEnergyWorker::new();
            worker.z_engine = variant.map(|v| Box::new(OsZEngine::new(v)));
            worker
        };
        hybrid::reset_energy_kernel_coverage();
        let spherical_nao = self.spherical_number_of_aos();
        let offsets = self.spherical_shell_offsets();
        let shell_pairs = canonical_pairs(self.shells.len());
        let mut integrals = PackedAoEri::zeros(spherical_nao);

        if rayon::current_num_threads() > 1 {
            let partial_statistics = {
                let writer = ParallelPackedWriter::new(&mut integrals.values);
                (0..shell_pairs.len())
                    .into_par_iter()
                    .map_init(new_worker, |worker, pair_ab| {
                        let [shell_a, shell_b] = shell_pairs[pair_ab];
                        let mut statistics = OsScreeningStatistics::default();
                        for pair_cd in 0..=pair_ab {
                            let [shell_c, shell_d] = shell_pairs[pair_cd];
                            statistics.considered_shell_quartets += 1;
                            let (bound, csam_tighter) =
                                self.shell_quartet_bound(shell_a, shell_b, shell_c, shell_d);
                            if self.integral_tolerance > 0.0 && bound <= self.integral_tolerance {
                                record_screened(&mut statistics, csam_tighter);
                                continue;
                            }
                            let original = [shell_a, shell_b, shell_c, shell_d];
                            let tolerance = self.primitive_tolerance(original, 1.0);
                            let order =
                                self.evaluate_spherical_value_block(worker, original, tolerance);
                            statistics.evaluated_shell_quartets += 1;
                            self.for_each_unique_spherical_ao_quartet(
                                original,
                                order,
                                pair_ab,
                                pair_cd,
                                &offsets,
                                &worker.block,
                                |mu, nu, lambda, sigma, value| {
                                    writer.write(mu, nu, lambda, sigma, value)
                                },
                            );
                        }
                        statistics
                    })
                    .collect::<Vec<_>>()
            };
            self.statistics = OsScreeningStatistics::default();
            for part in partial_statistics {
                merge_statistics(&mut self.statistics, part);
            }
            hybrid::print_energy_kernel_coverage();
            return integrals;
        }

        let packed_pairs: Vec<_> = shell_pairs
            .iter()
            .map(|&[a, b]| {
                spherical_packed_pairs(
                    [offsets[a], offsets[b]],
                    [n_spherical(self.shells[a].shell.l), n_spherical(self.shells[b].shell.l)],
                    a == b,
                )
            })
            .collect();
        let mut worker = new_worker();
        self.statistics = OsScreeningStatistics::default();
        for pair_ab in 0..shell_pairs.len() {
            let [shell_a, shell_b] = shell_pairs[pair_ab];
            for pair_cd in 0..=pair_ab {
                let [shell_c, shell_d] = shell_pairs[pair_cd];
                self.statistics.considered_shell_quartets += 1;
                let (bound, csam_tighter) =
                    self.shell_quartet_bound(shell_a, shell_b, shell_c, shell_d);
                if self.integral_tolerance > 0.0 && bound <= self.integral_tolerance {
                    record_screened(&mut self.statistics, csam_tighter);
                    continue;
                }
                let original = [shell_a, shell_b, shell_c, shell_d];
                let tolerance = self.primitive_tolerance(original, 1.0);
                let order = self.evaluate_spherical_value_block(&mut worker, original, tolerance);
                self.statistics.evaluated_shell_quartets += 1;
                store_spherical_packed_block(
                    &packed_pairs[pair_ab],
                    &packed_pairs[pair_cd],
                    pair_ab == pair_cd,
                    self.spherical_original_strides(original, order),
                    &worker.block,
                    &mut integrals.values,
                );
            }
        }
        hybrid::print_energy_kernel_coverage();
        integrals
    }

    /// Contracts pure spherical ERI derivatives directly into nuclear forces.
    pub(crate) fn build_direct_two_electron_gradient_spherical(
        &mut self,
        density: &Array2<f64>,
        number_of_atoms: usize,
    ) -> Result<Vec<[f64; 3]>> {
        let spherical_nao = self.spherical_number_of_aos();
        if density.dim() != (spherical_nao, spherical_nao) {
            anyhow::bail!("spherical RHF ERI-gradient density has an unexpected dimension");
        }
        self.ensure_gradient_ordered_pairs();
        let offsets = self.spherical_shell_offsets();
        let density_bounds = self.spherical_density_shell_pair_maxima(density, &offsets);
        let shell_pairs = canonical_pairs(self.shells.len());
        let tasks = if rayon::current_num_threads() > 1 {
            self.cost_balanced_gradient_tasks(&shell_pairs, true)
        } else {
            vec![(0..shell_pairs.len()).collect()]
        };

        let partials = (0..tasks.len())
            .into_par_iter()
            .map(|task| {
                let mut worker = SphericalGradientWorker::new();
                let mut gradient = vec![[0.0; 3]; number_of_atoms];
                let mut statistics = OsScreeningStatistics::default();
                for &pair_ab in &tasks[task] {
                    let [shell_a, shell_b] = shell_pairs[pair_ab];
                    for pair_cd in 0..=pair_ab {
                        let [shell_c, shell_d] = shell_pairs[pair_cd];
                        statistics.considered_shell_quartets += 1;
                        let original = [shell_a, shell_b, shell_c, shell_d];
                        let (bound, csam_tighter) =
                            self.shell_quartet_bound(shell_a, shell_b, shell_c, shell_d);
                        if self.integral_tolerance > 0.0 && bound <= self.integral_tolerance {
                            record_screened(&mut statistics, csam_tighter);
                            continue;
                        }
                        let density_bound =
                            self.two_electron_gradient_density_bound(original, &density_bounds);
                        if density_bound == 0.0
                            || (self.integral_tolerance > 0.0
                                && bound * density_bound <= self.integral_tolerance)
                        {
                            statistics.density_screened_shell_quartets += 1;
                            continue;
                        }
                        let tolerance = 0.1 * self.primitive_tolerance(original, density_bound);
                        self.accumulate_spherical_gradient_block_adjoint(
                            &mut worker,
                            original,
                            pair_ab,
                            pair_cd,
                            &offsets,
                            tolerance,
                            &mut gradient,
                            |_ao_pair_ab, _ao_pair_cd, mu, nu, lambda, sigma| {
                                canonical_rhf_eri_energy_coefficient(density, mu, nu, lambda, sigma)
                            },
                        );
                        statistics.evaluated_shell_quartets += 1;
                    }
                }
                (gradient, statistics)
            })
            .collect::<Vec<_>>();

        let mut gradient = vec![[0.0; 3]; number_of_atoms];
        self.statistics = OsScreeningStatistics::default();
        for (part_gradient, part_statistics) in partials {
            for (target, contribution) in gradient.iter_mut().zip(part_gradient) {
                for axis in 0..3 {
                    target[axis] += contribution[axis];
                }
            }
            merge_statistics(&mut self.statistics, part_statistics);
        }
        Ok(gradient)
    }

    fn spherical_density_shell_pair_maxima(
        &self,
        density: &Array2<f64>,
        offsets: &[usize],
    ) -> Vec<f64> {
        let shell_count = self.shells.len();
        let mut maxima = vec![0.0_f64; shell_count * shell_count];
        for shell_a in 0..self.shells.len() {
            let na = n_spherical(self.shells[shell_a].shell.l);
            for shell_b in 0..=shell_a {
                let nb = n_spherical(self.shells[shell_b].shell.l);
                let mut maximum = 0.0_f64;
                for ia in 0..na {
                    for ib in 0..nb {
                        maximum = maximum
                            .max(density[(offsets[shell_a] + ia, offsets[shell_b] + ib)].abs());
                    }
                }
                maxima[shell_a * shell_count + shell_b] = maximum;
                maxima[shell_b * shell_count + shell_a] = maximum;
            }
        }
        maxima
    }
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

    #[test]
    fn cached_spherical_packing_matches_canonical_indices_for_spdf_permutations() {
        let dimensions = [1, 3, 5, 7];
        let offsets = [0, 1, 4, 9];
        let shell_pairs = canonical_pairs(4);
        let cached: Vec<_> = shell_pairs.iter().map(|&[a, b]| {
            spherical_packed_pairs([offsets[a], offsets[b]], [dimensions[a], dimensions[b]], a == b)
        }).collect();
        let permutations = [
            [0, 1, 2, 3], [1, 0, 2, 3], [0, 1, 3, 2], [1, 0, 3, 2],
            [2, 3, 0, 1], [3, 2, 0, 1], [2, 3, 1, 0], [3, 2, 1, 0],
        ];
        for order in permutations {
            let mut expected = PackedAoEri::zeros(16);
            let mut actual = vec![f64::NAN; expected.values.len()];
            for pair_ab in 0..shell_pairs.len() {
                let [a, b] = shell_pairs[pair_ab];
                for pair_cd in 0..=pair_ab {
                    let [c, d] = shell_pairs[pair_cd];
                    let shells = [a, b, c, d];
                    let dims = order.map(|position| dimensions[shells[position]]);
                    let evaluated_strides = [dims[1]*dims[2]*dims[3], dims[2]*dims[3], dims[3], 1];
                    let mut strides = [0; 4];
                    for position in 0..4 {
                        strides[order[position]] = evaluated_strides[position];
                    }
                    let block: Vec<_> = (0..dims.iter().product()).map(|i| 1.0 + i as f64).collect();
                    store_spherical_packed_block(&cached[pair_ab], &cached[pair_cd], pair_ab == pair_cd,
                                                strides, &block, &mut actual);
                    for ia in 0..dimensions[a] {
                        for ib in 0..dimensions[b] {
                            if a == b && ib > ia { continue; }
                            for ic in 0..dimensions[c] {
                                for id in 0..dimensions[d] {
                                    if c == d && id > ic { continue; }
                                    let [mu, nu, lambda, sigma] = [offsets[a]+ia, offsets[b]+ib, offsets[c]+ic, offsets[d]+id];
                                    if pair_ab == pair_cd && shell_pair_index(lambda, sigma) > shell_pair_index(mu, nu) {
                                        continue;
                                    }
                                    expected.set_canonical(mu, nu, lambda, sigma,
                                        block[ia*strides[0] + ib*strides[1] + ic*strides[2] + id*strides[3]]);
                                }
                            }
                        }
                    }
                }
            }
            assert_eq!(actual, expected.values, "recurrence order {order:?}");
        }
    }

    /// Smooth nonzero canonical coefficients exercise every contraction path
    /// without depending on the MP2 intermediate builder in this integral test.
    struct TestDerivativeDensity;

    impl CanonicalEriDerivativeDensity for TestDerivativeDensity {
        fn canonical_coefficient(&self, mu: usize, nu: usize, lambda: usize, sigma: usize) -> f64 {
            let pair_ab = shell_pair_index(mu, nu);
            let pair_cd = shell_pair_index(lambda, sigma);
            self.canonical_coefficient_with_pair_indices(pair_ab, pair_cd, mu, nu, lambda, sigma)
        }

        fn canonical_coefficient_with_pair_indices(
            &self,
            pair_ab: usize,
            pair_cd: usize,
            _mu: usize,
            _nu: usize,
            _lambda: usize,
            _sigma: usize,
        ) -> f64 {
            let (larger, smaller) = if pair_ab >= pair_cd {
                (pair_ab, pair_cd)
            } else {
                (pair_cd, pair_ab)
            };
            1.0e-3 * (1 + larger + 2 * smaller) as f64
        }
    }

    struct PureCoulombTestDensity<'a> {
        density: &'a Array2<f64>,
        expose_for_screening: bool,
    }

    impl CanonicalEriDerivativeDensity for PureCoulombTestDensity<'_> {
        fn canonical_coefficient(&self, mu: usize, nu: usize, lambda: usize, sigma: usize) -> f64 {
            let mut symmetry_factor = 1.0;
            if mu == nu {
                symmetry_factor *= 0.5;
            }
            if lambda == sigma {
                symmetry_factor *= 0.5;
            }
            if mu == lambda && nu == sigma {
                symmetry_factor *= 0.5;
            }
            symmetry_factor * 4.0 * self.density[(mu, nu)] * self.density[(lambda, sigma)]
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

        fn pure_coulomb_density(&self) -> Option<&Array2<f64>> {
            self.expose_for_screening.then_some(self.density)
        }
    }

    struct ThreadedGeneralGradients {
        cartesian: Vec<[f64; 3]>,
        spherical: Vec<[f64; 3]>,
        cartesian_statistics: OsScreeningStatistics,
        spherical_statistics: OsScreeningStatistics,
    }

    fn calculate_general_gradients(thread_count: usize) -> ThreadedGeneralGradients {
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
                let density = TestDerivativeDensity;
                let cartesian = prepared
                    .build_direct_two_electron_gradient_with_density(&density, 3)
                    .expect("Cartesian general gradient must succeed");
                let cartesian_statistics = prepared.statistics();
                let spherical = prepared
                    .build_direct_two_electron_gradient_spherical_with_density(&density, 3)
                    .expect("spherical general gradient must succeed");
                let spherical_statistics = prepared.statistics();
                ThreadedGeneralGradients {
                    cartesian,
                    spherical,
                    cartesian_statistics,
                    spherical_statistics,
                }
            })
    }

    fn assert_close(left: &[[f64; 3]], right: &[[f64; 3]]) {
        for (left_atom, right_atom) in left.iter().zip(right) {
            for axis in 0..3 {
                assert!((left_atom[axis] - right_atom[axis]).abs() < 2.0e-11);
            }
        }
    }

    fn assert_same_statistics(left: OsScreeningStatistics, right: OsScreeningStatistics) {
        assert_eq!(
            left.considered_shell_quartets,
            right.considered_shell_quartets
        );
        assert_eq!(
            left.schwarz_screened_shell_quartets,
            right.schwarz_screened_shell_quartets
        );
        assert_eq!(
            left.csam_screened_shell_quartets,
            right.csam_screened_shell_quartets
        );
        assert_eq!(
            left.density_screened_shell_quartets,
            right.density_screened_shell_quartets
        );
        assert_eq!(
            left.evaluated_shell_quartets,
            right.evaluated_shell_quartets
        );
    }

    #[test]
    fn pure_coulomb_density_screen_preserves_sparse_spherical_gradient() {
        ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .expect("test Rayon pool must be constructible")
            .install(|| {
                let mut molecule = Molecule::new(WATER).basis("sto-3g");
                let mut prepared = PreparedMolecularOsIntegrals::new_hybrid(
                    &mut molecule,
                    0.0,
                    super::super::EriShellScreening::Schwarz,
                );
                let nao = prepared.spherical_number_of_aos();
                let mut density = Array2::<f64>::zeros((nao, nao));
                let last = nao - 1;
                density[(0, 0)] = 0.8;
                density[(last, last)] = 0.3;
                density[(0, last)] = 0.2;
                density[(last, 0)] = 0.2;

                let unscreened_provider = PureCoulombTestDensity {
                    density: &density,
                    expose_for_screening: false,
                };
                let unscreened = prepared
                    .build_direct_two_electron_gradient_spherical_with_density(
                        &unscreened_provider,
                        3,
                    )
                    .expect("unscreened pure-Coulomb gradient must succeed");
                let unscreened_statistics = prepared.statistics();

                let screened_provider = PureCoulombTestDensity {
                    density: &density,
                    expose_for_screening: true,
                };
                let screened = prepared
                    .build_direct_two_electron_gradient_spherical_with_density(
                        &screened_provider,
                        3,
                    )
                    .expect("screened pure-Coulomb gradient must succeed");
                let screened_statistics = prepared.statistics();

                assert_close(&unscreened, &screened);
                assert!(screened_statistics.density_screened_shell_quartets > 0);
                assert!(
                    screened_statistics.evaluated_shell_quartets
                        < unscreened_statistics.evaluated_shell_quartets
                );
            });
    }

    #[test]
    fn general_derivative_density_agrees_between_one_and_four_workers() {
        let serial = calculate_general_gradients(1);
        let parallel = calculate_general_gradients(4);

        assert_close(&serial.cartesian, &parallel.cartesian);
        assert_close(&serial.spherical, &parallel.spherical);
        assert_close(&serial.cartesian, &serial.spherical);
        assert_close(&parallel.cartesian, &parallel.spherical);
        assert_same_statistics(serial.cartesian_statistics, parallel.cartesian_statistics);
        assert_same_statistics(serial.spherical_statistics, parallel.spherical_statistics);
    }
}
