//! Effective MP2 two-particle density used by derivative ERI contraction.
//!
//! The virtual-back-transformed MP2 amplitude already has two AO indices. The
//! remaining occupied-index contraction used to be repeated for every ERI
//! derivative and every symmetry permutation of that ERI. This is needlessly
//! expensive: for propanal it repeated a 15 by 15 contraction millions of
//! times.
//!
//! For small and medium AO spaces we therefore transform those two occupied
//! indices once, form each symmetry-unique AO-pair coefficient directly, and
//! retain only that packed array. Larger calculations retain the established scalar path rather than making an
//! uncontrolled memory demand.

use ndarray::{Array2, Array4};

use crate::molecule_integrals::CanonicalEriDerivativeDensity;
use crate::numeric::memory::{array_bytes, MemoryBudget, DEFAULT_MAX_MEMORY_MB};
use crate::numeric::parallel::deterministic_reduction_task_count;

/// Data required to evaluate one ordered effective-density coefficient.
pub(crate) struct Mp2EffectiveTwoParticleDensity<'a> {
    first_stage_tbar: &'a Array4<f64>,
    occupied_coefficients: &'a Array2<f64>,
    density: &'a Array2<f64>,
    relaxed_density: &'a Array2<f64>,
    /// Packed eightfold-canonical derivative coefficients when a bounded
    /// precomputation is affordable. This is intentionally not an ERI tensor.
    packed_canonical_coefficients: Option<Vec<f64>>,
}

impl CanonicalEriDerivativeDensity for Mp2EffectiveTwoParticleDensity<'_> {
    fn canonical_coefficient(&self, mu: usize, nu: usize, lambda: usize, sigma: usize) -> f64 {
        Mp2EffectiveTwoParticleDensity::canonical_coefficient(self, mu, nu, lambda, sigma)
    }

    #[inline(always)]
    fn canonical_coefficient_with_pair_indices(
        &self,
        pair_ab: usize,
        pair_cd: usize,
        mu: usize,
        nu: usize,
        lambda: usize,
        sigma: usize,
    ) -> f64 {
        if let Some(coefficients) = &self.packed_canonical_coefficients {
            return coefficients[packed_pair_index(pair_ab, pair_cd)];
        }
        Mp2EffectiveTwoParticleDensity::canonical_coefficient(self, mu, nu, lambda, sigma)
    }
}

impl<'a> Mp2EffectiveTwoParticleDensity<'a> {
    pub(crate) fn new(
        first_stage_tbar: &'a Array4<f64>,
        occupied_coefficients: &'a Array2<f64>,
        density: &'a Array2<f64>,
        relaxed_density: &'a Array2<f64>,
        max_memory_mb: usize,
    ) -> Self {
        let packed_canonical_coefficients = build_packed_canonical_coefficients(
            first_stage_tbar,
            occupied_coefficients,
            density,
            relaxed_density,
            max_memory_mb,
        );
        Self {
            first_stage_tbar,
            occupied_coefficients,
            density,
            relaxed_density,
            packed_canonical_coefficients,
        }
    }

    /// Returns Delta(mu nu, lambda sigma) for one ordered ERI.
    #[inline]
    pub(crate) fn ordered_coefficient(
        &self,
        mu: usize,
        nu: usize,
        lambda: usize,
        sigma: usize,
    ) -> f64 {
        let nocc = self.occupied_coefficients.ncols();
        let mut full_tbar = 0.0;
        for i in 0..nocc {
            let left = self.occupied_coefficients[(mu, i)];
            if left == 0.0 {
                continue;
            }
            for j in 0..nocc {
                full_tbar += left
                    * self.first_stage_tbar[(i, j, nu, lambda)]
                    * self.occupied_coefficients[(sigma, j)];
            }
        }

        let relaxed_correlation_mu_nu = self.relaxed_density[(mu, nu)] - self.density[(mu, nu)];
        let relaxed_correlation_mu_lambda =
            self.relaxed_density[(mu, lambda)] - self.density[(mu, lambda)];

        // The quadratic terms are the validated spin-summed RHF density. The
        // remaining pair is the derivative of the RHF two-electron operator
        // contracted with the relaxed MP2 one-particle density.
        2.0 * full_tbar + 0.5 * self.density[(lambda, sigma)] * self.density[(mu, nu)]
            - 0.25 * self.density[(nu, sigma)] * self.density[(mu, lambda)]
            + self.density[(lambda, sigma)] * relaxed_correlation_mu_nu
            - 0.5 * self.density[(nu, sigma)] * relaxed_correlation_mu_lambda
    }

    /// Sums Delta over every distinct ordered permutation represented by one
    /// canonical chemists-notation ERI.
    ///
    /// Equality among indices can collapse several of the eight formal
    /// permutations. Explicit deduplication avoids both missing and duplicate
    /// derivative contributions.
    pub(crate) fn canonical_coefficient(
        &self,
        mu: usize,
        nu: usize,
        lambda: usize,
        sigma: usize,
    ) -> f64 {
        if let Some(coefficients) = &self.packed_canonical_coefficients {
            return coefficients[packed_eri_index(mu, nu, lambda, sigma)];
        }
        let permutations = [
            [mu, nu, lambda, sigma],
            [nu, mu, lambda, sigma],
            [mu, nu, sigma, lambda],
            [nu, mu, sigma, lambda],
            [lambda, sigma, mu, nu],
            [sigma, lambda, mu, nu],
            [lambda, sigma, nu, mu],
            [sigma, lambda, nu, mu],
        ];
        let mut unique = [[usize::MAX; 4]; 8];
        let mut unique_count = 0usize;
        let mut coefficient = 0.0;
        for permutation in permutations {
            if unique[..unique_count].contains(&permutation) {
                continue;
            }
            unique[unique_count] = permutation;
            unique_count += 1;
            coefficient += self.ordered_coefficient(
                permutation[0],
                permutation[1],
                permutation[2],
                permutation[3],
            );
        }
        coefficient
    }
}

/// Builds packed canonical coefficients from a one-time full occupied-index
/// transform. The returned vector has the same eightfold AO-pair-pair layout
/// as a packed ERI, but stores Lagrangian coefficients rather than integrals.
fn build_packed_canonical_coefficients(
    first_stage_tbar: &Array4<f64>,
    occupied: &Array2<f64>,
    density: &Array2<f64>,
    relaxed_density: &Array2<f64>,
    max_memory_mb: usize,
) -> Option<Vec<f64>> {
    let (nocc, second_nocc, nao, second_nao) = first_stage_tbar.dim();
    if nocc != second_nocc
        || nao != second_nao
        || occupied.dim() != (nao, nocc)
        || density.dim() != (nao, nao)
        || relaxed_density.dim() != (nao, nao)
    {
        return None;
    }
    let pair_count = nao.checked_mul(nao.checked_add(1)?)?.checked_div(2)?;
    let packed_length = pair_count
        .checked_mul(pair_count.checked_add(1)?)?
        .checked_div(2)?;
    let packed_bytes = array_bytes::<f64>(packed_length)?;
    let budget = MemoryBudget::from_megabytes(max_memory_mb).ok()?;

    // Account for data already retained by this stage and every simultaneously
    // active coefficient-builder scratch area. The cache is enabled only when
    // the complete local working set fits the caller's method budget.
    let retained_elements = first_stage_tbar
        .len()
        .checked_add(occupied.len())?
        .checked_add(density.len())?
        .checked_add(relaxed_density.len())?;
    let retained_bytes = array_bytes::<f64>(retained_elements)?;
    let pair_component_bytes = pair_count.checked_mul(std::mem::size_of::<(usize, usize)>())?;
    let scratch_bytes_per_worker = array_bytes::<f64>(nocc.checked_mul(nao)?)?;
    let active_workers = rayon::current_num_threads().max(1).min(pair_count.max(1));
    let required_bytes = retained_bytes
        .checked_add(pair_component_bytes)?
        .checked_add(packed_bytes)?
        .checked_add(scratch_bytes_per_worker.checked_mul(active_workers)?)?;
    if required_bytes > budget.max_bytes() {
        return None;
    }

    let tbar = first_stage_tbar.as_slice()?;
    let occupied = occupied.as_slice()?;
    let density = density.as_slice()?;
    let relaxed_density = relaxed_density.as_slice()?;
    // The occupied-amplitude tensor is viewed as a matrix between composite
    // indices i,nu and j,lambda. Canonical AO pairs have at most two ordered
    // orientations, so multiplying this matrix by one pair vector requires
    // only one or two occupied contractions per element. The result is then
    // dotted with every earlier AO pair and written directly to one contiguous
    // row of the packed cache.
    //
    // Symmetrizing the matrix action combines both ERI pair-exchange
    // orientations in one pass. This identity is exact even if small numerical
    // noise makes Tbar(i,j,nu,lambda) differ from Tbar(j,i,lambda,nu).
    let pair_components = ao_pair_components(nao);
    let context = PackedPairTransform {
        nocc,
        nao,
        tbar,
        occupied,
        density,
        relaxed_density,
        pair_components: &pair_components,
    };
    let mut packed = vec![0.0; packed_length];
    let task_count = deterministic_reduction_task_count(pair_count);
    fill_packed_pair_rows(&context, &mut packed, 0, pair_count, task_count);
    Some(packed)
}

/// Read-only data shared by the disjoint packed-row tasks.
struct PackedPairTransform<'a> {
    nocc: usize,
    nao: usize,
    tbar: &'a [f64],
    occupied: &'a [f64],
    density: &'a [f64],
    relaxed_density: &'a [f64],
    pair_components: &'a [(usize, usize)],
}

/// Returns AO pair components in the same lower-triangular order used by ERIs.
fn ao_pair_components(nao: usize) -> Vec<(usize, usize)> {
    let mut components = Vec::with_capacity(nao * (nao + 1) / 2);
    for larger in 0..nao {
        for smaller in 0..=larger {
            components.push((larger, smaller));
        }
    }
    components
}

/// Fills a contiguous collection of packed pair rows.
///
/// Each recursive branch owns a disjoint mutable slice. Rayon can therefore
/// schedule the coefficient work without locks, atomics, or thread-private
/// copies of the large packed cache.
fn fill_packed_pair_rows(
    context: &PackedPairTransform<'_>,
    output: &mut [f64],
    row_begin: usize,
    row_end: usize,
    task_budget: usize,
) {
    debug_assert_eq!(
        output.len(),
        packed_row_prefix(row_end) - packed_row_prefix(row_begin)
    );
    if task_budget <= 1 || row_end - row_begin <= 1 {
        fill_packed_pair_rows_sequential(context, output, row_begin, row_end);
        return;
    }

    let split_row = balanced_packed_row_split(row_begin, row_end);
    let split_offset = packed_row_prefix(split_row) - packed_row_prefix(row_begin);
    let (left_output, right_output) = output.split_at_mut(split_offset);
    let left_tasks = task_budget / 2;
    let right_tasks = task_budget - left_tasks;
    rayon::join(
        || fill_packed_pair_rows(context, left_output, row_begin, split_row, left_tasks),
        || fill_packed_pair_rows(context, right_output, split_row, row_end, right_tasks),
    );
}

fn fill_packed_pair_rows_sequential(
    context: &PackedPairTransform<'_>,
    output: &mut [f64],
    row_begin: usize,
    row_end: usize,
) {
    let mut symmetric_action = vec![0.0; context.nocc * context.nao];
    let mut output_offset = 0usize;

    for pair_p in row_begin..row_end {
        build_symmetric_pair_action(context, pair_p, &mut symmetric_action);
        for pair_q in 0..=pair_p {
            let pair_amplitude = pair_action_dot(context, pair_q, &symmetric_action);
            let amplitude_coefficient = if pair_p == pair_q {
                2.0 * pair_amplitude
            } else {
                4.0 * pair_amplitude
            };
            output[output_offset + pair_q] =
                amplitude_coefficient + canonical_density_coefficient(context, pair_p, pair_q);
        }
        output_offset += pair_p + 1;
    }
}

/// Applies the symmetric part of the occupied-amplitude matrix to one AO pair.
///
/// For unequal pair indices, the pair vector contains both ordered
/// orientations. Averaging Tbar with its pair transpose allows one matrix
/// action to supply both pair-exchange contributions required by the canonical
/// derivative coefficient.
fn build_symmetric_pair_action(context: &PackedPairTransform<'_>, pair: usize, output: &mut [f64]) {
    output.fill(0.0);
    let (first, second) = context.pair_components[pair];
    let nocc = context.nocc;
    let nao = context.nao;

    for i in 0..nocc {
        let output_i = i * nao;
        for j in 0..nocc {
            let first_coefficient = 0.5 * context.occupied[first * nocc + j];
            let direct_block = (i * nocc + j) * nao * nao;
            let transpose_first_block = ((j * nocc + i) * nao + second) * nao;
            for nu in 0..nao {
                output[output_i + nu] += first_coefficient
                    * (context.tbar[direct_block + nu * nao + second]
                        + context.tbar[transpose_first_block + nu]);
            }

            if first != second {
                let second_coefficient = 0.5 * context.occupied[second * nocc + j];
                let transpose_second_block = ((j * nocc + i) * nao + first) * nao;
                for nu in 0..nao {
                    output[output_i + nu] += second_coefficient
                        * (context.tbar[direct_block + nu * nao + first]
                            + context.tbar[transpose_second_block + nu]);
                }
            }
        }
    }
}

/// Contracts one transformed composite-index vector with an AO pair vector.
#[inline(always)]
fn pair_action_dot(context: &PackedPairTransform<'_>, pair: usize, action: &[f64]) -> f64 {
    let (first, second) = context.pair_components[pair];
    let mut value = 0.0;
    for i in 0..context.nocc {
        let action_i = i * context.nao;
        value += context.occupied[first * context.nocc + i] * action[action_i + second];
        if first != second {
            value += context.occupied[second * context.nocc + i] * action[action_i + first];
        }
    }
    value
}

/// Adds the density-only terms for all unique ERI permutations represented by
/// one canonical pair-pair entry.
#[inline(always)]
fn canonical_density_coefficient(
    context: &PackedPairTransform<'_>,
    pair_p: usize,
    pair_q: usize,
) -> f64 {
    let p = context.pair_components[pair_p];
    let q = context.pair_components[pair_q];
    let p_count = if p.0 == p.1 { 1 } else { 2 };
    let q_count = if q.0 == q.1 { 1 } else { 2 };
    let mut value = 0.0;

    for p_orientation in 0..p_count {
        let (mu, nu) = oriented_pair(p, p_orientation);
        for q_orientation in 0..q_count {
            let (lambda, sigma) = oriented_pair(q, q_orientation);
            value += ordered_density_coefficient(context, mu, nu, lambda, sigma);
            if pair_p != pair_q {
                value += ordered_density_coefficient(context, lambda, sigma, mu, nu);
            }
        }
    }
    value
}

#[inline(always)]
fn oriented_pair(pair: (usize, usize), orientation: usize) -> (usize, usize) {
    if orientation == 0 {
        pair
    } else {
        (pair.1, pair.0)
    }
}

#[inline(always)]
fn ordered_density_coefficient(
    context: &PackedPairTransform<'_>,
    mu: usize,
    nu: usize,
    lambda: usize,
    sigma: usize,
) -> f64 {
    let nao = context.nao;
    let index = |row: usize, column: usize| row * nao + column;
    let correlation_mu_nu = context.relaxed_density[index(mu, nu)] - context.density[index(mu, nu)];
    let correlation_mu_lambda =
        context.relaxed_density[index(mu, lambda)] - context.density[index(mu, lambda)];

    0.5 * context.density[index(lambda, sigma)] * context.density[index(mu, nu)]
        - 0.25 * context.density[index(nu, sigma)] * context.density[index(mu, lambda)]
        + context.density[index(lambda, sigma)] * correlation_mu_nu
        - 0.5 * context.density[index(nu, sigma)] * correlation_mu_lambda
}

#[inline(always)]
const fn packed_row_prefix(row: usize) -> usize {
    row * (row + 1) / 2
}

/// Chooses a row boundary that approximately halves packed output work.
fn balanced_packed_row_split(row_begin: usize, row_end: usize) -> usize {
    let begin_work = packed_row_prefix(row_begin);
    let target = begin_work + (packed_row_prefix(row_end) - begin_work) / 2;
    let mut low = row_begin + 1;
    let mut high = row_end - 1;
    while low < high {
        let middle = low + (high - low) / 2;
        if packed_row_prefix(middle) < target {
            low = middle + 1;
        } else {
            high = middle;
        }
    }
    low
}

#[inline(always)]
fn tbar_index(nocc: usize, nao: usize, i: usize, j: usize, nu: usize, lambda: usize) -> usize {
    (((i * nocc + j) * nao + nu) * nao) + lambda
}

#[inline(always)]
fn ao_pair_index(first: usize, second: usize) -> usize {
    let (larger, smaller) = if first >= second {
        (first, second)
    } else {
        (second, first)
    };
    larger * (larger + 1) / 2 + smaller
}

#[inline(always)]
fn packed_eri_index(mu: usize, nu: usize, lambda: usize, sigma: usize) -> usize {
    packed_pair_index(ao_pair_index(mu, nu), ao_pair_index(lambda, sigma))
}

#[inline(always)]
fn packed_pair_index(first_pair: usize, second_pair: usize) -> usize {
    let (larger, smaller) = if first_pair >= second_pair {
        (first_pair, second_pair)
    } else {
        (second_pair, first_pair)
    };
    larger * (larger + 1) / 2 + smaller
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canonical_coefficient_deduplicates_equal_indices() {
        let tbar = Array4::<f64>::zeros((1, 1, 2, 2));
        let occupied = Array2::from_shape_vec((2, 1), vec![1.0, 0.0]).unwrap();
        let density = Array2::from_shape_vec((2, 2), vec![0.7, 0.2, 0.2, 0.4]).unwrap();
        let relaxed_density = Array2::from_shape_vec((2, 2), vec![0.1, 0.3, 0.3, -0.2]).unwrap();
        let effective = Mp2EffectiveTwoParticleDensity::new(
            &tbar,
            &occupied,
            &density,
            &relaxed_density,
            DEFAULT_MAX_MEMORY_MB,
        );

        assert_eq!(
            effective.canonical_coefficient(0, 0, 0, 0),
            effective.ordered_coefficient(0, 0, 0, 0)
        );

        let expected = effective.ordered_coefficient(1, 0, 0, 0)
            + effective.ordered_coefficient(0, 1, 0, 0)
            + effective.ordered_coefficient(0, 0, 1, 0)
            + effective.ordered_coefficient(0, 0, 0, 1);
        assert!((effective.canonical_coefficient(1, 0, 0, 0) - expected).abs() < 1.0e-15);
    }

    #[test]
    fn packed_coefficients_match_the_scalar_contraction() {
        let tbar = Array4::from_shape_vec((1, 1, 2, 2), vec![0.13, -0.22, 0.37, 0.41]).unwrap();
        let occupied = Array2::from_shape_vec((2, 1), vec![0.8, -0.6]).unwrap();
        let density = Array2::from_shape_vec((2, 2), vec![0.7, 0.2, 0.2, 0.4]).unwrap();
        let relaxed_density = Array2::from_shape_vec((2, 2), vec![0.1, 0.3, 0.3, -0.2]).unwrap();
        let cached = Mp2EffectiveTwoParticleDensity::new(
            &tbar,
            &occupied,
            &density,
            &relaxed_density,
            DEFAULT_MAX_MEMORY_MB,
        );
        assert!(cached.packed_canonical_coefficients.is_some());
        let scalar = Mp2EffectiveTwoParticleDensity {
            first_stage_tbar: &tbar,
            occupied_coefficients: &occupied,
            density: &density,
            relaxed_density: &relaxed_density,
            packed_canonical_coefficients: None,
        };

        for mu in 0..2 {
            for nu in 0..2 {
                for lambda in 0..2 {
                    for sigma in 0..2 {
                        let difference = cached.canonical_coefficient(mu, nu, lambda, sigma)
                            - scalar.canonical_coefficient(mu, nu, lambda, sigma);
                        assert!(
                            difference.abs() < 1.0e-14,
                            "coefficient ({mu}{nu}|{lambda}{sigma}) differs by {difference:e}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn packed_pair_transform_matches_scalar_for_multiple_occupied_orbitals() {
        let tbar = Array4::from_shape_fn((2, 2, 3, 3), |(i, j, nu, lambda)| {
            0.07 * (1 + i) as f64 - 0.11 * j as f64 + 0.03 * nu as f64 - 0.02 * lambda as f64
                + 0.005 * (i * lambda + j * nu) as f64
        });
        let occupied =
            Array2::from_shape_vec((3, 2), vec![0.81, -0.17, 0.34, 0.72, -0.48, 0.53]).unwrap();
        let density = Array2::from_shape_vec(
            (3, 3),
            vec![0.9, 0.2, -0.1, 0.2, 0.7, 0.05, -0.1, 0.05, 0.4],
        )
        .unwrap();
        let relaxed_density = Array2::from_shape_vec(
            (3, 3),
            vec![0.83, 0.16, -0.04, 0.16, 0.68, 0.09, -0.04, 0.09, 0.46],
        )
        .unwrap();

        let cached = Mp2EffectiveTwoParticleDensity::new(
            &tbar,
            &occupied,
            &density,
            &relaxed_density,
            DEFAULT_MAX_MEMORY_MB,
        );
        let scalar = Mp2EffectiveTwoParticleDensity {
            first_stage_tbar: &tbar,
            occupied_coefficients: &occupied,
            density: &density,
            relaxed_density: &relaxed_density,
            packed_canonical_coefficients: None,
        };

        for mu in 0..3 {
            for nu in 0..3 {
                for lambda in 0..3 {
                    for sigma in 0..3 {
                        let difference = cached.canonical_coefficient(mu, nu, lambda, sigma)
                            - scalar.canonical_coefficient(mu, nu, lambda, sigma);
                        assert!(
                            difference.abs() < 5.0e-13,
                            "coefficient ({mu}{nu}|{lambda}{sigma}) differs by {difference:e}"
                        );
                    }
                }
            }
        }
    }
}
