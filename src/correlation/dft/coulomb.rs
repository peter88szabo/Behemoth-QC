//! Pure Coulomb contraction of packed four-centre AO integrals.
//!
//! Hartree-Fock Fock builders combine Coulomb and exchange. A pure LDA
//! Kohn-Sham matrix instead needs J alone. This module treats the eightfold
//! packed ERIs as a symmetric matrix in canonical AO-pair space and performs
//! exactly one symmetric matrix-vector contraction with the spin-summed
//! density.

use anyhow::{bail, Result};
use ndarray::Array2;
use rayon::prelude::*;

use crate::molecule_integrals::PackedAoEri;

#[cfg(all(test, feature = "libxc"))]
mod timings;

/// Coulomb AO matrix and its one-half density contraction.
#[derive(Clone, Debug)]
pub struct CoulombBuild {
    /// J_mn equals the complete contraction of P_ls with (mn|ls).
    pub matrix: Array2<f64>,
    /// Classical Hartree energy, one-half Tr[P J].
    pub energy: f64,
}

/// Builds the local-density Hartree matrix from packed chemists-notation ERIs.
///
/// Off-diagonal AO-pair densities carry a factor of two because the canonical
/// pair represents both P_ls and P_sl. The packed ERI storage is symmetric in
/// its two pair indices, so each stored off-diagonal pair-pair value updates
/// both output entries. No exchange arithmetic is performed.
pub fn build_coulomb_matrix(
    density: &Array2<f64>,
    electron_repulsion_integrals: &PackedAoEri,
) -> Result<CoulombBuild> {
    let number_of_aos = density.nrows();
    if density.ncols() != number_of_aos {
        bail!("DFT Coulomb density must be square");
    }
    if electron_repulsion_integrals.number_of_aos() != number_of_aos {
        bail!("DFT Coulomb density and packed ERI dimensions do not match");
    }
    if density.iter().any(|value| !value.is_finite()) {
        bail!("DFT Coulomb density contains a non-finite value");
    }

    let number_of_pairs = number_of_aos * (number_of_aos + 1) / 2;
    let mut pair_density = Vec::with_capacity(number_of_pairs);
    for first in 0..number_of_aos {
        for second in 0..=first {
            let multiplicity = if first == second { 1.0 } else { 2.0 };
            pair_density.push(multiplicity * density[(first, second)]);
        }
    }

    let pair_coulomb = if rayon::current_num_threads() > 1 && number_of_pairs > 1 {
        build_pair_coulomb_parallel(&pair_density, electron_repulsion_integrals)
    } else {
        build_pair_coulomb_serial(&pair_density, electron_repulsion_integrals)
    };

    finish_coulomb_build(number_of_aos, &pair_density, pair_coulomb)
}

/// Retains the original cache-local pair traversal for one-worker runs.
fn build_pair_coulomb_serial(
    pair_density: &[f64],
    electron_repulsion_integrals: &PackedAoEri,
) -> Vec<f64> {
    let number_of_pairs = pair_density.len();
    let mut pair_coulomb = vec![0.0; number_of_pairs];
    for larger_pair in 0..number_of_pairs {
        accumulate_pair_row(
            &mut pair_coulomb,
            pair_density,
            larger_pair,
            electron_repulsion_integrals,
        );
    }
    pair_coulomb
}

/// Divides packed ERI rows among worker-private Coulomb vectors.
///
/// Every packed row updates two pair indices, so sharing the output would need
/// atomics or locks in the innermost loop. Private vectors avoid both. Their
/// ordered merge makes repeated calculations deterministic for a fixed worker
/// count and costs little compared with the pair-pair contraction.
fn build_pair_coulomb_parallel(
    pair_density: &[f64],
    electron_repulsion_integrals: &PackedAoEri,
) -> Vec<f64> {
    let number_of_pairs = pair_density.len();
    // One full pair vector per active worker bounds private storage by the
    // actual Rayon pool size. Creating extra logical tasks would duplicate a
    // potentially large O(N_AO squared) scratch vector without useful work.
    let task_count = rayon::current_num_threads().min(number_of_pairs).max(1);
    let partials = (0..task_count)
        .into_par_iter()
        .map(|task| {
            let mut partial = vec![0.0; number_of_pairs];
            for larger_pair in (task..number_of_pairs).step_by(task_count) {
                accumulate_pair_row(
                    &mut partial,
                    pair_density,
                    larger_pair,
                    electron_repulsion_integrals,
                );
            }
            partial
        })
        .collect::<Vec<_>>();

    let mut pair_coulomb = vec![0.0; number_of_pairs];
    for partial in partials {
        for (target, contribution) in pair_coulomb.iter_mut().zip(partial) {
            *target += contribution;
        }
    }
    pair_coulomb
}

/// Accumulate one row of the packed Coulomb matrix in a worker's private J.
///
/// In canonical AO-pair space `d` already includes the off-diagonal factor
/// of two. For `q < p` the same integral `V[p,q]` adds `V[p,q] d[q]` to
/// `J[p]` and `V[p,q] d[p]` to `J[q]`. Only the first update applies on
/// the diagonal. The output has units of hartree for a spin-summed density.
///
/// Keep the running value of `J[p]` local and expose the disjoint prefix
/// `J[..p]` to the compiler. This eliminates a load/store dependency on
/// every integral without changing either summation order or the worker
/// partition. Start with the existing value so the routine also accepts
/// a nonzero partial vector.
#[inline(always)]
fn accumulate_pair_row(
    pair_coulomb: &mut [f64],
    pair_density: &[f64],
    larger_pair: usize,
    electron_repulsion_integrals: &PackedAoEri,
) {
    let row = electron_repulsion_integrals.pair_row(larger_pair);
    debug_assert_eq!(row.len(), larger_pair + 1);
    let (prefix, rest) = pair_coulomb.split_at_mut(larger_pair);
    let d = pair_density[larger_pair];
    let mut current = rest[0];
    for ((value, &density), &integral) in prefix.iter_mut().zip(pair_density).zip(row) {
        current += integral * density;
        *value += integral * d;
    }
    rest[0] = current + row[larger_pair] * d;
}

/// Expands pair-space J and evaluates the classical Hartree energy.
fn finish_coulomb_build(
    number_of_aos: usize,
    pair_density: &[f64],
    pair_coulomb: Vec<f64>,
) -> Result<CoulombBuild> {
    let mut matrix = Array2::<f64>::zeros((number_of_aos, number_of_aos));
    let mut pair = 0usize;
    for first in 0..number_of_aos {
        for second in 0..=first {
            let value = pair_coulomb[pair];
            matrix[(first, second)] = value;
            matrix[(second, first)] = value;
            pair += 1;
        }
    }

    let energy = 0.5
        * pair_density
            .iter()
            .zip(&pair_coulomb)
            .map(|(&density_value, &coulomb_value)| density_value * coulomb_value)
            .sum::<f64>();
    Ok(CoulombBuild { matrix, energy })
}

#[cfg(test)]
mod tests {
    use ndarray::{array, Array4};
    use rayon::ThreadPoolBuilder;

    use super::*;

    /// Exercise the original packed contraction on signed data with
    /// nonzero initial J. Both short and long rows must agree bit for bit
    /// with the scalar definition, including the first diagonal-only row.
    #[test]
    fn packed_row_accumulation_preserves_scalar_order() {
        let n = 48;
        let pairs = n * (n + 1) / 2;
        let mut eri = PackedAoEri::zeros(n);
        for (i, v) in eri.values_mut().iter_mut().enumerate() {
            *v = ((i * 13 % 97) as f64 - 47.0) / 19.0;
        }
        let density: Vec<_> = (0..pairs)
            .map(|p| ((p * 11 % 31) as f64 - 15.0) / 7.0)
            .collect();
        let mut expected = density.clone();
        let mut actual = expected.clone();
        for p in (0..pairs).rev() {
            let row = eri.pair_row(p);
            for q in 0..p {
                expected[p] += row[q] * density[q];
                expected[q] += row[q] * density[p];
            }
            expected[p] += row[p] * density[p];
            accumulate_pair_row(&mut actual, &density, p, &eri);
        }
        for (p, (&a, &b)) in actual.iter().zip(&expected).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "AO pair {p}");
        }
    }

    #[test]
    fn packed_pair_contraction_matches_explicit_four_index_definition() {
        let number_of_aos = 3;
        let mut tensor = Array4::<f64>::zeros((3, 3, 3, 3));
        // Generate a symmetric pair-pair matrix and expand it through the same
        // canonical index definition used by chemists-notation AO ERIs.
        for mu in 0..number_of_aos {
            for nu in 0..number_of_aos {
                for lambda in 0..number_of_aos {
                    for sigma in 0..number_of_aos {
                        let first_pair = pair_index(mu, nu);
                        let second_pair = pair_index(lambda, sigma);
                        let low = first_pair.min(second_pair) as f64;
                        let high = first_pair.max(second_pair) as f64;
                        tensor[(mu, nu, lambda, sigma)] = 0.1 + 0.017 * low + 0.011 * high;
                    }
                }
            }
        }
        let packed = PackedAoEri::from_tensor(&tensor);
        let density = array![[1.2, 0.2, -0.1], [0.2, 0.7, 0.05], [-0.1, 0.05, 0.4]];
        let one_worker = ThreadPoolBuilder::new().num_threads(1).build().unwrap();
        let four_workers = ThreadPoolBuilder::new().num_threads(4).build().unwrap();
        let build = one_worker
            .install(|| build_coulomb_matrix(&density, &packed))
            .unwrap();
        let parallel = four_workers
            .install(|| build_coulomb_matrix(&density, &packed))
            .unwrap();

        let mut reference = Array2::<f64>::zeros((3, 3));
        for mu in 0..number_of_aos {
            for nu in 0..number_of_aos {
                for lambda in 0..number_of_aos {
                    for sigma in 0..number_of_aos {
                        reference[(mu, nu)] +=
                            density[(lambda, sigma)] * tensor[(mu, nu, lambda, sigma)];
                    }
                }
            }
        }
        for (&got, &expected) in build.matrix.iter().zip(reference.iter()) {
            assert!((got - expected).abs() < 2.0e-15);
        }
        let reference_energy = 0.5
            * density
                .iter()
                .zip(reference.iter())
                .map(|(&p, &j)| p * j)
                .sum::<f64>();
        assert!((build.energy - reference_energy).abs() < 2.0e-15);
        assert!((parallel.energy - build.energy).abs() < 2.0e-14);
        for (&parallel_value, &serial_value) in parallel.matrix.iter().zip(build.matrix.iter()) {
            assert!((parallel_value - serial_value).abs() < 2.0e-14);
        }
    }

    fn pair_index(first: usize, second: usize) -> usize {
        let larger = first.max(second);
        let smaller = first.min(second);
        larger * (larger + 1) / 2 + smaller
    }
}
