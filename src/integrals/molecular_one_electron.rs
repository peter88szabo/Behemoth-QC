//! Shared execution of symmetry-unique one-electron AO pairs.
//!
//! Each worker owns output rows. Only the upper triangle is evaluated, then
//! mirrored after the parallel region. No locks, atomics or changed primitive
//! summation order are needed; one and many workers produce identical entries.

use ndarray::Array2;
use rayon::prelude::*;

pub(super) fn build_symmetric(
    number_of_aos: usize,
    evaluate: impl Fn(usize, usize) -> f64 + Sync,
) -> Array2<f64> {
    let mut matrix = Array2::zeros((number_of_aos, number_of_aos));
    if number_of_aos == 0 {
        return matrix;
    }
    let values = matrix
        .as_slice_mut()
        .expect("one-electron matrix is contiguous");
    let fill_row = |(row, output): (usize, &mut [f64])| {
        for (column, value) in output.iter_mut().enumerate().skip(row) {
            *value = evaluate(row, column);
        }
    };
    if rayon::current_num_threads() > 1 {
        values
            .par_chunks_mut(number_of_aos)
            .enumerate()
            .for_each(fill_row);
    } else {
        values
            .chunks_mut(number_of_aos)
            .enumerate()
            .for_each(fill_row);
    }
    for row in 0..number_of_aos {
        for column in row + 1..number_of_aos {
            values[column * number_of_aos + row] = values[row * number_of_aos + column];
        }
    }
    matrix
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::integrals::{
        kinetic::kinetic_ao_pair_sym, nuclear::nuclear_ao_pair, overlap::overlap_ao_pair,
    };
    use crate::molecule::Molecule;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn symmetric_pairs_are_evaluated_once_including_empty_matrices() {
        for n in [0, 1, 7, 129] {
            let calls = AtomicUsize::new(0);
            let actual = build_symmetric(n, |i, j| {
                calls.fetch_add(1, Ordering::Relaxed);
                (i * n + j) as f64
            });
            assert_eq!(calls.load(Ordering::Relaxed), n * (n + 1) / 2);
            for i in 0..n {
                for j in 0..n {
                    assert_eq!(actual[(i, j)], (i.min(j) * n + i.max(j)) as f64);
                }
            }
        }
    }

    #[test]
    fn parallel_one_electron_matrices_match_serial_pair_oracle_through_f_shells() {
        let mut molecule = Molecule::new(
            "2
HCl
H .1 -.2 .3
Cl .3 .4 1.5
",
        )
        .basis("def2-tzvp");
        molecule.flatten_atom_orbital_info_for_hamiltonian();
        let aos = &molecule.ao_data_flat;
        assert!(aos.iter().any(|ao| ao.lquant.iter().sum::<isize>() == 3));
        let centers: Vec<_> = molecule.atom.iter().map(|a| a.coord).collect();
        let charges: Vec<_> = molecule.atom.iter().map(|a| a.nproton as f64).collect();
        let mut expected: [Array2<f64>; 3] =
            std::array::from_fn(|_| Array2::zeros((aos.len(), aos.len())));
        for i in 0..aos.len() {
            for j in i..aos.len() {
                let (a, b) = (&aos[i], &aos[j]);
                let values = [
                    overlap_ao_pair(
                        &a.lquant, &b.lquant, &a.exps, &b.exps, &a.coeffs, &b.coeffs, &a.center,
                        &b.center,
                    ),
                    kinetic_ao_pair_sym(
                        &a.lquant, &b.lquant, &a.exps, &b.exps, &a.coeffs, &b.coeffs, &a.center,
                        &b.center,
                    ),
                    nuclear_ao_pair(
                        &a.lquant, &b.lquant, &a.exps, &b.exps, &a.coeffs, &b.coeffs, &a.center,
                        &b.center, &centers, &charges,
                    ),
                ];
                for k in 0..3 {
                    expected[k][(i, j)] = values[k];
                    expected[k][(j, i)] = values[k];
                }
            }
        }
        for workers in [1, 2, 8] {
            let actual = rayon::ThreadPoolBuilder::new()
                .num_threads(workers)
                .build()
                .unwrap()
                .install(|| {
                    let mut copy = molecule.clone();
                    [
                        copy.build_overlap_matrix(),
                        copy.build_kinetic_matrix(),
                        copy.build_nuclear_attraction_matrix(),
                    ]
                });
            for k in 0..3 {
                assert_eq!(actual[k], expected[k], "operator {k}, workers {workers}");
            }
        }
    }
}
