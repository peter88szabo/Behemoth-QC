//! Shared occupied-pair amplitude contractions for MP2 gradient intermediates.
//!
//! The all-electron and frozen-core gradients both need the same three
//! quintic amplitude contractions:
//! ```text
//! X1(a,c) = sum(i,j,b) Tbar(j,i,a,b) T(i,j,b,c)
//! Q(a,K)  = sum(i,j,b) Tbar(j,i,a,b) Kvo(i,j,b,K)
//! A(i,k)  = sum(j,a,b) Tbar(i,j,a,b) T(j,k,b,a)
//! ```
//! Written as scalar loops these are the only fifth-order steps of the
//! gradient that never reach BLAS, and they do not scale with worker count.
//! Both are fixed here at once: for one fixed outer occupied index the
//! remaining sums collapse into the inner dimension of a single large matrix
//! product, so each task issues two or one GEMM rather than nocc small ones.
//!
//! Tasks are one per outer occupied index and are independent of the worker
//! count. Partial results are merged in ascending index order, so repeated
//! runs agree bit for bit at any thread count.

use anyhow::{anyhow, bail, Result};
use ndarray::{s, Array2, Array4, ArrayView2, ShapeBuilder};
use rayon::prelude::*;

use crate::numeric::linalg::LinAlg;

/// Contracts occupied-pair amplitudes into the virtual-virtual amplitude
/// product X1 and the mixed occupied source Q.
///
/// `spin_adapted` and `amplitudes` are indexed (i, j, a, b) and `kvo` is
/// indexed (i, j, b, K), where K runs over the occupied columns retained by
/// the caller. The returned matrices are X1(a, c) and Q(a, K).
pub(crate) fn contract_amplitude_pairs(
    spin_adapted: &Array4<f64>,
    amplitudes: &Array4<f64>,
    kvo: &Array4<f64>,
    linalg: &LinAlg,
) -> Result<(Array2<f64>, Array2<f64>)> {
    let (pair_occupied, pair_occupied_second, nvir, nvir_second) = spin_adapted.dim();
    let occupied_columns = kvo.dim().3;
    if pair_occupied != pair_occupied_second || nvir != nvir_second {
        bail!("MP2 spin-adapted amplitudes are not an occupied-pair virtual-pair block");
    }
    if amplitudes.dim() != spin_adapted.dim() {
        bail!("MP2 amplitudes and spin-adapted amplitudes have different dimensions");
    }
    if kvo.dim().0 != pair_occupied || kvo.dim().1 != pair_occupied || kvo.dim().2 != nvir {
        bail!("MP2 Kvo block does not match the amplitude occupied-pair space");
    }
    if pair_occupied == 0 || nvir == 0 {
        return Ok((
            Array2::zeros((nvir, nvir)),
            Array2::zeros((nvir, occupied_columns)),
        ));
    }

    let partials = (0..pair_occupied)
        .into_par_iter()
        .map(|i| -> Result<(Array2<f64>, Array2<f64>)> {
            // left(a, j*nvir + b) = Tbar(j, i, a, b). The j and b sums become
            // one contraction index shared by both products.
            let mut left = Array2::<f64>::zeros((nvir, pair_occupied * nvir));
            for j in 0..pair_occupied {
                let tbar_ji = spin_adapted.slice(s![j, i, .., ..]);
                for a in 0..nvir {
                    let mut row = left.row_mut(a);
                    for b in 0..nvir {
                        row[j * nvir + b] = tbar_ji[(a, b)];
                    }
                }
            }

            // T(i, j, b, c) and Kvo(i, j, b, K) are already contiguous with
            // the composite row index j*nvir + b, so no copy is required.
            let amplitude_block = amplitudes
                .slice(s![i, .., .., ..])
                .into_shape((pair_occupied * nvir, nvir))
                .map_err(|error| {
                    anyhow!("MP2 amplitude occupied block is not contiguous: {error}")
                })?;
            let kvo_block = kvo
                .slice(s![i, .., .., ..])
                .into_shape((pair_occupied * nvir, occupied_columns))
                .map_err(|error| anyhow!("MP2 Kvo occupied block is not contiguous: {error}"))?;

            Ok((
                linalg.matmul_views(left.view(), amplitude_block),
                linalg.matmul_views(left.view(), kvo_block),
            ))
        })
        .collect::<Result<Vec<_>>>()?;

    let mut x1 = Array2::<f64>::zeros((nvir, nvir));
    let mut q = Array2::<f64>::zeros((nvir, occupied_columns));
    for (x1_partial, q_partial) in partials {
        x1 += &x1_partial;
        q += &q_partial;
    }
    Ok((x1, q))
}

/// Builds A(i,k) = sum(j) Tr[T(j,k) Tbar(i,j)] over the correlated occupied
/// space.
///
/// For one fixed j the trace becomes a Frobenius product of two flattened
/// virtual-pair blocks, so the sum over i and k is a single matrix product.
pub(crate) fn contract_amplitude_overlap(
    spin_adapted: &Array4<f64>,
    amplitudes: &Array4<f64>,
    linalg: &LinAlg,
) -> Result<Array2<f64>> {
    let (pair_occupied, pair_occupied_second, nvir, nvir_second) = spin_adapted.dim();
    if pair_occupied != pair_occupied_second || nvir != nvir_second {
        bail!("MP2 spin-adapted amplitudes are not an occupied-pair virtual-pair block");
    }
    if amplitudes.dim() != spin_adapted.dim() {
        bail!("MP2 amplitudes and spin-adapted amplitudes have different dimensions");
    }
    if pair_occupied == 0 || nvir == 0 {
        return Ok(Array2::zeros((pair_occupied, pair_occupied)));
    }

    let virtual_pair_length = nvir * nvir;
    let occupied_stride = pair_occupied * virtual_pair_length;
    let spin_adapted_values = spin_adapted
        .as_slice()
        .ok_or_else(|| anyhow!("MP2 spin-adapted amplitudes are not contiguous"))?;

    let partials = (0..pair_occupied)
        .into_par_iter()
        .map(|j| -> Result<Array2<f64>> {
            // left(i, a*nvir + b) = Tbar(i, j, a, b). Each occupied-pair block
            // is contiguous, so a strided two-dimensional view avoids a copy.
            let offset = j * virtual_pair_length;
            let span = (pair_occupied - 1) * occupied_stride + virtual_pair_length;
            let left = ArrayView2::from_shape(
                (pair_occupied, virtual_pair_length).strides((occupied_stride, 1)),
                &spin_adapted_values[offset..offset + span],
            )
            .map_err(|error| {
                anyhow!("could not view MP2 amplitudes over occupied pairs: {error}")
            })?;

            // right(k, a*nvir + b) = T(j, k, b, a) carries the transposition
            // that turns the Frobenius product into the required trace.
            let mut right = Array2::<f64>::zeros((pair_occupied, virtual_pair_length));
            for k in 0..pair_occupied {
                let amplitude_block = amplitudes.slice(s![j, k, .., ..]);
                let mut row = right.row_mut(k);
                for a in 0..nvir {
                    for b in 0..nvir {
                        row[a * nvir + b] = amplitude_block[(b, a)];
                    }
                }
            }

            Ok(linalg.matmul_transpose_right_views(left, right.view()))
        })
        .collect::<Result<Vec<_>>>()?;

    let mut overlap = Array2::<f64>::zeros((pair_occupied, pair_occupied));
    for partial in partials {
        overlap += &partial;
    }
    Ok(overlap)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::numeric::linalg::Backend;

    fn reference_blocks(
        nocc: usize,
        nvir: usize,
        ncol: usize,
    ) -> (Array4<f64>, Array4<f64>, Array4<f64>) {
        let spin_adapted = Array4::from_shape_fn((nocc, nocc, nvir, nvir), |(i, j, a, b)| {
            (2 + 3 * i + 5 * j + 7 * a + 11 * b) as f64 / 37.0
        });
        let amplitudes = Array4::from_shape_fn((nocc, nocc, nvir, nvir), |(i, j, a, b)| {
            (1 + 13 * i + 2 * j + 3 * a + 5 * b) as f64 / 41.0
        });
        let kvo = Array4::from_shape_fn((nocc, nocc, nvir, ncol), |(i, j, a, k)| {
            (4 + 7 * i + 11 * j + 2 * a + 3 * k) as f64 / 53.0
        });
        (spin_adapted, amplitudes, kvo)
    }

    #[test]
    fn pair_contractions_match_the_direct_scalar_loops() {
        let (nocc, nvir, ncol) = (4usize, 5usize, 6usize);
        let (spin_adapted, amplitudes, kvo) = reference_blocks(nocc, nvir, ncol);
        let linalg = LinAlg::new(Backend::Auto).unwrap();

        let mut expected_x1 = Array2::<f64>::zeros((nvir, nvir));
        let mut expected_q = Array2::<f64>::zeros((nvir, ncol));
        for i in 0..nocc {
            for j in 0..nocc {
                for a in 0..nvir {
                    for b in 0..nvir {
                        let tbar_ji_ab = spin_adapted[(j, i, a, b)];
                        for c in 0..nvir {
                            expected_x1[(a, c)] += tbar_ji_ab * amplitudes[(i, j, b, c)];
                        }
                        for k in 0..ncol {
                            expected_q[(a, k)] += tbar_ji_ab * kvo[(i, j, b, k)];
                        }
                    }
                }
            }
        }

        let (x1, q) = contract_amplitude_pairs(&spin_adapted, &amplitudes, &kvo, &linalg).unwrap();
        for (left, right) in x1.iter().zip(expected_x1.iter()) {
            assert!((left - right).abs() < 1.0e-12, "{left} vs {right}");
        }
        for (left, right) in q.iter().zip(expected_q.iter()) {
            assert!((left - right).abs() < 1.0e-12, "{left} vs {right}");
        }
    }

    #[test]
    fn occupied_overlap_matches_the_direct_scalar_loops() {
        let (nocc, nvir, ncol) = (4usize, 5usize, 3usize);
        let (spin_adapted, amplitudes, _) = reference_blocks(nocc, nvir, ncol);
        let linalg = LinAlg::new(Backend::Auto).unwrap();

        let mut expected = Array2::<f64>::zeros((nocc, nocc));
        for i in 0..nocc {
            for k in 0..nocc {
                let mut value = 0.0;
                for j in 0..nocc {
                    for a in 0..nvir {
                        for b in 0..nvir {
                            value += amplitudes[(j, k, a, b)] * spin_adapted[(i, j, b, a)];
                        }
                    }
                }
                expected[(i, k)] = value;
            }
        }

        let overlap = contract_amplitude_overlap(&spin_adapted, &amplitudes, &linalg).unwrap();
        for (left, right) in overlap.iter().zip(expected.iter()) {
            assert!((left - right).abs() < 1.0e-12, "{left} vs {right}");
        }
    }

    #[test]
    fn single_occupied_orbital_is_handled() {
        let (nocc, nvir, ncol) = (1usize, 3usize, 1usize);
        let (spin_adapted, amplitudes, kvo) = reference_blocks(nocc, nvir, ncol);
        let linalg = LinAlg::new(Backend::Auto).unwrap();
        let (x1, _) = contract_amplitude_pairs(&spin_adapted, &amplitudes, &kvo, &linalg).unwrap();
        let overlap = contract_amplitude_overlap(&spin_adapted, &amplitudes, &linalg).unwrap();

        let mut expected_x1 = Array2::<f64>::zeros((nvir, nvir));
        for a in 0..nvir {
            for b in 0..nvir {
                for c in 0..nvir {
                    expected_x1[(a, c)] += spin_adapted[(0, 0, a, b)] * amplitudes[(0, 0, b, c)];
                }
            }
        }
        for (left, right) in x1.iter().zip(expected_x1.iter()) {
            assert!((left - right).abs() < 1.0e-12);
        }
        assert_eq!(overlap.dim(), (1, 1));
    }
}
