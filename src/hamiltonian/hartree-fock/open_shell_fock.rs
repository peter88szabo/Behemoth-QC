//! Symmetry-packed AO Fock construction for unrestricted and open-shell SCF.
//!
//! A single canonical ERI traversal accumulates the shared Coulomb term and
//! the separate alpha and beta exchange terms. It uses the direct packed-pair
//! algebra employed by the closed-shell builder, rather than materializing the
//! eight ordered members of each ERI symmetry class. This removes redundant
//! packed-index work while preserving the exact Pople-Nesbet equations.

use anyhow::{bail, Result};
use ndarray::Array2;
use rayon::prelude::*;

use crate::molecule_integrals::PackedAoEri;
use crate::numeric::parallel::deterministic_reduction_task_count;

/// Builds alpha and beta AO Fock matrices from one-spin densities.
///
/// F alpha = h + J[P alpha + P beta] - K[P alpha]
/// F beta  = h + J[P alpha + P beta] - K[P beta]
///
/// The serial and Rayon paths use the same canonical ERI traversal. Parallel
/// workers own private matrix partials, which are merged in task order for a
/// reproducible result at a fixed worker count.
pub(super) fn build_open_shell_focks(
    core: &Array2<f64>,
    alpha: &Array2<f64>,
    beta: &Array2<f64>,
    eris: &PackedAoEri,
) -> Result<(Array2<f64>, Array2<f64>)> {
    build_open_shell_focks_with_exact_exchange_fraction(core, alpha, beta, eris, 1.0)
}

/// Builds spin-resolved Coulomb plus scaled full-range exact-exchange matrices.
///
/// `a_x = 0` gives two identical `h + J[P_alpha + P_beta]` matrices, while
/// `a_x = 1` recovers the ordinary Pople--Nesbet UHF builder above. Keeping the
/// interpolation inside the canonical packed-ERI traversal avoids separate J
/// and K passes for global-hybrid UKS.
pub(crate) fn build_open_shell_focks_with_exact_exchange_fraction(
    core: &Array2<f64>,
    alpha: &Array2<f64>,
    beta: &Array2<f64>,
    eris: &PackedAoEri,
    exact_exchange_fraction: f64,
) -> Result<(Array2<f64>, Array2<f64>)> {
    if !exact_exchange_fraction.is_finite() || exact_exchange_fraction < 0.0 {
        bail!("open-shell exact-exchange fraction must be finite and nonnegative");
    }
    let n = core.nrows();
    if core.ncols() != n
        || alpha.dim() != (n, n)
        || beta.dim() != (n, n)
        || eris.number_of_aos() != n
    {
        bail!("open-shell Fock matrices have inconsistent AO dimensions");
    }

    let alpha_storage = alpha.as_standard_layout();
    let beta_storage = beta.as_standard_layout();
    let alpha_values = alpha_storage
        .as_slice()
        .expect("a standard-layout alpha density is contiguous");
    let beta_values = beta_storage
        .as_slice()
        .expect("a standard-layout beta density is contiguous");
    let total_density = alpha_values
        .iter()
        .zip(beta_values)
        .map(|(&alpha_value, &beta_value)| alpha_value + beta_value)
        .collect::<Vec<_>>();
    let pairs = canonical_ao_pairs(n);

    let (mut alpha_fock, mut beta_fock) = if rayon::current_num_threads() > 1 {
        build_open_shell_focks_parallel(
            core,
            alpha_values,
            beta_values,
            &total_density,
            eris,
            &pairs,
            exact_exchange_fraction,
        )
    } else {
        build_open_shell_focks_serial(
            core,
            alpha_values,
            beta_values,
            &total_density,
            eris,
            &pairs,
            exact_exchange_fraction,
        )
    };
    symmetrize(&mut alpha_fock, n);
    symmetrize(&mut beta_fock, n);
    Ok((alpha_fock, beta_fock))
}

/// Traverses every packed ERI row directly on one worker.
fn build_open_shell_focks_serial(
    core: &Array2<f64>,
    alpha: &[f64],
    beta: &[f64],
    total: &[f64],
    eris: &PackedAoEri,
    pairs: &[[usize; 2]],
    exact_exchange_fraction: f64,
) -> (Array2<f64>, Array2<f64>) {
    let n = core.nrows();
    let mut alpha_fock = core.as_standard_layout().into_owned();
    let mut beta_fock = core.as_standard_layout().into_owned();
    let alpha_values = alpha_fock
        .as_slice_mut()
        .expect("a standard-layout alpha Fock matrix is contiguous");
    let beta_values = beta_fock
        .as_slice_mut()
        .expect("a standard-layout beta Fock matrix is contiguous");
    for pair_ab in 0..pairs.len() {
        accumulate_packed_fock_row(
            alpha_values,
            beta_values,
            alpha,
            beta,
            total,
            n,
            pairs,
            pair_ab,
            eris,
            exact_exchange_fraction,
        );
    }
    (alpha_fock, beta_fock)
}

/// Divides canonical ERI rows among private open-shell Fock partials.
fn build_open_shell_focks_parallel(
    core: &Array2<f64>,
    alpha: &[f64],
    beta: &[f64],
    total: &[f64],
    eris: &PackedAoEri,
    pairs: &[[usize; 2]],
    exact_exchange_fraction: f64,
) -> (Array2<f64>, Array2<f64>) {
    let n = core.nrows();
    let task_count = deterministic_reduction_task_count(pairs.len());
    let partials = (0..task_count)
        .into_par_iter()
        .map(|task| {
            let mut alpha_partial = vec![0.0; n * n];
            let mut beta_partial = vec![0.0; n * n];
            for pair_ab in (task..pairs.len()).step_by(task_count) {
                accumulate_packed_fock_row(
                    &mut alpha_partial,
                    &mut beta_partial,
                    alpha,
                    beta,
                    total,
                    n,
                    pairs,
                    pair_ab,
                    eris,
                    exact_exchange_fraction,
                );
            }
            (alpha_partial, beta_partial)
        })
        .collect::<Vec<_>>();

    let mut alpha_fock = core.as_standard_layout().into_owned();
    let mut beta_fock = core.as_standard_layout().into_owned();
    let alpha_values = alpha_fock
        .as_slice_mut()
        .expect("a standard-layout alpha Fock matrix is contiguous");
    let beta_values = beta_fock
        .as_slice_mut()
        .expect("a standard-layout beta Fock matrix is contiguous");
    for (alpha_partial, beta_partial) in partials {
        for ((alpha_target, beta_target), (alpha_value, beta_value)) in alpha_values
            .iter_mut()
            .zip(beta_values.iter_mut())
            .zip(alpha_partial.into_iter().zip(beta_partial))
        {
            *alpha_target += alpha_value;
            *beta_target += beta_value;
        }
    }
    (alpha_fock, beta_fock)
}

/// Applies the canonical packed-ERI row to simultaneous alpha and beta Focks.
///
/// This is the open-shell counterpart of the closed-shell canonical traversal.
/// Coulomb updates use the spin-summed density, whereas each exchange update
/// receives its own one-spin density. The factors are exact for
/// F spin = h + J[P total] - K[P spin].
#[allow(clippy::too_many_arguments)]
fn accumulate_packed_fock_row(
    alpha_fock: &mut [f64],
    beta_fock: &mut [f64],
    alpha: &[f64],
    beta: &[f64],
    total: &[f64],
    n: usize,
    pairs: &[[usize; 2]],
    pair_ab: usize,
    eris: &PackedAoEri,
    exact_exchange_fraction: f64,
) {
    let [mu, nu] = pairs[pair_ab];
    let pair_ab_factor = if mu == nu { 0.5 } else { 1.0 };
    let mu_nu = mu * n + nu;
    let total_mu_nu = total[mu_nu];
    let mut coulomb_mu_nu = 0.0;
    let mut pair_cd = 0usize;
    let eri_row = eris.pair_row(pair_ab);

    for lambda in 0..mu {
        let off_diagonal_end = pair_cd + lambda;
        coulomb_mu_nu += accumulate_off_diagonal_cd_range(
            alpha_fock,
            beta_fock,
            alpha,
            beta,
            total,
            n,
            mu,
            nu,
            lambda,
            &eri_row[pair_cd..off_diagonal_end],
            pair_ab_factor,
            total_mu_nu,
            exact_exchange_fraction,
        );
        pair_cd = off_diagonal_end;

        let weighted = eri_row[pair_cd] * pair_ab_factor * 0.5;
        coulomb_mu_nu += accumulate_canonical_open_shell_update(
            alpha_fock,
            beta_fock,
            alpha,
            beta,
            total,
            n,
            mu,
            nu,
            lambda,
            lambda,
            weighted,
            total_mu_nu,
            exact_exchange_fraction,
        );
        pair_cd += 1;
    }

    let lambda = mu;
    let off_diagonal_end = pair_cd + nu;
    coulomb_mu_nu += accumulate_off_diagonal_cd_range(
        alpha_fock,
        beta_fock,
        alpha,
        beta,
        total,
        n,
        mu,
        nu,
        lambda,
        &eri_row[pair_cd..off_diagonal_end],
        pair_ab_factor,
        total_mu_nu,
        exact_exchange_fraction,
    );
    pair_cd = off_diagonal_end;

    let pair_cd_factor = if lambda == nu { 0.5 } else { 1.0 };
    let weighted = eri_row[pair_cd] * pair_ab_factor * pair_cd_factor * 0.5;
    coulomb_mu_nu += accumulate_canonical_open_shell_update(
        alpha_fock,
        beta_fock,
        alpha,
        beta,
        total,
        n,
        mu,
        nu,
        lambda,
        nu,
        weighted,
        total_mu_nu,
        exact_exchange_fraction,
    );
    pair_cd += 1;
    debug_assert_eq!(pair_cd, eri_row.len());

    alpha_fock[mu_nu] += coulomb_mu_nu;
    beta_fock[mu_nu] += coulomb_mu_nu;
}

/// Applies one off-diagonal second-pair range to both open-shell Focks.
#[allow(clippy::too_many_arguments)]
fn accumulate_off_diagonal_cd_range(
    alpha_fock: &mut [f64],
    beta_fock: &mut [f64],
    alpha: &[f64],
    beta: &[f64],
    total: &[f64],
    n: usize,
    mu: usize,
    nu: usize,
    lambda: usize,
    eri_values: &[f64],
    pair_ab_factor: f64,
    total_mu_nu: f64,
    exact_exchange_fraction: f64,
) -> f64 {
    let mu_row = mu * n;
    let nu_row = nu * n;
    let lambda_row = lambda * n;
    let mu_lambda = mu_row + lambda;
    let nu_lambda = nu_row + lambda;
    let alpha_mu_lambda = alpha[mu_lambda];
    let alpha_nu_lambda = alpha[nu_lambda];
    let beta_mu_lambda = beta[mu_lambda];
    let beta_nu_lambda = beta[nu_lambda];
    let exchange_factor = 2.0 * pair_ab_factor * exact_exchange_fraction;

    let mut alpha_exchange_mu_lambda = 0.0;
    let mut alpha_exchange_nu_lambda = 0.0;
    let mut beta_exchange_mu_lambda = 0.0;
    let mut beta_exchange_nu_lambda = 0.0;
    let mut coulomb_mu_nu = 0.0;

    for (sigma, &integral) in eri_values.iter().enumerate() {
        let mu_sigma = mu_row + sigma;
        let nu_sigma = nu_row + sigma;
        let lambda_sigma = lambda_row + sigma;

        alpha_exchange_mu_lambda += alpha[nu_sigma] * integral;
        alpha_exchange_nu_lambda += alpha[mu_sigma] * integral;
        beta_exchange_mu_lambda += beta[nu_sigma] * integral;
        beta_exchange_nu_lambda += beta[mu_sigma] * integral;
        alpha_fock[nu_sigma] -= alpha_mu_lambda * exchange_factor * integral;
        alpha_fock[mu_sigma] -= alpha_nu_lambda * exchange_factor * integral;
        beta_fock[nu_sigma] -= beta_mu_lambda * exchange_factor * integral;
        beta_fock[mu_sigma] -= beta_nu_lambda * exchange_factor * integral;

        coulomb_mu_nu += total[lambda_sigma] * integral;
        let coulomb_lambda_sigma = 4.0 * total_mu_nu * pair_ab_factor * integral;
        alpha_fock[lambda_sigma] += coulomb_lambda_sigma;
        beta_fock[lambda_sigma] += coulomb_lambda_sigma;
    }

    alpha_fock[mu_lambda] -= exchange_factor * alpha_exchange_mu_lambda;
    alpha_fock[nu_lambda] -= exchange_factor * alpha_exchange_nu_lambda;
    beta_fock[mu_lambda] -= exchange_factor * beta_exchange_mu_lambda;
    beta_fock[nu_lambda] -= exchange_factor * beta_exchange_nu_lambda;
    4.0 * pair_ab_factor * coulomb_mu_nu
}

/// Applies one fully canonical second pair to both open-shell Focks.
#[allow(clippy::too_many_arguments)]
fn accumulate_canonical_open_shell_update(
    alpha_fock: &mut [f64],
    beta_fock: &mut [f64],
    alpha: &[f64],
    beta: &[f64],
    total: &[f64],
    n: usize,
    mu: usize,
    nu: usize,
    lambda: usize,
    sigma: usize,
    weighted: f64,
    total_mu_nu: f64,
    exact_exchange_fraction: f64,
) -> f64 {
    let mu_lambda = mu * n + lambda;
    let nu_sigma = nu * n + sigma;
    let mu_sigma = mu * n + sigma;
    let nu_lambda = nu * n + lambda;
    let lambda_sigma = lambda * n + sigma;
    let exchange_weighted = 2.0 * weighted * exact_exchange_fraction;

    alpha_fock[mu_lambda] -= alpha[nu_sigma] * exchange_weighted;
    alpha_fock[nu_sigma] -= alpha[mu_lambda] * exchange_weighted;
    alpha_fock[mu_sigma] -= alpha[nu_lambda] * exchange_weighted;
    alpha_fock[nu_lambda] -= alpha[mu_sigma] * exchange_weighted;
    beta_fock[mu_lambda] -= beta[nu_sigma] * exchange_weighted;
    beta_fock[nu_sigma] -= beta[mu_lambda] * exchange_weighted;
    beta_fock[mu_sigma] -= beta[nu_lambda] * exchange_weighted;
    beta_fock[nu_lambda] -= beta[mu_sigma] * exchange_weighted;

    let coulomb_weighted = 4.0 * weighted;
    let coulomb_lambda_sigma = total_mu_nu * coulomb_weighted;
    alpha_fock[lambda_sigma] += coulomb_lambda_sigma;
    beta_fock[lambda_sigma] += coulomb_lambda_sigma;
    total[lambda_sigma] * coulomb_weighted
}

/// Builds canonical AO pairs in the same order as PackedAoEri rows.
fn canonical_ao_pairs(number_of_aos: usize) -> Vec<[usize; 2]> {
    let mut pairs = Vec::with_capacity(number_of_aos * (number_of_aos + 1) / 2);
    for first in 0..number_of_aos {
        for second in 0..=first {
            pairs.push([first, second]);
        }
    }
    pairs
}

/// Restores exact Hermitian symmetry after serial or deterministic reduction.
fn symmetrize(matrix: &mut Array2<f64>, n: usize) {
    for row in 0..n {
        for column in 0..row {
            let value = 0.5 * (matrix[(row, column)] + matrix[(column, row)]);
            matrix[(row, column)] = value;
            matrix[(column, row)] = value;
        }
    }
}

#[cfg(test)]
mod tests {
    use ndarray::{Array2, Array4};

    use super::*;

    #[test]
    fn packed_open_shell_focks_match_dense_reference() {
        let eris = test_eris(3);
        let core = Array2::from_shape_vec(
            (3, 3),
            vec![-1.2, 0.1, -0.2, 0.1, -0.8, 0.3, -0.2, 0.3, -0.5],
        )
        .unwrap();
        let alpha = Array2::from_shape_vec(
            (3, 3),
            vec![0.9, 0.2, -0.1, 0.2, 0.6, 0.05, -0.1, 0.05, 0.3],
        )
        .unwrap();
        let beta = Array2::from_shape_vec(
            (3, 3),
            vec![0.7, -0.1, 0.08, -0.1, 0.5, 0.04, 0.08, 0.04, 0.2],
        )
        .unwrap();
        let (alpha_fock, beta_fock) = build_open_shell_focks(&core, &alpha, &beta, &eris).unwrap();
        let (wanted_alpha, wanted_beta) = dense_reference(&core, &alpha, &beta, &eris);
        assert_close(&alpha_fock, &wanted_alpha);
        assert_close(&beta_fock, &wanted_beta);
    }

    #[test]
    fn parallel_open_shell_focks_match_dense_reference() {
        let eris = test_eris(3);
        let core = Array2::eye(3);
        let alpha = Array2::from_shape_fn((3, 3), |(row, column)| {
            if row == column {
                0.4 + row as f64 * 0.1
            } else {
                0.03
            }
        });
        let beta = Array2::from_shape_fn((3, 3), |(row, column)| {
            if row == column {
                0.2 + row as f64 * 0.1
            } else {
                -0.02
            }
        });
        let (wanted_alpha, wanted_beta) = dense_reference(&core, &alpha, &beta, &eris);
        let (alpha_fock, beta_fock) = rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .build()
            .unwrap()
            .install(|| build_open_shell_focks(&core, &alpha, &beta, &eris).unwrap());
        assert_close(&alpha_fock, &wanted_alpha);
        assert_close(&beta_fock, &wanted_beta);
    }

    #[test]
    fn fractional_open_shell_exchange_interpolates_between_j_and_uhf() {
        let eris = test_eris(3);
        let core = Array2::eye(3);
        let alpha = Array2::from_shape_vec(
            (3, 3),
            vec![0.8, 0.1, -0.04, 0.1, 0.5, 0.02, -0.04, 0.02, 0.2],
        )
        .unwrap();
        let beta = Array2::from_shape_vec(
            (3, 3),
            vec![0.6, -0.03, 0.05, -0.03, 0.35, 0.01, 0.05, 0.01, 0.15],
        )
        .unwrap();
        let (j_alpha, j_beta) =
            build_open_shell_focks_with_exact_exchange_fraction(&core, &alpha, &beta, &eris, 0.0)
                .unwrap();
        let (hf_alpha, hf_beta) =
            build_open_shell_focks_with_exact_exchange_fraction(&core, &alpha, &beta, &eris, 1.0)
                .unwrap();
        let (hybrid_alpha, hybrid_beta) =
            build_open_shell_focks_with_exact_exchange_fraction(&core, &alpha, &beta, &eris, 0.25)
                .unwrap();
        let wanted_alpha = &j_alpha + &((&hf_alpha - &j_alpha) * 0.25);
        let wanted_beta = &j_beta + &((&hf_beta - &j_beta) * 0.25);
        assert_close(&hybrid_alpha, &wanted_alpha);
        assert_close(&hybrid_beta, &wanted_beta);
    }

    fn dense_reference(
        core: &Array2<f64>,
        alpha: &Array2<f64>,
        beta: &Array2<f64>,
        eris: &PackedAoEri,
    ) -> (Array2<f64>, Array2<f64>) {
        let n = core.nrows();
        let mut alpha_fock = core.clone();
        let mut beta_fock = core.clone();
        for mu in 0..n {
            for nu in 0..n {
                for lambda in 0..n {
                    for sigma in 0..n {
                        let coulomb = (alpha[(lambda, sigma)] + beta[(lambda, sigma)])
                            * eris.get(mu, nu, lambda, sigma);
                        alpha_fock[(mu, nu)] +=
                            coulomb - alpha[(lambda, sigma)] * eris.get(mu, lambda, nu, sigma);
                        beta_fock[(mu, nu)] +=
                            coulomb - beta[(lambda, sigma)] * eris.get(mu, lambda, nu, sigma);
                    }
                }
            }
        }
        (alpha_fock, beta_fock)
    }

    fn test_eris(number_of_aos: usize) -> PackedAoEri {
        let mut tensor =
            Array4::<f64>::zeros((number_of_aos, number_of_aos, number_of_aos, number_of_aos));
        for mu in 0..number_of_aos {
            for nu in 0..number_of_aos {
                for lambda in 0..number_of_aos {
                    for sigma in 0..number_of_aos {
                        let first = pair_index(mu, nu);
                        let second = pair_index(lambda, sigma);
                        let (larger, smaller) = if first >= second {
                            (first, second)
                        } else {
                            (second, first)
                        };
                        tensor[(mu, nu, lambda, sigma)] =
                            0.01 * (larger * (larger + 1) / 2 + smaller + 1) as f64;
                    }
                }
            }
        }
        PackedAoEri::from_tensor(&tensor)
    }

    fn pair_index(first: usize, second: usize) -> usize {
        let (larger, smaller) = if first >= second {
            (first, second)
        } else {
            (second, first)
        };
        larger * (larger + 1) / 2 + smaller
    }

    fn assert_close(actual: &Array2<f64>, wanted: &Array2<f64>) {
        for (&actual_value, &wanted_value) in actual.iter().zip(wanted.iter()) {
            assert!(
                (actual_value - wanted_value).abs() < 2.0e-12,
                "got {actual_value:.16e}, wanted {wanted_value:.16e}"
            );
        }
    }
}
