use anyhow::{bail, Result};
use ndarray::Array2;
use rayon::prelude::*;

use crate::molecule::Molecule;
use crate::molecule_integrals::PackedAoEri;
use crate::numeric::parallel::deterministic_reduction_task_count;

/// Forms the spin-summed closed-shell AO density from occupied spatial MOs.
///
/// Each occupied spatial orbital contains one alpha and one beta electron, so
/// every occupied-orbital outer product carries a factor of two.
pub(super) fn closed_shell_density(
    coefficients: &Array2<f64>,
    occupied_orbitals: usize,
) -> Result<Array2<f64>> {
    let (number_of_aos, number_of_mos) = coefficients.dim();
    if occupied_orbitals > number_of_mos {
        bail!(
            "cannot occupy {occupied_orbitals} RHF orbitals when only {number_of_mos} are available"
        );
    }

    let mut density = Array2::<f64>::zeros((number_of_aos, number_of_aos));
    for mu in 0..number_of_aos {
        for nu in 0..=mu {
            let mut value = 0.0;
            for orbital in 0..occupied_orbitals {
                value += 2.0 * coefficients[(mu, orbital)] * coefficients[(nu, orbital)];
            }
            density[(mu, nu)] = value;
            density[(nu, mu)] = value;
        }
    }
    Ok(density)
}

/// Builds the restricted closed-shell AO Fock matrix from packed ERIs.
///
/// One worker uses the cache-local serial traversal directly. Multiple workers
/// divide canonical AO-pair rows among private Fock matrices and merge those
/// matrices in deterministic task order.
pub(super) fn build_fock_matrix(
    core_hamiltonian: &Array2<f64>,
    density: &Array2<f64>,
    electron_repulsion_integrals: &PackedAoEri,
) -> Result<Array2<f64>> {
    build_fock_matrix_with_exact_exchange_fraction(
        core_hamiltonian,
        density,
        electron_repulsion_integrals,
        1.0,
    )
}

/// Builds `H + J - a_x K/2` for a spin-summed restricted density in one
/// packed-ERI traversal. RHF uses `a_x = 1`; global-hybrid RKS uses the
/// fraction reported by LibXC.
pub(crate) fn build_fock_matrix_with_exact_exchange_fraction(
    core_hamiltonian: &Array2<f64>,
    density: &Array2<f64>,
    electron_repulsion_integrals: &PackedAoEri,
    exact_exchange_fraction: f64,
) -> Result<Array2<f64>> {
    let (number_of_aos, number_of_columns) = core_hamiltonian.dim();
    if number_of_aos != number_of_columns {
        bail!("RHF core Hamiltonian must be square");
    }
    if density.dim() != (number_of_aos, number_of_aos) {
        bail!("RHF density and core Hamiltonian dimensions do not match");
    }
    if electron_repulsion_integrals.number_of_aos() != number_of_aos {
        bail!("RHF packed ERIs and AO matrices do not match");
    }
    if !exact_exchange_fraction.is_finite() || exact_exchange_fraction < 0.0 {
        bail!("restricted exact-exchange fraction must be finite and nonnegative");
    }

    if rayon::current_num_threads() > 1 {
        return Ok(build_fock_matrix_parallel(
            core_hamiltonian,
            density,
            electron_repulsion_integrals,
            exact_exchange_fraction,
        ));
    }

    let density_storage = density.as_standard_layout();
    let density_values = density_storage
        .as_slice()
        .expect("a standard-layout RHF density must be contiguous");
    let mut fock = core_hamiltonian.as_standard_layout().into_owned();
    let fock_values = fock
        .as_slice_mut()
        .expect("a standard-layout RHF Fock matrix must be contiguous");

    for mu in 0..number_of_aos {
        for nu in 0..=mu {
            let pair_ab = mu * (mu + 1) / 2 + nu;
            let eri_row = electron_repulsion_integrals.pair_row(pair_ab);
            let pair_ab_factor = if mu == nu { 0.5 } else { 1.0 };
            let mu_nu = mu * number_of_aos + nu;
            let density_mu_nu = density_values[mu_nu];
            let mut coulomb_mu_nu = 0.0;
            let mut pair_cd = 0usize;

            for lambda in 0..mu {
                let off_diagonal_end = pair_cd + lambda;
                coulomb_mu_nu += accumulate_off_diagonal_cd_range(
                    fock_values,
                    density_values,
                    number_of_aos,
                    mu,
                    nu,
                    lambda,
                    &eri_row[pair_cd..off_diagonal_end],
                    pair_ab_factor,
                    density_mu_nu,
                    exact_exchange_fraction,
                );
                pair_cd = off_diagonal_end;

                let weighted = eri_row[pair_cd] * pair_ab_factor * 0.5;
                coulomb_mu_nu += accumulate_canonical_fock_update(
                    fock_values,
                    density_values,
                    number_of_aos,
                    mu,
                    nu,
                    lambda,
                    lambda,
                    weighted,
                    density_mu_nu,
                    exact_exchange_fraction,
                );
                pair_cd += 1;
            }

            let lambda = mu;
            let off_diagonal_end = pair_cd + nu;
            coulomb_mu_nu += accumulate_off_diagonal_cd_range(
                fock_values,
                density_values,
                number_of_aos,
                mu,
                nu,
                lambda,
                &eri_row[pair_cd..off_diagonal_end],
                pair_ab_factor,
                density_mu_nu,
                exact_exchange_fraction,
            );
            pair_cd = off_diagonal_end;

            let pair_cd_factor = if lambda == nu { 0.5 } else { 1.0 };
            let weighted = eri_row[pair_cd] * pair_ab_factor * pair_cd_factor * 0.5;
            coulomb_mu_nu += accumulate_canonical_fock_update(
                fock_values,
                density_values,
                number_of_aos,
                mu,
                nu,
                lambda,
                nu,
                weighted,
                density_mu_nu,
                exact_exchange_fraction,
            );
            pair_cd += 1;
            debug_assert_eq!(pair_cd, eri_row.len());

            unsafe {
                *fock_values.get_unchecked_mut(mu_nu) += coulomb_mu_nu;
            }
        }
    }
    symmetrize_fock(fock_values, number_of_aos);
    Ok(fock)
}

/// Builds a packed-ERI Fock matrix from deterministic worker-private partials.
fn build_fock_matrix_parallel(
    core_hamiltonian: &Array2<f64>,
    density: &Array2<f64>,
    electron_repulsion_integrals: &PackedAoEri,
    exact_exchange_fraction: f64,
) -> Array2<f64> {
    let number_of_aos = core_hamiltonian.nrows();
    let density_storage = density.as_standard_layout();
    let density_values = density_storage
        .as_slice()
        .expect("a standard-layout RHF density must be contiguous");

    let mut ao_pairs = Vec::with_capacity(number_of_aos * (number_of_aos + 1) / 2);
    for mu in 0..number_of_aos {
        for nu in 0..=mu {
            ao_pairs.push([mu, nu]);
        }
    }
    let task_count = deterministic_reduction_task_count(ao_pairs.len());
    let partials = (0..task_count)
        .into_par_iter()
        .map(|task| {
            let mut partial = vec![0.0; number_of_aos * number_of_aos];
            for pair_ab in (task..ao_pairs.len()).step_by(task_count) {
                let [mu, nu] = ao_pairs[pair_ab];
                accumulate_packed_fock_row(
                    &mut partial,
                    density_values,
                    number_of_aos,
                    mu,
                    nu,
                    pair_ab,
                    electron_repulsion_integrals,
                    exact_exchange_fraction,
                );
            }
            partial
        })
        .collect::<Vec<_>>();

    let mut fock = core_hamiltonian.as_standard_layout().into_owned();
    let fock_values = fock
        .as_slice_mut()
        .expect("a standard-layout RHF Fock matrix must be contiguous");
    for partial in partials {
        for (target, contribution) in fock_values.iter_mut().zip(partial) {
            *target += contribution;
        }
    }
    symmetrize_fock(fock_values, number_of_aos);
    fock
}

/// Accumulates one canonical AO-pair row into a worker-private Fock matrix.
#[inline(always)]
fn accumulate_packed_fock_row(
    fock_values: &mut [f64],
    density_values: &[f64],
    number_of_aos: usize,
    mu: usize,
    nu: usize,
    pair_ab: usize,
    electron_repulsion_integrals: &PackedAoEri,
    exact_exchange_fraction: f64,
) {
    let eri_row = electron_repulsion_integrals.pair_row(pair_ab);
    let pair_ab_factor = if mu == nu { 0.5 } else { 1.0 };
    let mu_nu = mu * number_of_aos + nu;
    let density_mu_nu = density_values[mu_nu];
    let mut coulomb_mu_nu = 0.0;
    let mut pair_cd = 0usize;

    for lambda in 0..mu {
        let off_diagonal_end = pair_cd + lambda;
        coulomb_mu_nu += accumulate_off_diagonal_cd_range(
            fock_values,
            density_values,
            number_of_aos,
            mu,
            nu,
            lambda,
            &eri_row[pair_cd..off_diagonal_end],
            pair_ab_factor,
            density_mu_nu,
            exact_exchange_fraction,
        );
        pair_cd = off_diagonal_end;

        let weighted = eri_row[pair_cd] * pair_ab_factor * 0.5;
        coulomb_mu_nu += accumulate_canonical_fock_update(
            fock_values,
            density_values,
            number_of_aos,
            mu,
            nu,
            lambda,
            lambda,
            weighted,
            density_mu_nu,
            exact_exchange_fraction,
        );
        pair_cd += 1;
    }

    let lambda = mu;
    let off_diagonal_end = pair_cd + nu;
    coulomb_mu_nu += accumulate_off_diagonal_cd_range(
        fock_values,
        density_values,
        number_of_aos,
        mu,
        nu,
        lambda,
        &eri_row[pair_cd..off_diagonal_end],
        pair_ab_factor,
        density_mu_nu,
        exact_exchange_fraction,
    );
    pair_cd = off_diagonal_end;

    let pair_cd_factor = if lambda == nu { 0.5 } else { 1.0 };
    let weighted = eri_row[pair_cd] * pair_ab_factor * pair_cd_factor * 0.5;
    coulomb_mu_nu += accumulate_canonical_fock_update(
        fock_values,
        density_values,
        number_of_aos,
        mu,
        nu,
        lambda,
        nu,
        weighted,
        density_mu_nu,
        exact_exchange_fraction,
    );
    pair_cd += 1;
    debug_assert_eq!(pair_cd, eri_row.len());

    unsafe {
        *fock_values.get_unchecked_mut(mu_nu) += coulomb_mu_nu;
    }
}

/// Restores exact matrix symmetry after canonical updates and reductions.
fn symmetrize_fock(fock_values: &mut [f64], number_of_aos: usize) {
    for row in 0..number_of_aos {
        for column in 0..row {
            let lower = row * number_of_aos + column;
            let upper = column * number_of_aos + row;
            let value = 0.5 * (fock_values[lower] + fock_values[upper]);
            fock_values[lower] = value;
            fock_values[upper] = value;
        }
    }
}

/// Applies the off-diagonal sigma range for one fixed lambda value.
///
/// The exchange destinations F(mu,lambda) and F(nu,lambda) do not change
/// across this range. Their contributions are accumulated locally and written
/// once after the loop. The other three Fock destinations advance with sigma
/// and are already contiguous within their respective matrix rows.
#[inline(always)]
fn accumulate_off_diagonal_cd_range(
    fock: &mut [f64],
    density: &[f64],
    number_of_aos: usize,
    mu: usize,
    nu: usize,
    lambda: usize,
    eri_values: &[f64],
    weight_factor: f64,
    density_mu_nu: f64,
    exact_exchange_fraction: f64,
) -> f64 {
    let mu_row = mu * number_of_aos;
    let nu_row = nu * number_of_aos;
    let lambda_row = lambda * number_of_aos;
    let mu_lambda = mu_row + lambda;
    let nu_lambda = nu_row + lambda;
    let density_mu_lambda = unsafe { *density.get_unchecked(mu_lambda) };
    let density_nu_lambda = unsafe { *density.get_unchecked(nu_lambda) };
    let exchange_mu_sigma_factor = density_nu_lambda * weight_factor * exact_exchange_fraction;
    let exchange_nu_sigma_factor = density_mu_lambda * weight_factor * exact_exchange_fraction;
    let coulomb_lambda_sigma_factor = 4.0 * density_mu_nu * weight_factor;

    let mut exchange_mu_lambda = 0.0;
    let mut exchange_nu_lambda = 0.0;
    let mut coulomb_mu_nu = 0.0;

    for (sigma, &integral) in eri_values.iter().enumerate() {
        let mu_sigma = mu_row + sigma;
        let nu_sigma = nu_row + sigma;
        let lambda_sigma = lambda_row + sigma;

        // All row offsets come from valid AO indices, and sigma is strictly
        // smaller than or equal to the fixed lambda supplied by the caller.
        unsafe {
            exchange_mu_lambda += *density.get_unchecked(nu_sigma) * integral;
            *fock.get_unchecked_mut(nu_sigma) -= exchange_nu_sigma_factor * integral;
            *fock.get_unchecked_mut(mu_sigma) -= exchange_mu_sigma_factor * integral;
            exchange_nu_lambda += *density.get_unchecked(mu_sigma) * integral;

            coulomb_mu_nu += *density.get_unchecked(lambda_sigma) * integral;
            *fock.get_unchecked_mut(lambda_sigma) += coulomb_lambda_sigma_factor * integral;
        }
    }

    unsafe {
        *fock.get_unchecked_mut(mu_lambda) -=
            weight_factor * exact_exchange_fraction * exchange_mu_lambda;
        *fock.get_unchecked_mut(nu_lambda) -=
            weight_factor * exact_exchange_fraction * exchange_nu_lambda;
    }
    4.0 * weight_factor * coulomb_mu_nu
}

/// Applies the six RHF updates generated by one symmetry-unique AO integral.
///
/// The caller proves that all four AO indices are smaller than the matrix
/// dimension. Flat row-major storage removes ndarray stride calculations and
/// bounds checks from the innermost packed-integral loop. Updates remain
/// sequential because equality among AO indices can make several destinations
/// identical.
#[inline(always)]
fn accumulate_canonical_fock_update(
    fock: &mut [f64],
    density: &[f64],
    number_of_aos: usize,
    mu: usize,
    nu: usize,
    lambda: usize,
    sigma: usize,
    weighted: f64,
    density_mu_nu: f64,
    exact_exchange_fraction: f64,
) -> f64 {
    let mu_lambda = mu * number_of_aos + lambda;
    let nu_sigma = nu * number_of_aos + sigma;
    let mu_sigma = mu * number_of_aos + sigma;
    let nu_lambda = nu * number_of_aos + lambda;
    let lambda_sigma = lambda * number_of_aos + sigma;

    // Every flat index is formed from loop variables in zero through the AO
    // dimension minus one. Density and Fock both contain dimension squared
    // values, so all unchecked accesses below are within their allocations.
    unsafe {
        let exchange_weighted = exact_exchange_fraction * weighted;
        *fock.get_unchecked_mut(mu_lambda) -= *density.get_unchecked(nu_sigma) * exchange_weighted;
        *fock.get_unchecked_mut(nu_sigma) -= *density.get_unchecked(mu_lambda) * exchange_weighted;
        *fock.get_unchecked_mut(mu_sigma) -= *density.get_unchecked(nu_lambda) * exchange_weighted;
        *fock.get_unchecked_mut(nu_lambda) -= *density.get_unchecked(mu_sigma) * exchange_weighted;

        let coulomb_weighted = 4.0 * weighted;
        *fock.get_unchecked_mut(lambda_sigma) += density_mu_nu * coulomb_weighted;
        *density.get_unchecked(lambda_sigma) * coulomb_weighted
    }
}

/// Evaluates one half of the elementwise contraction of P with H plus F.
pub(super) fn electronic_energy(
    density: &Array2<f64>,
    core_hamiltonian: &Array2<f64>,
    fock: &Array2<f64>,
) -> Result<f64> {
    if density.dim() != core_hamiltonian.dim() || density.dim() != fock.dim() {
        bail!("RHF energy matrices have inconsistent dimensions");
    }

    let mut energy = 0.0;
    for ((&p, &h), &f) in density.iter().zip(core_hamiltonian.iter()).zip(fock.iter()) {
        energy += 0.5 * p * (h + f);
    }
    Ok(energy)
}

/// Calculates the classical pairwise nuclear repulsion in atomic units.
pub(super) fn nuclear_repulsion_energy(molecule: &Molecule) -> Result<f64> {
    let mut energy = 0.0;
    for atom_a in 0..molecule.atom.len() {
        for atom_b in 0..atom_a {
            let displacement = [
                molecule.atom[atom_a].coord[0] - molecule.atom[atom_b].coord[0],
                molecule.atom[atom_a].coord[1] - molecule.atom[atom_b].coord[1],
                molecule.atom[atom_a].coord[2] - molecule.atom[atom_b].coord[2],
            ];
            let distance_squared = displacement.iter().map(|value| value * value).sum::<f64>();
            if distance_squared <= f64::EPSILON {
                bail!(
                    "RHF nuclear repulsion is undefined for coincident atoms {} and {}",
                    atom_b + 1,
                    atom_a + 1
                );
            }
            let charge_product =
                molecule.atom[atom_a].effective_nuclear_charge() as f64 * molecule.atom[atom_b].effective_nuclear_charge() as f64;
            energy += charge_product / distance_squared.sqrt();
        }
    }
    Ok(energy)
}

/// Root mean square element change between two AO density matrices.
pub(super) fn density_rms_change(old: &Array2<f64>, new: &Array2<f64>) -> Result<f64> {
    if old.dim() != new.dim() {
        bail!("RHF density matrices have inconsistent dimensions");
    }
    if old.is_empty() {
        return Ok(0.0);
    }

    let squared_change = old
        .iter()
        .zip(new.iter())
        .map(|(&old_value, &new_value)| {
            let difference = new_value - old_value;
            difference * difference
        })
        .sum::<f64>();
    Ok((squared_change / old.len() as f64).sqrt())
}

/// Blends an output density with the preceding input density.
///
/// The damping value is the fraction of the old density which is retained.
pub(super) fn damp_density(
    old: &Array2<f64>,
    output: &Array2<f64>,
    damping: f64,
) -> Result<Array2<f64>> {
    if old.dim() != output.dim() {
        bail!("RHF density matrices have inconsistent dimensions");
    }
    if damping == 0.0 {
        return Ok(output.clone());
    }
    Ok(output * (1.0 - damping) + old * damping)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array4;
    use rayon::ThreadPoolBuilder;

    #[test]
    fn one_doubly_occupied_orbital_has_factor_two() {
        let coefficients = Array2::from_shape_vec((2, 2), vec![0.8, -0.6, 0.6, 0.8]).unwrap();
        let density = closed_shell_density(&coefficients, 1).unwrap();
        assert!((density[(0, 0)] - 1.28).abs() < 1.0e-14);
        assert!((density[(0, 1)] - 0.96).abs() < 1.0e-14);
        assert!((density[(1, 1)] - 0.72).abs() < 1.0e-14);
    }

    #[test]
    fn fock_builder_uses_closed_shell_coulomb_exchange_factor() {
        let core = Array2::from_elem((1, 1), -1.0);
        let density = Array2::from_elem((1, 1), 2.0);
        let eri = PackedAoEri::from_tensor(&Array4::from_elem((1, 1, 1, 1), 0.7));
        let fock = build_fock_matrix(&core, &density, &eri).unwrap();
        assert!((fock[(0, 0)] - (-0.3)).abs() < 1.0e-14);
    }

    #[test]
    fn packed_fock_traversal_matches_dense_definition() {
        let number_of_aos = 4usize;
        let pair_index = |first: usize, second: usize| {
            let (larger, smaller) = if first >= second {
                (first, second)
            } else {
                (second, first)
            };
            larger * (larger + 1) / 2 + smaller
        };

        // Construct a deterministic tensor that obeys the complete eightfold
        // ERI symmetry while assigning a distinct value to every pair-pair
        // equivalence class.
        let mut tensor =
            Array4::<f64>::zeros((number_of_aos, number_of_aos, number_of_aos, number_of_aos));
        for mu in 0..number_of_aos {
            for nu in 0..number_of_aos {
                for lambda in 0..number_of_aos {
                    for sigma in 0..number_of_aos {
                        let first_pair = pair_index(mu, nu);
                        let second_pair = pair_index(lambda, sigma);
                        let (larger, smaller) = if first_pair >= second_pair {
                            (first_pair, second_pair)
                        } else {
                            (second_pair, first_pair)
                        };
                        tensor[(mu, nu, lambda, sigma)] =
                            (1 + larger * (larger + 1) / 2 + smaller) as f64 * 0.001;
                    }
                }
            }
        }
        let eri = PackedAoEri::from_tensor(&tensor);

        let mut core = Array2::<f64>::zeros((number_of_aos, number_of_aos));
        let mut density = Array2::<f64>::zeros((number_of_aos, number_of_aos));
        for row in 0..number_of_aos {
            for column in 0..=row {
                let core_value = (2 * row + column + 1) as f64 * -0.03;
                let density_value = (row + 3 * column + 2) as f64 * 0.04;
                core[(row, column)] = core_value;
                core[(column, row)] = core_value;
                density[(row, column)] = density_value;
                density[(column, row)] = density_value;
            }
        }

        let serial_fock = ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap()
            .install(|| build_fock_matrix(&core, &density, &eri).unwrap());
        let parallel_fock = ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap()
            .install(|| build_fock_matrix(&core, &density, &eri).unwrap());
        let mut dense_fock = core.clone();
        for mu in 0..number_of_aos {
            for nu in 0..number_of_aos {
                for lambda in 0..number_of_aos {
                    for sigma in 0..number_of_aos {
                        dense_fock[(mu, nu)] += density[(lambda, sigma)]
                            * (eri.get(mu, nu, lambda, sigma)
                                - 0.5 * eri.get(mu, lambda, nu, sigma));
                    }
                }
            }
        }

        for ((&serial, &parallel), &dense) in serial_fock
            .iter()
            .zip(parallel_fock.iter())
            .zip(dense_fock.iter())
        {
            assert!(
                (serial - dense).abs() < 2.0e-14,
                "serial packed Fock value {serial} differs from dense reference {dense}"
            );
            assert!(
                (parallel - serial).abs() < 2.0e-14,
                "parallel packed Fock value {parallel} differs from serial value {serial}"
            );
        }
    }

    #[test]
    fn fractional_exact_exchange_interpolates_between_j_and_rhf() {
        let number_of_aos = 2usize;
        let pair_index = |first: usize, second: usize| {
            let (larger, smaller) = if first >= second {
                (first, second)
            } else {
                (second, first)
            };
            larger * (larger + 1) / 2 + smaller
        };
        let tensor = Array4::from_shape_fn(
            (number_of_aos, number_of_aos, number_of_aos, number_of_aos),
            |(mu, nu, lambda, sigma)| {
                let first_pair = pair_index(mu, nu);
                let second_pair = pair_index(lambda, sigma);
                let (larger, smaller) = if first_pair >= second_pair {
                    (first_pair, second_pair)
                } else {
                    (second_pair, first_pair)
                };
                (1 + larger * (larger + 1) / 2 + smaller) as f64 * 0.07
            },
        );
        let eri = PackedAoEri::from_tensor(&tensor);
        let core = Array2::from_shape_vec((2, 2), vec![-1.0, 0.2, 0.2, -0.6]).unwrap();
        let density = Array2::from_shape_vec((2, 2), vec![1.2, 0.3, 0.3, 0.8]).unwrap();

        let j = build_fock_matrix_with_exact_exchange_fraction(&core, &density, &eri, 0.0).unwrap();
        let rhf =
            build_fock_matrix_with_exact_exchange_fraction(&core, &density, &eri, 1.0).unwrap();
        let hybrid =
            build_fock_matrix_with_exact_exchange_fraction(&core, &density, &eri, 0.25).unwrap();
        let expected = &j * 0.75 + &rhf * 0.25;
        for (&actual, &reference) in hybrid.iter().zip(expected.iter()) {
            assert!((actual - reference).abs() < 2.0e-14);
        }
    }
}
