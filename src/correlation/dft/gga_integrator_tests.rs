//! Regression tests for the generalized-gradient molecular XC integrator.

use ndarray::Array2;
use rayon::ThreadPoolBuilder;

use crate::hamiltonian::hartree_fock::RhfBasisRepresentation;
use crate::molecule::Molecule;

#[cfg(feature = "libxc")]
use super::functionals::LibxcGgaPair;
use super::functionals::Pbe;
use super::{MolecularGrid, MolecularGridOptions, PreparedGgaXcIntegrator};

fn water_pbe_integrator() -> (PreparedGgaXcIntegrator<Pbe>, usize) {
    let water = Molecule::new("3
water
O 0.0 0.0 0.0
H 0.0 0.757 0.586
H 0.0 -0.757 0.586
")
        .basis("sto-3g");
    let grid = MolecularGrid::build(
        &water,
        &MolecularGridOptions {
            radial_points: 75,
            angular_points: 50,
            ..MolecularGridOptions::default()
        },
    )
    .unwrap();
    let integrator =
        PreparedGgaXcIntegrator::new(&water, RhfBasisRepresentation::Cartesian, grid, Pbe, 256)
            .unwrap();
    let number_of_aos = integrator.number_of_aos();
    (integrator, number_of_aos)
}

/// A genuine closed-shell density P = 2 C C^T for an arbitrary but
/// non-degenerate occupied-orbital block.
///
/// An arbitrary symmetric matrix is not a valid density: it is not
/// guaranteed positive semidefinite, so the real-space density it generates
/// can go negative far from the molecule. Building P from an explicit
/// coefficient matrix guarantees rho(r) >= 0 everywhere by construction,
/// exactly as a converged SCF density would, while still giving every
/// diagonal and off-diagonal P entry a nonzero, distinct value.
fn sample_density(number_of_aos: usize) -> Array2<f64> {
    let occupied = 5.min(number_of_aos);
    let coefficients = Array2::from_shape_fn((number_of_aos, occupied), |(ao, orbital)| {
        0.35 + 0.05 * ao as f64 - 0.03 * orbital as f64 + 0.02 * ((ao * 3 + orbital) as f64).sin()
    });
    2.0 * coefficients.dot(&coefficients.t())
}

#[test]
fn gga_electron_count_integrates_to_the_grid_density_integral() {
    let (integrator, number_of_aos) = water_pbe_integrator();
    // This small system's AO-plus-gradient cache is a few megabytes, well
    // within the test integrator's 256 MiB budget, so every other test in
    // this module exercises the cached path, not the on-demand fallback.
    // Asserting it explicitly here turns that into a real regression check
    // rather than an accident of problem size.
    assert!(
        integrator.has_cached_ao_values(),
        "the water/STO-3G test system should fit the GGA AO-gradient cache"
    );
    let density = sample_density(number_of_aos);
    let result = integrator.integrate(&density).unwrap();
    assert!(result.timings.fused_xc_seconds > 0.0);
    assert_eq!(result.timings.density_seconds, 0.0);
    assert_eq!(result.timings.functional_seconds, 0.0);
    assert_eq!(result.timings.xc_matrix_seconds, 0.0);
    assert!(result.timings.total_seconds >= result.timings.fused_xc_seconds);
    assert!(result.integrated_electron_count > 0.0);
    assert!(result.xc_energy < 0.0);
    assert_eq!(result.xc_matrix.dim(), (number_of_aos, number_of_aos));
}

#[test]
fn factorized_gga_matches_dense_density_through_f_shells() {
    use ndarray::ShapeBuilder;
    let molecule = Molecule::new("2
HCl
H .1 -.2 .3
Cl .3 .4 1.5
")
        .basis("def2-tzvp");
    let grid = MolecularGrid::build(&molecule, &MolecularGridOptions {
        radial_points: 35, angular_points: 110,
        ..MolecularGridOptions::default()
    }).unwrap().spatially_ordered(256);
    // Both AO caching and its memory-limited fallback must support the path.
    for memory in [1, 256] {
        let integrator = PreparedGgaXcIntegrator::new(&molecule,
            RhfBasisRepresentation::Spherical, grid.clone(), Pbe, memory).unwrap();
        let n = integrator.number_of_aos();
        for occupied in [2, 5, n / 2] {
            let coefficients = Array2::from_shape_fn((n, occupied), |(ao, orbital)| {
                0.07 * (0.23 * (ao * 3 + orbital + 1) as f64).sin()
            });
            let density = 2.0 * coefficients.dot(&coefficients.t());
            let expected = integrator.integrate(&density).unwrap();
            let actual = integrator.integrate_with_orbitals(&density, &coefficients, occupied).unwrap();
            assert!((actual.xc_energy - expected.xc_energy).abs() < 1e-11);
            assert!((actual.integrated_electron_count - expected.integrated_electron_count).abs() < 1e-11);
            assert!(actual.xc_matrix.iter().zip(&expected.xc_matrix).all(|(a,b)| (a-b).abs() < 1e-11));
            let column_major = Array2::from_shape_fn((n, occupied + 3).f(), |(row, column)| {
                if column < occupied { coefficients[(row, column)] } else { 0.23 }
            });
            let repacked = integrator.integrate_with_orbitals(&density, &column_major, occupied).unwrap();
            assert!((repacked.xc_energy - expected.xc_energy).abs() < 1e-11);
            assert!(repacked.xc_matrix.iter().zip(&expected.xc_matrix).all(|(a,b)| (a-b).abs() < 1e-11));
        }
        let density = Array2::zeros((n, n));
        assert!(integrator.integrate_with_orbitals(&density, &Array2::zeros((n-1, 2)), 2).is_err());
        assert!(integrator.integrate_with_orbitals(&density, &Array2::zeros((n, 2)), 3).is_err());
        assert!(integrator.integrate_with_orbitals(&density, &Array2::from_elem((n, 2), f64::NAN), 2).is_err());
    }
}

#[test]
fn gga_density_layouts_agree() {
    use ndarray::ShapeBuilder;
    let (integrator, number_of_aos) = water_pbe_integrator();
    let density = sample_density(number_of_aos);
    let column_major = Array2::from_shape_fn(density.dim().f(), |index| density[index]);
    let expected = integrator.integrate(&density).unwrap();
    let actual = integrator.integrate(&column_major).unwrap();
    assert_eq!(actual.xc_energy, expected.xc_energy);
    assert_eq!(actual.integrated_electron_count, expected.integrated_electron_count);
    assert_eq!(actual.xc_matrix, expected.xc_matrix);
}

#[test]
fn spatial_gga_batches_preserve_energy_and_potential() {
    let molecule = Molecule::new("2
Separated C centers
C -2.5 0 0
C 2.5 .1 .2
")
        .basis("def2-svp");
    let grid = MolecularGrid::build(&molecule, &MolecularGridOptions {
        radial_points: 50, angular_points: 110,
        ..MolecularGridOptions::default()
    }).unwrap();
    let make = |grid| PreparedGgaXcIntegrator::new(
        &molecule, RhfBasisRepresentation::Spherical, grid, Pbe, 64).unwrap();
    let original = make(grid.clone());
    let density = sample_density(original.number_of_aos());
    let expected = original.integrate(&density).unwrap();
    for leaf in [128,512] {
        let sorted = make(grid.clone().spatially_ordered(leaf));
        let actual = sorted.integrate(&density).unwrap();
        assert_eq!(sorted.grid_point_count(), original.grid_point_count());
        assert!((actual.xc_energy-expected.xc_energy).abs() < 1e-10);
        assert!((actual.integrated_electron_count-expected.integrated_electron_count).abs() < 1e-10);
        assert!(actual.xc_matrix.iter().zip(&expected.xc_matrix)
            .all(|(a,b)| (a-b).abs() < 1e-11));
    }
}

#[test]
fn gga_on_demand_path_matches_the_cached_path() {
    // A deliberately tiny memory budget forces the on-demand fallback even
    // for this small system, so the two code paths inside `integrate` --
    // cached and recomputed-per-batch -- can be checked against each other
    // directly, not only against finite differences.
    let water = Molecule::new("3
water
O 0.0 0.0 0.0
H 0.0 0.757 0.586
H 0.0 -0.757 0.586
")
        .basis("sto-3g");
    let grid_for_cached = MolecularGrid::build(
        &water,
        &MolecularGridOptions {
            radial_points: 75,
            angular_points: 50,
            ..MolecularGridOptions::default()
        },
    )
    .unwrap();
    let grid_for_on_demand = MolecularGrid::build(
        &water,
        &MolecularGridOptions {
            radial_points: 75,
            angular_points: 50,
            ..MolecularGridOptions::default()
        },
    )
    .unwrap();
    let cached = PreparedGgaXcIntegrator::new(
        &water,
        RhfBasisRepresentation::Cartesian,
        grid_for_cached,
        Pbe,
        256,
    )
    .unwrap();
    let on_demand = PreparedGgaXcIntegrator::new(
        &water,
        RhfBasisRepresentation::Cartesian,
        grid_for_on_demand,
        Pbe,
        1,
    )
    .unwrap();
    assert!(cached.has_cached_ao_values());
    assert!(!on_demand.has_cached_ao_values());

    let density = sample_density(cached.number_of_aos());
    let cached_result = cached.integrate(&density).unwrap();
    let on_demand_result = on_demand.integrate(&density).unwrap();
    // The two budgets choose different batch sizes, so batch partials are
    // summed in a different grouping; unlike the fixed-batching determinism
    // test above, exact equality is not the right expectation here, only
    // agreement far tighter than any physical or SCF convergence tolerance.
    let energy_difference = (cached_result.xc_energy - on_demand_result.xc_energy).abs();
    assert!(
        energy_difference < 1.0e-11,
        "xc_energy differs by {energy_difference:.3e} between cached and on-demand paths"
    );
    let electron_difference = (cached_result.integrated_electron_count
        - on_demand_result.integrated_electron_count)
        .abs();
    assert!(
        electron_difference < 1.0e-11,
        "integrated electron count differs by {electron_difference:.3e}"
    );
    let matrix_difference = (&cached_result.xc_matrix - &on_demand_result.xc_matrix)
        .iter()
        .fold(0.0_f64, |max, &value| max.max(value.abs()));
    assert!(
        matrix_difference < 1.0e-11,
        "xc_matrix differs by up to {matrix_difference:.3e}"
    );
}

#[test]
fn gga_xc_matrix_is_the_density_derivative_of_grid_energy() {
    // This is the required variational-identity gate for a generalized-
    // gradient functional: V_xc must be dE_xc/dP at every entry, not only on
    // the diagonal, because the gradient term couples every AO pair through
    // grad(phi_m phi_n). Both a diagonal and an off-diagonal perturbation are
    // checked so a bug that only affects the cross term is not missed.
    let (integrator, number_of_aos) = water_pbe_integrator();
    let density = sample_density(number_of_aos);
    let result = integrator.integrate(&density).unwrap();

    let step = 1.0e-6;
    let mut checked_off_diagonal = false;
    for row in 0..number_of_aos {
        for column in 0..=row {
            let mut plus = density.clone();
            let mut minus = density.clone();
            if row == column {
                plus[(row, row)] += step;
                minus[(row, row)] -= step;
            } else {
                plus[(row, column)] += step;
                plus[(column, row)] += step;
                minus[(row, column)] -= step;
                minus[(column, row)] -= step;
                checked_off_diagonal = true;
            }
            let plus_energy = integrator.integrate(&plus).unwrap().xc_energy;
            let minus_energy = integrator.integrate(&minus).unwrap().xc_energy;
            let finite_difference = (plus_energy - minus_energy) / (2.0 * step);

            // An off-diagonal perturbation changes both P_rc and P_cr, so the
            // analytic comparison is against the sum of the two matrix
            // entries, which are equal because V_xc is symmetric.
            let analytic = if row == column {
                result.xc_matrix[(row, row)]
            } else {
                result.xc_matrix[(row, column)] + result.xc_matrix[(column, row)]
            };
            assert!(
                (analytic - finite_difference).abs() < 5.0e-7,
                "row={row}, column={column}: analytic={analytic:.10e}, finite difference={finite_difference:.10e}"
            );
        }
    }
    assert!(
        checked_off_diagonal,
        "test must exercise an off-diagonal entry"
    );
}

#[cfg(feature = "libxc")]
#[test]
fn analytical_gga_fxc_action_matches_finite_difference_of_xc_matrix() {
    let water = Molecule::new("3
water
O 0.0 0.0 0.0
H 0.0 0.757 0.586
H 0.0 -0.757 0.586
")
        .basis("sto-3g");
    let grid = MolecularGrid::build(
        &water,
        &MolecularGridOptions {
            radial_points: 75,
            angular_points: 50,
            ..MolecularGridOptions::default()
        },
    )
    .unwrap();
    let integrator = PreparedGgaXcIntegrator::new(
        &water,
        RhfBasisRepresentation::Cartesian,
        grid,
        LibxcGgaPair::new("gga_x_pbe", "gga_c_pbe").unwrap(),
        256,
    )
    .unwrap();
    let density = sample_density(integrator.number_of_aos());
    let direction = Array2::from_shape_fn(density.dim(), |(row, column)| {
        0.02 * (1 + row.min(column) + 2 * row.max(column)) as f64
    });
    let analytical = integrator
        .apply_restricted_kernel(&density, &direction)
        .unwrap();

    // The one-shot kernel above is independent of the grouped packed
    // accumulation used by repeated matrix-free products. Exercise both
    // cached and recomputed AOs, including a partial final batch.
    for memory in [1, 256] {
        let grid = MolecularGrid::build(
            &water,
            &MolecularGridOptions {
                radial_points: 75,
                angular_points: 50,
                ..MolecularGridOptions::default()
            },
        )
        .unwrap();
        let grouped = PreparedGgaXcIntegrator::new_for_response(
            &water,
            RhfBasisRepresentation::Cartesian,
            grid,
            LibxcGgaPair::new("gga_x_pbe", "gga_c_pbe").unwrap(),
            memory,
            density.nrows(),
        )
        .unwrap();
        assert_eq!(grouped.has_cached_ao_values(), memory == 256);
        let action = grouped.prepare_restricted_kernel_action(&density).unwrap();
        let y = action.apply(&direction).unwrap();
        for (&v, &reference) in y.iter().zip(&analytical) {
            assert!((v - reference).abs() < 1e-10, "{v} vs {reference}");
        }
    }

    let step = 1.0e-5;
    let plus_density = &density + &direction.mapv(|value| step * value);
    let minus_density = &density - &direction.mapv(|value| step * value);
    let plus = integrator.integrate(&plus_density).unwrap().xc_matrix;
    let minus = integrator.integrate(&minus_density).unwrap().xc_matrix;
    let finite_difference = (plus - minus) / (2.0 * step);
    let maximum_error = analytical
        .iter()
        .zip(finite_difference.iter())
        .map(|(left, right)| (left - right).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        maximum_error < 2.0e-6,
        "analytical GGA delta Vxc/delta P disagrees with the central finite difference: maximum AO-matrix error={maximum_error:.3e}\nanalytical={analytical:?}\nfinite_difference={finite_difference:?}"
    );
}

#[cfg(feature = "libxc")]
#[test]
fn analytical_unrestricted_gga_fxc_action_matches_spin_xc_finite_difference() {
    let water = Molecule::new("3
water
O 0.0 0.0 0.0
H 0.0 0.757 0.586
H 0.0 -0.757 0.586
")
        .basis("sto-3g");
    let grid = MolecularGrid::build(
        &water,
        &MolecularGridOptions {
            radial_points: 50,
            angular_points: 50,
            ..MolecularGridOptions::default()
        },
    )
    .unwrap();
    let integrator = PreparedGgaXcIntegrator::new(
        &water,
        RhfBasisRepresentation::Cartesian,
        grid,
        LibxcGgaPair::new("gga_x_pbe", "gga_c_pbe").unwrap(),
        256,
    )
    .unwrap();
    let total = sample_density(integrator.number_of_aos());
    let alpha_density = total.mapv(|value| 0.61 * value);
    let beta_density = total.mapv(|value| 0.39 * value);
    let alpha_direction = alpha_density.mapv(|value| 0.037 * value);
    let beta_direction = beta_density.mapv(|value| -0.029 * value);
    let (analytical_alpha, analytical_beta) = integrator
        .apply_unrestricted_kernel(
            &alpha_density,
            &beta_density,
            &alpha_direction,
            &beta_direction,
        )
        .unwrap();

    let step = 1.0e-5;
    let alpha_plus = &alpha_density + &alpha_direction.mapv(|value| step * value);
    let alpha_minus = &alpha_density - &alpha_direction.mapv(|value| step * value);
    let beta_plus = &beta_density + &beta_direction.mapv(|value| step * value);
    let beta_minus = &beta_density - &beta_direction.mapv(|value| step * value);
    let plus = integrator
        .integrate_unrestricted(&alpha_plus, &beta_plus)
        .unwrap();
    let minus = integrator
        .integrate_unrestricted(&alpha_minus, &beta_minus)
        .unwrap();
    let finite_alpha = (plus.alpha_xc_matrix - minus.alpha_xc_matrix) / (2.0 * step);
    let finite_beta = (plus.beta_xc_matrix - minus.beta_xc_matrix) / (2.0 * step);
    let maximum_error = analytical_alpha
        .iter()
        .zip(finite_alpha.iter())
        .chain(analytical_beta.iter().zip(finite_beta.iter()))
        .map(|(left, right)| (left - right).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        maximum_error < 3.0e-6,
        "analytical unrestricted GGA response differs from the spin-XC finite difference by {maximum_error:.3e}"
    );
}

#[cfg(feature = "libxc")]
#[test]
fn unrestricted_gga_occupied_virtual_kernel_matches_ao_direction_oracle() {
    let water = Molecule::new("3
water
O 0.0 0.0 0.0
H 0.0 0.757 0.586
H 0.0 -0.757 0.586
")
        .basis("sto-3g");
    let grid = MolecularGrid::build(
        &water,
        &MolecularGridOptions {
            radial_points: 50,
            angular_points: 50,
            ..MolecularGridOptions::default()
        },
    )
    .unwrap();
    let integrator = PreparedGgaXcIntegrator::new(
        &water,
        RhfBasisRepresentation::Cartesian,
        grid,
        LibxcGgaPair::new("gga_x_pbe", "gga_c_pbe").unwrap(),
        256,
    )
    .unwrap();
    let number_of_aos = integrator.number_of_aos();
    let total = sample_density(number_of_aos);
    let alpha_density = total.mapv(|value| 0.57 * value);
    let beta_density = total.mapv(|value| 0.43 * value);
    let coefficients = |columns: usize, phase: f64| {
        Array2::from_shape_fn((number_of_aos, columns), |(ao, orbital)| {
            0.11 + 0.025 * ao as f64 - 0.041 * orbital as f64
                + 0.037 * (phase + 2.0 * ao as f64 + orbital as f64).sin()
        })
    };
    let alpha_occupied = coefficients(2, 0.2);
    let alpha_virtual = coefficients(2, 0.7);
    let beta_occupied = coefficients(1, 1.1);
    let beta_virtual = coefficients(3, 1.8);
    let alpha_dimension = alpha_occupied.ncols() * alpha_virtual.ncols();
    let beta_dimension = beta_occupied.ncols() * beta_virtual.ncols();
    let dimension = alpha_dimension + beta_dimension;
    let batched = integrator
        .build_unrestricted_ov_kernel_matrix(
            &alpha_density,
            &beta_density,
            alpha_occupied.view(),
            alpha_virtual.view(),
            beta_occupied.view(),
            beta_virtual.view(),
        )
        .unwrap();
    let mut oracle = Array2::<f64>::zeros((dimension, dimension));
    let zero = Array2::<f64>::zeros((number_of_aos, number_of_aos));
    for j in 0..alpha_occupied.ncols() {
        for b in 0..alpha_virtual.ncols() {
            let source = j * alpha_virtual.ncols() + b;
            let direction = Array2::from_shape_fn((number_of_aos, number_of_aos), |(mu, nu)| {
                0.5 * (alpha_occupied[(mu, j)] * alpha_virtual[(nu, b)]
                    + alpha_virtual[(mu, b)] * alpha_occupied[(nu, j)])
            });
            let (alpha_response, beta_response) = integrator
                .apply_unrestricted_kernel(&alpha_density, &beta_density, &direction, &zero)
                .unwrap();
            let alpha_projected = alpha_occupied.t().dot(&alpha_response.dot(&alpha_virtual));
            let beta_projected = beta_occupied.t().dot(&beta_response.dot(&beta_virtual));
            for i in 0..alpha_occupied.ncols() {
                for a in 0..alpha_virtual.ncols() {
                    oracle[(i * alpha_virtual.ncols() + a, source)] = alpha_projected[(i, a)];
                }
            }
            for i in 0..beta_occupied.ncols() {
                for a in 0..beta_virtual.ncols() {
                    oracle[(alpha_dimension + i * beta_virtual.ncols() + a, source)] =
                        beta_projected[(i, a)];
                }
            }
        }
    }
    for j in 0..beta_occupied.ncols() {
        for b in 0..beta_virtual.ncols() {
            let source = alpha_dimension + j * beta_virtual.ncols() + b;
            let direction = Array2::from_shape_fn((number_of_aos, number_of_aos), |(mu, nu)| {
                0.5 * (beta_occupied[(mu, j)] * beta_virtual[(nu, b)]
                    + beta_virtual[(mu, b)] * beta_occupied[(nu, j)])
            });
            let (alpha_response, beta_response) = integrator
                .apply_unrestricted_kernel(&alpha_density, &beta_density, &zero, &direction)
                .unwrap();
            let alpha_projected = alpha_occupied.t().dot(&alpha_response.dot(&alpha_virtual));
            let beta_projected = beta_occupied.t().dot(&beta_response.dot(&beta_virtual));
            for i in 0..alpha_occupied.ncols() {
                for a in 0..alpha_virtual.ncols() {
                    oracle[(i * alpha_virtual.ncols() + a, source)] = alpha_projected[(i, a)];
                }
            }
            for i in 0..beta_occupied.ncols() {
                for a in 0..beta_virtual.ncols() {
                    oracle[(alpha_dimension + i * beta_virtual.ncols() + a, source)] =
                        beta_projected[(i, a)];
                }
            }
        }
    }
    let maximum_error = batched
        .iter()
        .zip(oracle.iter())
        .map(|(left, right)| (left - right).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        maximum_error < 3.0e-10,
        "batched unrestricted GGA kernel differs from its AO oracle by {maximum_error:.3e}"
    );
}

#[cfg(feature = "libxc")]
#[test]
fn polarized_gga_closed_shell_projection_recovers_restricted_singlet_kernel() {
    let water = Molecule::new("3
water
O 0.0 0.0 0.0
H 0.0 0.757 0.586
H 0.0 -0.757 0.586
")
        .basis("sto-3g");
    let grid = MolecularGrid::build(
        &water,
        &MolecularGridOptions {
            radial_points: 50,
            angular_points: 50,
            ..MolecularGridOptions::default()
        },
    )
    .unwrap();
    let integrator = PreparedGgaXcIntegrator::new(
        &water,
        RhfBasisRepresentation::Cartesian,
        grid,
        LibxcGgaPair::new("gga_x_pbe", "gga_c_pbe").unwrap(),
        256,
    )
    .unwrap();
    let number_of_aos = integrator.number_of_aos();
    let density = sample_density(number_of_aos);
    let occupied = Array2::from_shape_fn((number_of_aos, 2), |(ao, orbital)| {
        0.13 + 0.04 * ao as f64 - 0.07 * orbital as f64 + 0.03 * ((2 * ao + orbital) as f64).sin()
    });
    let virtuals = Array2::from_shape_fn((number_of_aos, 3), |(ao, orbital)| {
        -0.11 + 0.02 * ao as f64 + 0.05 * orbital as f64 + 0.04 * ((ao + 3 * orbital) as f64).cos()
    });
    let restricted = integrator
        .build_closed_shell_ov_kernel_matrix(&density, occupied.view(), virtuals.view())
        .unwrap();
    let (projected_singlet, projected_triplet) = integrator
        .build_closed_shell_spin_ov_kernel_matrices(&density, occupied.view(), virtuals.view())
        .unwrap();
    let maximum_error = restricted
        .iter()
        .zip(projected_singlet.iter())
        .map(|(left, right)| (left - right).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        maximum_error < 3.0e-10,
        "polarized GGA singlet projection differs from the restricted kernel by {maximum_error:.3e}"
    );
    assert!(projected_triplet.iter().all(|value| value.is_finite()));
    for row in 0..projected_triplet.nrows() {
        for column in 0..row {
            assert!(
                (projected_triplet[(row, column)] - projected_triplet[(column, row)]).abs()
                    < 2.0e-12
            );
        }
    }
}

#[cfg(feature = "libxc")]
#[test]
fn batched_gga_occupied_virtual_kernel_matches_ao_direction_oracle() {
    let water = Molecule::new("3
water
O 0.0 0.0 0.0
H 0.0 0.757 0.586
H 0.0 -0.757 0.586
")
        .basis("sto-3g");
    let grid = MolecularGrid::build(
        &water,
        &MolecularGridOptions {
            radial_points: 75,
            angular_points: 50,
            ..MolecularGridOptions::default()
        },
    )
    .unwrap();
    let integrator = PreparedGgaXcIntegrator::new(
        &water,
        RhfBasisRepresentation::Cartesian,
        grid,
        LibxcGgaPair::new("gga_x_pbe", "gga_c_pbe").unwrap(),
        256,
    )
    .unwrap();
    let number_of_aos = integrator.number_of_aos();
    let density = sample_density(number_of_aos);
    let occupied = Array2::from_shape_fn((number_of_aos, 2), |(ao, orbital)| {
        0.13 + 0.04 * ao as f64 - 0.07 * orbital as f64 + 0.03 * ((2 * ao + orbital) as f64).sin()
    });
    let virtuals = Array2::from_shape_fn((number_of_aos, 3), |(ao, orbital)| {
        -0.11 + 0.02 * ao as f64 + 0.05 * orbital as f64 + 0.04 * ((ao + 3 * orbital) as f64).cos()
    });

    let batched = integrator
        .build_closed_shell_ov_kernel_matrix(&density, occupied.view(), virtuals.view())
        .unwrap();
    let oracle = integrator
        .build_closed_shell_ov_kernel_matrix_oracle(&density, occupied.view(), virtuals.view())
        .unwrap();
    let maximum_error = batched
        .iter()
        .zip(oracle.iter())
        .map(|(left, right)| (left - right).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        maximum_error < 2.0e-10,
        "batched GGA occupied-virtual kernel differs from the AO-direction oracle by {maximum_error:.3e}\nbatched={batched:?}\noracle={oracle:?}"
    );
}

/// The factorized unrestricted kernel (signed rank-k updates of the 8x8
/// point matrices) against the four-GEMM-blocks construction, on a genuinely
/// open shell: different alpha and beta densities and different alpha/beta
/// occupied and virtual counts, so every spin block is rectangular.
#[cfg(feature = "libxc")]
#[test]
fn factorized_unrestricted_gga_kernel_matches_the_gemm_oracle() {
    let water = Molecule::new("3
water
O 0.0 0.0 0.0
H 0.0 0.757 0.586
H 0.0 -0.757 0.586
")
        .basis("sto-3g");
    let grid = MolecularGrid::build(
        &water,
        &MolecularGridOptions {
            radial_points: 75,
            angular_points: 50,
            ..MolecularGridOptions::default()
        },
    )
    .unwrap();
    let integrator = PreparedGgaXcIntegrator::new(
        &water,
        RhfBasisRepresentation::Cartesian,
        grid,
        LibxcGgaPair::new("gga_x_pbe", "gga_c_pbe").unwrap(),
        256,
    )
    .unwrap();
    let number_of_aos = integrator.number_of_aos();
    let alpha_density = sample_density(number_of_aos);
    let beta_density = alpha_density.mapv(|value| 0.6 * value);
    let orbitals = |count: usize, shift: f64| {
        Array2::from_shape_fn((number_of_aos, count), |(ao, orbital)| {
            shift + 0.04 * ao as f64 - 0.07 * orbital as f64 + 0.03 * ((2 * ao + 3 * orbital) as f64).sin()
        })
    };
    let (alpha_occupied, alpha_virtual) = (orbitals(2, 0.13), orbitals(3, -0.11));
    let (beta_occupied, beta_virtual) = (orbitals(1, 0.09), orbitals(4, -0.05));
    let views = (
        alpha_occupied.view(),
        alpha_virtual.view(),
        beta_occupied.view(),
        beta_virtual.view(),
    );
    let factorized = integrator
        .build_unrestricted_ov_kernel_matrix(&alpha_density, &beta_density, views.0, views.1, views.2, views.3)
        .unwrap();
    let oracle = integrator
        .build_unrestricted_ov_kernel_matrix_oracle(&alpha_density, &beta_density, views.0, views.1, views.2, views.3)
        .unwrap();
    assert_eq!(factorized.dim(), (2 * 3 + 4, 2 * 3 + 4));
    let scale = oracle.iter().fold(0.0_f64, |m, &v| m.max(v.abs()));
    let maximum_error = factorized
        .iter()
        .zip(oracle.iter())
        .map(|(left, right)| (left - right).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        maximum_error < 1.0e-10 * scale.max(1.0),
        "factorized unrestricted GGA kernel differs from the GEMM oracle by {maximum_error:.3e} (scale {scale:.3e})"
    );
}

#[test]
fn parallel_gga_integration_matches_the_one_worker_path() {
    // Grid batches are reduced in ascending grid order regardless of which
    // worker finishes first, so a multi-worker run must reproduce the serial
    // result bit for bit, not merely to within a tolerance. Anything looser
    // would mean the reduction order had become thread-dependent.
    let run = |workers: usize| {
        let pool = ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .expect("a Rayon pool for the GGA determinism test");
        pool.install(|| {
            let (integrator, number_of_aos) = water_pbe_integrator();
            let density = sample_density(number_of_aos);
            let result = integrator.integrate(&density).unwrap();
            (
                result.xc_energy,
                result.integrated_electron_count,
                result.xc_matrix,
            )
        })
    };

    let (serial_energy, serial_electrons, serial_matrix) = run(1);
    for workers in [2, 4] {
        let (energy, electrons, matrix) = run(workers);
        assert_eq!(
            energy, serial_energy,
            "xc_energy differs at {workers} workers"
        );
        assert_eq!(
            electrons, serial_electrons,
            "electron count differs at {workers} workers"
        );
        assert_eq!(
            matrix, serial_matrix,
            "xc_matrix differs at {workers} workers"
        );
    }
}

#[test]
fn unrestricted_gga_integrator_has_the_exact_closed_shell_limit() {
    let (integrator, number_of_aos) = water_pbe_integrator();
    let total_density = sample_density(number_of_aos);
    let spin_density = &total_density * 0.5;
    let restricted = integrator.integrate(&total_density).unwrap();
    let unrestricted = integrator
        .integrate_unrestricted(&spin_density, &spin_density)
        .unwrap();
    assert!((unrestricted.xc_energy - restricted.xc_energy).abs() < 2.0e-11);
    assert!(
        (unrestricted.integrated_alpha_electrons + unrestricted.integrated_beta_electrons
            - restricted.integrated_electron_count)
            .abs()
            < 2.0e-11
    );
    for spin_matrix in [&unrestricted.alpha_xc_matrix, &unrestricted.beta_xc_matrix] {
        let difference = (spin_matrix - &restricted.xc_matrix)
            .iter()
            .fold(0.0_f64, |worst, value| worst.max(value.abs()));
        assert!(
            difference < 2.0e-10,
            "XC matrix differs by {difference:.3e}"
        );
    }
}

/// Timing of the unrestricted kernel, factorized against the GEMM oracle, on a
/// real radical: isoprene-OH (15 atoms, doublet), UKS PBE0/def2-SVP orbitals,
/// the default grid. Ignored: run alone in release with
/// `cargo test --release -- --ignored unrestricted_gga_kernel_timing`.
#[cfg(feature = "libxc")]
#[test]
#[ignore = "timing; run alone in release"]
fn unrestricted_gga_kernel_timing_on_a_radical() {
    use super::functionals::LibxcHybridGga;
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/validation/fixtures/isoprene_oh.xyz");
    let xyz = std::fs::read_to_string(path).expect("isoprene_oh.xyz");
    let mut molecule = Molecule::new(&xyz).charge(0).multi(2).basis("def2-svp");
    let options = super::RksOptions { verbosity: 0, ..super::RksOptions::default() };
    let uks = molecule.density_functional_unrestricted_libxc(&options, "hyb_gga_xc_pbeh").expect("UKS PBE0");
    let grid = MolecularGrid::build(&molecule, &MolecularGridOptions::default()).expect("grid");
    let points = grid.len();
    let integrator = PreparedGgaXcIntegrator::new(
        &molecule,
        uks.basis_representation,
        grid,
        LibxcHybridGga::new("hyb_gga_xc_pbeh").expect("PBE0"),
        8000,
    )
    .expect("integrator");
    let split = |orbitals: &Array2<f64>, occupied: usize| {
        (
            orbitals.slice(ndarray::s![.., ..occupied]).to_owned(),
            orbitals.slice(ndarray::s![.., occupied..]).to_owned(),
        )
    };
    let (ao, av) = split(&uks.alpha_molecular_orbitals, uks.alpha_electrons);
    let (bo, bv) = split(&uks.beta_molecular_orbitals, uks.beta_electrons);
    let dimension = ao.ncols() * av.ncols() + bo.ncols() * bv.ncols();

    let start = std::time::Instant::now();
    let factorized = integrator
        .build_unrestricted_ov_kernel_matrix(&uks.alpha_density, &uks.beta_density, ao.view(), av.view(), bo.view(), bv.view())
        .expect("factorized");
    let factorized_seconds = start.elapsed().as_secs_f64();
    let start = std::time::Instant::now();
    let oracle = integrator
        .build_unrestricted_ov_kernel_matrix_oracle(&uks.alpha_density, &uks.beta_density, ao.view(), av.view(), bo.view(), bv.view())
        .expect("oracle");
    let oracle_seconds = start.elapsed().as_secs_f64();
    let scale = oracle.iter().fold(0.0_f64, |m, &v| m.max(v.abs()));
    let difference = factorized.iter().zip(oracle.iter()).map(|(a, b)| (a - b).abs()).fold(0.0_f64, f64::max);
    println!(
        "  isoprene-OH UKS PBE0/def2-SVP: {dimension} configurations, {points} grid points: \
         factorized {factorized_seconds:.2} s, GEMM oracle {oracle_seconds:.2} s ({:.1}x), max difference {difference:.2e} (scale {scale:.2e})",
        oracle_seconds / factorized_seconds
    );
    assert!(difference < 1.0e-10 * scale.max(1.0));
}
