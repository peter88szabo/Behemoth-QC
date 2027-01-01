//! Variational regression tests for the tau-meta-GGA molecular integrator.

use ndarray::Array2;

use crate::hamiltonian::hartree_fock::RhfBasisRepresentation;
use crate::molecule::Molecule;

use super::functionals::{MggaFunctional, MggaOutput};
use super::{GridPruning, MolecularGrid, MolecularGridOptions, PreparedMggaXcIntegrator};

/// A deliberately simple functional that activates rho, sigma, and tau at
/// once. Its exact derivatives make factor-of-two errors in any descriptor
/// visible without depending on a particular LibXC parametrization.
#[derive(Clone, Copy, Debug)]
struct LinearMgga;

impl MggaFunctional for LinearMgga {
    fn name(&self) -> &'static str {
        "LINEAR-MGGA-TEST"
    }

    fn evaluate(
        &self,
        rho_alpha: f64,
        rho_beta: f64,
        sigma_aa: f64,
        sigma_ab: f64,
        sigma_bb: f64,
        tau_alpha: f64,
        tau_beta: f64,
    ) -> MggaOutput {
        const RHO_FACTOR: f64 = -0.37;
        const SIGMA_FACTOR: f64 = 0.19;
        const TAU_FACTOR: f64 = 0.43;
        MggaOutput {
            energy_density: RHO_FACTOR * (rho_alpha + rho_beta)
                + SIGMA_FACTOR * (sigma_aa + 2.0 * sigma_ab + sigma_bb)
                + TAU_FACTOR * (tau_alpha + tau_beta),
            potential_alpha: RHO_FACTOR,
            potential_beta: RHO_FACTOR,
            potential_sigma_aa: SIGMA_FACTOR,
            potential_sigma_ab: 2.0 * SIGMA_FACTOR,
            potential_sigma_bb: SIGMA_FACTOR,
            potential_tau_alpha: TAU_FACTOR,
            potential_tau_beta: TAU_FACTOR,
        }
    }
}

fn water_integrator() -> PreparedMggaXcIntegrator<LinearMgga> {
    let water = Molecule::new(
        "3
water
O 0.0 0.0 0.0
H 0.0 0.757 0.586
H 0.0 -0.757 0.586
",
    )
    .basis("sto-3g");
    let grid = MolecularGrid::build(
        &water,
        &MolecularGridOptions {
            radial_points: 20,
            angular_points: 26,
            pruning: GridPruning::None,
            weight_cutoff: 0.0,
            ..MolecularGridOptions::default()
        },
    )
    .unwrap();
    PreparedMggaXcIntegrator::new(
        &water,
        RhfBasisRepresentation::Cartesian,
        grid,
        LinearMgga,
        128,
    )
    .unwrap()
}

#[test]
fn mgga_xc_matrix_is_the_density_derivative_of_grid_energy() {
    let integrator = water_integrator();
    let number_of_aos = integrator.number_of_aos();
    let density = Array2::from_diag_elem(number_of_aos, 1.0);
    let result = integrator.integrate(&density).unwrap();
    // The coarse test grid makes the sigma contribution large, so a 1e-5
    // perturbation avoids subtraction noise while remaining deep in the
    // central finite-difference regime.
    let step = 1.0e-5;

    for (row, column) in [(0, 0), (1, 0)] {
        let mut plus = density.clone();
        let mut minus = density.clone();
        plus[(row, column)] += step;
        minus[(row, column)] -= step;
        if row != column {
            plus[(column, row)] += step;
            minus[(column, row)] -= step;
        }
        let finite_difference = (integrator.integrate(&plus).unwrap().xc_energy
            - integrator.integrate(&minus).unwrap().xc_energy)
            / (2.0 * step);
        let analytic = if row == column {
            result.xc_matrix[(row, row)]
        } else {
            result.xc_matrix[(row, column)] + result.xc_matrix[(column, row)]
        };
        assert!(
            (analytic - finite_difference).abs() < 2.0e-7,
            "({row},{column}): analytic={analytic:.12e}, finite difference={finite_difference:.12e}"
        );
    }
    let asymmetry = (&result.xc_matrix - &result.xc_matrix.t())
        .iter()
        .fold(0.0_f64, |worst, value| worst.max(value.abs()));
    assert!(
        asymmetry < 1.0e-14,
        "meta-GGA XC matrix asymmetry is {asymmetry:.3e}"
    );
}

#[test]
fn occupied_orbital_and_density_matrix_descriptor_paths_agree() {
    let integrator = water_integrator();
    let number_of_aos = integrator.number_of_aos();
    let occupied = 3;
    let coefficients = Array2::from_shape_fn((number_of_aos, occupied), |(ao, orbital)| {
        0.21 + 0.037 * ao as f64 - 0.019 * orbital as f64
            + 0.011 * ((2 * ao + orbital) as f64).sin()
    });
    let density = 2.0 * coefficients.dot(&coefficients.t());
    let matrix_path = integrator.integrate(&density).unwrap();
    let orbital_path = integrator
        .integrate_with_orbitals(&density, &coefficients, occupied)
        .unwrap();

    assert!((matrix_path.xc_energy - orbital_path.xc_energy).abs() < 2.0e-11);
    assert!(
        (matrix_path.integrated_electron_count - orbital_path.integrated_electron_count).abs()
            < 2.0e-11
    );
    let matrix_difference = (&matrix_path.xc_matrix - &orbital_path.xc_matrix)
        .iter()
        .fold(0.0_f64, |worst, value| worst.max(value.abs()));
    assert!(
        matrix_difference < 2.0e-11,
        "descriptor paths produce XC matrices differing by {matrix_difference:.3e}"
    );
}

#[test]
fn unrestricted_mgga_matrices_are_independent_spin_density_derivatives() {
    let integrator = water_integrator();
    let number_of_aos = integrator.number_of_aos();
    let alpha_density = Array2::from_diag_elem(number_of_aos, 0.73);
    let beta_density = Array2::from_diag_elem(number_of_aos, 0.41);
    let result = integrator
        .integrate_unrestricted(&alpha_density, &beta_density)
        .unwrap();
    let step = 1.0e-5;

    for (spin, row, column) in [
        ("alpha", 0, 0),
        ("alpha", 1, 0),
        ("beta", 2, 2),
        ("beta", 2, 0),
    ] {
        let mut alpha_plus = alpha_density.clone();
        let mut alpha_minus = alpha_density.clone();
        let mut beta_plus = beta_density.clone();
        let mut beta_minus = beta_density.clone();
        let (plus, minus) = if spin == "alpha" {
            (&mut alpha_plus, &mut alpha_minus)
        } else {
            (&mut beta_plus, &mut beta_minus)
        };
        plus[(row, column)] += step;
        minus[(row, column)] -= step;
        if row != column {
            plus[(column, row)] += step;
            minus[(column, row)] -= step;
        }
        let plus_energy = integrator
            .integrate_unrestricted(&alpha_plus, &beta_plus)
            .unwrap()
            .xc_energy;
        let minus_energy = integrator
            .integrate_unrestricted(&alpha_minus, &beta_minus)
            .unwrap()
            .xc_energy;
        let finite_difference = (plus_energy - minus_energy) / (2.0 * step);
        let matrix = if spin == "alpha" {
            &result.alpha_xc_matrix
        } else {
            &result.beta_xc_matrix
        };
        let analytic = if row == column {
            matrix[(row, row)]
        } else {
            matrix[(row, column)] + matrix[(column, row)]
        };
        assert!(
            (analytic - finite_difference).abs() < 2.0e-7,
            "{spin} ({row},{column}): analytic={analytic:.12e}, finite difference={finite_difference:.12e}"
        );
    }
}

#[test]
fn unrestricted_occupied_orbital_and_density_paths_agree() {
    let integrator = water_integrator();
    let number_of_aos = integrator.number_of_aos();
    let alpha_occupied = 3;
    let beta_occupied = 2;
    let alpha_orbitals = Array2::from_shape_fn((number_of_aos, alpha_occupied), |(ao, orbital)| {
        0.17 + 0.031 * ao as f64 - 0.023 * orbital as f64
            + 0.009 * ((3 * ao + orbital) as f64).sin()
    });
    let beta_orbitals = Array2::from_shape_fn((number_of_aos, beta_occupied), |(ao, orbital)| {
        0.13 - 0.019 * ao as f64
            + 0.027 * orbital as f64
            + 0.007 * ((ao + 2 * orbital) as f64).cos()
    });
    let alpha_density = alpha_orbitals.dot(&alpha_orbitals.t());
    let beta_density = beta_orbitals.dot(&beta_orbitals.t());
    let matrix_path = integrator
        .integrate_unrestricted(&alpha_density, &beta_density)
        .unwrap();
    let orbital_path = integrator
        .integrate_unrestricted_with_orbitals(
            &alpha_density,
            &beta_density,
            &alpha_orbitals,
            alpha_occupied,
            &beta_orbitals,
            beta_occupied,
        )
        .unwrap();

    assert!((matrix_path.xc_energy - orbital_path.xc_energy).abs() < 2.0e-11);
    assert!(
        (matrix_path.integrated_alpha_electrons - orbital_path.integrated_alpha_electrons).abs()
            < 2.0e-11
    );
    assert!(
        (matrix_path.integrated_beta_electrons - orbital_path.integrated_beta_electrons).abs()
            < 2.0e-11
    );
    for (label, matrix, orbital) in [
        (
            "alpha",
            &matrix_path.alpha_xc_matrix,
            &orbital_path.alpha_xc_matrix,
        ),
        (
            "beta",
            &matrix_path.beta_xc_matrix,
            &orbital_path.beta_xc_matrix,
        ),
    ] {
        let difference = (matrix - orbital)
            .iter()
            .fold(0.0_f64, |worst, value| worst.max(value.abs()));
        assert!(
            difference < 2.0e-11,
            "{label} descriptor paths differ by {difference:.3e}"
        );
    }
}

#[test]
fn closed_shell_unrestricted_mgga_reduces_to_restricted_mgga() {
    let integrator = water_integrator();
    let number_of_aos = integrator.number_of_aos();
    let one_spin = Array2::from_shape_fn((number_of_aos, number_of_aos), |(row, column)| {
        if row == column {
            0.61
        } else {
            0.017
        }
    });
    let restricted = integrator.integrate(&(2.0 * &one_spin)).unwrap();
    let unrestricted = integrator
        .integrate_unrestricted(&one_spin, &one_spin)
        .unwrap();

    assert!((restricted.xc_energy - unrestricted.xc_energy).abs() < 2.0e-11);
    assert!(
        (restricted.integrated_electron_count
            - unrestricted.integrated_alpha_electrons
            - unrestricted.integrated_beta_electrons)
            .abs()
            < 2.0e-11
    );
    for (label, matrix) in [
        ("alpha", &unrestricted.alpha_xc_matrix),
        ("beta", &unrestricted.beta_xc_matrix),
    ] {
        let difference = (&restricted.xc_matrix - matrix)
            .iter()
            .fold(0.0_f64, |worst, value| worst.max(value.abs()));
        assert!(
            difference < 2.0e-11,
            "closed-shell {label} XC matrix differs from RKS by {difference:.3e}"
        );
    }
}
