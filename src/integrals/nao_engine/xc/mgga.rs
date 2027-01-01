//! Tau-dependent meta-GGA exchange-correlation on the NAO grid, closed shell.
//!
//! Adds the kinetic-energy density to the GGA descriptors,
//!
//! ```text
//! tau_total = 1/2 sum_(mu nu) D_(mu nu) grad phi_mu . grad phi_nu,
//! ```
//!
//! which for a closed-shell density with occupation two is exactly
//! `tau_alpha + tau_beta`. Its Fock contribution follows from
//! `d tau_alpha / d D_(mu nu) = 1/4 grad phi_mu . grad phi_nu`, giving
//!
//! ```text
//! V_(mu nu) += int 1/2 v_tau grad phi_mu . grad phi_nu,
//! ```
//!
//! with `v_tau = 1/2 (v_tau_alpha + v_tau_beta)`. That matches the Gaussian
//! meta-GGA integrator's convention exactly, which is what lets the two
//! engines be compared against each other at all.

use ndarray::{Array2, ArrayView2};

use crate::correlation::dft::functionals::{MggaFunctional, MggaOutput};

use super::super::eval::evaluate_batch;
use super::super::tolerances::NaoTolerances;
use super::super::{NaoBasis, NaoGrid};
use super::density::batch_density;

/// Exchange-correlation energy, matrix, and integrated electron count.
#[derive(Clone, Debug)]
pub struct MggaXcResult {
    pub energy: f64,
    pub matrix: Array2<f64>,
    pub integrated_electrons: f64,
}

/// Assembles `E_xc` and `V_xc` for a closed-shell density with a meta-GGA.
pub fn mgga_exchange_correlation<F: MggaFunctional>(
    basis: &NaoBasis,
    grid: &NaoGrid,
    density_matrix: ArrayView2<'_, f64>,
    functional: &F,
    tolerances: &NaoTolerances,
) -> MggaXcResult {
    let orbital_count = basis.orbital_count();
    let mut matrix = Array2::<f64>::zeros((orbital_count, orbital_count));
    let mut energy = 0.0;
    let mut integrated_electrons = 0.0;

    for batch in grid.batches() {
        let points = &grid.points()[batch.start..batch.end];
        let weights = &grid.weights()[batch.start..batch.end];
        let values = evaluate_batch(basis, points, batch, tolerances.orbital_value, true);
        let active = values.orbital_count();
        if active == 0 {
            continue;
        }
        let point_count = values.point_count;
        let density = batch_density(&values, density_matrix, true);

        // projected[beta][u][p] = sum_v D_uv d_beta phi_v
        let mut projected: [Vec<f64>; 3] = std::array::from_fn(|_| vec![0.0; active * point_count]);
        for beta in 0..3 {
            for left in 0..active {
                let global_left = values.active_orbitals[left];
                let start = left * point_count;
                for right in 0..active {
                    let coefficient = density_matrix[(global_left, values.active_orbitals[right])];
                    if coefficient == 0.0 {
                        continue;
                    }
                    let row = values.gradient_column(beta, right);
                    let out = &mut projected[beta][start..start + point_count];
                    for point in 0..point_count {
                        out[point] += coefficient * row[point];
                    }
                }
            }
        }

        let mut sigma = vec![0.0; point_count];
        let mut tau = vec![0.0; point_count];
        for point in 0..point_count {
            for axis in 0..3 {
                sigma[point] += density.gradient[axis][point] * density.gradient[axis][point];
            }
            let mut kinetic = 0.0;
            for beta in 0..3 {
                for column in 0..active {
                    kinetic += values.gradient_column(beta, column)[point]
                        * projected[beta][column * point_count + point];
                }
            }
            tau[point] = 0.5 * kinetic;
        }

        let mut outputs = vec![MggaOutput::default(); point_count];
        functional.evaluate_restricted_batch(&density.density, &sigma, &tau, &mut outputs);

        let mut weighted_potential = vec![0.0; point_count];
        let mut gradient_coefficient = vec![0.0; point_count];
        let mut tau_coefficient = vec![0.0; point_count];
        for point in 0..point_count {
            let output = outputs[point];
            energy += weights[point] * output.energy_density;
            integrated_electrons += weights[point] * density.density[point];
            weighted_potential[point] =
                weights[point] * 0.5 * (output.potential_alpha + output.potential_beta);
            gradient_coefficient[point] = weights[point]
                * 0.5
                * (output.potential_sigma_aa
                    + output.potential_sigma_ab
                    + output.potential_sigma_bb);
            tau_coefficient[point] = weights[point] * 0.5 * output.restricted_tau_potential();
        }

        // grad rho . grad phi_i
        let mut density_projected = vec![0.0; active * point_count];
        for column in 0..active {
            let start = column * point_count;
            for axis in 0..3 {
                let row = values.gradient_column(axis, column);
                let field = &density.gradient[axis];
                for point in 0..point_count {
                    density_projected[start + point] += field[point] * row[point];
                }
            }
        }

        for left in 0..active {
            let left_row = values.column(left);
            let global_left = values.active_orbitals[left];
            for right in 0..=left {
                let right_row = values.column(right);
                let mut sum = 0.0;
                for point in 0..point_count {
                    sum += weighted_potential[point] * left_row[point] * right_row[point]
                        + gradient_coefficient[point]
                            * (density_projected[left * point_count + point] * right_row[point]
                                + left_row[point] * density_projected[right * point_count + point]);
                }
                // tau term: 1/2 v_tau grad phi_u . grad phi_v
                for axis in 0..3 {
                    let left_gradient = values.gradient_column(axis, left);
                    let right_gradient = values.gradient_column(axis, right);
                    for point in 0..point_count {
                        sum +=
                            tau_coefficient[point] * left_gradient[point] * right_gradient[point];
                    }
                }
                let global_right = values.active_orbitals[right];
                matrix[(global_left, global_right)] += sum;
                if global_left != global_right {
                    matrix[(global_right, global_left)] += sum;
                }
            }
        }
    }

    MggaXcResult {
        energy,
        matrix,
        integrated_electrons,
    }
}
