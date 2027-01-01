//! Nuclear gradient of the spin-polarized exchange-correlation energy.
//!
//! Same three motions as the restricted case -- quadrature weight, basis
//! centers, and grid points -- but each spin density responds independently,
//! and the GGA term now couples them through `sigma_ab`.
//!
//! Writing `P^s_u = (D_s phi)_u` and `Q^s_(beta,u) = sum_v D^s_uv d_beta
//! phi_v`, the derivative of each spin density and of its gradient is
//!
//! ```text
//! d rho_s / d R_(C alpha)      = delta_(C,H) d_alpha rho_s
//!                                - 2 sum_(u on C) (d_alpha phi_u) P^s_u
//! d (d_beta rho_s) / d R_(C a) = 2 [ delta_(C,H) sum_(all u) T^s
//!                                    - sum_(u on C) T^s ]_(a beta)
//! T^s_(a beta, u) = (d_a d_beta phi_u) P^s_u + (d_a phi_u) Q^s_(beta,u).
//! ```
//!
//! The energy responds through `rho_a`, `rho_b`, and the three gradient
//! invariants, so the sigma channel contracts `A_s` -- the same combination
//! the potential uses -- against `d(grad rho_s)/dR`.

use ndarray::{Array2, ArrayView2};

use crate::correlation::dft::functionals::{
    GgaFunctional, GgaOutput, LdaFunctional, LdaOutput, MggaFunctional, MggaOutput,
};

use super::super::eval::{evaluate_batch, evaluate_batch_to_order, DerivativeOrder};
use super::super::grid::partition_derivative::partition_derivative;
use super::super::tolerances::NaoTolerances;
use super::super::{NaoBasis, NaoGrid};
use super::density::batch_density;

#[inline]
fn hessian_slot(a: usize, b: usize) -> usize {
    match (a.min(b), a.max(b)) {
        (0, 0) => 0,
        (1, 1) => 1,
        (2, 2) => 2,
        (0, 1) => 3,
        (0, 2) => 4,
        _ => 5,
    }
}

/// `dE_xc/dR` for a spin-polarized LDA, shaped `(atoms, 3)`.
pub fn uks_lda_xc_gradient<F: LdaFunctional>(
    basis: &NaoBasis,
    grid: &NaoGrid,
    centers: &[[f64; 3]],
    alpha_density: ArrayView2<'_, f64>,
    beta_density: ArrayView2<'_, f64>,
    functional: &F,
    tolerances: &NaoTolerances,
) -> Array2<f64> {
    let atom_count = centers.len();
    let mut gradient = Array2::<f64>::zeros((atom_count, 3));
    let atom_of_orbital = basis.atom_of_orbital();

    for batch in grid.batches() {
        let points = &grid.points()[batch.start..batch.end];
        let weights = &grid.weights()[batch.start..batch.end];
        let raw_weights = &grid.raw_weights()[batch.start..batch.end];
        let parents = &grid.parent_atom()[batch.start..batch.end];
        let values = evaluate_batch(basis, points, batch, tolerances.orbital_value, true);
        let active = values.orbital_count();
        if active == 0 {
            continue;
        }
        let point_count = values.point_count;
        let up = batch_density(&values, alpha_density, true);
        let down = batch_density(&values, beta_density, true);

        let mut outputs = vec![LdaOutput::default(); point_count];
        functional.evaluate_batch(&up.density, &down.density, &mut outputs);

        for point in 0..point_count {
            let parent = parents[point] as usize;
            let weight = weights[point];
            let output = outputs[point];

            if output.energy_density != 0.0 {
                let partition = partition_derivative(centers, points[point], parent);
                let scale = raw_weights[point] * output.energy_density;
                for atom in 0..atom_count {
                    for alpha in 0..3 {
                        gradient[(atom, alpha)] +=
                            scale * partition.derivative(parent, atom, alpha);
                    }
                }
            }

            for (channel, potential) in [
                (&up, output.potential_alpha),
                (&down, output.potential_beta),
            ] {
                if potential == 0.0 {
                    continue;
                }
                for column in 0..active {
                    let global = values.active_orbitals[column];
                    let atom = atom_of_orbital[global];
                    let contracted = channel.contracted[column * point_count + point];
                    if contracted == 0.0 {
                        continue;
                    }
                    for alpha in 0..3 {
                        let derivative = values.gradient_column(alpha, column)[point];
                        gradient[(atom, alpha)] -=
                            2.0 * weight * potential * derivative * contracted;
                    }
                }
                for alpha in 0..3 {
                    gradient[(parent, alpha)] +=
                        weight * potential * channel.gradient[alpha][point];
                }
            }
        }
    }

    gradient
}

/// `dE_xc/dR` for a spin-polarized GGA, shaped `(atoms, 3)`.
pub fn uks_gga_xc_gradient<F: GgaFunctional>(
    basis: &NaoBasis,
    grid: &NaoGrid,
    centers: &[[f64; 3]],
    alpha_density: ArrayView2<'_, f64>,
    beta_density: ArrayView2<'_, f64>,
    functional: &F,
    tolerances: &NaoTolerances,
) -> Array2<f64> {
    let atom_count = centers.len();
    let mut gradient = Array2::<f64>::zeros((atom_count, 3));
    let atom_of_orbital = basis.atom_of_orbital();

    for batch in grid.batches() {
        let points = &grid.points()[batch.start..batch.end];
        let weights = &grid.weights()[batch.start..batch.end];
        let raw_weights = &grid.raw_weights()[batch.start..batch.end];
        let parents = &grid.parent_atom()[batch.start..batch.end];
        let values = evaluate_batch_to_order(
            basis,
            points,
            batch,
            tolerances.orbital_value,
            DerivativeOrder::Hessian,
        );
        let active = values.orbital_count();
        if active == 0 {
            continue;
        }
        let point_count = values.point_count;
        let up = batch_density(&values, alpha_density, true);
        let down = batch_density(&values, beta_density, true);

        // Q^s[beta][u][p]
        let mut projected_up: [Vec<f64>; 3] =
            std::array::from_fn(|_| vec![0.0; active * point_count]);
        let mut projected_down: [Vec<f64>; 3] =
            std::array::from_fn(|_| vec![0.0; active * point_count]);
        for beta in 0..3 {
            for left in 0..active {
                let global_left = values.active_orbitals[left];
                let start = left * point_count;
                for right in 0..active {
                    let global_right = values.active_orbitals[right];
                    let row = values.gradient_column(beta, right);
                    let coefficient_up = alpha_density[(global_left, global_right)];
                    if coefficient_up != 0.0 {
                        for point in 0..point_count {
                            projected_up[beta][start + point] += coefficient_up * row[point];
                        }
                    }
                    let coefficient_down = beta_density[(global_left, global_right)];
                    if coefficient_down != 0.0 {
                        for point in 0..point_count {
                            projected_down[beta][start + point] += coefficient_down * row[point];
                        }
                    }
                }
            }
        }

        let mut sigma_aa = vec![0.0; point_count];
        let mut sigma_ab = vec![0.0; point_count];
        let mut sigma_bb = vec![0.0; point_count];
        for point in 0..point_count {
            for axis in 0..3 {
                sigma_aa[point] += up.gradient[axis][point] * up.gradient[axis][point];
                sigma_ab[point] += up.gradient[axis][point] * down.gradient[axis][point];
                sigma_bb[point] += down.gradient[axis][point] * down.gradient[axis][point];
            }
        }
        let mut outputs = vec![GgaOutput::default(); point_count];
        functional.evaluate_batch(
            &up.density,
            &down.density,
            &sigma_aa,
            &sigma_ab,
            &sigma_bb,
            &mut outputs,
        );

        for point in 0..point_count {
            let parent = parents[point] as usize;
            let weight = weights[point];
            let output = outputs[point];

            // 1. Weight motion.
            if output.energy_density != 0.0 {
                let partition = partition_derivative(centers, points[point], parent);
                let scale = raw_weights[point] * output.energy_density;
                for atom in 0..atom_count {
                    for alpha in 0..3 {
                        gradient[(atom, alpha)] +=
                            scale * partition.derivative(parent, atom, alpha);
                    }
                }
            }

            // 2. The rho channels.
            for (channel, potential) in [
                (&up, output.potential_alpha),
                (&down, output.potential_beta),
            ] {
                if potential == 0.0 {
                    continue;
                }
                for column in 0..active {
                    let global = values.active_orbitals[column];
                    let atom = atom_of_orbital[global];
                    let contracted = channel.contracted[column * point_count + point];
                    if contracted == 0.0 {
                        continue;
                    }
                    for alpha in 0..3 {
                        let derivative = values.gradient_column(alpha, column)[point];
                        gradient[(atom, alpha)] -=
                            2.0 * weight * potential * derivative * contracted;
                    }
                }
                for alpha in 0..3 {
                    gradient[(parent, alpha)] +=
                        weight * potential * channel.gradient[alpha][point];
                }
            }

            // 3. The sigma channel. A_s is the same combination the potential
            //    uses, so the two cannot drift apart.
            let mut field: [[f64; 3]; 2] = [[0.0; 3]; 2];
            for axis in 0..3 {
                field[0][axis] = 2.0 * output.potential_sigma_aa * up.gradient[axis][point]
                    + output.potential_sigma_ab * down.gradient[axis][point];
                field[1][axis] = 2.0 * output.potential_sigma_bb * down.gradient[axis][point]
                    + output.potential_sigma_ab * up.gradient[axis][point];
            }

            for (spin, channel) in [&up, &down].into_iter().enumerate() {
                let projected = if spin == 0 {
                    &projected_up
                } else {
                    &projected_down
                };
                for column in 0..active {
                    let global = values.active_orbitals[column];
                    let atom = atom_of_orbital[global];
                    let contracted = channel.contracted[column * point_count + point];
                    for alpha in 0..3 {
                        let mut accumulated = 0.0;
                        for beta in 0..3 {
                            let coefficient = field[spin][beta];
                            if coefficient == 0.0 {
                                continue;
                            }
                            let curvature =
                                values.hessian_column(hessian_slot(alpha, beta), column)[point];
                            let mixed = values.gradient_column(alpha, column)[point]
                                * projected[beta][column * point_count + point];
                            accumulated += coefficient * (curvature * contracted + mixed);
                        }
                        if accumulated == 0.0 {
                            continue;
                        }
                        let term = 2.0 * weight * accumulated;
                        gradient[(parent, alpha)] += term;
                        gradient[(atom, alpha)] -= term;
                    }
                }
            }
        }
    }

    gradient
}

/// `dE_xc/dR` for a spin-polarized meta-GGA, shaped `(atoms, 3)`.
///
/// Adds the kinetic-energy-density channel to the spin-resolved GGA gradient.
/// With `Q^s_(beta,u) = sum_v D^s_uv d_beta phi_v`,
///
/// ```text
/// d tau_s / d R_(C alpha) = delta_(C,H) sum_(all u) S^s_(alpha,u)
///                           - sum_(u on C) S^s_(alpha,u),
/// S^s_(alpha,u) = sum_beta (d_alpha d_beta phi_u) Q^s_(beta,u),
/// ```
///
/// which reuses the AO Hessians the sigma channel already needs.
pub fn uks_mgga_xc_gradient<F: MggaFunctional>(
    basis: &NaoBasis,
    grid: &NaoGrid,
    centers: &[[f64; 3]],
    alpha_density: ArrayView2<'_, f64>,
    beta_density: ArrayView2<'_, f64>,
    functional: &F,
    tolerances: &NaoTolerances,
) -> Array2<f64> {
    let atom_count = centers.len();
    let mut gradient = Array2::<f64>::zeros((atom_count, 3));
    let atom_of_orbital = basis.atom_of_orbital();

    for batch in grid.batches() {
        let points = &grid.points()[batch.start..batch.end];
        let weights = &grid.weights()[batch.start..batch.end];
        let raw_weights = &grid.raw_weights()[batch.start..batch.end];
        let parents = &grid.parent_atom()[batch.start..batch.end];
        let values = evaluate_batch_to_order(
            basis,
            points,
            batch,
            tolerances.orbital_value,
            DerivativeOrder::Hessian,
        );
        let active = values.orbital_count();
        if active == 0 {
            continue;
        }
        let point_count = values.point_count;
        let up = batch_density(&values, alpha_density, true);
        let down = batch_density(&values, beta_density, true);

        let mut projected_up: [Vec<f64>; 3] =
            std::array::from_fn(|_| vec![0.0; active * point_count]);
        let mut projected_down: [Vec<f64>; 3] =
            std::array::from_fn(|_| vec![0.0; active * point_count]);
        for beta in 0..3 {
            for left in 0..active {
                let global_left = values.active_orbitals[left];
                let start = left * point_count;
                for right in 0..active {
                    let global_right = values.active_orbitals[right];
                    let row = values.gradient_column(beta, right);
                    let up_coefficient = alpha_density[(global_left, global_right)];
                    if up_coefficient != 0.0 {
                        for point in 0..point_count {
                            projected_up[beta][start + point] += up_coefficient * row[point];
                        }
                    }
                    let down_coefficient = beta_density[(global_left, global_right)];
                    if down_coefficient != 0.0 {
                        for point in 0..point_count {
                            projected_down[beta][start + point] += down_coefficient * row[point];
                        }
                    }
                }
            }
        }

        let mut sigma_aa = vec![0.0; point_count];
        let mut sigma_ab = vec![0.0; point_count];
        let mut sigma_bb = vec![0.0; point_count];
        let mut tau_up = vec![0.0; point_count];
        let mut tau_down = vec![0.0; point_count];
        for point in 0..point_count {
            for axis in 0..3 {
                sigma_aa[point] += up.gradient[axis][point] * up.gradient[axis][point];
                sigma_ab[point] += up.gradient[axis][point] * down.gradient[axis][point];
                sigma_bb[point] += down.gradient[axis][point] * down.gradient[axis][point];
            }
            let mut kinetic_up = 0.0;
            let mut kinetic_down = 0.0;
            for beta in 0..3 {
                for column in 0..active {
                    let derivative = values.gradient_column(beta, column)[point];
                    kinetic_up += derivative * projected_up[beta][column * point_count + point];
                    kinetic_down += derivative * projected_down[beta][column * point_count + point];
                }
            }
            tau_up[point] = 0.5 * kinetic_up;
            tau_down[point] = 0.5 * kinetic_down;
        }

        let mut outputs = vec![MggaOutput::default(); point_count];
        functional.evaluate_batch(
            &up.density,
            &down.density,
            &sigma_aa,
            &sigma_ab,
            &sigma_bb,
            &tau_up,
            &tau_down,
            &mut outputs,
        );

        for point in 0..point_count {
            let parent = parents[point] as usize;
            let weight = weights[point];
            let output = outputs[point];

            if output.energy_density != 0.0 {
                let partition = partition_derivative(centers, points[point], parent);
                let scale = raw_weights[point] * output.energy_density;
                for atom in 0..atom_count {
                    for alpha in 0..3 {
                        gradient[(atom, alpha)] +=
                            scale * partition.derivative(parent, atom, alpha);
                    }
                }
            }

            // rho channels.
            for (channel, potential) in [
                (&up, output.potential_alpha),
                (&down, output.potential_beta),
            ] {
                if potential == 0.0 {
                    continue;
                }
                for column in 0..active {
                    let global = values.active_orbitals[column];
                    let atom = atom_of_orbital[global];
                    let contracted = channel.contracted[column * point_count + point];
                    if contracted == 0.0 {
                        continue;
                    }
                    for alpha in 0..3 {
                        let derivative = values.gradient_column(alpha, column)[point];
                        gradient[(atom, alpha)] -=
                            2.0 * weight * potential * derivative * contracted;
                    }
                }
                for alpha in 0..3 {
                    gradient[(parent, alpha)] +=
                        weight * potential * channel.gradient[alpha][point];
                }
            }

            // sigma and tau channels, per spin.
            let mut field: [[f64; 3]; 2] = [[0.0; 3]; 2];
            for axis in 0..3 {
                field[0][axis] = 2.0 * output.potential_sigma_aa * up.gradient[axis][point]
                    + output.potential_sigma_ab * down.gradient[axis][point];
                field[1][axis] = 2.0 * output.potential_sigma_bb * down.gradient[axis][point]
                    + output.potential_sigma_ab * up.gradient[axis][point];
            }
            let tau_potential = [output.potential_tau_alpha, output.potential_tau_beta];

            for (spin, channel) in [&up, &down].into_iter().enumerate() {
                let projected = if spin == 0 {
                    &projected_up
                } else {
                    &projected_down
                };
                for column in 0..active {
                    let global = values.active_orbitals[column];
                    let atom = atom_of_orbital[global];
                    let contracted = channel.contracted[column * point_count + point];
                    for alpha in 0..3 {
                        let mut sigma_term = 0.0;
                        let mut tau_term = 0.0;
                        for beta in 0..3 {
                            let curvature =
                                values.hessian_column(hessian_slot(alpha, beta), column)[point];
                            let projection = projected[beta][column * point_count + point];
                            let coefficient = field[spin][beta];
                            if coefficient != 0.0 {
                                sigma_term += coefficient
                                    * (curvature * contracted
                                        + values.gradient_column(alpha, column)[point]
                                            * projection);
                            }
                            tau_term += curvature * projection;
                        }
                        let total = 2.0 * sigma_term + tau_potential[spin] * tau_term;
                        if total == 0.0 {
                            continue;
                        }
                        gradient[(parent, alpha)] += weight * total;
                        gradient[(atom, alpha)] -= weight * total;
                    }
                }
            }
        }
    }

    gradient
}
