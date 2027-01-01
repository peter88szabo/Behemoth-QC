//! Spin-polarized exchange-correlation on the NAO grid.
//!
//! The restricted paths collapse both spin channels into one density; here the
//! two are carried separately, which is what an open-shell system needs and
//! what every spin-resolved functional in `correlation::dft::functionals`
//! already expects.
//!
//! The GGA gradient convention matches the Gaussian engine's spin-resolved
//! integrator exactly:
//!
//! ```text
//! A_alpha = 2 v_sigma_aa grad rho_alpha + v_sigma_ab grad rho_beta
//! V^alpha_uv = int [ v_alpha phi_u phi_v + A_alpha . grad(phi_u phi_v) ]
//! ```
//!
//! with `alpha` and `beta` exchanged for the other channel.

use ndarray::{Array2, ArrayView2};

use crate::correlation::dft::functionals::{
    GgaFunctional, GgaOutput, LdaFunctional, LdaOutput, MggaFunctional, MggaOutput,
};

use super::super::eval::evaluate_batch;
use super::super::tolerances::NaoTolerances;
use super::super::{NaoBasis, NaoGrid};
use super::density::batch_density;

/// Spin-resolved exchange-correlation energy and potentials.
#[derive(Clone, Debug)]
pub struct UksXcResult {
    pub energy: f64,
    pub alpha: Array2<f64>,
    pub beta: Array2<f64>,
    pub alpha_electrons: f64,
    pub beta_electrons: f64,
}

/// Spin-polarized LDA exchange-correlation.
pub fn uks_lda_exchange_correlation<F: LdaFunctional>(
    basis: &NaoBasis,
    grid: &NaoGrid,
    alpha_density: ArrayView2<'_, f64>,
    beta_density: ArrayView2<'_, f64>,
    functional: &F,
    tolerances: &NaoTolerances,
) -> UksXcResult {
    let n = basis.orbital_count();
    let mut result = UksXcResult {
        energy: 0.0,
        alpha: Array2::zeros((n, n)),
        beta: Array2::zeros((n, n)),
        alpha_electrons: 0.0,
        beta_electrons: 0.0,
    };

    for batch in grid.batches() {
        let points = &grid.points()[batch.start..batch.end];
        let weights = &grid.weights()[batch.start..batch.end];
        let values = evaluate_batch(basis, points, batch, tolerances.orbital_value, false);
        let active = values.orbital_count();
        if active == 0 {
            continue;
        }
        let point_count = values.point_count;
        let up = batch_density(&values, alpha_density, false);
        let down = batch_density(&values, beta_density, false);

        let mut outputs = vec![LdaOutput::default(); point_count];
        functional.evaluate_batch(&up.density, &down.density, &mut outputs);

        let mut weighted_alpha = vec![0.0; point_count];
        let mut weighted_beta = vec![0.0; point_count];
        for point in 0..point_count {
            result.energy += weights[point] * outputs[point].energy_density;
            result.alpha_electrons += weights[point] * up.density[point];
            result.beta_electrons += weights[point] * down.density[point];
            weighted_alpha[point] = weights[point] * outputs[point].potential_alpha;
            weighted_beta[point] = weights[point] * outputs[point].potential_beta;
        }

        for left in 0..active {
            let left_row = values.column(left);
            let global_left = values.active_orbitals[left];
            for right in 0..=left {
                let right_row = values.column(right);
                let mut sum_alpha = 0.0;
                let mut sum_beta = 0.0;
                for point in 0..point_count {
                    let product = left_row[point] * right_row[point];
                    sum_alpha += weighted_alpha[point] * product;
                    sum_beta += weighted_beta[point] * product;
                }
                let global_right = values.active_orbitals[right];
                result.alpha[(global_left, global_right)] += sum_alpha;
                result.beta[(global_left, global_right)] += sum_beta;
                if global_left != global_right {
                    result.alpha[(global_right, global_left)] += sum_alpha;
                    result.beta[(global_right, global_left)] += sum_beta;
                }
            }
        }
    }

    result
}

/// Spin-polarized GGA exchange-correlation.
pub fn uks_gga_exchange_correlation<F: GgaFunctional>(
    basis: &NaoBasis,
    grid: &NaoGrid,
    alpha_density: ArrayView2<'_, f64>,
    beta_density: ArrayView2<'_, f64>,
    functional: &F,
    tolerances: &NaoTolerances,
) -> UksXcResult {
    let n = basis.orbital_count();
    let mut result = UksXcResult {
        energy: 0.0,
        alpha: Array2::zeros((n, n)),
        beta: Array2::zeros((n, n)),
        alpha_electrons: 0.0,
        beta_electrons: 0.0,
    };

    for batch in grid.batches() {
        let points = &grid.points()[batch.start..batch.end];
        let weights = &grid.weights()[batch.start..batch.end];
        let values = evaluate_batch(basis, points, batch, tolerances.orbital_value, true);
        let active = values.orbital_count();
        if active == 0 {
            continue;
        }
        let point_count = values.point_count;
        let up = batch_density(&values, alpha_density, true);
        let down = batch_density(&values, beta_density, true);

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

        let mut weighted_alpha = vec![0.0; point_count];
        let mut weighted_beta = vec![0.0; point_count];
        let mut axis_alpha: [Vec<f64>; 3] = std::array::from_fn(|_| vec![0.0; point_count]);
        let mut axis_beta: [Vec<f64>; 3] = std::array::from_fn(|_| vec![0.0; point_count]);
        for point in 0..point_count {
            let output = outputs[point];
            result.energy += weights[point] * output.energy_density;
            result.alpha_electrons += weights[point] * up.density[point];
            result.beta_electrons += weights[point] * down.density[point];
            weighted_alpha[point] = weights[point] * output.potential_alpha;
            weighted_beta[point] = weights[point] * output.potential_beta;
            for axis in 0..3 {
                axis_alpha[axis][point] = weights[point]
                    * (2.0 * output.potential_sigma_aa * up.gradient[axis][point]
                        + output.potential_sigma_ab * down.gradient[axis][point]);
                axis_beta[axis][point] = weights[point]
                    * (2.0 * output.potential_sigma_bb * down.gradient[axis][point]
                        + output.potential_sigma_ab * up.gradient[axis][point]);
            }
        }

        // A_spin . grad phi_u, per active orbital.
        let mut projected_alpha = vec![0.0; active * point_count];
        let mut projected_beta = vec![0.0; active * point_count];
        for column in 0..active {
            let start = column * point_count;
            for axis in 0..3 {
                let row = values.gradient_column(axis, column);
                for point in 0..point_count {
                    projected_alpha[start + point] += axis_alpha[axis][point] * row[point];
                    projected_beta[start + point] += axis_beta[axis][point] * row[point];
                }
            }
        }

        for left in 0..active {
            let left_row = values.column(left);
            let global_left = values.active_orbitals[left];
            for right in 0..=left {
                let right_row = values.column(right);
                let mut sum_alpha = 0.0;
                let mut sum_beta = 0.0;
                for point in 0..point_count {
                    let product = left_row[point] * right_row[point];
                    sum_alpha += weighted_alpha[point] * product
                        + projected_alpha[left * point_count + point] * right_row[point]
                        + projected_alpha[right * point_count + point] * left_row[point];
                    sum_beta += weighted_beta[point] * product
                        + projected_beta[left * point_count + point] * right_row[point]
                        + projected_beta[right * point_count + point] * left_row[point];
                }
                let global_right = values.active_orbitals[right];
                result.alpha[(global_left, global_right)] += sum_alpha;
                result.beta[(global_left, global_right)] += sum_beta;
                if global_left != global_right {
                    result.alpha[(global_right, global_left)] += sum_alpha;
                    result.beta[(global_right, global_left)] += sum_beta;
                }
            }
        }
    }

    result
}

/// Spin-polarized meta-GGA exchange-correlation.
///
/// Adds `tau_s = 1/2 sum_(mu nu) D^s_(mu nu) grad phi_mu . grad phi_nu` to the
/// GGA descriptors. Its Fock contribution is
/// `V^s_(mu nu) += int 1/2 v_tau_s grad phi_mu . grad phi_nu`, matching the
/// Gaussian unrestricted meta-GGA integrator.
pub fn uks_mgga_exchange_correlation<F: MggaFunctional>(
    basis: &NaoBasis,
    grid: &NaoGrid,
    alpha_density: ArrayView2<'_, f64>,
    beta_density: ArrayView2<'_, f64>,
    functional: &F,
    tolerances: &NaoTolerances,
) -> UksXcResult {
    let n = basis.orbital_count();
    let mut result = UksXcResult {
        energy: 0.0,
        alpha: Array2::zeros((n, n)),
        beta: Array2::zeros((n, n)),
        alpha_electrons: 0.0,
        beta_electrons: 0.0,
    };

    for batch in grid.batches() {
        let points = &grid.points()[batch.start..batch.end];
        let weights = &grid.weights()[batch.start..batch.end];
        let values = evaluate_batch(basis, points, batch, tolerances.orbital_value, true);
        let active = values.orbital_count();
        if active == 0 {
            continue;
        }
        let point_count = values.point_count;
        let up = batch_density(&values, alpha_density, true);
        let down = batch_density(&values, beta_density, true);

        // Q^s[beta][u][p] = sum_v D^s_uv d_beta phi_v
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

        let mut weighted_alpha = vec![0.0; point_count];
        let mut weighted_beta = vec![0.0; point_count];
        let mut tau_alpha = vec![0.0; point_count];
        let mut tau_beta = vec![0.0; point_count];
        let mut axis_alpha: [Vec<f64>; 3] = std::array::from_fn(|_| vec![0.0; point_count]);
        let mut axis_beta: [Vec<f64>; 3] = std::array::from_fn(|_| vec![0.0; point_count]);
        for point in 0..point_count {
            let output = outputs[point];
            result.energy += weights[point] * output.energy_density;
            result.alpha_electrons += weights[point] * up.density[point];
            result.beta_electrons += weights[point] * down.density[point];
            weighted_alpha[point] = weights[point] * output.potential_alpha;
            weighted_beta[point] = weights[point] * output.potential_beta;
            tau_alpha[point] = 0.5 * weights[point] * output.potential_tau_alpha;
            tau_beta[point] = 0.5 * weights[point] * output.potential_tau_beta;
            for axis in 0..3 {
                axis_alpha[axis][point] = weights[point]
                    * (2.0 * output.potential_sigma_aa * up.gradient[axis][point]
                        + output.potential_sigma_ab * down.gradient[axis][point]);
                axis_beta[axis][point] = weights[point]
                    * (2.0 * output.potential_sigma_bb * down.gradient[axis][point]
                        + output.potential_sigma_ab * up.gradient[axis][point]);
            }
        }

        let mut projected_alpha = vec![0.0; active * point_count];
        let mut projected_beta = vec![0.0; active * point_count];
        for column in 0..active {
            let start = column * point_count;
            for axis in 0..3 {
                let row = values.gradient_column(axis, column);
                for point in 0..point_count {
                    projected_alpha[start + point] += axis_alpha[axis][point] * row[point];
                    projected_beta[start + point] += axis_beta[axis][point] * row[point];
                }
            }
        }

        for left in 0..active {
            let left_row = values.column(left);
            let global_left = values.active_orbitals[left];
            for right in 0..=left {
                let right_row = values.column(right);
                let mut sum_alpha = 0.0;
                let mut sum_beta = 0.0;
                for point in 0..point_count {
                    let product = left_row[point] * right_row[point];
                    sum_alpha += weighted_alpha[point] * product
                        + projected_alpha[left * point_count + point] * right_row[point]
                        + projected_alpha[right * point_count + point] * left_row[point];
                    sum_beta += weighted_beta[point] * product
                        + projected_beta[left * point_count + point] * right_row[point]
                        + projected_beta[right * point_count + point] * left_row[point];
                }
                for axis in 0..3 {
                    let left_gradient = values.gradient_column(axis, left);
                    let right_gradient = values.gradient_column(axis, right);
                    for point in 0..point_count {
                        let product = left_gradient[point] * right_gradient[point];
                        sum_alpha += tau_alpha[point] * product;
                        sum_beta += tau_beta[point] * product;
                    }
                }
                let global_right = values.active_orbitals[right];
                result.alpha[(global_left, global_right)] += sum_alpha;
                result.beta[(global_left, global_right)] += sum_beta;
                if global_left != global_right {
                    result.alpha[(global_right, global_left)] += sum_alpha;
                    result.beta[(global_right, global_left)] += sum_beta;
                }
            }
        }
    }

    result
}
