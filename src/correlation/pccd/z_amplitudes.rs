//! The pCCD Lambda (`z`) amplitudes.
//!
//! ```text
//! r(i,a) = <ii|aa>
//!        + 2 D(i,a) z(i,a)
//!        - 2 [ 2 <ia|ia> - <ia|ai> - 2 <ii|aa> t(i,a) ] z(i,a)
//!        + sum_j [ -2 <jj|aa> t(j,a) z(i,a) - 2 <ii|aa> z(j,a) t(j,a)
//!                  + <ii|jj> z(j,a) + yO(i,j) z(j,a) ]
//!        + sum_b [ -2 <ii|bb> t(i,b) z(i,a) - 2 <ii|aa> z(i,b) t(i,b)
//!                  + <bb|aa> z(i,b) + yV(a,b) z(i,b) ]
//! ```
//!
//! with `yO(i,j) = sum_a <ii|aa> t(j,a)` and `yV(a,b) = sum_i <ii|aa> t(i,b)`.
//!
//! # Why these exist
//!
//! pCCD is not variational, so `dE/dt` does not vanish and the derivative of
//! the energy with respect to anything else -- orbital rotations, nuclear
//! positions -- would need `dt/dx`. The Lambda multipliers make the Lagrangian
//! stationary in `t`, which removes that term: the orbital gradient built from
//! the resulting response density matrices *is* the total derivative of the
//! converged pCCD energy. That is the entire reason Stage 3 needs Stage 2.
//!
//! # Three transcription traps
//!
//! The index orders differ from the `t` residual and are **not** typos:
//! `<ii|jj>` here against `<jj|ii>` there, `<bb|aa>` here against `<aa|bb>`
//! there, and `yO` built from the other transpose. All three are load-bearing.

use anyhow::{ensure, Result};
use ndarray::{Array2, Axis};

use crate::solver::diis::Diis;

use super::integrals::PccdSlices;
use super::options::PccdOptions;

/// A converged Lambda solve.
#[derive(Clone, Debug)]
pub(super) struct LambdaSolution {
    pub multipliers: Array2<f64>,
    pub converged: bool,
    pub iterations: usize,
    pub residual_norm: f64,
}

/// Evaluates the Lambda residual, in matrix form.
pub(super) fn z_residual(
    slices: &PccdSlices,
    denominators: &Array2<f64>,
    amplitudes: &Array2<f64>,
    multipliers: &Array2<f64>,
) -> Array2<f64> {
    let oooo = &slices.oooo;
    let oovv = &slices.oovv;
    let ovov = &slices.ovov;
    let ovvo = &slices.ovvo;
    let vvvv = &slices.vvvv;

    // P = <ii|aa> o t and R = z o t; every quadratic term is a sum over one of
    // them along one index.
    let pair = oovv * amplitudes;
    let mixed = multipliers * amplitudes;
    let pair_columns = pair.sum_axis(Axis(0)); // over j, length V
    let pair_rows = pair.sum_axis(Axis(1)); // over b, length O
    let mixed_columns = mixed.sum_axis(Axis(0));
    let mixed_rows = mixed.sum_axis(Axis(1));

    let y_occupied = oovv.dot(&amplitudes.t()); // yO(i,j)
    let y_virtual = oovv.t().dot(amplitudes); // yV(a,b)

    // Note the index orders: OOOO (not transposed) and VVVV (not transposed),
    // the opposite of the t residual in both places.
    let mut residual = oooo.dot(multipliers);
    residual += &y_occupied.dot(multipliers);
    residual += &multipliers.dot(vvvv);
    residual += &multipliers.dot(&y_virtual.t());
    residual += oovv;
    residual.scaled_add(2.0, &(denominators * multipliers));

    // Terms that are elementwise multiples of z(i,a).
    let mut z_prefactor = ovov * 2.0 - ovvo;
    z_prefactor.scaled_add(-2.0, &pair);
    for (i, mut row) in z_prefactor.outer_iter_mut().enumerate() {
        for (a, value) in row.iter_mut().enumerate() {
            *value += pair_columns[a] + pair_rows[i];
        }
    }
    residual.scaled_add(-2.0, &(&z_prefactor * multipliers));

    // Terms that are elementwise multiples of <ii|aa>.
    let mut integral_prefactor = Array2::<f64>::zeros(oovv.raw_dim());
    for (i, mut row) in integral_prefactor.outer_iter_mut().enumerate() {
        for (a, value) in row.iter_mut().enumerate() {
            *value = mixed_columns[a] + mixed_rows[i];
        }
    }
    residual.scaled_add(-2.0, &(&integral_prefactor * oovv));

    residual
}

/// Solves the Lambda equations from a zero guess, given converged `t`.
pub(super) fn solve_multipliers(
    slices: &PccdSlices,
    denominators: &Array2<f64>,
    amplitudes: &Array2<f64>,
    options: &PccdOptions,
) -> Result<LambdaSolution> {
    let shape = amplitudes.raw_dim();
    ensure!(
        denominators.raw_dim() == shape,
        "the Lambda denominators and amplitudes have different shapes"
    );

    let mut multipliers = Array2::<f64>::zeros(shape);
    let mut diis = Diis::new(options.diis_depth.max(2));
    let use_diis = options.diis_depth > 1;

    let mut converged = false;
    let mut iterations = 0usize;
    let mut residual_norm = f64::INFINITY;

    while iterations < options.max_amplitude_iterations {
        iterations += 1;

        let residual = z_residual(slices, denominators, amplitudes, &multipliers);
        residual_norm = residual.iter().fold(0.0f64, |acc, r| acc.max(r.abs()));
        if !residual_norm.is_finite() {
            anyhow::bail!(
                "the pCCD Lambda residual became non-finite at iteration {iterations}"
            );
        }

        let step: Vec<f64> = residual
            .iter()
            .zip(denominators.iter())
            .map(|(r, d)| -0.5 * r / d)
            .collect();
        for (target, value) in multipliers.iter_mut().zip(step.iter()) {
            *target += value;
        }

        if use_diis {
            diis.push(multipliers.iter().copied().collect(), step);
            if let Some(extrapolated) = diis.extrapolate() {
                if extrapolated.len() == multipliers.len() {
                    for (target, value) in multipliers.iter_mut().zip(extrapolated) {
                        *target = value;
                    }
                }
            }
        }

        if residual_norm < options.amplitude_threshold {
            converged = true;
            break;
        }
    }

    Ok(LambdaSolution {
        multipliers,
        converged,
        iterations,
        residual_norm,
    })
}
