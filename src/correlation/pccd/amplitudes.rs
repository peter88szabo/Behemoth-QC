//! The pCCD pair amplitudes.
//!
//! ```text
//! r(i,a) = (ii|aa)
//!        + 2 D(i,a) t(i,a)
//!        - 2 [ 2 (ia|ia) - (ia|ai) - (ii|aa) t(i,a) ] t(i,a)
//!        + sum_j [ -2 (jj|aa) t(j,a) t(i,a) + (jj|ii) t(j,a) + yO(i,j) t(j,a) ]
//!        + sum_b [ -2 (ii|bb) t(i,b) t(i,a) + (aa|bb) t(i,b) ]
//! ```
//!
//! with `yO(i,j) = sum_a t(i,a) (jj|aa)` and `D(i,a) = eps_a - eps_i`.
//!
//! # Transcription, not derivation
//!
//! This is a literal transcription of QuAcK's `pCCD_t_residual.f90`. The index
//! orders are load-bearing and are *not* symmetric: the `sum_j` term contracts
//! `OOOO(j,i)`, not `OOOO(i,j)`, and the Lambda residual that Stage 2 adds uses
//! the opposite order in the same place. Keeping the transcription literal is
//! what makes the digit-exact comparison against QuAcK a test of this file
//! rather than a test of an algebraic rearrangement made on the way in.
//!
//! The cost is `O(O^2 V + O V^2)` per iteration with `O V` amplitudes, so a
//! pCCD iteration is cheaper than forming the MP2 energy once.

use anyhow::{bail, ensure, Result};
use ndarray::{Array2, Axis};

use crate::solver::diis::Diis;

use super::integrals::PccdSlices;
use super::options::PccdOptions;

/// A converged (or failed) amplitude solve.
#[derive(Clone, Debug)]
pub(super) struct AmplitudeSolution {
    pub amplitudes: Array2<f64>,
    pub correlation_energy: f64,
    pub converged: bool,
    pub iterations: usize,
    pub residual_norm: f64,
}

/// Evaluates the `t` amplitude residual.
///
/// `denominators` carries `D(i,a) = eps_a - eps_i`, which appears explicitly in
/// the residual and is *not* only a preconditioner.
///
/// # Matrix form
///
/// QuAcK writes this as a scalar `i, a` loop wrapping inner `j` and `b` loops.
/// Every one of those inner sums is a matrix product or a reduction over one
/// index, so the whole residual is four GEMMs, two reductions and elementwise
/// work -- algebraically identical, and it hands the `O(O^2 V + O V^2)` term to
/// BLAS instead of a scalar loop:
///
/// ```text
/// P        = (ii|aa) o t                     elementwise
/// yO       = t (ii|aa)^T                     GEMM
/// sum_j (jj|ii) t(j,a)   = (OOOO^T t)(i,a)   GEMM
/// sum_j yO(i,j) t(j,a)   = (yO t)(i,a)       GEMM
/// sum_b (aa|bb) t(i,b)   = (t VVVV^T)(i,a)   GEMM
/// sum_j (jj|aa) t(j,a)   = column sums of P
/// sum_b (ii|bb) t(i,b)   = row sums of P
/// ```
///
/// The index orders are load-bearing and are *not* symmetric: the `sum_j` term
/// contracts `OOOO^T`, not `OOOO`, and the Lambda residual that Stage 2 adds
/// uses the opposite order in the same place.
pub(super) fn t_residual(
    slices: &PccdSlices,
    denominators: &Array2<f64>,
    amplitudes: &Array2<f64>,
) -> Array2<f64> {
    let oooo = &slices.oooo;
    let oovv = &slices.oovv;
    let ovov = &slices.ovov;
    let ovvo = &slices.ovvo;
    let vvvv = &slices.vvvv;

    // P(i,a) = (ii|aa) t(i,a); both quadratic reductions are sums over it.
    let pair = oovv * amplitudes;
    let column_sums = pair.sum_axis(Axis(0)); // over j, length V
    let row_sums = pair.sum_axis(Axis(1)); // over b, length O

    // yO(i,j) = sum_a t(i,a) (jj|aa)
    let y_occupied = amplitudes.dot(&oovv.t());

    let mut residual = oooo.t().dot(amplitudes);
    residual += &y_occupied.dot(amplitudes);
    residual += &amplitudes.dot(&vvvv.t());
    residual += oovv;
    residual
        .scaled_add(2.0, &(denominators * amplitudes));

    // The remaining terms are all elementwise multiples of t(i,a).
    let mut prefactor = ovov * 2.0 - ovvo;
    prefactor -= &pair;
    for (i, mut row) in prefactor.outer_iter_mut().enumerate() {
        for (a, value) in row.iter_mut().enumerate() {
            *value += column_sums[a] + row_sums[i];
        }
    }
    residual.scaled_add(-2.0, &(&prefactor * amplitudes));

    residual
}

/// The pCCD correlation energy for a given set of amplitudes.
///
/// `Ec = sum_ia (ii|aa) t(i,a)`. Note this contracts the *Coulomb* pair slice,
/// which is why pCCD needs no exchange-like integral to report an energy.
pub(super) fn correlation_energy(slices: &PccdSlices, amplitudes: &Array2<f64>) -> f64 {
    slices
        .oovv
        .iter()
        .zip(amplitudes.iter())
        .map(|(integral, amplitude)| integral * amplitude)
        .sum()
}

/// Applies one Jacobi step to the amplitudes and returns the step taken.
///
/// QuAcK's update is undamped: `t <- t - r / (2 D)`. The factor of one half
/// pairs with the `2 D t` term in the residual, so the step is the ordinary
/// quasi-Newton one for a diagonal Jacobian.
///
/// # Extension point: divergence policy
///
/// pCCD exists to describe strong static correlation -- stretched bonds, where
/// `D` becomes small and an undamped step can overshoot into a different
/// solution or diverge outright. QuAcK has no guard at all. Any guard added
/// here must stay **off by default**, because step 2 of the validation ladder
/// is a digit-exact comparison against QuAcK and a silently damped step would
/// make that comparison meaningless.
fn jacobi_step(
    residual: &Array2<f64>,
    denominators: &Array2<f64>,
    amplitudes: &mut Array2<f64>,
) -> Array2<f64> {
    let step = residual
        .iter()
        .zip(denominators.iter())
        .map(|(r, d)| -0.5 * r / d)
        .collect::<Vec<f64>>();
    let step = Array2::from_shape_vec(residual.raw_dim(), step)
        .expect("the Jacobi step has the shape of the residual it was built from");
    *amplitudes += &step;
    step
}

/// Solves the pCCD amplitude equations from a zero guess.
pub(super) fn solve_amplitudes(
    slices: &PccdSlices,
    denominators: &Array2<f64>,
    options: &PccdOptions,
) -> Result<AmplitudeSolution> {
    let occupied = slices.occupied();
    let virtuals = slices.virtual_orbitals();
    ensure!(
        occupied > 0 && virtuals > 0,
        "pCCD needs at least one active occupied and one active virtual orbital, \
         but the active window is {occupied} x {virtuals}"
    );
    ensure!(
        denominators.dim() == (occupied, virtuals),
        "the pCCD denominators are {:?} but the integral slices are {occupied} x {virtuals}",
        denominators.dim()
    );

    let smallest = denominators
        .iter()
        .fold(f64::INFINITY, |acc, d| acc.min(d.abs()));
    if smallest < options.denominator_tolerance {
        bail!(
            "the smallest pCCD pair denominator is {smallest:.3e} Hartree, below the \
             tolerance {:.3e}; the reference has a vanishing gap and the Jacobi update \
             that divides by it is not meaningful",
            options.denominator_tolerance
        );
    }

    let mut amplitudes = Array2::<f64>::zeros((occupied, virtuals));
    let mut diis = Diis::new(options.diis_depth.max(2));
    let use_diis = options.diis_depth > 1;

    let mut converged = false;
    let mut iterations = 0usize;
    let mut residual_norm = f64::INFINITY;
    let mut energy = 0.0;

    if options.verbosity > 1 {
        println!();
        println!("  ---------------------------------------");
        println!("  | pCCD calculation: t amplitudes      |");
        println!("  ---------------------------------------");
        println!("  |   # |         Ec(pCCD) |       Conv |");
        println!("  ---------------------------------------");
    }

    while iterations < options.max_amplitude_iterations {
        iterations += 1;

        let residual = t_residual(slices, denominators, &amplitudes);
        residual_norm = residual.iter().fold(0.0f64, |acc, r| acc.max(r.abs()));

        if !residual_norm.is_finite() {
            bail!(
                "the pCCD amplitude residual became non-finite at iteration {iterations}; \
                 the amplitude equations have diverged"
            );
        }

        let step = jacobi_step(&residual, denominators, &mut amplitudes);
        energy = correlation_energy(slices, &amplitudes);

        if use_diis {
            diis.push(
                amplitudes.iter().copied().collect(),
                step.iter().copied().collect(),
            );
            if let Some(extrapolated) = diis.extrapolate() {
                if extrapolated.len() == amplitudes.len() {
                    for (target, value) in amplitudes.iter_mut().zip(extrapolated) {
                        *target = value;
                    }
                }
            }
        }

        if options.verbosity > 1 {
            println!("  | {iterations:>3} | {energy:>16.10} | {residual_norm:>10.6} |");
        }

        if residual_norm < options.amplitude_threshold {
            converged = true;
            break;
        }
    }

    if options.verbosity > 1 {
        println!("  ---------------------------------------");
    }

    // The energy reported is the one belonging to the amplitudes returned,
    // which after a DIIS extrapolation is not the one printed for the step
    // before it.
    energy = correlation_energy(slices, &amplitudes);

    Ok(AmplitudeSolution {
        amplitudes,
        correlation_energy: energy,
        converged,
        iterations,
        residual_norm,
    })
}
