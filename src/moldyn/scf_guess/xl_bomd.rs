//! Extended-Lagrangian Born-Oppenheimer dynamics with dissipation.
//!
//! Every other scheme in this module predicts the next step's electronic
//! structure from previous converged ones. This one does something different
//! in kind, and the difference is the point.
//!
//! # What it changes
//!
//! Ordinary Born-Oppenheimer dynamics takes its forces from a converged
//! wavefunction. The SCF never converges exactly -- it stops at a threshold --
//! so every force carries a small systematic error, and that error depends on
//! where the SCF *started*, which is to say on the history. The trajectory
//! therefore leaks energy, monotonically, and tightening the threshold slows
//! the leak without stopping it. That is the hysteresis measured elsewhere in
//! this module, where plain reuse of the previous step drifts three orders of
//! magnitude faster than using no guess at all.
//!
//! XL-BOMD carries an **auxiliary density** `P` as a genuine dynamical
//! variable alongside the nuclei, evolving under its own equation of motion
//! from an extended Lagrangian in which it is harmonically bound to the
//! converged ground-state density `D`:
//!
//! ```text
//! d^2 P / dt^2 = omega^2 (D[P] - P)
//! ```
//!
//! `P` is *propagated*, never optimised. Because it is never optimised it
//! carries no optimisation history, so there is no mechanism for error to
//! acquire a preferred direction. Time reversibility becomes a property of
//! the equations of motion rather than of a guess heuristic, and energy
//! conservation stops depending on how tightly the SCF was converged. That is
//! what allows the threshold to be loosened -- the economy that open-shell
//! dynamics otherwise cannot afford.
//!
//! Integrating with Verlet and writing `kappa = dt^2 omega^2` gives
//! `P_{n+1} = 2 P_n - P_{n-1} + kappa (D_n - P_n)`. Exactly reversible, and
//! therefore only *marginally* stable: it neither accumulates noise nor
//! forgets a genuine discontinuity. A single SCF landing on a different
//! solution is remembered forever, which is a failure this module has
//! measured directly.
//!
//! # The dissipation
//!
//! Niklasson's remedy adds a weak dissipative force, Eq. (22) of the 2009
//! paper:
//!
//! ```text
//! P_{n+1} = 2 P_n - P_{n-1} + kappa (D_n - P_n) + alpha sum_{k=0}^{K} c_k P_{n-k}
//! ```
//!
//! The `c_k` come from the same idea as the Verlet scheme itself: expand
//! `P_{n-k}` in a Taylor series about `P_n` and take the linear combination
//! that removes the constant term and every odd power of `dt` up to a chosen
//! order. Time-reversal symmetry is then broken only at order `dt^(2K-3)` --
//! weakly enough not to disturb the nuclear trajectory, strongly enough to
//! drain accumulated numerical noise.
//!
//! `kappa` and `alpha` are *not* derivable: they were optimised numerically
//! against the stability of the coupled recursion and are tabulated per `K`.
//! [`TABLE`] reproduces Table I of the paper verbatim.
//!
//! Larger `K` means weaker dissipation (`alpha` falls by three orders of
//! magnitude from `K = 3` to `K = 9`) and a longer history. Smaller `K`
//! damps harder, which is what a noisy SCF wants.
//!
//! # Reference
//!
//! A. M. N. Niklasson, P. Steneteg, A. Odell, N. Bock, M. Challacombe,
//! C. J. Tymczak, E. Holmstroem, G. Zheng and V. Weber, "Extended Lagrangian
//! Born-Oppenheimer molecular dynamics with dissipation", *J. Chem. Phys.*
//! **130**, 214109 (2009). Equation (22) and Table I.
//!
//! The wavefunction generalisation of P. Steneteg, I. A. Abrikosov, V. Weber
//! and A. M. N. Niklasson, *Phys. Rev. B* **82**, 075110 (2010), which
//! propagates orbitals rather than the density, is not implemented; this
//! propagates the density matrix, which is what the 2009 paper describes.

use anyhow::{bail, Result};

/// Smallest and largest history length the paper tabulates.
pub const MIN_POINTS: usize = 3;
pub const MAX_POINTS: usize = 9;

/// Dissipation parameters for one history length.
#[derive(Clone, Copy, Debug)]
pub struct Dissipation {
    /// `kappa = dt^2 omega^2`, the strength of the harmonic coupling to the
    /// converged density.
    pub kappa: f64,
    /// Coupling constant of the dissipative force.
    pub alpha: f64,
    /// `c_k` for `k = 0 ..= K`, newest first.
    pub coefficients: &'static [f64],
}

/// Table I of Niklasson *et al.* (2009), indexed by `K`.
///
/// `alpha` is stored already scaled: the paper tabulates `alpha x 10^-3`.
///
/// Every row's `c_k` sum to zero. That is not decoration -- it is what makes
/// the dissipative term preserve the trace, and therefore the electron count,
/// of the propagated density. It is checked in the tests, and it is how this
/// transcription was verified against the printed table.
pub const TABLE: [(usize, Dissipation); 7] = [
    (3, Dissipation { kappa: 1.69, alpha: 0.150, coefficients: &[-2.0, 3.0, 0.0, -1.0] }),
    (4, Dissipation { kappa: 1.75, alpha: 0.057, coefficients: &[-3.0, 6.0, -2.0, -2.0, 1.0] }),
    (
        5,
        Dissipation {
            kappa: 1.82,
            alpha: 0.018,
            coefficients: &[-6.0, 14.0, -8.0, -3.0, 4.0, -1.0],
        },
    ),
    (
        6,
        Dissipation {
            kappa: 1.84,
            alpha: 0.0055,
            coefficients: &[-14.0, 36.0, -27.0, -2.0, 12.0, -6.0, 1.0],
        },
    ),
    (
        7,
        Dissipation {
            kappa: 1.86,
            alpha: 0.0016,
            coefficients: &[-36.0, 99.0, -88.0, 11.0, 32.0, -25.0, 8.0, -1.0],
        },
    ),
    (
        8,
        Dissipation {
            kappa: 1.88,
            alpha: 0.00044,
            coefficients: &[-99.0, 286.0, -286.0, 78.0, 78.0, -90.0, 42.0, -10.0, 1.0],
        },
    ),
    (
        9,
        Dissipation {
            kappa: 1.89,
            alpha: 0.00012,
            coefficients: &[-286.0, 858.0, -936.0, 364.0, 168.0, -300.0, 184.0, -63.0, 12.0, -1.0],
        },
    ),
];

/// The tabulated parameters for `points = K`.
pub fn dissipation(points: usize) -> Result<Dissipation> {
    TABLE
        .iter()
        .find(|(k, _)| *k == points)
        .map(|(_, parameters)| *parameters)
        .ok_or_else(|| {
            anyhow::anyhow!(
                "XL-BOMD is tabulated for {MIN_POINTS} to {MAX_POINTS} steps only, not {points}; \
                 the dissipation parameters were optimised numerically per history length and \
                 cannot be interpolated"
            )
        })
}

/// How many auxiliary matrices must be kept: `P_n` back to `P_{n-K}`.
pub fn history_depth(points: usize) -> usize {
    points + 1
}

/// One step of Eq. (22).
///
/// `auxiliary` is `P_n, P_{n-1}, ... P_{n-K}`, newest first, and `converged`
/// is the density the SCF just produced from `P_n`. Returns `P_{n+1}`.
pub fn propagate(
    auxiliary: &[ndarray::Array2<f64>],
    converged: &ndarray::Array2<f64>,
    parameters: Dissipation,
) -> Result<ndarray::Array2<f64>> {
    if auxiliary.len() < 2 {
        bail!("XL-BOMD needs at least two auxiliary matrices to propagate");
    }
    // The Verlet core plus the harmonic pull towards the converged density.
    let mut next = &auxiliary[0] * 2.0 - &auxiliary[1]
        + (converged - &auxiliary[0]) * parameters.kappa;
    // ...and the dissipative force, over as much history as exists. Early in
    // a trajectory the window is short; the missing terms are the oldest and
    // smallest, and the window fills within K steps.
    for (k, &c) in parameters.coefficients.iter().enumerate() {
        if let Some(past) = auxiliary.get(k) {
            next = next + past * (parameters.alpha * c);
        }
    }
    Ok(next)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::{array, Array2};

    /// Every row's coefficients must sum to zero, or the dissipative force
    /// changes the trace of the propagated density and the auxiliary loses
    /// electrons. This is also how the table was checked against the paper:
    /// a mis-transcribed digit breaks it.
    #[test]
    fn every_row_conserves_the_trace() {
        for (k, parameters) in TABLE {
            let sum: f64 = parameters.coefficients.iter().sum();
            assert!(sum.abs() < 1e-12, "K={k}: c_k sum to {sum}, must be zero");
            assert_eq!(
                parameters.coefficients.len(),
                k + 1,
                "K={k}: expected {} coefficients",
                k + 1
            );
        }
    }

    /// The tabulated parameters must be the paper's, and in the right places.
    /// Spot-checked at both ends of the table.
    #[test]
    fn the_table_matches_the_paper() {
        let three = dissipation(3).unwrap();
        assert!((three.kappa - 1.69).abs() < 1e-12);
        assert!((three.alpha - 0.150).abs() < 1e-12);
        assert_eq!(three.coefficients, &[-2.0, 3.0, 0.0, -1.0]);

        let nine = dissipation(9).unwrap();
        assert!((nine.kappa - 1.89).abs() < 1e-12);
        assert!((nine.alpha - 0.00012).abs() < 1e-12);
        assert_eq!(nine.coefficients[0], -286.0);
        assert_eq!(nine.coefficients[9], -1.0);

        // Dissipation must weaken monotonically with the window.
        let alphas: Vec<f64> = TABLE.iter().map(|(_, p)| p.alpha).collect();
        for pair in alphas.windows(2) {
            assert!(pair[1] < pair[0], "alpha must fall with K: {alphas:?}");
        }
    }

    /// Outside the tabulated range the scheme must refuse rather than
    /// interpolate parameters that were never fitted.
    #[test]
    fn an_untabulated_window_is_refused() {
        assert!(dissipation(2).is_err());
        assert!(dissipation(10).is_err());
        for k in MIN_POINTS..=MAX_POINTS {
            assert!(dissipation(k).is_ok(), "K={k} should be tabulated");
        }
    }

    /// A trajectory that has stopped moving is a fixed point: with the
    /// auxiliary already equal to the converged density, the propagation must
    /// return that same density. The Verlet core, the harmonic term and the
    /// dissipative term must each vanish, which they do only if the
    /// coefficients sum to zero.
    #[test]
    fn a_stationary_state_is_a_fixed_point() {
        for (k, parameters) in TABLE {
            let density = array![[2.0, 0.3], [0.3, 0.5]];
            let auxiliary: Vec<Array2<f64>> = vec![density.clone(); history_depth(k)];
            let next = propagate(&auxiliary, &density, parameters).unwrap();
            for (got, expected) in next.iter().zip(density.iter()) {
                assert!(
                    (got - expected).abs() < 1e-12,
                    "K={k}: stationary state moved, {next:?} vs {density:?}"
                );
            }
        }
    }

    /// The harmonic term must actually pull the auxiliary towards the
    /// converged density: if they differ, the next auxiliary must lie closer.
    /// This is the mechanism by which the propagation tracks the true density
    /// at all, so it is checked rather than assumed.
    #[test]
    fn the_auxiliary_is_pulled_towards_the_converged_density() {
        for (k, parameters) in TABLE {
            let converged = array![[1.0, 0.0], [0.0, 1.0]];
            // A static auxiliary sitting away from it: the Verlet core
            // contributes nothing, so only the harmonic pull acts.
            let auxiliary: Vec<Array2<f64>> =
                vec![Array2::<f64>::zeros((2, 2)); history_depth(k)];
            let next = propagate(&auxiliary, &converged, parameters).unwrap();
            let before = 1.0f64;
            let after = (next[(0, 0)] - converged[(0, 0)]).abs();
            assert!(
                after < before,
                "K={k}: the auxiliary moved away from the converged density ({after} vs {before})"
            );
            // And the step taken is exactly kappa times the gap.
            assert!(
                (next[(0, 0)] - parameters.kappa).abs() < 1e-12,
                "K={k}: expected a step of kappa={}, got {}",
                parameters.kappa,
                next[(0, 0)]
            );
        }
    }

    #[test]
    fn propagation_needs_a_previous_step() {
        let density = array![[1.0]];
        assert!(propagate(&[density.clone()], &density, dissipation(3).unwrap()).is_err());
    }
}
