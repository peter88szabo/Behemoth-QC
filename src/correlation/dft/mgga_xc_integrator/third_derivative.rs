//! Third functional derivatives of a meta-GGA on the quadrature grid.
//!
//! Furche Eqs. (21) and (24) carry `g^xc` contracted twice with the transition
//! density. As for the rungs below, this is not assembled from the
//! eighty-four third-derivative components by hand: it differentiates the
//! *kernel* along `rho -> rho + lambda n`, so the AO contraction is the
//! kernel's and only the point weights change.
//!
//! # What moves under lambda
//!
//! Four things, and the fourth is the one that does not:
//!
//! | quantity | derivative |
//! |---|---|
//! | the ground-state density and gradients | `n_s` and `grad n_s` |
//! | the gradient invariants' variation `dsigma_p` | `2 grad(n) . grad(n)` combinations |
//! | every functional derivative | the next derivative up, contracted |
//! | the tau variation `dtau_s` | **zero** |
//!
//! `dtau_s` is built from the direction alone -- it is
//! `1/2 sum n_{mu nu} grad chi_mu . grad chi_nu` -- and carries no dependence
//! on the ground-state density, so it does not move. The gradient invariants'
//! variation does move, because `dsigma` pairs a ground-state gradient with a
//! direction gradient.
//!
//! # The weights
//!
//! Writing `dv` for the kernel's own variation and `d2v` for its lambda slope,
//! the coefficients are the kernel's with `v -> dv` and one extra factor on
//! the terms where the direction's gradient already appears:
//!
//! ```text
//! a_s   = w d2v_rho_s
//! b_s,i = w ( 2 d2v_sigma_ss d_i rho_s + 4 dv_sigma_ss d_i n_s
//!           +   d2v_sigma_ab d_i rho_s' + 2 dv_sigma_ab d_i n_s' )
//! t_s   = w d2v_tau_s / 2
//! ```
//!
//! The `4` and the `2` are each two contributions that coincide: one from
//! differentiating the coefficient, one from differentiating the ground-state
//! gradient. They are the same factors the GGA case carries, for the same
//! reason.

use anyhow::{bail, Result};
use ndarray::Array2;

use super::descriptor_factor;
use super::{AoStorage, PreparedMggaXcIntegrator, ScreenedAoBatch};
use crate::correlation::dft::functionals::{
    MggaKernelOutput, MggaThirdDerivativeFunctional, MggaThirdDerivativeOutput,
    RestrictedMggaKernelOutput,
};
use crate::numeric::blas_threads::SingleThreadedBlas;

impl<F: MggaThirdDerivativeFunctional> PreparedMggaXcIntegrator<F> {
    /// The closed-shell `g^xc` contracted twice with the transition density.
    ///
    /// The restricted counterpart of
    /// [`Self::apply_unrestricted_third_derivative`]. Like it, this
    /// differentiates the *kernel* along `rho -> rho + lambda n` rather than
    /// assembling the third-derivative tensor by hand, so the AO contraction
    /// is the kernel's and only the point weights change.
    ///
    /// Every argument is a total, matching
    /// [`Self::apply_restricted_kernel`].
    pub fn apply_restricted_third_derivative(
        &self,
        density: &Array2<f64>,
        direction: &Array2<f64>,
    ) -> Result<Array2<f64>> {
        let number_of_aos = self.basis.number_of_aos();
        for (label, matrix) in [
            ("ground-state density", density),
            ("transition density", direction),
        ] {
            if matrix.dim() != (number_of_aos, number_of_aos) {
                bail!(
                    "restricted meta-GGA {label} dimension does not match the prepared AO basis"
                );
            }
            if matrix.iter().any(|value| !value.is_finite()) {
                bail!("restricted meta-GGA {label} contains a non-finite value");
            }
        }
        if !self.functional.supports_restricted_third_derivatives() {
            bail!(
                "the exchange-correlation functional does not provide analytic third \
                 derivatives, which an excited-state gradient needs"
            );
        }

        let _blas_guard = SingleThreadedBlas::acquire();
        let mut response = Array2::<f64>::zeros((number_of_aos, number_of_aos));
        let mut accumulate = |partial: Array2<f64>, active: &[u32]| {
            for (row, &row_ao) in active.iter().enumerate() {
                for (column, &column_ao) in active.iter().enumerate() {
                    response[(row_ao as usize, column_ao as usize)] += partial[(row, column)];
                }
            }
        };

        match &self.ao_storage {
            AoStorage::Cached(batches) => {
                for batch in batches {
                    let partial = self.restricted_third_derivative_batch(
                        density,
                        direction,
                        batch.start,
                        batch.end,
                        &batch.values,
                    )?;
                    accumulate(partial, &batch.values.active);
                }
            }
            AoStorage::OnDemand => {
                for start in (0..self.grid.len()).step_by(self.batch_size) {
                    let end = (start + self.batch_size).min(self.grid.len());
                    let ao = ScreenedAoBatch::from_complete(
                        &self
                            .basis
                            .evaluate_batch_with_gradient(self.grid.batch(start..end)),
                        super::AO_SCREENING_THRESHOLD,
                    );
                    let partial = self
                        .restricted_third_derivative_batch(density, direction, start, end, &ao)?;
                    accumulate(partial, &ao.active);
                }
            }
        }
        super::mirror_lower_triangle(&mut response);
        Ok(response)
    }

    /// One grid batch of [`Self::apply_restricted_third_derivative`].
    ///
    /// `sigma_slope` is the one term with no counterpart in the kernel: the
    /// lambda derivative of `dsigma = 2 grad(rho) . grad(n)`, which is
    /// `2 |grad n|^2` because only `grad(rho)` moves. `dtau` contributes no
    /// such term -- it is built from the direction alone and does not move at
    /// all.
    fn restricted_third_derivative_batch(
        &self,
        density: &Array2<f64>,
        direction: &Array2<f64>,
        start: usize,
        end: usize,
        ao: &ScreenedAoBatch,
    ) -> Result<Array2<f64>> {
        let retained = ao.retained_ao_count();
        if retained == 0 {
            return Ok(Array2::zeros((0, 0)));
        }
        let ground = self.evaluate_density(density, None, start, end, ao)?;
        let response = self.direction_batch(direction, start, end, ao)?;
        let point_count = end - start;

        // The ground-state potential is deliberately absent. Its only
        // appearance in the kernel, `2 v_sigma grad(n)`, differentiates into
        // the `4 delta_v_sigma grad(n)` term below, so evaluating it here
        // would be dead work.
        let mut kernels = vec![RestrictedMggaKernelOutput::default(); point_count];
        self.functional.evaluate_restricted_kernel_batch(
            &ground.rho,
            &ground.sigma,
            &ground.tau,
            &mut kernels,
        )?;
        // Use the same spin-summed K[Q,Q] as the explicit nuclear
        // derivative. The AO tau contraction alone carries a factor 1/2.
        let mut coefficients = self.functional.evaluate_restricted_potential_curvature(
            &ground.rho,
            &ground.sigma,
            &ground.tau,
            &kernels,
            &|p| {
                (
                    std::array::from_fn(|axis| ground.gradient[axis][p]),
                    [
                        response.rho[p],
                        response.gradient[0][p],
                        response.gradient[1][p],
                        response.gradient[2][p],
                        response.tau[p],
                    ],
                )
            },
        )?;
        for (p, row) in coefficients.iter_mut().enumerate() {
            let weight = self.grid.weights()[start + p];
            for v in row.iter_mut() {
                *v *= weight;
            }
            row[4] *= 0.5;
        }
        descriptor_factor::contract(&ao.values, &ao.gradient, &coefficients)
    }

    /// Polarized `g^xc` contracted twice with a spin-resolved direction.
    ///
    /// The normalisation matches [`Self::apply_unrestricted_kernel`], so a
    /// caller scaling one must scale the other identically.
    pub fn apply_unrestricted_third_derivative(
        &self,
        alpha_density: &Array2<f64>,
        beta_density: &Array2<f64>,
        alpha_direction: &Array2<f64>,
        beta_direction: &Array2<f64>,
    ) -> Result<(Array2<f64>, Array2<f64>)> {
        let number_of_aos = self.basis.number_of_aos();
        for (label, matrix) in [
            ("alpha ground-state density", alpha_density),
            ("beta ground-state density", beta_density),
            ("alpha transition density", alpha_direction),
            ("beta transition density", beta_direction),
        ] {
            if matrix.dim() != (number_of_aos, number_of_aos) {
                bail!("meta-GGA {label} dimension does not match the prepared AO basis");
            }
            if matrix.iter().any(|value| !value.is_finite()) {
                bail!("meta-GGA {label} contains a non-finite value");
            }
        }
        if !self.functional.supports_third_derivatives() {
            bail!(
                "the exchange-correlation functional does not provide analytic third \
                 derivatives, which an excited-state gradient needs"
            );
        }

        let _blas_guard = SingleThreadedBlas::acquire();
        let mut alpha = Array2::<f64>::zeros((number_of_aos, number_of_aos));
        let mut beta = Array2::<f64>::zeros((number_of_aos, number_of_aos));
        let mut accumulate = |partial: (Array2<f64>, Array2<f64>), active: &[u32]| {
            for (target, source) in [(&mut alpha, &partial.0), (&mut beta, &partial.1)] {
                for (row, &row_ao) in active.iter().enumerate() {
                    for (column, &column_ao) in active.iter().enumerate() {
                        target[(row_ao as usize, column_ao as usize)] += source[(row, column)];
                    }
                }
            }
        };

        match &self.ao_storage {
            AoStorage::Cached(batches) => {
                for batch in batches {
                    let partial = self.third_derivative_batch(
                        alpha_density,
                        beta_density,
                        alpha_direction,
                        beta_direction,
                        batch.start,
                        batch.end,
                        &batch.values,
                    )?;
                    accumulate(partial, &batch.values.active);
                }
            }
            AoStorage::OnDemand => {
                for start in (0..self.grid.len()).step_by(self.batch_size) {
                    let end = (start + self.batch_size).min(self.grid.len());
                    let ao = ScreenedAoBatch::from_complete(
                        &self
                            .basis
                            .evaluate_batch_with_gradient(self.grid.batch(start..end)),
                        super::AO_SCREENING_THRESHOLD,
                    );
                    let partial = self.third_derivative_batch(
                        alpha_density,
                        beta_density,
                        alpha_direction,
                        beta_direction,
                        start,
                        end,
                        &ao,
                    )?;
                    accumulate(partial, &ao.active);
                }
            }
        }
        // The descriptor contraction accumulates a lower triangle only.
        super::mirror_lower_triangle(&mut alpha);
        super::mirror_lower_triangle(&mut beta);
        Ok((alpha, beta))
    }

    /// One grid batch, deliberately the same shape as the kernel batch it
    /// differentiates.
    #[allow(clippy::too_many_arguments)]
    fn third_derivative_batch(
        &self,
        alpha_density: &Array2<f64>,
        beta_density: &Array2<f64>,
        alpha_direction: &Array2<f64>,
        beta_direction: &Array2<f64>,
        start: usize,
        end: usize,
        ao: &ScreenedAoBatch,
    ) -> Result<(Array2<f64>, Array2<f64>)> {
        if ao.retained_ao_count() == 0 {
            return Ok((Array2::zeros((0, 0)), Array2::zeros((0, 0))));
        }
        let ground =
            self.evaluate_spin_density(alpha_density, beta_density, None, start, end, ao)?;
        let direction = [
            self.direction_batch(alpha_direction, start, end, ao)?,
            self.direction_batch(beta_direction, start, end, ao)?,
        ];
        let point_count = end - start;

        let mut kernels = vec![MggaKernelOutput::default(); point_count];
        self.functional.evaluate_spin_kernel_batch(
            &ground.rho_alpha,
            &ground.rho_beta,
            &ground.sigma_aa,
            &ground.sigma_ab,
            &ground.sigma_bb,
            &ground.tau_alpha,
            &ground.tau_beta,
            &mut kernels,
        )?;
        let mut third = vec![MggaThirdDerivativeOutput::default(); point_count];
        self.functional.evaluate_spin_third_derivative_batch(
            &ground.rho_alpha,
            &ground.rho_beta,
            &ground.sigma_aa,
            &ground.sigma_ab,
            &ground.sigma_bb,
            &ground.tau_alpha,
            &ground.tau_beta,
            &mut third,
        )?;

        let ground_gradient = [&ground.gradient_alpha, &ground.gradient_beta];
        let mut alpha_coefficients = Vec::with_capacity(point_count);
        let mut beta_coefficients = Vec::with_capacity(point_count);
        for point in 0..point_count {
            let weight = self.grid.weights()[start + point];
            let kernel = kernels[point];
            let g3 = third[point];
            let n = [direction[0].rho[point], direction[1].rho[point]];
            let delta_tau = [direction[0].tau[point], direction[1].tau[point]];

            // `delta_sigma` is the kernel's own variation; `sigma_slope` is its
            // lambda derivative, the only place the direction gradient enters
            // quadratically. `delta_tau` has no lambda derivative at all.
            let mut delta_sigma = [0.0; 3];
            let mut sigma_slope = [0.0; 3];
            for axis in 0..3 {
                let (ga, gb) = (
                    ground_gradient[0][axis][point],
                    ground_gradient[1][axis][point],
                );
                let (na, nb) = (
                    direction[0].gradient[axis][point],
                    direction[1].gradient[axis][point],
                );
                delta_sigma[0] += 2.0 * ga * na;
                delta_sigma[1] += ga * nb + gb * na;
                delta_sigma[2] += 2.0 * gb * nb;
                sigma_slope[0] += 2.0 * na * na;
                sigma_slope[1] += 2.0 * na * nb;
                sigma_slope[2] += 2.0 * nb * nb;
            }

            // The lambda slope of one second-derivative block: the third
            // derivative contracted with the direction, in the same pattern the
            // kernel uses to contract the second derivative.
            let slope_of = |pick: &dyn Fn(usize, usize) -> (f64, f64, f64)| {
                // `pick` returns the third derivative with a rho, a sigma or a
                // tau index appended; the three are summed with their
                // respective variations.
                let mut total = 0.0;
                for t in 0..2 {
                    total += pick(0, t).0 * n[t];
                }
                for p in 0..3 {
                    total += pick(1, p).1 * delta_sigma[p];
                }
                for t in 0..2 {
                    total += pick(2, t).2 * delta_tau[t];
                }
                total
            };
            let slope_rho_rho = |a: usize, b: usize| {
                slope_of(&|kind, index| match kind {
                    0 => (g3.rho_rho_rho(a, b, index), 0.0, 0.0),
                    1 => (0.0, g3.rho_rho_sigma(a, b, index), 0.0),
                    _ => (0.0, 0.0, g3.rho_rho_tau(a, b, index)),
                })
            };
            let slope_rho_sigma = |a: usize, p: usize| {
                slope_of(&|kind, index| match kind {
                    0 => (g3.rho_rho_sigma(a, index, p), 0.0, 0.0),
                    1 => (0.0, g3.rho_sigma_sigma(a, p, index), 0.0),
                    _ => (0.0, 0.0, g3.rho_sigma_tau(a, p, index)),
                })
            };
            let slope_rho_tau = |a: usize, s: usize| {
                slope_of(&|kind, index| match kind {
                    0 => (g3.rho_rho_tau(a, index, s), 0.0, 0.0),
                    1 => (0.0, g3.rho_sigma_tau(a, index, s), 0.0),
                    _ => (0.0, 0.0, g3.rho_tau_tau(a, s, index)),
                })
            };
            let slope_sigma_sigma = |p: usize, q: usize| {
                slope_of(&|kind, index| match kind {
                    0 => (g3.rho_sigma_sigma(index, p, q), 0.0, 0.0),
                    1 => (0.0, g3.sigma_sigma_sigma(p, q, index), 0.0),
                    _ => (0.0, 0.0, g3.sigma_sigma_tau(p, q, index)),
                })
            };
            let slope_sigma_tau = |p: usize, s: usize| {
                slope_of(&|kind, index| match kind {
                    0 => (g3.rho_sigma_tau(index, p, s), 0.0, 0.0),
                    1 => (0.0, g3.sigma_sigma_tau(p, index, s), 0.0),
                    _ => (0.0, 0.0, g3.sigma_tau_tau(p, s, index)),
                })
            };
            let slope_tau_tau = |s: usize, t: usize| {
                slope_of(&|kind, index| match kind {
                    0 => (g3.rho_tau_tau(index, s, t), 0.0, 0.0),
                    1 => (0.0, g3.sigma_tau_tau(index, s, t), 0.0),
                    _ => (0.0, 0.0, g3.tau_tau_tau(s, t, index)),
                })
            };

            // The kernel's own variations, reused rather than recomputed.
            let delta_v_sigma = std::array::from_fn::<_, 3, _>(|p| {
                (0..2).map(|t| kernel.rho_sigma(t, p) * n[t]).sum::<f64>()
                    + (0..3)
                        .map(|q| kernel.sigma_sigma(p, q) * delta_sigma[q])
                        .sum::<f64>()
                    + (0..2)
                        .map(|t| kernel.sigma_tau(p, t) * delta_tau[t])
                        .sum::<f64>()
            });

            // The lambda slopes of the three first-derivative variations. Each
            // picks up an extra term where the *kernel* meets `sigma_slope`,
            // because `dsigma` itself moves.
            let slope_v_rho = std::array::from_fn::<_, 2, _>(|s| {
                (0..2).map(|t| slope_rho_rho(s, t) * n[t]).sum::<f64>()
                    + (0..3)
                        .map(|p| slope_rho_sigma(s, p) * delta_sigma[p])
                        .sum::<f64>()
                    + (0..2)
                        .map(|t| slope_rho_tau(s, t) * delta_tau[t])
                        .sum::<f64>()
                    + (0..3)
                        .map(|p| kernel.rho_sigma(s, p) * sigma_slope[p])
                        .sum::<f64>()
            });
            let slope_v_sigma = std::array::from_fn::<_, 3, _>(|p| {
                (0..2).map(|t| slope_rho_sigma(t, p) * n[t]).sum::<f64>()
                    + (0..3)
                        .map(|q| slope_sigma_sigma(p, q) * delta_sigma[q])
                        .sum::<f64>()
                    + (0..2)
                        .map(|t| slope_sigma_tau(p, t) * delta_tau[t])
                        .sum::<f64>()
                    + (0..3)
                        .map(|q| kernel.sigma_sigma(p, q) * sigma_slope[q])
                        .sum::<f64>()
            });
            let slope_v_tau = std::array::from_fn::<_, 2, _>(|s| {
                (0..2).map(|t| slope_rho_tau(t, s) * n[t]).sum::<f64>()
                    + (0..3)
                        .map(|p| slope_sigma_tau(p, s) * delta_sigma[p])
                        .sum::<f64>()
                    + (0..2)
                        .map(|t| slope_tau_tau(s, t) * delta_tau[t])
                        .sum::<f64>()
                    + (0..3)
                        .map(|p| kernel.sigma_tau(p, s) * sigma_slope[p])
                        .sum::<f64>()
            });

            let mut alpha_gradient = [0.0; 3];
            let mut beta_gradient = [0.0; 3];
            for axis in 0..3 {
                let (ga, gb) = (
                    ground_gradient[0][axis][point],
                    ground_gradient[1][axis][point],
                );
                let (na, nb) = (
                    direction[0].gradient[axis][point],
                    direction[1].gradient[axis][point],
                );
                alpha_gradient[axis] = weight
                    * (2.0 * slope_v_sigma[0] * ga
                        + 4.0 * delta_v_sigma[0] * na
                        + slope_v_sigma[1] * gb
                        + 2.0 * delta_v_sigma[1] * nb);
                beta_gradient[axis] = weight
                    * (2.0 * slope_v_sigma[2] * gb
                        + 4.0 * delta_v_sigma[2] * nb
                        + slope_v_sigma[1] * ga
                        + 2.0 * delta_v_sigma[1] * na);
            }
            alpha_coefficients.push([
                weight * slope_v_rho[0],
                alpha_gradient[0],
                alpha_gradient[1],
                alpha_gradient[2],
                0.5 * weight * slope_v_tau[0],
            ]);
            beta_coefficients.push([
                weight * slope_v_rho[1],
                beta_gradient[0],
                beta_gradient[1],
                beta_gradient[2],
                0.5 * weight * slope_v_tau[1],
            ]);
        }

        Ok((
            descriptor_factor::contract(&ao.values, &ao.gradient, &alpha_coefficients)?,
            descriptor_factor::contract(&ao.values, &ao.gradient, &beta_coefficients)?,
        ))
    }
}
