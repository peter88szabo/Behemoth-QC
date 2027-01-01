//! Third functional derivatives of a spin-polarized GGA on the quadrature grid.
//!
//! The open-shell counterpart of [`super::gga_third_derivative`]. Furche
//! Eqs. (21) and (24) carry
//!
//! ```text
//! 2 sum_{kc sigma' , ld sigma''} g^xc_{pq sigma, kc sigma', ld sigma''}
//!     (X+Y)_{kc sigma'} (X+Y)_{ld sigma''}
//! ```
//!
//! and on an unrestricted reference the transition density has two independent
//! spin blocks, so the unpolarized shortcut the restricted path takes is not
//! available. All four LibXC third-derivative families are needed.
//!
//! # How the weights are obtained
//!
//! Not by writing out `g^xc` index by index -- with two densities and three
//! gradient invariants there are thirty-five independent components, and a
//! transposed pair is completely silent. Instead this differentiates the
//! *kernel* along `rho -> rho + lambda n`, exactly as the restricted file
//! does, so the result keeps the kernel's AO contraction and only the point
//! weights change.
//!
//! Writing the polarized kernel of `apply_unrestricted_kernel` as
//!
//! ```text
//! value_s = 1/2 w dv_rho_s
//! axis_a  = w ( 2 dv_sigma_aa grad(rho_a) + 2 v_sigma_aa grad(n_a)
//!             +   dv_sigma_ab grad(rho_b) +   v_sigma_ab grad(n_b) )
//! ```
//!
//! three things move under `lambda`: the ground-state gradients, with
//! `d grad(rho_s) / d lambda = grad(n_s)`; the gradient-invariant variations,
//! with `d dsigma_pq / d lambda = 2 grad(n_p) . grad(n_q)`; and the derivative
//! coefficients themselves, which is where the third derivatives enter. Note
//! that `d v_sigma_p / d lambda` is just `dv_sigma_p`, the kernel's own
//! variation, so no new quantity is needed for that piece. The result is
//!
//! ```text
//! value_s = 1/2 w d2v_rho_s
//! axis_a  = w ( 2 d2v_sigma_aa grad(rho_a) + 4 dv_sigma_aa grad(n_a)
//!             +   d2v_sigma_ab grad(rho_b) + 2 dv_sigma_ab grad(n_b) )
//! ```
//!
//! where `d2` denotes the `lambda` slope of the kernel variation. The `4` and
//! the `2` are each two separate contributions that happen to coincide: one
//! from differentiating the coefficient, one from differentiating the
//! ground-state gradient. They are written as `4` and `2` rather than as sums
//! because the derivation above is the record of where they came from.
//!
//! The beta block is the same with `a` and `b` exchanged, which is why the
//! mixed `sigma_ab` term appears in both and the pure ones do not.

use anyhow::{bail, Context, Result};
use ndarray::Array2;

use super::functionals::{
    GgaThirdDerivativeFunctional, SpinGgaKernelOutput, SpinGgaThirdDerivativeOutput,
};
use super::gga_xc_integrator::{
    complete_gga_xc_matrix, contract_screened_density_direction, scatter_screened_matrix,
    AoStorage, PreparedGgaXcIntegrator, ScreenedAoBatch, AO_SCREENING_THRESHOLD,
};
use crate::numeric::blas_threads::SingleThreadedBlas;
use crate::numeric::linalg::{Backend, LinAlg};

impl<F: GgaThirdDerivativeFunctional> PreparedGgaXcIntegrator<F> {
    /// Polarized `g^xc` contracted twice with one spin-resolved direction.
    ///
    /// `alpha_density` and `beta_density` are the ground-state densities,
    /// which fix every functional derivative. The two directions are the
    /// effective density of Eq. (32), the symmetric AO transition density of
    /// each spin, and they enter quadratically.
    ///
    /// The normalisation matches
    /// `PreparedGgaXcIntegrator::apply_unrestricted_kernel`, so a caller that
    /// scales one by a coupling factor must scale the other the same way.
    pub fn apply_unrestricted_third_derivative(
        &self,
        alpha_density: &Array2<f64>,
        beta_density: &Array2<f64>,
        alpha_direction: &Array2<f64>,
        beta_direction: &Array2<f64>,
    ) -> Result<(Array2<f64>, Array2<f64>)> {
        let number_of_aos = self.number_of_aos();
        for (label, matrix) in [
            ("alpha ground-state density", alpha_density),
            ("beta ground-state density", beta_density),
            ("alpha transition density", alpha_direction),
            ("beta transition density", beta_direction),
        ] {
            if matrix.dim() != (number_of_aos, number_of_aos) {
                bail!("DFT GGA {label} dimension does not match the prepared AO basis");
            }
            if matrix.iter().any(|value| !value.is_finite()) {
                bail!("DFT GGA {label} contains a non-finite value");
            }
        }
        if !self.functional.supports_third_derivatives() {
            bail!(
                "the exchange-correlation functional does not provide analytic third \
                 derivatives, which an excited-state gradient needs"
            );
        }

        let _blas_guard = SingleThreadedBlas::acquire();
        let mut alpha_response = Array2::<f64>::zeros((number_of_aos, number_of_aos));
        let mut beta_response = Array2::<f64>::zeros((number_of_aos, number_of_aos));
        let mut accumulate = |partial: (Array2<f64>, Array2<f64>), active: &[u32]| {
            scatter_screened_matrix(&mut alpha_response, &partial.0, active);
            scatter_screened_matrix(&mut beta_response, &partial.1, active);
        };
        match &self.ao_storage {
            AoStorage::Cached(batches) => {
                for batch in batches {
                    let partial = self.unrestricted_third_derivative_batch(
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
                        AO_SCREENING_THRESHOLD,
                    );
                    let partial = self.unrestricted_third_derivative_batch(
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
        complete_gga_xc_matrix(&mut alpha_response);
        complete_gga_xc_matrix(&mut beta_response);
        Ok((alpha_response, beta_response))
    }

    /// One grid batch of [`Self::apply_unrestricted_third_derivative`].
    #[allow(clippy::too_many_arguments)]
    fn unrestricted_third_derivative_batch(
        &self,
        alpha_density: &Array2<f64>,
        beta_density: &Array2<f64>,
        alpha_direction: &Array2<f64>,
        beta_direction: &Array2<f64>,
        start: usize,
        end: usize,
        ao: &ScreenedAoBatch,
    ) -> Result<(Array2<f64>, Array2<f64>)> {
        let retained = ao.retained_ao_count();
        if retained == 0 {
            return Ok((Array2::zeros((0, 0)), Array2::zeros((0, 0))));
        }
        let ground = self.evaluate_spin_density(alpha_density, beta_density, start, end, ao)?;
        let response = [
            contract_screened_density_direction(alpha_direction, ao)?,
            contract_screened_density_direction(beta_direction, ao)?,
        ];
        let point_count = ground.rho_alpha.len();

        let mut kernels = vec![SpinGgaKernelOutput::default(); point_count];
        self.functional.evaluate_spin_kernel_batch(
            &ground.rho_alpha,
            &ground.rho_beta,
            &ground.sigma_aa,
            &ground.sigma_ab,
            &ground.sigma_bb,
            &mut kernels,
        )?;
        let mut third = vec![SpinGgaThirdDerivativeOutput::default(); point_count];
        self.functional.evaluate_spin_third_derivative_batch(
            &ground.rho_alpha,
            &ground.rho_beta,
            &ground.sigma_aa,
            &ground.sigma_ab,
            &ground.sigma_bb,
            &mut third,
        )?;

        let mut value_weight = [vec![0.0; point_count], vec![0.0; point_count]];
        let mut axis_weight =
            std::array::from_fn::<_, 2, _>(|_| std::array::from_fn::<_, 3, _>(|_| vec![0.0; point_count]));
        for point in 0..point_count {
            let ground_gradient = [&ground.gradient_alpha, &ground.gradient_beta];
            // `delta_sigma` is the kernel's own variation of the gradient
            // invariants; `sigma_slope` is its lambda derivative, the only
            // place where the transition gradient enters quadratically.
            let mut delta_sigma = [0.0; 3];
            let mut sigma_slope = [0.0; 3];
            for axis in 0..3 {
                let (ga, gb) = (
                    ground_gradient[0][axis][point],
                    ground_gradient[1][axis][point],
                );
                let (na, nb) = (
                    response[0].gradient[axis][point],
                    response[1].gradient[axis][point],
                );
                delta_sigma[0] += 2.0 * ga * na;
                delta_sigma[1] += na * gb + ga * nb;
                delta_sigma[2] += 2.0 * gb * nb;
                sigma_slope[0] += 2.0 * na * na;
                sigma_slope[1] += 2.0 * na * nb;
                sigma_slope[2] += 2.0 * nb * nb;
            }
            let delta_rho = [response[0].rho[point], response[1].rho[point]];
            let kernel = kernels[point];
            let g3 = third[point];

            // The lambda slopes of the three second-derivative blocks. Each is
            // the third derivative contracted with the direction, in the same
            // pattern the kernel uses to contract the second derivative.
            let slope_of_rho_rho = |first: usize, second: usize| {
                (0..2)
                    .map(|spin| g3.rho_rho_rho(first, second, spin) * delta_rho[spin])
                    .sum::<f64>()
                    + (0..3)
                        .map(|sigma| g3.rho_rho_sigma(first, second, sigma) * delta_sigma[sigma])
                        .sum::<f64>()
            };
            let slope_of_rho_sigma = |spin: usize, sigma: usize| {
                (0..2)
                    .map(|other| g3.rho_rho_sigma(spin, other, sigma) * delta_rho[other])
                    .sum::<f64>()
                    + (0..3)
                        .map(|other| g3.rho_sigma_sigma(spin, sigma, other) * delta_sigma[other])
                        .sum::<f64>()
            };
            let slope_of_sigma_sigma = |first: usize, second: usize| {
                (0..2)
                    .map(|spin| g3.rho_sigma_sigma(spin, first, second) * delta_rho[spin])
                    .sum::<f64>()
                    + (0..3)
                        .map(|other| {
                            g3.sigma_sigma_sigma(first, second, other) * delta_sigma[other]
                        })
                        .sum::<f64>()
            };

            // The kernel's own variation of v_sigma, reused rather than
            // recomputed: it is exactly `d v_sigma / d lambda`.
            let delta_vsigma = std::array::from_fn::<_, 3, _>(|sigma| {
                (0..2)
                    .map(|spin| kernel.density_sigma[spin][sigma] * delta_rho[spin])
                    .sum::<f64>()
                    + (0..3)
                        .map(|other| kernel.sigma_sigma[sigma][other] * delta_sigma[other])
                        .sum::<f64>()
            });
            let slope_vrho = std::array::from_fn::<_, 2, _>(|spin| {
                (0..2)
                    .map(|other| slope_of_rho_rho(spin, other) * delta_rho[other])
                    .sum::<f64>()
                    + (0..3)
                        .map(|sigma| slope_of_rho_sigma(spin, sigma) * delta_sigma[sigma])
                        .sum::<f64>()
                    + (0..3)
                        .map(|sigma| kernel.density_sigma[spin][sigma] * sigma_slope[sigma])
                        .sum::<f64>()
            });
            let slope_vsigma = std::array::from_fn::<_, 3, _>(|sigma| {
                (0..2)
                    .map(|spin| slope_of_rho_sigma(spin, sigma) * delta_rho[spin])
                    .sum::<f64>()
                    + (0..3)
                        .map(|other| slope_of_sigma_sigma(sigma, other) * delta_sigma[other])
                        .sum::<f64>()
                    + (0..3)
                        .map(|other| kernel.sigma_sigma[sigma][other] * sigma_slope[other])
                        .sum::<f64>()
            });
            if !slope_vrho.iter().chain(slope_vsigma.iter()).all(|v| v.is_finite()) {
                bail!(
                    "unrestricted GGA third derivative is non-finite at grid point {}",
                    start + point
                );
            }

            let weight = self.grid.weights()[start + point];
            value_weight[0][point] = 0.5 * weight * slope_vrho[0];
            value_weight[1][point] = 0.5 * weight * slope_vrho[1];
            for axis in 0..3 {
                let (ga, gb) = (
                    ground_gradient[0][axis][point],
                    ground_gradient[1][axis][point],
                );
                let (na, nb) = (
                    response[0].gradient[axis][point],
                    response[1].gradient[axis][point],
                );
                axis_weight[0][axis][point] = weight
                    * (2.0 * slope_vsigma[0] * ga
                        + 4.0 * delta_vsigma[0] * na
                        + slope_vsigma[1] * gb
                        + 2.0 * delta_vsigma[1] * nb);
                axis_weight[1][axis][point] = weight
                    * (2.0 * slope_vsigma[2] * gb
                        + 4.0 * delta_vsigma[2] * nb
                        + slope_vsigma[1] * ga
                        + 2.0 * delta_vsigma[1] * na);
            }
        }

        let linalg = LinAlg::new(Backend::Auto)
            .context("failed to initialize linear algebra for the unrestricted GGA third derivative")?;
        let mut blocks = Vec::with_capacity(2);
        for spin in 0..2 {
            let mut weighted = Array2::<f64>::zeros((retained, point_count));
            for ao_index in 0..retained {
                for point in 0..point_count {
                    weighted[(ao_index, point)] = value_weight[spin][point]
                        * ao.values[(ao_index, point)]
                        + (0..3)
                            .map(|axis| {
                                axis_weight[spin][axis][point]
                                    * ao.gradient[axis][(ao_index, point)]
                            })
                            .sum::<f64>();
                }
            }
            blocks.push(linalg.matmul_transpose_right_views(ao.values.view(), weighted.view()));
        }
        let beta = blocks.pop().expect("two spin blocks");
        let alpha = blocks.pop().expect("two spin blocks");
        Ok((alpha, beta))
    }
}
