//! Third functional derivatives of a GGA on the quadrature grid.
//!
//! Furche Eqs. (21) and (24) each carry a term
//!
//! ```text
//! 2 sum_{kc sigma' , ld sigma''} g^xc_{pq sigma, kc sigma', ld sigma''}
//!     (X+Y)_{kc sigma'} (X+Y)_{ld sigma''}
//! ```
//!
//! and Section III.B says how to get it without new machinery: the
//! excited-state exchange-correlation contributions "are obtained by formally
//! replacing first derivatives of `f` by second and third derivatives,
//! multiplied by an effective density and its gradients on the quadrature
//! grid", the effective density being the first-order density response of
//! Eq. (32) -- the transition density.
//!
//! # The contraction
//!
//! The object built here is the derivative of the kernel with respect to the
//! ground-state density, taken in the direction of the transition density.
//! That is exactly what `g^xc` contracted twice with `(X+Y)` is: if `K` is the
//! second derivative of `E_xc` then `g^xc` is the third, and
//!
//! ```text
//! sum_{JK} g^xc_{IJK} n_J n_K  =  d/d lambda { K_{rho + lambda n}[n] }_I
//! ```
//!
//! Writing the restricted kernel of `apply_restricted_kernel` as
//!
//! ```text
//! K[n]_{mu nu} = integral w { P chi chi + 2 Q . grad(chi chi) }
//!   P = f_rr n + 2 f_rs t
//!   Q = (f_rs n + 2 f_ss t) g + f_s grad n          t = g . grad n
//! ```
//!
//! and differentiating along `rho -> rho + lambda n`, where
//! `d f_xy / d lambda = f_xyr n + 2 f_xys t`, `d g / d lambda = grad n` and
//! `d t / d lambda = |grad n|^2 = u`, gives the same shape with
//!
//! ```text
//! A = f_rrr n^2 + 4 f_rrs n t + 4 f_rss t^2 + 2 f_rs u
//! B = f_rrs n^2 + 4 f_rss n t + 4 f_sss t^2 + 2 f_ss u
//! C = 2 (f_rs n + 2 f_ss t)
//!
//! G[n,n]_{mu nu} = integral w { A chi chi + 2 (B g + C grad n) . grad(chi chi) }
//! ```
//!
//! Three of those four coefficients would be invisible to a check that only
//! looked at the local-density limit, where `t`, `u` and every sigma
//! derivative vanish and `A` collapses to `f_rrr n^2`. The test for this
//! contraction therefore differentiates the kernel numerically rather than
//! comparing against a simplified form.

use anyhow::{bail, Context, Result};
use ndarray::Array2;

use super::functionals::{
    GgaThirdDerivativeFunctional, RestrictedGgaKernelOutput, RestrictedGgaThirdDerivativeOutput,
};
use super::gga_xc_integrator::{
    complete_gga_xc_matrix, contract_screened_density_direction, scatter_screened_matrix,
    AoStorage, PreparedGgaXcIntegrator, ScreenedAoBatch, AO_SCREENING_THRESHOLD,
};
use crate::numeric::blas_threads::SingleThreadedBlas;
use crate::numeric::linalg::{Backend, LinAlg};

impl<F: GgaThirdDerivativeFunctional> PreparedGgaXcIntegrator<F> {
    /// `g^xc` contracted twice with one density direction.
    ///
    /// `density` is the ground-state density, which fixes every functional
    /// derivative. `direction` is the effective density of Eq. (32), the
    /// symmetric AO transition density, and it enters quadratically.
    ///
    /// The result has the same normalisation as
    /// `PreparedGgaXcIntegrator::apply_restricted_kernel`, so a caller that
    /// scales one by a spin or coupling factor must scale the other the same
    /// way.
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
        let mut response = Array2::<f64>::zeros((number_of_aos, number_of_aos));
        match &self.ao_storage {
            AoStorage::Cached(batches) => {
                for batch in batches {
                    let partial = self.third_derivative_batch(
                        density,
                        direction,
                        batch.start,
                        batch.end,
                        &batch.values,
                    )?;
                    scatter_screened_matrix(&mut response, &partial, &batch.values.active);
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
                    let partial =
                        self.third_derivative_batch(density, direction, start, end, &ao)?;
                    scatter_screened_matrix(&mut response, &partial, &ao.active);
                }
            }
        }
        complete_gga_xc_matrix(&mut response);
        Ok(response)
    }

    /// One grid batch of [`Self::apply_restricted_third_derivative`].
    ///
    /// Deliberately the same shape as the kernel batch it differentiates: the
    /// weights change, the AO contraction does not.
    fn third_derivative_batch(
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
        let ground = self.evaluate_density(density, start, end, ao)?;
        let response = contract_screened_density_direction(direction, ao)?;
        let point_count = ground.rho.len();

        let mut kernels = vec![RestrictedGgaKernelOutput::default(); point_count];
        self.functional
            .evaluate_restricted_kernel_batch(&ground.rho, &ground.sigma, &mut kernels)?;
        let mut third = vec![RestrictedGgaThirdDerivativeOutput::default(); point_count];
        self.functional.evaluate_restricted_third_derivative_batch(
            &ground.rho,
            &ground.sigma,
            &mut third,
        )?;

        let mut value_weight = vec![0.0; point_count];
        let mut axis_weight = std::array::from_fn::<_, 3, _>(|_| vec![0.0; point_count]);
        for point in 0..point_count {
            let n = response.rho[point];
            // t = grad(rho) . grad(n), u = |grad n|^2. The kernel batch works
            // with `delta_sigma = 2 t`; both factors of two are written out
            // here rather than folded in, because the coefficients below carry
            // several of them and a hidden one is hard to find later.
            let t: f64 = (0..3)
                .map(|axis| ground.gradient[axis][point] * response.gradient[axis][point])
                .sum();
            let u: f64 = (0..3)
                .map(|axis| response.gradient[axis][point] * response.gradient[axis][point])
                .sum();
            let k = kernels[point];
            let g3 = third[point];

            let a = g3.rrr * n * n + 4.0 * g3.rrs * n * t + 4.0 * g3.rss * t * t
                + 2.0 * k.density_sigma * u;
            let b = g3.rrs * n * n + 4.0 * g3.rss * n * t + 4.0 * g3.sss * t * t
                + 2.0 * k.sigma_sigma * u;
            let c = 2.0 * (k.density_sigma * n + 2.0 * k.sigma_sigma * t);
            if !a.is_finite() || !b.is_finite() || !c.is_finite() {
                bail!(
                    "restricted GGA third derivative is non-finite at grid point {}",
                    start + point
                );
            }

            let weight = self.grid.weights()[start + point];
            value_weight[point] = 0.5 * weight * a;
            for axis in 0..3 {
                axis_weight[axis][point] = 2.0
                    * weight
                    * (b * ground.gradient[axis][point] + c * response.gradient[axis][point]);
            }
        }

        let mut weighted_ao = Array2::<f64>::zeros((retained, point_count));
        for ao_index in 0..retained {
            for point in 0..point_count {
                weighted_ao[(ao_index, point)] = value_weight[point] * ao.values[(ao_index, point)]
                    + (0..3)
                        .map(|axis| axis_weight[axis][point] * ao.gradient[axis][(ao_index, point)])
                        .sum::<f64>();
            }
        }
        let linalg = LinAlg::new(Backend::Auto)
            .context("failed to initialize linear algebra for the GGA third derivative")?;
        Ok(linalg.matmul_transpose_right_views(ao.values.view(), weighted_ao.view()))
    }
}
