//! Third functional derivatives of an LDA on the quadrature grid.
//!
//! The local counterpart of [`super::gga_third_derivative`] and
//! [`super::spin_gga_third_derivative`]. Furche Eqs. (21) and (24) each carry
//!
//! ```text
//! 2 sum_{kc sigma' , ld sigma''} g^xc_{pq sigma, kc sigma', ld sigma''}
//!     (X+Y)_{kc sigma'} (X+Y)_{ld sigma''}
//! ```
//!
//! and for a local functional it collapses to almost nothing. Writing `n` for
//! the effective density of Eq. (32), the kernel is
//!
//! ```text
//! K[n]_{mu nu} = integral w f_rr n chi chi
//! ```
//!
//! and differentiating along `rho -> rho + lambda n`, where
//! `d f_rr / d lambda = f_rrr n`, gives the same shape with one coefficient
//! instead of three:
//!
//! ```text
//! G[n,n]_{mu nu} = integral w f_rrr n^2 chi chi
//! ```
//!
//! The polarized case is the same statement with the spin sums written out:
//! `K_s = integral w sum_t f_{st} n_t chi chi` becomes
//! `G_s = integral w sum_{tu} f_{stu} n_t n_u chi chi`.
//!
//! # Why this is a separate file rather than the GGA path with zero sigma
//!
//! An LDA *is* a GGA whose energy does not depend on `sigma`, so the GGA
//! machinery would give the right answer. It would also evaluate AO gradients
//! at every grid point and multiply all of them by zero, and it would route
//! through LibXC's GGA handle for a functional that has an LDA one. The
//! derivation above is three lines; the saving is not worth the indirection.

use anyhow::{bail, Context, Result};
use ndarray::Array2;

use super::functionals::{LdaThirdDerivativeFunctional, LdaThirdDerivativeOutput};
use super::xc_integrator::PreparedXcIntegrator;
use crate::numeric::blas_threads::SingleThreadedBlas;
use crate::numeric::linalg::{Backend, LinAlg};

impl<F: LdaThirdDerivativeFunctional> PreparedXcIntegrator<F> {
    /// `g^xc` contracted twice with one density direction.
    ///
    /// `density` is the ground-state density, which fixes every functional
    /// derivative; `direction` is the symmetric AO transition density, and it
    /// enters quadratically. The result has the same normalisation as
    /// [`PreparedXcIntegrator::apply_restricted_kernel`], so a caller scaling
    /// one must scale the other identically.
    pub fn apply_restricted_third_derivative(
        &self,
        density: &Array2<f64>,
        direction: &Array2<f64>,
    ) -> Result<Array2<f64>> {
        self.third_derivative_driver(
            [density, density],
            [direction, direction],
            /* restricted = */ true,
        )
        .map(|(alpha, _)| alpha)
    }

    /// `g^xc` contracted twice with a spin-resolved direction.
    ///
    /// The normalisation matches
    /// [`PreparedXcIntegrator::apply_unrestricted_kernel`].
    pub fn apply_unrestricted_third_derivative(
        &self,
        alpha_density: &Array2<f64>,
        beta_density: &Array2<f64>,
        alpha_direction: &Array2<f64>,
        beta_direction: &Array2<f64>,
    ) -> Result<(Array2<f64>, Array2<f64>)> {
        self.third_derivative_driver(
            [alpha_density, beta_density],
            [alpha_direction, beta_direction],
            /* restricted = */ false,
        )
    }

    /// Both cases, which differ only in how the point weight is reduced.
    fn third_derivative_driver(
        &self,
        density: [&Array2<f64>; 2],
        direction: [&Array2<f64>; 2],
        restricted: bool,
    ) -> Result<(Array2<f64>, Array2<f64>)> {
        let number_of_aos = self.number_of_aos();
        for matrix in density.iter().chain(direction.iter()) {
            if matrix.dim() != (number_of_aos, number_of_aos) {
                bail!("DFT LDA third-derivative density does not match the prepared AO basis");
            }
            if matrix.iter().any(|value| !value.is_finite()) {
                bail!("DFT LDA third-derivative density contains a non-finite value");
            }
        }
        if !self.functional.supports_third_derivatives() {
            bail!(
                "the exchange-correlation functional does not provide analytic third \
                 derivatives, which an excited-state gradient needs"
            );
        }

        let _blas_guard = SingleThreadedBlas::acquire();
        let linalg = LinAlg::new(Backend::Auto)
            .context("failed to initialize linear algebra for the LDA third derivative")?;
        let mut alpha = Array2::<f64>::zeros((number_of_aos, number_of_aos));
        let mut beta = Array2::<f64>::zeros((number_of_aos, number_of_aos));

        let mut accumulate = |start: usize, ao: &Array2<f64>| -> Result<()> {
            let (a, b) =
                self.third_derivative_batch(density, direction, start, ao, &linalg, restricted)?;
            alpha += &a;
            beta += &b;
            Ok(())
        };
        match self.ao_storage_batches() {
            Some(batches) => {
                for (start, values) in batches {
                    accumulate(start, values)?;
                }
            }
            None => {
                for start in (0..self.grid.len()).step_by(self.batch_size) {
                    let end = (start + self.batch_size).min(self.grid.len());
                    let values = self.basis.evaluate_batch(self.grid.batch(start..end));
                    accumulate(start, &values)?;
                }
            }
        }
        super::xc_integrator::symmetrize_xc_matrix(&mut alpha);
        super::xc_integrator::symmetrize_xc_matrix(&mut beta);
        Ok((alpha, beta))
    }

    /// One grid batch, deliberately the same shape as the kernel batch it
    /// differentiates: the weight changes, the AO contraction does not.
    #[allow(clippy::too_many_arguments)]
    fn third_derivative_batch(
        &self,
        density: [&Array2<f64>; 2],
        direction: [&Array2<f64>; 2],
        start: usize,
        ao: &Array2<f64>,
        linalg: &LinAlg,
        restricted: bool,
    ) -> Result<(Array2<f64>, Array2<f64>)> {
        let point_count = ao.ncols();
        let number_of_aos = self.number_of_aos();
        // The grid fields: both ground-state spin densities and both
        // directions. For the restricted case the two halves are the same
        // matrix, so `rho` below is the total and `n` the total direction.
        let field = |matrix: &Array2<f64>| -> Vec<f64> {
            let product = linalg.matmul(matrix, ao);
            (0..point_count)
                .map(|point| {
                    (0..number_of_aos)
                        .map(|index| ao[(index, point)] * product[(index, point)])
                        .sum::<f64>()
                })
                .collect()
        };
        let rho = [field(density[0]), field(density[1])];
        let n = [field(direction[0]), field(direction[1])];

        let mut alpha_weight = vec![0.0; point_count];
        let mut beta_weight = vec![0.0; point_count];
        if restricted {
            // `rho[0]` and `n[0]` are already the totals here.
            let total: Vec<f64> = rho[0].iter().map(|value| value.max(0.0)).collect();
            let mut third = vec![0.0; point_count];
            self.functional
                .evaluate_restricted_third_derivative_batch(&total, &mut third)?;
            for point in 0..point_count {
                let value = n[0][point];
                alpha_weight[point] =
                    self.grid.weights()[start + point] * third[point] * value * value;
            }
        } else {
            let rho_alpha: Vec<f64> = rho[0].iter().map(|value| value.max(0.0)).collect();
            let rho_beta: Vec<f64> = rho[1].iter().map(|value| value.max(0.0)).collect();
            let mut third = vec![LdaThirdDerivativeOutput::default(); point_count];
            self.functional
                .evaluate_third_derivative_batch(&rho_alpha, &rho_beta, &mut third)?;
            for point in 0..point_count {
                let g3 = third[point];
                let weight = self.grid.weights()[start + point];
                let contract = |spin: usize| -> f64 {
                    let mut total = 0.0;
                    for other in 0..2 {
                        for third_index in 0..2 {
                            total += g3.rho_rho_rho(spin, other, third_index)
                                * n[other][point]
                                * n[third_index][point];
                        }
                    }
                    total
                };
                alpha_weight[point] = weight * contract(0);
                beta_weight[point] = weight * contract(1);
            }
        }

        let build = |weights: &[f64]| -> Result<Array2<f64>> {
            if weights.iter().any(|value| !value.is_finite()) {
                bail!(
                    "the LDA third derivative is non-finite in the grid batch starting at {start}"
                );
            }
            let mut weighted = Array2::<f64>::zeros(ao.raw_dim());
            for point in 0..point_count {
                for index in 0..number_of_aos {
                    weighted[(index, point)] = ao[(index, point)] * weights[point];
                }
            }
            Ok(linalg.matmul_transpose_right_views(weighted.view(), ao.view()))
        };
        Ok((build(&alpha_weight)?, build(&beta_weight)?))
    }
}
