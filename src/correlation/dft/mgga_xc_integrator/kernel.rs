//! The meta-GGA exchange-correlation response kernel on the quadrature grid.
//!
//! The tau-dependent counterpart of the GGA kernel: the directional derivative
//! of the Kohn-Sham potential matrix with respect to the density, which is what
//! `(A+-B)` needs.
//!
//! # What changes relative to a GGA
//!
//! One new variable per spin, and it behaves differently from the others in
//! exactly one respect that is easy to get wrong.
//!
//! The density response is built from an AO density matrix the same way the
//! ground-state density is, **except** for the doubling:
//!
//! ```text
//! n_s      = sum_{mu nu} n^s_{mu nu} chi_mu chi_nu
//! grad n_s = 2 sum_{mu nu} n^s_{mu nu} (grad chi_mu) chi_nu
//! dtau_s   = 1/2 sum_{mu nu} n^s_{mu nu} grad chi_mu . grad chi_nu
//! ```
//!
//! The gradient row carries a factor of two because only one of its two AO
//! indices is differentiated, so the transpose contributes equally. The tau row
//! does **not**, because both indices already carry a gradient and the
//! bilinear form is complete as written. That asymmetry between the two rows is
//! the single easiest thing to get wrong here, and it is the same convention
//! LibXC and the reference implementations use.
//!
//! # The variations
//!
//! With `f` the functional and `delta` the variation along the direction,
//!
//! ```text
//! dsigma_aa = 2 grad(rho_a) . grad(n_a)
//! dsigma_ab = grad(rho_a) . grad(n_b) + grad(rho_b) . grad(n_a)
//! dsigma_bb = 2 grad(rho_b) . grad(n_b)
//! ```
//!
//! and each first derivative varies by the chain rule over all three variable
//! families:
//!
//! ```text
//! dv_rho_s   = sum_t f_{rho_s rho_t} n_t + sum_p f_{rho_s sigma_p} dsigma_p
//!            + sum_t f_{rho_s tau_t} dtau_t
//! dv_sigma_p = sum_t f_{rho_t sigma_p} n_t + sum_q f_{sigma_p sigma_q} dsigma_q
//!            + sum_t f_{sigma_p tau_t} dtau_t
//! dv_tau_s   = sum_t f_{rho_t tau_s} n_t + sum_p f_{sigma_p tau_s} dsigma_p
//!            + sum_t f_{tau_s tau_t} dtau_t
//! ```
//!
//! Note the index orders on the cross families: `rho_sigma` and `rho_tau` and
//! `sigma_tau` are each indexed by their two *different* variable types, so
//! reading one backwards is not caught by symmetry. The accessors on
//! [`MggaKernelOutput`] name which is which, and are pinned against numerical
//! derivatives of the potential.
//!
//! # The contraction
//!
//! Identical in shape to the potential's, which is why it goes through the
//! same [`descriptor_factor::contract`]: an arrow-structured coefficient
//! triple `[value, gradient, tau]` giving
//!
//! ```text
//! a chi_mu chi_nu + sum_i b_i (d_i chi_mu chi_nu + chi_mu d_i chi_nu)
//!   + t sum_i d_i chi_mu d_i chi_nu
//! ```
//!
//! The potential supplies `a = w v_rho`, `b = w (2 v_sigma_ss grad rho_s + ...)`
//! and `t = w v_tau / 2`; the kernel supplies the same with `v` replaced by
//! `dv`, plus the extra gradient terms where the *direction*'s gradient appears
//! against the unvaried `v_sigma`.

use anyhow::{bail, Context, Result};
use ndarray::Array2;

use super::descriptor_factor;
use super::{AoStorage, PreparedMggaXcIntegrator, ScreenedAoBatch};
use crate::correlation::dft::functionals::{
    MggaKernelFunctional, MggaKernelOutput, MggaOutput, RestrictedMggaKernelOutput,
};
use crate::numeric::blas_threads::SingleThreadedBlas;
use crate::numeric::linalg::{Backend, LinAlg};

/// The density response of one spin channel: value, gradient and tau.
///
/// Deliberately **not** a [`super::DensityBatch`]. That type validates and
/// clamps its density to be non-negative, which is right for a ground state
/// and wrong here: a transition density is a difference of products and is
/// routinely negative over large regions of space.
pub(super) struct DirectionBatch {
    pub(super) rho: Vec<f64>,
    pub(super) gradient: [Vec<f64>; 3],
    pub(super) tau: Vec<f64>,
}

impl<F: MggaKernelFunctional> PreparedMggaXcIntegrator<F> {
    /// Applies the polarized meta-GGA kernel to a spin-resolved AO density
    /// direction.
    ///
    /// `alpha_density` and `beta_density` are the ground-state spin densities,
    /// which fix every functional derivative; the two directions are the
    /// symmetric AO transition densities. The normalisation matches the GGA
    /// integrator's `apply_unrestricted_kernel`, so the two are
    /// interchangeable from a response solver's point of view.
    pub fn apply_unrestricted_kernel(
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
            ("alpha density direction", alpha_direction),
            ("beta density direction", beta_direction),
        ] {
            if matrix.dim() != (number_of_aos, number_of_aos) {
                bail!("meta-GGA {label} dimension does not match the prepared AO basis");
            }
            if matrix.iter().any(|value| !value.is_finite()) {
                bail!("meta-GGA {label} contains a non-finite value");
            }
        }
        if !self.functional.supports_kernel() {
            bail!(
                "the exchange-correlation functional does not provide analytic second \
                 derivatives, which a response calculation needs"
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
                    let partial = self.kernel_batch(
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
                    let partial = self.kernel_batch(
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
        // `descriptor_factor::contract` accumulates through a lower-triangular
        // rank-k update, so every partial carries only the lower triangle and
        // the result has to be completed. The potential path does the same
        // thing after its own accumulation.
        super::mirror_lower_triangle(&mut alpha);
        super::mirror_lower_triangle(&mut beta);
        Ok((alpha, beta))
    }

    /// Applies the closed-shell meta-GGA kernel to an AO-density direction.
    ///
    /// The restricted counterpart of [`Self::apply_unrestricted_kernel`], and
    /// the tau-dependent counterpart of the GGA integrator's
    /// `apply_restricted_kernel`. Every argument is a **total**: the converged
    /// closed-shell density and a symmetric transition density in the same
    /// convention, matching [`MggaFunctional::evaluate_restricted`] and the
    /// three `restricted_*_potential` accessors.
    ///
    /// The returned AO matrix is the analytical directional derivative of the
    /// restricted meta-GGA potential matrix, so it compares directly with
    /// `[Vxc(P + h dP) - Vxc(P - h dP)] / (2h)`.
    ///
    /// # Why this is not the polarized path with equal spins
    ///
    /// It would give the same number. It would also evaluate LibXC's polarized
    /// handle, which returns twenty-one second-derivative families where six
    /// suffice, and contract two spin blocks that are equal by construction.
    /// Closing the shell collapses every spin index, and this path is written
    /// to take that reduction rather than undo it afterwards.
    pub fn apply_restricted_kernel(
        &self,
        density: &Array2<f64>,
        direction: &Array2<f64>,
    ) -> Result<Array2<f64>> {
        let number_of_aos = self.basis.number_of_aos();
        for (label, matrix) in [
            ("ground-state density", density),
            ("density direction", direction),
        ] {
            if matrix.dim() != (number_of_aos, number_of_aos) {
                bail!("restricted meta-GGA {label} dimension does not match the prepared AO basis");
            }
            if matrix.iter().any(|value| !value.is_finite()) {
                bail!("restricted meta-GGA {label} contains a non-finite value");
            }
        }
        if !self.functional.supports_kernel() {
            bail!(
                "the exchange-correlation functional does not provide analytic second \
                 derivatives, which a response calculation needs"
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
                    let partial = self.restricted_kernel_batch(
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
                    let partial =
                        self.restricted_kernel_batch(density, direction, start, end, &ao)?;
                    accumulate(partial, &ao.active);
                }
            }
        }
        super::mirror_lower_triangle(&mut response);
        Ok(response)
    }

    /// One grid batch of [`Self::apply_restricted_kernel`].
    ///
    /// The coefficient triple is the potential's with `v` replaced by `dv`,
    /// plus the one term the potential has no counterpart for: the *direction*
    /// gradient contracted against the unvaried `v_sigma`, which is what makes
    /// the kernel a derivative of a gradient-dependent functional rather than
    /// a reweighting of it.
    fn restricted_kernel_batch(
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

        let mut potentials = vec![MggaOutput::default(); point_count];
        self.functional.evaluate_restricted_batch(
            &ground.rho,
            &ground.sigma,
            &ground.tau,
            &mut potentials,
        );
        let mut kernels = vec![RestrictedMggaKernelOutput::default(); point_count];
        self.functional.evaluate_restricted_kernel_batch(
            &ground.rho,
            &ground.sigma,
            &ground.tau,
            &mut kernels,
        )?;

        let coefficients: Vec<[f64; 5]> = (0..point_count)
            .map(|point| {
                let weight = self.grid.weights()[start + point];
                let kernel = kernels[point];
                let n = response.rho[point];
                let dtau = response.tau[point];
                // sigma = |grad rho|^2, so its variation carries the factor of
                // two that the density and tau rows do not.
                let dsigma = 2.0
                    * (0..3)
                        .map(|axis| ground.gradient[axis][point] * response.gradient[axis][point])
                        .sum::<f64>();
                let dv_rho = kernel.density_density * n
                    + kernel.density_sigma * dsigma
                    + kernel.density_tau * dtau;
                let dv_sigma = kernel.density_sigma * n
                    + kernel.sigma_sigma * dsigma
                    + kernel.sigma_tau * dtau;
                let dv_tau =
                    kernel.density_tau * n + kernel.sigma_tau * dsigma + kernel.tau_tau * dtau;
                let v_sigma = potentials[point].restricted_sigma_potential();
                let gradient_row = |axis: usize| {
                    weight
                        * (2.0 * dv_sigma * ground.gradient[axis][point]
                            + 2.0 * v_sigma * response.gradient[axis][point])
                };
                [
                    weight * dv_rho,
                    gradient_row(0),
                    gradient_row(1),
                    gradient_row(2),
                    0.5 * weight * dv_tau,
                ]
            })
            .collect();
        descriptor_factor::contract(&ao.values, &ao.gradient, &coefficients)
    }

    /// The density response of one spin, without the ground-state clamping.
    pub(super) fn direction_batch(
        &self,
        direction: &Array2<f64>,
        start: usize,
        end: usize,
        ao: &ScreenedAoBatch,
    ) -> Result<DirectionBatch> {
        let point_count = end - start;
        let retained = ao.retained_ao_count();
        if retained == 0 {
            return Ok(DirectionBatch {
                rho: vec![0.0; point_count],
                gradient: std::array::from_fn(|_| vec![0.0; point_count]),
                tau: vec![0.0; point_count],
            });
        }
        let mut screened = Array2::<f64>::zeros((retained, retained));
        for (row, &row_ao) in ao.active.iter().enumerate() {
            for (column, &column_ao) in ao.active.iter().enumerate() {
                screened[(row, column)] = direction[(row_ao as usize, column_ao as usize)];
            }
        }
        let linalg = LinAlg::new(Backend::Auto)
            .context("failed to initialize meta-GGA kernel linear algebra")?;
        let times_values = linalg.matmul(&screened, &ao.values);
        let mut rho = vec![0.0; point_count];
        let mut gradient: [Vec<f64>; 3] = std::array::from_fn(|_| vec![0.0; point_count]);
        let mut tau = vec![0.0; point_count];
        for index in 0..retained {
            for point in 0..point_count {
                let contracted = times_values[(index, point)];
                rho[point] += ao.values[(index, point)] * contracted;
                for axis in 0..3 {
                    gradient[axis][point] += ao.gradient[axis][(index, point)] * contracted;
                }
            }
        }
        for axis in 0..3 {
            let times_gradient = linalg.matmul(&screened, &ao.gradient[axis]);
            for index in 0..retained {
                for point in 0..point_count {
                    tau[point] +=
                        0.5 * ao.gradient[axis][(index, point)] * times_gradient[(index, point)];
                }
            }
        }
        // Only the gradient row doubles; see the module documentation.
        for component in &mut gradient {
            for value in component {
                *value *= 2.0;
            }
        }
        Ok(DirectionBatch {
            rho,
            gradient,
            tau,
        })
    }

    /// One grid batch of [`Self::apply_unrestricted_kernel`].
    #[allow(clippy::too_many_arguments)]
    fn kernel_batch(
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
        let ground =
            self.evaluate_spin_density(alpha_density, beta_density, None, start, end, ao)?;
        let direction = [
            self.direction_batch(alpha_direction, start, end, ao)?,
            self.direction_batch(beta_direction, start, end, ao)?,
        ];
        let point_count = end - start;

        let mut values = vec![MggaOutput::default(); point_count];
        self.functional.evaluate_batch(
            &ground.rho_alpha,
            &ground.rho_beta,
            &ground.sigma_aa,
            &ground.sigma_ab,
            &ground.sigma_bb,
            &ground.tau_alpha,
            &ground.tau_beta,
            &mut values,
        );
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

        let ground_gradient = [&ground.gradient_alpha, &ground.gradient_beta];
        let mut alpha_coefficients = Vec::with_capacity(point_count);
        let mut beta_coefficients = Vec::with_capacity(point_count);
        for point in 0..point_count {
            let weight = self.grid.weights()[start + point];
            let kernel = kernels[point];
            let value = values[point];
            let n = [direction[0].rho[point], direction[1].rho[point]];
            let delta_tau = [direction[0].tau[point], direction[1].tau[point]];

            let mut delta_sigma = [0.0; 3];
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
            }

            // The chain rule over all three variable families. The index order
            // on each cross family is the accessor's, not a guess: `rho_sigma`
            // takes (spin, sigma), `rho_tau` takes (spin, tau), `sigma_tau`
            // takes (sigma, spin).
            let delta_v_rho = std::array::from_fn::<_, 2, _>(|spin| {
                (0..2).map(|t| kernel.rho_rho(spin, t) * n[t]).sum::<f64>()
                    + (0..3)
                        .map(|p| kernel.rho_sigma(spin, p) * delta_sigma[p])
                        .sum::<f64>()
                    + (0..2)
                        .map(|t| kernel.rho_tau(spin, t) * delta_tau[t])
                        .sum::<f64>()
            });
            let delta_v_sigma = std::array::from_fn::<_, 3, _>(|p| {
                (0..2).map(|t| kernel.rho_sigma(t, p) * n[t]).sum::<f64>()
                    + (0..3)
                        .map(|q| kernel.sigma_sigma(p, q) * delta_sigma[q])
                        .sum::<f64>()
                    + (0..2)
                        .map(|t| kernel.sigma_tau(p, t) * delta_tau[t])
                        .sum::<f64>()
            });
            let delta_v_tau = std::array::from_fn::<_, 2, _>(|spin| {
                (0..2).map(|t| kernel.rho_tau(t, spin) * n[t]).sum::<f64>()
                    + (0..3)
                        .map(|p| kernel.sigma_tau(p, spin) * delta_sigma[p])
                        .sum::<f64>()
                    + (0..2)
                        .map(|t| kernel.tau_tau(spin, t) * delta_tau[t])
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
                    * (2.0 * delta_v_sigma[0] * ga
                        + 2.0 * value.potential_sigma_aa * na
                        + delta_v_sigma[1] * gb
                        + value.potential_sigma_ab * nb);
                beta_gradient[axis] = weight
                    * (2.0 * delta_v_sigma[2] * gb
                        + 2.0 * value.potential_sigma_bb * nb
                        + delta_v_sigma[1] * ga
                        + value.potential_sigma_ab * na);
            }
            alpha_coefficients.push([
                weight * delta_v_rho[0],
                alpha_gradient[0],
                alpha_gradient[1],
                alpha_gradient[2],
                0.5 * weight * delta_v_tau[0],
            ]);
            beta_coefficients.push([
                weight * delta_v_rho[1],
                beta_gradient[0],
                beta_gradient[1],
                beta_gradient[2],
                0.5 * weight * delta_v_tau[1],
            ]);
        }

        Ok((
            descriptor_factor::contract(&ao.values, &ao.gradient, &alpha_coefficients)?,
            descriptor_factor::contract(&ao.values, &ao.gradient, &beta_coefficients)?,
        ))
    }
}
