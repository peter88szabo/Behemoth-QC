//! AO-direct matrix-free TDA operators.
//!
//! Dense response builders remain the correctness reference. Davidson trial
//! vectors are converted to AO transition densities here, response potentials
//! are applied in AO space, and the result is projected back to `(i,a)` space.
//! Consequently no squared response matrix or four-index MO ERI block is
//! required by this solver path.

use std::cell::Cell;
use std::time::Instant;

use anyhow::{ensure, Context, Result};
use ndarray::{Array1, Array2};

use crate::molecule_integrals::PackedAoEri;

use super::integral_source::{PreparedExchange, PreparedIntegrals};
use crate::numeric::davidson::DavidsonOperator;
use crate::numeric::linalg::{Backend, LinAlg};

use super::types::{
    ExactConfiguration, ExactOperatorTimings, ExactOrbitalSpin, ExactReferenceMethod,
    ExactSpinChannel,
};

pub(crate) trait ExactTdaDavidsonOperator: DavidsonOperator {
    fn reference_method(&self) -> ExactReferenceMethod;
    fn configurations(&self) -> &[ExactConfiguration];
    fn timings(&self) -> ExactOperatorTimings;
}

#[derive(Default)]
struct Counters {
    applications: Cell<usize>,
    transition_density: Cell<f64>,
    coulomb: Cell<f64>,
    exchange: Cell<f64>,
    xc: Cell<f64>,
    projection: Cell<f64>,
}

impl Counters {
    fn snapshot(&self) -> ExactOperatorTimings {
        ExactOperatorTimings {
            applications: self.applications.get(),
            transition_density_seconds: self.transition_density.get(),
            coulomb_seconds: self.coulomb.get(),
            exchange_seconds: self.exchange.get(),
            xc_kernel_seconds: self.xc.get(),
            projection_seconds: self.projection.get(),
        }
    }
}

/// Restricted AO-direct TDA operator.
///
/// `xc_action` receives the symmetric spin-summed transition density. Exact
/// exchange instead contracts the unsymmetric half density: its projection is
/// `(ij|ab)`. Symmetrizing it would incorrectly mix in `(ib|ja)` from B.
pub(crate) struct RestrictedAoTdaOperator<'a, F>
where
    F: Fn(&[Array2<f64>]) -> Result<Vec<Array2<f64>>>,
{
    method: ExactReferenceMethod,
    configurations: Vec<ExactConfiguration>,
    occupied: Array2<f64>,
    virtuals: Array2<f64>,
    gaps: Array1<f64>,
    integrals: &'a PreparedIntegrals<'a>,
    /// Vector-independent exchange work, prepared once for the occupied block.
    exchange: PreparedExchange,
    spin: ExactSpinChannel,
    exact_exchange: f64,
    xc_action: F,
    number_of_aos: usize,
    counters: Counters,
}

impl<'a, F> RestrictedAoTdaOperator<'a, F>
where
    F: Fn(&[Array2<f64>]) -> Result<Vec<Array2<f64>>>,
{
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        method: ExactReferenceMethod,
        orbital_energies: &[f64],
        nocc: usize,
        coefficients: &Array2<f64>,
        integrals: &'a PreparedIntegrals<'a>,
        spin: ExactSpinChannel,
        exact_exchange: f64,
        xc_action: F,
    ) -> Result<Self> {
        let (nao, nmo) = coefficients.dim();
        ensure!(
            spin != ExactSpinChannel::Unrestricted,
            "restricted operator received unrestricted spin"
        );
        ensure!(
            nocc > 0 && nocc < nmo,
            "matrix-free TDA needs occupied and virtual orbitals"
        );
        ensure!(
            orbital_energies.len() == nmo && integrals.number_of_aos() == nao,
            "matrix-free TDA dimensions do not match"
        );
        ensure!(
            exact_exchange.is_finite() && exact_exchange >= 0.0,
            "invalid exact-exchange fraction"
        );
        let nvirt = nmo - nocc;
        let mut configurations = Vec::with_capacity(nocc * nvirt);
        let mut gaps = Array1::zeros(nocc * nvirt);
        for i in 0..nocc {
            for a in 0..nvirt {
                let ia = i * nvirt + a;
                let virtual_orbital = nocc + a;
                let gap = orbital_energies[virtual_orbital] - orbital_energies[i];
                ensure!(gap.is_finite(), "matrix-free TDA orbital gap is not finite");
                gaps[ia] = gap;
                configurations.push(ExactConfiguration {
                    spin: None,
                    occupied: i,
                    virtual_orbital,
                    energy_gap: gap,
                });
            }
        }
        let occupied = coefficients.slice(ndarray::s![.., 0..nocc]).to_owned();
        // A pure functional never contracts exchange; skip the preparation
        // rather than paying a transform whose result is never read.
        let exchange = if exact_exchange > 0.0 {
            integrals.prepare_exchange(&occupied)?
        } else {
            PreparedExchange::Exact
        };
        Ok(Self {
            method,
            configurations,
            occupied,
            virtuals: coefficients.slice(ndarray::s![.., nocc..nmo]).to_owned(),
            gaps,
            integrals,
            exchange,
            spin,
            exact_exchange,
            xc_action,
            number_of_aos: nao,
            counters: Counters::default(),
        })
    }
}

impl<F> DavidsonOperator for RestrictedAoTdaOperator<'_, F>
where
    F: Fn(&[Array2<f64>]) -> Result<Vec<Array2<f64>>>,
{
    fn dimension(&self) -> usize {
        self.gaps.len()
    }

    fn diagonal(&self) -> Result<Array1<f64>> {
        // Exact diagonal construction would itself require one response per
        // configuration. Orbital gaps are the standard cheap preconditioner.
        Ok(self.gaps.clone())
    }

    fn apply(&self, x: &Array1<f64>) -> Result<Array1<f64>> {
        ensure!(
            x.len() == self.gaps.len(),
            "restricted TDA trial-vector size mismatch"
        );
        self.counters
            .applications
            .set(self.counters.applications.get() + 1);
        let linalg = LinAlg::new(Backend::Auto)?;
        let nocc = self.occupied.ncols();
        let nvirt = self.virtuals.ncols();

        let started = Instant::now();
        let amplitudes = Array2::from_shape_vec((nocc, nvirt), x.to_vec())
            .context("could not reshape restricted TDA trial vector")?;
        let left = linalg.matmul_views(self.occupied.view(), amplitudes.view());
        let half = linalg.matmul_transpose_right_views(left.view(), self.virtuals.view());
        // The same half density factored the cheap way for a fitted kernel:
        // C_occ on the left, so the contraction cost follows the occupied count
        // rather than the larger virtual count.
        let right_factor =
            linalg.matmul_transpose_right_views(self.virtuals.view(), amplitudes.view());
        let direction = &half + &half.t();
        self.counters
            .transition_density
            .set(self.counters.transition_density.get() + started.elapsed().as_secs_f64());

        let mut response = Array2::<f64>::zeros((self.number_of_aos, self.number_of_aos));
        if self.spin == ExactSpinChannel::Singlet {
            let started = Instant::now();
            response += &self.integrals.coulomb(&direction)?;
            self.counters
                .coulomb
                .set(self.counters.coulomb.get() + started.elapsed().as_secs_f64());
        }
        if self.exact_exchange > 0.0 {
            let started = Instant::now();
            response.scaled_add(
                -self.exact_exchange,
                &self.exchange.apply(self.integrals, &half, &right_factor)?,
            );
            self.counters
                .exchange
                .set(self.counters.exchange.get() + started.elapsed().as_secs_f64());
        }
        let started = Instant::now();
        response += &(self.xc_action)(std::slice::from_ref(&direction))?.remove(0);
        self.counters
            .xc
            .set(self.counters.xc.get() + started.elapsed().as_secs_f64());

        let started = Instant::now();
        let left = linalg.matmul_views(self.occupied.t(), response.view());
        let projected = linalg.matmul_views(left.view(), self.virtuals.view());
        let mut sigma = Array1::zeros(x.len());
        for i in 0..nocc {
            for a in 0..nvirt {
                let ia = i * nvirt + a;
                sigma[ia] = self.gaps[ia] * x[ia] + projected[(i, a)];
            }
        }
        self.counters
            .projection
            .set(self.counters.projection.get() + started.elapsed().as_secs_f64());
        Ok(sigma)
    }

    fn apply_block(&self, x: &Array2<f64>) -> Result<Array2<f64>> {
        ensure!(
            x.nrows() == self.gaps.len(),
            "restricted TDA trial-block size mismatch"
        );
        if x.ncols() == 1 {
            let sigma = self.apply(&x.column(0).to_owned())?;
            return Array2::from_shape_vec((sigma.len(), 1), sigma.to_vec())
                .context("could not shape one-vector TDA sigma block");
        }
        let linalg = LinAlg::new(Backend::Auto)?;
        let nocc = self.occupied.ncols();
        let nvirt = self.virtuals.ncols();
        let block = x.ncols();
        self.counters
            .applications
            .set(self.counters.applications.get() + block);

        let started = Instant::now();
        let mut halves = Vec::with_capacity(block);
        let mut directions = Vec::with_capacity(block);
        let mut right_factors = Vec::with_capacity(block);
        for vector in 0..block {
            let amplitudes = Array2::from_shape_vec((nocc, nvirt), x.column(vector).to_vec())
                .context("could not reshape restricted TDA trial block")?;
            let left = linalg.matmul_views(self.occupied.view(), amplitudes.view());
            let half = linalg.matmul_transpose_right_views(left.view(), self.virtuals.view());
            right_factors
                .push(linalg.matmul_transpose_right_views(self.virtuals.view(), amplitudes.view()));
            directions.push(&half + &half.t());
            halves.push(half);
        }
        self.counters
            .transition_density
            .set(self.counters.transition_density.get() + started.elapsed().as_secs_f64());
        let mut responses =
            vec![Array2::<f64>::zeros((self.number_of_aos, self.number_of_aos)); block];
        if self.spin == ExactSpinChannel::Singlet {
            let started = Instant::now();
            for vector in 0..block {
                responses[vector] += &self.integrals.coulomb(&directions[vector])?;
            }
            self.counters
                .coulomb
                .set(self.counters.coulomb.get() + started.elapsed().as_secs_f64());
        }
        if self.exact_exchange > 0.0 {
            let started = Instant::now();
            let exchanges = self
                .exchange
                .apply_block(self.integrals, &halves, &right_factors)?;
            for vector in 0..block {
                responses[vector].scaled_add(-self.exact_exchange, &exchanges[vector]);
            }
            self.counters
                .exchange
                .set(self.counters.exchange.get() + started.elapsed().as_secs_f64());
        }
        let started = Instant::now();
        // One kernel pass for the whole block: the prepared GGA action stacks
        // the directions so its per-batch products run once at block width.
        let xc = (self.xc_action)(&directions)?;
        ensure!(xc.len() == block, "XC block action returned the wrong number of responses");
        for (response, contribution) in responses.iter_mut().zip(xc) {
            *response += &contribution;
        }
        self.counters
            .xc
            .set(self.counters.xc.get() + started.elapsed().as_secs_f64());

        let started = Instant::now();
        let mut sigma = Array2::zeros(x.dim());
        for vector in 0..block {
            let left = linalg.matmul_views(self.occupied.t(), responses[vector].view());
            let projected = linalg.matmul_views(left.view(), self.virtuals.view());
            for i in 0..nocc {
                for a in 0..nvirt {
                    let ia = i * nvirt + a;
                    sigma[(ia, vector)] = self.gaps[ia] * x[(ia, vector)] + projected[(i, a)];
                }
            }
        }
        self.counters
            .projection
            .set(self.counters.projection.get() + started.elapsed().as_secs_f64());
        Ok(sigma)
    }
}

impl<F> ExactTdaDavidsonOperator for RestrictedAoTdaOperator<'_, F>
where
    F: Fn(&[Array2<f64>]) -> Result<Vec<Array2<f64>>>,
{
    fn reference_method(&self) -> ExactReferenceMethod {
        self.method
    }
    fn configurations(&self) -> &[ExactConfiguration] {
        &self.configurations
    }
    fn timings(&self) -> ExactOperatorTimings {
        self.counters.snapshot()
    }
}

/// Unrestricted AO-direct TDA operator with explicit alpha and beta spaces.
pub(crate) struct UnrestrictedAoTdaOperator<'a, F>
where
    F: Fn(&Array2<f64>, &Array2<f64>) -> Result<(Array2<f64>, Array2<f64>)>,
{
    method: ExactReferenceMethod,
    configurations: Vec<ExactConfiguration>,
    alpha_occ: Array2<f64>,
    alpha_vir: Array2<f64>,
    beta_occ: Array2<f64>,
    beta_vir: Array2<f64>,
    gaps: Array1<f64>,
    integrals: &'a PreparedIntegrals<'a>,
    alpha_exchange: PreparedExchange,
    beta_exchange: PreparedExchange,
    exact_exchange: f64,
    xc_action: F,
    number_of_aos: usize,
    counters: Counters,
}

impl<'a, F> UnrestrictedAoTdaOperator<'a, F>
where
    F: Fn(&Array2<f64>, &Array2<f64>) -> Result<(Array2<f64>, Array2<f64>)>,
{
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        method: ExactReferenceMethod,
        alpha_energies: &[f64],
        beta_energies: &[f64],
        alpha_nocc: usize,
        beta_nocc: usize,
        alpha_coefficients: &Array2<f64>,
        beta_coefficients: &Array2<f64>,
        integrals: &'a PreparedIntegrals<'a>,
        exact_exchange: f64,
        xc_action: F,
    ) -> Result<Self> {
        let (nao, alpha_nmo) = alpha_coefficients.dim();
        let (beta_nao, beta_nmo) = beta_coefficients.dim();
        ensure!(
            nao == beta_nao && nao == integrals.number_of_aos(),
            "unrestricted AO dimensions do not match"
        );
        ensure!(
            alpha_nocc > 0 && alpha_nocc < alpha_nmo && beta_nocc > 0 && beta_nocc < beta_nmo,
            "unrestricted TDA needs both occupied-virtual spaces"
        );
        ensure!(
            alpha_energies.len() == alpha_nmo && beta_energies.len() == beta_nmo,
            "unrestricted orbital dimensions do not match"
        );
        ensure!(
            exact_exchange.is_finite() && exact_exchange >= 0.0,
            "invalid exact-exchange fraction"
        );
        let alpha_nvirt = alpha_nmo - alpha_nocc;
        let beta_nvirt = beta_nmo - beta_nocc;
        let alpha_dim = alpha_nocc * alpha_nvirt;
        let mut configurations = Vec::with_capacity(alpha_dim + beta_nocc * beta_nvirt);
        let mut gaps = Array1::zeros(alpha_dim + beta_nocc * beta_nvirt);
        for i in 0..alpha_nocc {
            for a in 0..alpha_nvirt {
                let ia = i * alpha_nvirt + a;
                let va = alpha_nocc + a;
                gaps[ia] = alpha_energies[va] - alpha_energies[i];
                configurations.push(ExactConfiguration {
                    spin: Some(ExactOrbitalSpin::Alpha),
                    occupied: i,
                    virtual_orbital: va,
                    energy_gap: gaps[ia],
                });
            }
        }
        for i in 0..beta_nocc {
            for a in 0..beta_nvirt {
                let ia = alpha_dim + i * beta_nvirt + a;
                let va = beta_nocc + a;
                gaps[ia] = beta_energies[va] - beta_energies[i];
                configurations.push(ExactConfiguration {
                    spin: Some(ExactOrbitalSpin::Beta),
                    occupied: i,
                    virtual_orbital: va,
                    energy_gap: gaps[ia],
                });
            }
        }
        ensure!(
            gaps.iter().all(|x| x.is_finite()),
            "unrestricted orbital gap is not finite"
        );
        let alpha_occ = alpha_coefficients
            .slice(ndarray::s![.., 0..alpha_nocc])
            .to_owned();
        let beta_occ = beta_coefficients
            .slice(ndarray::s![.., 0..beta_nocc])
            .to_owned();
        let (alpha_exchange, beta_exchange) = if exact_exchange > 0.0 {
            (
                integrals.prepare_exchange(&alpha_occ)?,
                integrals.prepare_exchange(&beta_occ)?,
            )
        } else {
            (PreparedExchange::Exact, PreparedExchange::Exact)
        };
        Ok(Self {
            method,
            configurations,
            alpha_occ,
            alpha_vir: alpha_coefficients
                .slice(ndarray::s![.., alpha_nocc..alpha_nmo])
                .to_owned(),
            beta_occ,
            beta_vir: beta_coefficients
                .slice(ndarray::s![.., beta_nocc..beta_nmo])
                .to_owned(),
            gaps,
            integrals,
            alpha_exchange,
            beta_exchange,
            exact_exchange,
            xc_action,
            number_of_aos: nao,
            counters: Counters::default(),
        })
    }

    /// Half transition density of one spin, with the low-rank right factor the
    /// fitted exchange kernel wants. The occupied coefficients are the left
    /// factor, so the caller already holds that half of the factorization.
    fn spin_half(
        &self,
        x: &[f64],
        occ: &Array2<f64>,
        vir: &Array2<f64>,
    ) -> Result<(Array2<f64>, Array2<f64>)> {
        let linalg = LinAlg::new(Backend::Auto)?;
        let amplitudes = Array2::from_shape_vec((occ.ncols(), vir.ncols()), x.to_vec())?;
        let left = linalg.matmul_views(occ.view(), amplitudes.view());
        let half = linalg.matmul_transpose_right_views(left.view(), vir.view());
        let right = linalg.matmul_transpose_right_views(vir.view(), amplitudes.view());
        Ok((half, right))
    }

    fn project(&self, alpha: &Array2<f64>, beta: &Array2<f64>) -> Result<Array1<f64>> {
        let linalg = LinAlg::new(Backend::Auto)?;
        let left = linalg.matmul_views(self.alpha_occ.t(), alpha.view());
        let alpha = linalg.matmul_views(left.view(), self.alpha_vir.view());
        let left = linalg.matmul_views(self.beta_occ.t(), beta.view());
        let beta = linalg.matmul_views(left.view(), self.beta_vir.view());
        Ok(Array1::from_iter(alpha.iter().chain(beta.iter()).copied()))
    }
}

impl<F> DavidsonOperator for UnrestrictedAoTdaOperator<'_, F>
where
    F: Fn(&Array2<f64>, &Array2<f64>) -> Result<(Array2<f64>, Array2<f64>)>,
{
    fn dimension(&self) -> usize {
        self.gaps.len()
    }
    fn diagonal(&self) -> Result<Array1<f64>> {
        Ok(self.gaps.clone())
    }
    fn apply(&self, x: &Array1<f64>) -> Result<Array1<f64>> {
        ensure!(
            x.len() == self.gaps.len(),
            "unrestricted TDA trial-vector size mismatch"
        );
        self.counters
            .applications
            .set(self.counters.applications.get() + 1);
        let alpha_dim = self.alpha_occ.ncols() * self.alpha_vir.ncols();
        let started = Instant::now();
        let (alpha_half, alpha_right) = self.spin_half(
            &x.as_slice().unwrap()[..alpha_dim],
            &self.alpha_occ,
            &self.alpha_vir,
        )?;
        let (beta_half, beta_right) = self.spin_half(
            &x.as_slice().unwrap()[alpha_dim..],
            &self.beta_occ,
            &self.beta_vir,
        )?;
        // A one-spin direction is half the Hermitian transition density.
        let alpha_direction = (&alpha_half + &alpha_half.t()).mapv(|v| 0.5 * v);
        let beta_direction = (&beta_half + &beta_half.t()).mapv(|v| 0.5 * v);
        self.counters
            .transition_density
            .set(self.counters.transition_density.get() + started.elapsed().as_secs_f64());
        let started = Instant::now();
        let (mut alpha_response, mut beta_response) = self
            .integrals
            .open_shell_coulomb(&alpha_direction, &beta_direction)?;
        self.counters
            .coulomb
            .set(self.counters.coulomb.get() + started.elapsed().as_secs_f64());
        if self.exact_exchange > 0.0 {
            let started = Instant::now();
            alpha_response.scaled_add(
                -self.exact_exchange,
                &self
                    .alpha_exchange
                    .apply(self.integrals, &alpha_half, &alpha_right)?,
            );
            beta_response.scaled_add(
                -self.exact_exchange,
                &self
                    .beta_exchange
                    .apply(self.integrals, &beta_half, &beta_right)?,
            );
            self.counters
                .exchange
                .set(self.counters.exchange.get() + started.elapsed().as_secs_f64());
        }
        let started = Instant::now();
        let (alpha_xc, beta_xc) = (self.xc_action)(&alpha_direction, &beta_direction)?;
        alpha_response += &alpha_xc;
        beta_response += &beta_xc;
        self.counters
            .xc
            .set(self.counters.xc.get() + started.elapsed().as_secs_f64());
        let started = Instant::now();
        let mut sigma = self.project(&alpha_response, &beta_response)?;
        for i in 0..sigma.len() {
            sigma[i] += self.gaps[i] * x[i];
        }
        self.counters
            .projection
            .set(self.counters.projection.get() + started.elapsed().as_secs_f64());
        Ok(sigma)
    }
}

impl<F> ExactTdaDavidsonOperator for UnrestrictedAoTdaOperator<'_, F>
where
    F: Fn(&Array2<f64>, &Array2<f64>) -> Result<(Array2<f64>, Array2<f64>)>,
{
    fn reference_method(&self) -> ExactReferenceMethod {
        self.method
    }
    fn configurations(&self) -> &[ExactConfiguration] {
        &self.configurations
    }
    fn timings(&self) -> ExactOperatorTimings {
        self.counters.snapshot()
    }
}

#[path = "transition_exchange.rs"]
mod exchange;

/// Exact K[T]_mn = sum_ls T_ls (ml|ns) for one real AO transition
/// density. Preserve the nonsymmetric part for the coupled A-B channel.
pub(super) fn transition_exchange(transition: &Array2<f64>, eris: &PackedAoEri) -> Result<Array2<f64>> {
    let n = eris.number_of_aos();
    ensure!(
        transition.dim() == (n, n),
        "transition exchange AO dimensions do not match"
    );
    Ok(exchange::contract(std::slice::from_ref(transition), eris).remove(0))
}

/// Apply the same exchange operator to a Davidson block. Both Coulomb
/// and range-separated packed integrals have the required symmetry.
pub(super) fn transition_exchange_block(
    transitions: &[Array2<f64>],
    eris: &PackedAoEri,
) -> Result<Vec<Array2<f64>>> {
    let n = eris.number_of_aos();
    ensure!(
        !transitions.is_empty(),
        "transition exchange block is empty"
    );
    ensure!(
        transitions.iter().all(|matrix| matrix.dim() == (n, n)),
        "transition exchange block AO dimensions do not match"
    );
    Ok(exchange::contract(transitions, eris))
}
