//! ACn: the adiabatic-connection integrand to order n in alpha, by
//! imaginary-frequency response. See Drwal et al., J. Phys. Chem. Lett.
//! 13, 4570 (2022), <https://doi.org/10.1021/acs.jpclett.2c00993>.
//!
//! # Equations
//!
//! The covariance is a frequency integral of the response
//! `C^alpha(w) = (w^2 + K_-^alpha K_+^alpha)^-1 K_-^alpha`, `G^alpha = (2/pi) int_0^inf C dw`.
//! With Taylor **coefficients** `C^alpha = sum_k alpha^k C_k` and
//!
//! ```text
//! P0 = w^2 + K_-^(0) K_+^(0)              (block diagonal)
//! P1 = K_-^(1) K_+^(0) + K_-^(0) K_+^(1)
//! P2 = K_-^(1) K_+^(1)
//! P0 C_0 = K_-^(0),   P0 C_1 = K_-^(1) - P1 C_0,   P0 C_k = -P1 C_(k-1) - P2 C_(k-2)
//! ```
//!
//! the integrated `W(alpha) = Tr{(G^alpha - G^0) g}'` gives
//!
//! ```text
//! E_ACn  = (2/pi) int dw sum_{k=1..n} Tr{C_k g}' / (k + 1)
//! E_AC1n = (1/pi) int dw sum_{k=1..n} Tr{C_k g}'           (endpoint-linear variant)
//! ```
//!
//! `n = 1` is AC0 (to quadrature accuracy); `n -> inf` is the full phAC when
//! the series converges. Nothing guarantees that it does (singularities in the
//! complex coupling plane limit the radius of convergence), so every order's
//! contribution is returned and an unconverged series is reported as such.
//!
//! # Factorised, projected recursion
//!
//! `g = D D^T` with `D = sqrt(m) L` (pair x factor). The prime (no
//! active-active x active-active term) is realised with
//! `D1 = (1 + P_Aa) D`, `D2 = (1 - P_Aa) D`: `Tr{C g}' = Tr(D2^T C D1)` because
//! `C` is symmetric. Only `Z_k = C_k D1` (pair x factor) is propagated, and only
//! the last two orders are kept.
//!
//! `P0^-1 = U diag(1/(Omega^2 + w^2)) V^T` block by block (alpha = 0 modes,
//! `zero_coupling`), and `K_-^(0) = U Omega U^T`, `K_+^(0) = V Omega V^T`
//! likewise; the only dense work per order and frequency is two products of
//! `K^(1)` (pair x pair) with a pair x factor matrix, through threaded CBLAS.

use anyhow::{ensure, Result};
use ndarray::{s, Array2};

use super::pair_space::{PairSpace, Sector};
use super::response_dense::symmetrised;
use super::zero_coupling::{BlockModes, ZeroCoupling};
use crate::correlation::gw::{ImaginaryQuadrature, ImaginaryQuadratureOptions};
use crate::numeric::tensor_contractions::row_major_matrix_product;

/// ACn settings.
#[derive(Debug, Clone, Copy)]
pub struct AcnOptions {
    /// Highest Taylor order `n` (GammCor: `Max_Cn`, its tests use 10).
    pub max_order: usize,
    /// Gauss-Legendre points of the `w = scale x/(1-x)` frequency grid
    /// (GammCor uses 18 points with scale 1, the same mapping).
    pub frequency_points: usize,
    pub frequency_scale: f64,
}

impl Default for AcnOptions {
    fn default() -> Self {
        Self { max_order: 10, frequency_points: 18, frequency_scale: 1.0 }
    }
}

/// Where the ACn recursion spends its time.
#[derive(Debug, Clone, Copy, Default)]
pub struct AcnTimings {
    /// Products of `K^(1)` (pair x pair) with pair x factor matrices (threaded CBLAS).
    pub gemm_seconds: f64,
    pub gemm_count: usize,
    /// Floating-point operations of those products (`2 n_pairs^2 rank` each).
    pub gemm_flops: f64,
    /// The block-wise alpha = 0 operators (`K^(0)`, `P0^-1`).
    pub zero_block_seconds: f64,
    /// Everything else (element-wise sums, traces, copies).
    pub other_seconds: f64,
    pub total_seconds: f64,
}

impl AcnTimings {
    /// Achieved GEMM rate, GFlop/s.
    pub fn gemm_rate(&self) -> f64 {
        if self.gemm_seconds > 0.0 { 1.0e-9 * self.gemm_flops / self.gemm_seconds } else { 0.0 }
    }
}

/// The ACn energies and the per-order history.
#[derive(Debug, Clone)]
pub struct AcnResult {
    /// `(2/pi) int Tr{C_k g}' dw` for `k = 1..=max_order` (index `k - 1`).
    pub order_traces: Vec<f64>,
    /// `E_ACn` for every `n` up to `max_order` (index `n - 1`).
    pub acn: Vec<f64>,
    /// `E_AC1n` for every `n` (index `n - 1`).
    pub ac1n: Vec<f64>,
    pub timings: AcnTimings,
}

impl AcnResult {
    /// Raw highest-order partial sum for recursion tests or diagnostics.
    /// For an energy with an order-convergence check, use
    /// `AcResult::total_acn` on the production driver result.
    pub fn correlation(&self) -> f64 {
        *self.acn.last().unwrap_or(&0.0)
    }
}

/// Which alpha = 0 operator to apply block by block.
#[derive(Clone, Copy)]
enum ZeroOperator {
    /// `K_-^(0) = U Omega U^T`
    Minus,
    /// `K_+^(0) = V Omega V^T`
    Plus,
    /// `P0^-1 = U (Omega^2 + w^2)^-1 V^T`
    InverseP0(f64),
}

/// `op X` for a pair x factor matrix `X`, block by block.
fn apply_zero(zero: &ZeroCoupling, operator: ZeroOperator, x: &Array2<f64>) -> Array2<f64> {
    let mut out = Array2::<f64>::zeros(x.dim());
    for block in &zero.blocks {
        let start = block.start();
        let size = block.len();
        let rows = x.slice(s![start..start + size, ..]);
        let weight = |omega: f64| match operator {
            ZeroOperator::Minus | ZeroOperator::Plus => omega,
            ZeroOperator::InverseP0(w) => 1.0 / (omega * omega + w * w),
        };
        match block {
            BlockModes::Diagonal { omega, .. } => {
                for (k, &value) in omega.iter().enumerate() {
                    let factor = weight(value);
                    out.row_mut(start + k).assign(&rows.row(k).mapv(|v| v * factor));
                }
            }
            BlockModes::Dense { omega, u, v, .. } => {
                // left Q, right R:  Minus: U . U^T,  Plus: V . V^T,  P0^-1: U . V^T
                let (left, right) = match operator {
                    ZeroOperator::Minus => (u, u),
                    ZeroOperator::Plus => (v, v),
                    ZeroOperator::InverseP0(_) => (u, v),
                };
                let mut middle = right.t().dot(&rows);
                for (k, mut row) in middle.rows_mut().into_iter().enumerate() {
                    let factor = weight(omega[k]);
                    row.mapv_inplace(|value| value * factor);
                }
                out.slice_mut(s![start..start + size, ..]).assign(&left.dot(&middle));
            }
        }
    }
    out
}

/// `M X` for a dense pair x pair `M` and pair x factor `X` (threaded CBLAS).
fn dense_product(matrix: &Array2<f64>, x: &Array2<f64>) -> Array2<f64> {
    let (m, k) = matrix.dim();
    let n = x.ncols();
    let a = matrix.as_standard_layout();
    let b = x.as_standard_layout();
    let mut out = vec![0.0; m * n];
    row_major_matrix_product(m, k, n, a.as_slice().unwrap(), b.as_slice().unwrap(), &mut out);
    Array2::from_shape_vec((m, n), out).expect("product shape")
}

/// `Tr(A^T B)` for equally shaped matrices.
fn trace_product(a: &Array2<f64>, b: &Array2<f64>) -> f64 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

/// ACn and AC1n for orders `1..=options.max_order`.
///
/// `scaled_factors` is `D` (factor x pair, as `kernel_sectors` returns it).
pub fn acn_energy(
    zero: &ZeroCoupling,
    pairs: &PairSpace,
    first_plus: &Array2<f64>,
    first_minus: &Array2<f64>,
    scaled_factors: &Array2<f64>,
    options: &AcnOptions,
) -> Result<AcnResult> {
    let n = pairs.len();
    ensure!(options.max_order >= 1, "ACn needs an order of at least 1");
    ensure!(scaled_factors.ncols() == n, "the factor matrix has {} pairs, the pair space {n}", scaled_factors.ncols());
    let k1_plus = symmetrised(first_plus);
    let k1_minus = symmetrised(first_minus);

    // D1 = (1 + P_Aa) D, D2 = (1 - P_Aa) D, pair x factor.
    let d = scaled_factors.t().as_standard_layout().into_owned();
    let mut d1 = d.clone();
    let mut d2 = d;
    let (aa_start, aa_end) = pairs.range(Sector::Aa);
    for i in aa_start..aa_end {
        d1.row_mut(i).mapv_inplace(|v| 2.0 * v);
        d2.row_mut(i).fill(0.0);
    }

    let quadrature = ImaginaryQuadrature::new(&ImaginaryQuadratureOptions {
        points: options.frequency_points,
        scale: options.frequency_scale,
    })?;
    let mut order_traces = vec![0.0; options.max_order];
    let start = std::time::Instant::now();
    let mut timings = AcnTimings::default();
    let rank = d1.ncols() as f64;
    let gemm = |timings: &mut AcnTimings, matrix: &Array2<f64>, x: &Array2<f64>| -> Array2<f64> {
        let clock = std::time::Instant::now();
        let product = dense_product(matrix, x);
        timings.gemm_seconds += clock.elapsed().as_secs_f64();
        timings.gemm_count += 1;
        timings.gemm_flops += 2.0 * (n as f64) * (n as f64) * rank;
        product
    };
    let block = |timings: &mut AcnTimings, operator: ZeroOperator, x: &Array2<f64>| -> Array2<f64> {
        let clock = std::time::Instant::now();
        let result = apply_zero(zero, operator, x);
        timings.zero_block_seconds += clock.elapsed().as_secs_f64();
        result
    };
    let k1_minus_d1 = gemm(&mut timings, &k1_minus, &d1);
    for (&omega, &weight) in quadrature.frequencies.iter().zip(&quadrature.weights) {
        let inverse = ZeroOperator::InverseP0(omega);
        // Z0 = P0^-1 K-0 D1
        let k0_d1 = block(&mut timings, ZeroOperator::Minus, &d1);
        let z0 = block(&mut timings, inverse, &k0_d1);
        // Z1 = P0^-1 [K-1 D1 - K-1 (K+0 Z0) - K-0 (K+1 Z0)]
        let k1p_z0 = gemm(&mut timings, &k1_plus, &z0);
        let kp0_z0 = block(&mut timings, ZeroOperator::Plus, &z0);
        let k1m_kp0_z0 = gemm(&mut timings, &k1_minus, &kp0_z0);
        let km0_k1p_z0 = block(&mut timings, ZeroOperator::Minus, &k1p_z0);
        let rhs = &(&k1_minus_d1 - &k1m_kp0_z0) - &km0_k1p_z0;
        let z1 = block(&mut timings, inverse, &rhs);
        order_traces[0] += weight * trace_product(&d2, &z1);

        // Zk = -P0^-1 [K-1 (K+0 Z(k-1) + K+1 Z(k-2)) + K-0 (K+1 Z(k-1))]
        let mut previous = z1;
        let mut older_plus = k1p_z0; // K+1 Z(k-2), starting with K+1 Z0
        for order in 2..=options.max_order {
            let k1p_prev = gemm(&mut timings, &k1_plus, &previous);
            let combined = &block(&mut timings, ZeroOperator::Plus, &previous) + &older_plus;
            let k1m_combined = gemm(&mut timings, &k1_minus, &combined);
            let rhs = &k1m_combined + &block(&mut timings, ZeroOperator::Minus, &k1p_prev);
            let current = block(&mut timings, inverse, &rhs).mapv(|v| -v);
            order_traces[order - 1] += weight * trace_product(&d2, &current);
            older_plus = k1p_prev;
            previous = current;
        }
    }
    timings.total_seconds = start.elapsed().as_secs_f64();
    timings.other_seconds = timings.total_seconds - timings.gemm_seconds - timings.zero_block_seconds;
    let scale = 2.0 / std::f64::consts::PI;
    for value in &mut order_traces {
        *value *= scale;
    }
    super::series_convergence::accumulate(order_traces, timings)
}
