//! ACn production path: symmetric 2n+1 recursion in the alpha = 0 mode basis,
//! all frequencies of a batch in one GEMM.
//!
//! Same energies as `acn::acn_energy` (the pair-basis three-term recursion,
//! kept as the reference and compared order by order in `production_tests`),
//! at half the GEMMs.
//!
//! # A symmetric pencil linear in alpha
//!
//! The ACn order traces are the Taylor coefficients of
//! `Tr(D2^T C(alpha, w) D1)` with `C = (K_- K_+ + w^2)^-1 K_-`. `C` is symmetric,
//! and it is the x block of the inverse of a symmetric matrix that is *linear*
//! in alpha: `x = C d` solves
//!
//! ```text
//! [ K_+     -1        ] [x]   [d]
//! [ -1      -K_-/w^2  ] [y] = [0]      (y = K_+ x - d)
//! ```
//!
//! With `x = U x^`, `y = w V y~` (`U = X+Y`, `V = X-Y` the alpha = 0 modes,
//! `U^T V = 1`; second row scaled by `w`) the matrix becomes, mode by mode,
//!
//! ```text
//! A(alpha) = A0 + alpha A1,   A0 = [ Omega  -w ; -w  -Omega ],   A1 = diag(M_+, -M_-)
//! ```
//!
//! with `M_- = V^T K_-^(1) V`, `M_+ = U^T K_+^(1) U` (`mode_basis`), and the
//! right-hand side `b = [U^T d ; 0]`. `A0` is 2x2 per mode, `A0^-1 = A0/(Omega^2 + w^2)`.
//!
//! # Wigner's 2n+1 rule
//!
//! For `f(alpha) = b^T A(alpha)^-1 b = sum_k alpha^k f_k` and the response
//! vectors `X_0 = A0^-1 b`, `X_(j+1) = -A0^-1 A1 X_j`:
//!
//! ```text
//! f_(a+b)   =  X_a^T A0 X_b         (any split)
//! f_(a+b+1) = -X_a^T A1 X_b
//! ```
//!
//! so `f_(2j-1) = -X_(j-1)^T (A1 X_(j-1))` and `f_(2j) = X_j^T A0 X_j`: order n
//! needs `ceil(n/2)` applications of `A1` (two GEMMs each) instead of n.
//!
//! # The energy prime
//!
//! `D1 = (1 + P_Aa) D`, `D2 = (1 - P_Aa) D`; with `C` symmetric the cross terms
//! cancel and `Tr(D2^T C D1) = Tr(D^T C D) - Tr(D_Aa^T C_(Aa,Aa) D_Aa)`. With
//! `D_Aa D_Aa^T = L L^T` (`n_Aa` columns, from the small eigendecomposition) the
//! second trace is the same quadratic form for the extra columns `S L`, with a
//! minus sign. Right-hand sides: `[D | S L]`, trace signs `[+1 ... | -1 ...]`.
//!
//! # Batching and fusion
//!
//! Frequencies are independent, so the response vectors of a batch sit side by
//! side (`n_pairs x (batch x columns)`) and each step costs two wide GEMMs; the
//! batch size follows the memory budget. Everything else -- `A0^-1`, both
//! traces, the frequency weights -- is one rayon pass over rows, in place.

use anyhow::{ensure, Result};
use ndarray::parallel::prelude::*;
use ndarray::{s, Array2, Axis};

use super::acn::{AcnOptions, AcnResult, AcnTimings};
use super::mode_basis::{transform_rows, ModeBasis, ModeKernels};
use super::pair_space::{PairSpace, Sector};
use super::zero_coupling::ZeroCoupling;
use crate::correlation::gw::{ImaginaryQuadrature, ImaginaryQuadratureOptions};
use crate::numeric::linalg::{Backend, LinAlg};
use crate::numeric::tensor_contractions::row_major_matrix_product;

/// Live `n_pairs x (batch x columns)` matrices: `X_j` (x^, y~) and `A1 X_j`.
const LIVE_MATRICES: usize = 4;

/// Eigenvalues of `D_Aa D_Aa^T` below this fraction of the largest are dropped.
const AA_RANK_THRESHOLD: f64 = 1.0e-14;

/// ACn and AC1n for orders `1..=options.max_order`.
///
/// `scaled_factors` is `D` (factor x pair, as `kernel_sectors` returns it);
/// `max_memory_mb` bounds the response vectors of one frequency batch (half of
/// it is used).
pub fn acn_energy_modes(
    zero: &ZeroCoupling,
    pairs: &PairSpace,
    modes: &ModeKernels,
    scaled_factors: &Array2<f64>,
    options: &AcnOptions,
    max_memory_mb: usize,
) -> Result<AcnResult> {
    let n = pairs.len();
    let max_order = options.max_order;
    ensure!(max_order >= 1, "ACn needs an order of at least 1");
    ensure!(scaled_factors.ncols() == n, "the factor matrix has {} pairs, the pair space {n}", scaled_factors.ncols());
    ensure!(modes.plus.dim() == (n, n) && modes.minus.dim() == (n, n), "mode kernels must be {n} x {n}");
    let start = std::time::Instant::now();
    let mut timings = AcnTimings::default();

    let (rhs, signs) = right_hand_sides(zero, pairs, scaled_factors)?;
    let columns = rhs.ncols();
    let omega: Vec<f64> = zero.omega.to_vec();
    let quadrature = ImaginaryQuadrature::new(&ImaginaryQuadratureOptions {
        points: options.frequency_points,
        scale: options.frequency_scale,
    })?;
    let frequencies: Vec<(f64, f64)> = quadrature.frequencies.iter().copied().zip(quadrature.weights.iter().copied()).collect();
    let per_frequency_bytes = (LIVE_MATRICES * n * columns * 8) as f64;
    let budget_bytes = 0.5 * (max_memory_mb as f64) * 1.0e6;
    let batch = ((budget_bytes / per_frequency_bytes).floor() as usize).clamp(1, frequencies.len());
    // A1 applications: step j gives f_(2j-1) and, if wanted, X_j and f_(2j).
    let steps = max_order.div_ceil(2);

    let mut order_traces = vec![0.0; max_order];
    for chunk in frequencies.chunks(batch) {
        let width = chunk.len() * columns;
        // X_0 = A0^-1 [b ; 0]:  x^ = Omega b / den,  y~ = -w b / den.
        let clock = std::time::Instant::now();
        let mut x = Array2::<f64>::zeros((n, width));
        let mut y = Array2::<f64>::zeros((n, width));
        x.axis_iter_mut(Axis(0))
            .into_par_iter()
            .zip(y.axis_iter_mut(Axis(0)).into_par_iter())
            .enumerate()
            .for_each(|(mu, (mut x_row, mut y_row))| {
                let b = rhs.row(mu);
                for (j, &(w, _)) in chunk.iter().enumerate() {
                    let den = omega[mu] * omega[mu] + w * w;
                    for c in 0..columns {
                        x_row[j * columns + c] = omega[mu] * b[c] / den;
                        y_row[j * columns + c] = -w * b[c] / den;
                    }
                }
            });
        let mut p = Array2::<f64>::zeros((n, width));
        let mut q = Array2::<f64>::zeros((n, width));
        timings.zero_block_seconds += clock.elapsed().as_secs_f64();

        for step in 1..=steps {
            // A1 X_(j-1) = (M_+ x^, -M_- y~); q holds +M_- y~.
            gemm_into(&mut timings, &modes.plus, &x, &mut p);
            gemm_into(&mut timings, &modes.minus, &y, &mut q);
            let form_next = 2 * step <= max_order;
            let clock = std::time::Instant::now();
            let (odd, even) = fused_step(&x, &y, &mut p, &mut q, &omega, chunk, &signs, form_next);
            timings.zero_block_seconds += clock.elapsed().as_secs_f64();
            order_traces[2 * step - 2] += odd;
            if form_next {
                order_traces[2 * step - 1] += even;
                std::mem::swap(&mut x, &mut p);
                std::mem::swap(&mut y, &mut q);
            }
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

/// The mode-basis right-hand sides `U^T [D | S L]` (pair x column) and the
/// trace sign of each column: `+1` for the `D` columns, `-1` for the `S L`
/// columns that remove the all-active block (`D_Aa D_Aa^T = L L^T`).
fn right_hand_sides(zero: &ZeroCoupling, pairs: &PairSpace, scaled_factors: &Array2<f64>) -> Result<(Array2<f64>, Vec<f64>)> {
    let n = pairs.len();
    let rank = scaled_factors.nrows();
    let d = scaled_factors.t();
    let (aa_start, aa_end) = pairs.range(Sector::Aa);

    let mut correction = Vec::new(); // columns of L (length n_Aa each)
    if aa_end > aa_start {
        let d_aa = d.slice(s![aa_start..aa_end, ..]);
        let gram = d_aa.dot(&d_aa.t());
        let (values, vectors) = LinAlg::new(Backend::Auto)?.eigh(&gram)?;
        let largest = values.iter().copied().fold(0.0, f64::max);
        for (index, &value) in values.iter().enumerate() {
            if value > AA_RANK_THRESHOLD * largest {
                correction.push(vectors.column(index).mapv(|v| v * value.sqrt()));
            }
        }
    }

    let columns = rank + correction.len();
    let mut rhs = Array2::<f64>::zeros((n, columns));
    rhs.slice_mut(s![.., ..rank]).assign(&d);
    for (c, l) in correction.iter().enumerate() {
        rhs.slice_mut(s![aa_start..aa_end, rank + c]).assign(l);
    }
    let mut signs = vec![1.0; rank];
    signs.resize(columns, -1.0);
    Ok((transform_rows(zero, &rhs, ModeBasis::U), signs))
}

/// `output = M X` into existing storage (threaded CBLAS, beta = 0).
fn gemm_into(timings: &mut AcnTimings, matrix: &Array2<f64>, x: &Array2<f64>, output: &mut Array2<f64>) {
    let (n, width) = x.dim();
    let clock = std::time::Instant::now();
    row_major_matrix_product(
        n,
        n,
        width,
        matrix.as_slice().expect("standard layout"),
        x.as_slice().expect("standard layout"),
        output.as_slice_mut().expect("standard layout"),
    );
    timings.gemm_seconds += clock.elapsed().as_secs_f64();
    timings.gemm_count += 1;
    timings.gemm_flops += 2.0 * (n as f64) * (n as f64) * (width as f64);
}

/// One fused pass over the rows (modes) after `p = M_+ x^`, `q = M_- y~`:
///
/// * `odd  = sum_j w_j sum_c s_c f_(2j-1)`, `f_(2j-1) = -(x^ . p - y~ . q)`;
/// * if `form_next`: `X_j = -A0^-1 (p, -q)` in place of `(p, q)`,
///   `x^ = -(Omega p + w q)/den`, `y~ = (w p - Omega q)/den`, and
///   `even = sum_j w_j sum_c s_c f_(2j)`, `f_(2j) = Omega(x^2 - y~^2) - 2 w x^ y~`.
#[allow(clippy::too_many_arguments)]
fn fused_step(
    x: &Array2<f64>,
    y: &Array2<f64>,
    p: &mut Array2<f64>,
    q: &mut Array2<f64>,
    omega: &[f64],
    chunk: &[(f64, f64)],
    signs: &[f64],
    form_next: bool,
) -> (f64, f64) {
    let columns = signs.len();
    p.axis_iter_mut(Axis(0))
        .into_par_iter()
        .zip(q.axis_iter_mut(Axis(0)).into_par_iter())
        .enumerate()
        .map(|(mu, (mut p_row, mut q_row))| {
            let (x_row, y_row) = (x.row(mu), y.row(mu));
            let (p_row, q_row) = (p_row.as_slice_mut().unwrap(), q_row.as_slice_mut().unwrap());
            let (x_row, y_row) = (x_row.as_slice().unwrap(), y_row.as_slice().unwrap());
            let o = omega[mu];
            let (mut odd, mut even) = (0.0, 0.0);
            for (j, &(w, weight)) in chunk.iter().enumerate() {
                let den = o * o + w * w;
                let block = j * columns..(j + 1) * columns;
                let (mut odd_j, mut even_j) = (0.0, 0.0);
                for ((((&xi, &yi), pi), qi), &sign) in
                    x_row[block.clone()].iter().zip(&y_row[block.clone()]).zip(&mut p_row[block.clone()]).zip(&mut q_row[block]).zip(signs)
                {
                    odd_j -= sign * (xi * *pi - yi * *qi);
                    if form_next {
                        let xn = -(o * *pi + w * *qi) / den;
                        let yn = (w * *pi - o * *qi) / den;
                        *pi = xn;
                        *qi = yn;
                        even_j += sign * (o * (xn * xn - yn * yn) - 2.0 * w * xn * yn);
                    }
                }
                odd += weight * odd_j;
                even += weight * even_j;
            }
            (odd, even)
        })
        .reduce(|| (0.0, 0.0), |a, b| (a.0 + b.0, a.1 + b.1))
}
