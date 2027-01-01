//! Zero-extended energy convolutions for the dense GW reference solver.
//!
//! QuaTrEx's use of FFT energy convolutions motivates this implementation.
//! It retains Behemoth's full signed transfer grid and analytic cell-integrated
//! Hilbert weights. No external implementation or half-grid convention is used.

use super::super::algebra::Complex;
use rustfft::{Fft, FftPlanner};
use std::sync::Arc;

/// Conservative crossover: tiny meshes retain the explicit reference sums.
/// This changes arithmetic cost, not the energy quadrature or GW approximation.
pub(super) const FFT_MIN_POINTS: usize = 128;

/// Reusable fixed-kernel linear convolution, with zero padding to prevent
/// circular wraparound. Signal/kernel elements may be complex. There is no
/// complex conjugation: correlations are expressed by reversing an input.
/// FFT normalization is applied once, after the unnormalized inverse transform.
pub(super) struct EnergyFilter {
    signal_len: usize,
    output_len: usize,
    kernel_fft: Vec<Complex>,
    forward: Arc<dyn Fft<f64>>,
    inverse: Arc<dyn Fft<f64>>,
}

impl EnergyFilter {
    /// Prepare a convolution of `signal_len` points with the supplied kernel.
    /// Callers validate mesh sizes (at most 32001 transfer points); the padded
    /// workspace remains linear in energy count and is independent of AO count.
    pub(super) fn new(signal_len: usize, kernel: &[Complex]) -> Self {
        assert!(signal_len > 0 && !kernel.is_empty());
        let output_len = signal_len + kernel.len() - 1;
        let size = output_len.next_power_of_two();
        let mut planner = FftPlanner::<f64>::new();
        let forward = planner.plan_fft_forward(size);
        let inverse = planner.plan_fft_inverse(size);
        let mut kernel_fft = vec![Complex::new(0.0, 0.0); size];
        kernel_fft[..kernel.len()].copy_from_slice(kernel);
        forward.process(&mut kernel_fft);
        Self {
            signal_len,
            output_len,
            kernel_fft,
            forward,
            inverse,
        }
    }

    /// Return all L+K-1 linear-convolution values, including the zero-extended
    /// tails. Selecting physical electron/transfer indices is the caller's job.
    pub(super) fn apply(&self, signal: &[Complex]) -> Vec<Complex> {
        assert_eq!(signal.len(), self.signal_len);
        let size = self.kernel_fft.len();
        let mut data = vec![Complex::new(0.0, 0.0); size];
        data[..signal.len()].copy_from_slice(signal);
        self.forward.process(&mut data);
        for (value, kernel) in data.iter_mut().zip(&self.kernel_fft) {
            *value *= kernel;
        }
        self.inverse.process(&mut data);
        data.truncate(self.output_len);
        for value in &mut data {
            *value /= size as f64;
        }
        data
    }
}
