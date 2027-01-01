//! The quadrature contour deformation integrates `W` on.
//!
//! The integrand of the contour-deformation self-energy is
//!
//! ```text
//! D / (D^2 + w^2) * W~(i w)
//! ```
//!
//! which decays like `1/w^2` and has no structure on the imaginary axis at
//! all: `W~(i w)` is smooth and monotone there, unlike the real axis where it
//! has a pole at every neutral excitation. A few dozen points therefore
//! integrate it to better than the accuracy of anything else in the
//! calculation, which is the arithmetic reason contour deformation is cheaper
//! than forming the spectrum.
//!
//! # The map
//!
//! Gauss-Legendre on `(0,1)`, pushed to `(0, infinity)` by
//!
//! ```text
//! w = w0 x / (1 - x),    dw = w0 / (1 - x)^2 dx
//! ```
//!
//! `w0` sets where the points cluster. It should sit near the scale of the
//! system's excitations, because that is where the integrand turns over;
//! putting it orders of magnitude away wastes points on a region where the
//! integrand is flat. One Hartree is a reasonable default for valence
//! spectroscopy and is what the default provides.

use anyhow::{ensure, Result};

use crate::integrals::nao_engine::grid::radial_rules::gauss_legendre_unit_interval;

/// Controls the imaginary-frequency quadrature.
#[derive(Clone, Copy, Debug)]
pub struct ImaginaryQuadratureOptions {
    /// Number of points.
    pub points: usize,
    /// The frequency the mapped points cluster around, in Hartree.
    pub scale: f64,
}

impl Default for ImaginaryQuadratureOptions {
    fn default() -> Self {
        Self {
            points: 48,
            scale: 1.0,
        }
    }
}

/// One quadrature rule on `(0, infinity)`.
#[derive(Clone, Debug)]
pub struct ImaginaryQuadrature {
    /// Frequencies, ascending.
    pub frequencies: Vec<f64>,
    /// Weights including the Jacobian of the map.
    pub weights: Vec<f64>,
}

impl ImaginaryQuadrature {
    pub fn new(options: &ImaginaryQuadratureOptions) -> Result<Self> {
        ensure!(
            options.points > 0,
            "the imaginary-frequency quadrature needs at least one point"
        );
        ensure!(
            options.scale > 0.0,
            "the imaginary-frequency quadrature scale must be positive, got {}",
            options.scale
        );
        let mut frequencies = Vec::with_capacity(options.points);
        let mut weights = Vec::with_capacity(options.points);
        for (position, weight) in gauss_legendre_unit_interval(options.points) {
            let remainder = 1.0 - position;
            frequencies.push(options.scale * position / remainder);
            weights.push(weight * options.scale / (remainder * remainder));
        }
        Ok(Self {
            frequencies,
            weights,
        })
    }

    pub fn len(&self) -> usize {
        self.frequencies.len()
    }

    pub fn is_empty(&self) -> bool {
        self.frequencies.is_empty()
    }

    /// Integrates `f` over `(0, infinity)`.
    pub fn integrate<F: Fn(f64) -> f64>(&self, f: F) -> f64 {
        self.frequencies
            .iter()
            .zip(&self.weights)
            .map(|(frequency, weight)| weight * f(*frequency))
            .sum()
    }
}
