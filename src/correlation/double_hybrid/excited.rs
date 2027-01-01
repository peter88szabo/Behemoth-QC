//! Restricted double-hybrid vertical excitations (hartree, bohr, real orbitals).
//!
//! See Grimme and Neese, JCP 127, 154116 (2007), doi:10.1063/1.2772854.
//! The parent hybrid determines the normalized TDDFT state and its unshifted frequency.
//! The doubles correction is evaluated once at that state. It is not part
//! of the hybrid potential, ground-state CPKS matrix, or Casida matrix.
//! The frozen-core policy always applies to the perturbative occupied
//! space. An explicit switch applies the same window to the parent.

mod driver;
mod pairs;
mod parent;
mod rijk;
pub use driver::spectrum;

use super::{DoubleHybridMethod, DoubleHybridOptions};
use anyhow::{ensure, Result};
use ndarray::Array2;

type Mat = Array2<f64>;

/// Electronic spin sector of the restricted, spin-adapted parent.
/// The triplet is represented by its M_S=0 component.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Spin {
    Singlet,
    Triplet,
}

impl Spin {
    /// Relative beta/alpha sign in the normalized spatial single.
    fn sign(self) -> f64 {
        if self == Self::Singlet {
            1.
        } else {
            -1.
        }
    }
}

/// Which excitation block is inserted in the two homogeneous quadratic
/// corrections. All three are equal for a normalized TDA state.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Amplitudes {
    /// X, with X^T X - Y^T Y = 1.
    #[default]
    Raw,
    /// X / sqrt(X^T X), normalized over the complete parent space.
    Unit,
    /// Transition-density amplitude X+Y without Euclidean renormalization.
    Plus,
}

impl Amplitudes {
    /// Select X or X+Y. The pair correction normalizes X for the Unit option.
    fn project(self, x: &Mat, y: &Mat) -> Mat {
        if self == Self::Plus {
            x + y
        } else {
            x.clone()
        }
    }
}

/// Independent *effective* multipliers (opposite spin, same spin).
/// No further hybrid or MP2 weight multiplies either correction.
#[derive(Clone, Copy, Debug)]
pub struct Scaling {
    pub direct: [f64; 2],
    pub indirect: [f64; 2],
}

/// User controls for one sector. Roots are counted from one in increasing
/// parent frequency order. Corrected gaps can change that ordering.
#[derive(Clone, Debug)]
pub struct Options {
    pub pairs: DoubleHybridOptions,
    pub spin: Spin,
    pub tda: bool,
    pub amplitudes: Amplitudes,
    /// None applies the ground recipe's effective OS/SS weights to U
    /// and T. Custom weights define an explicitly different model.
    pub scaling: Option<Scaling>,
    /// Full-range PT2/CIS(D) only. Default `Some("auto")` selects the
    /// matching RI auxiliary when available. `None` forces conventional
    /// pairs. The exact or RI-JK reference and parent are independent.
    pub pair_auxiliary: Option<String>,
    /// Omit the same core holes in the parent and the pair correction.
    /// The core orbitals remain variational in the reference determinant.
    pub freeze_parent: bool,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            pairs: Default::default(),
            spin: Spin::Singlet,
            tda: false,
            amplitudes: Amplitudes::Raw,
            scaling: None,
            pair_auxiliary: Some("auto".to_owned()),
            freeze_parent: false,
        }
    }
}

impl Options {
    /// Resolve six coefficients for a fixed hybrid. The first pair always
    /// matches the ground-state surface of the chosen double hybrid.
    fn weights(&self, method: DoubleHybridMethod) -> Result<[[f64; 2]; 3]> {
        let (os, ss) = method.pt2_coefficients();
        let base = [os, ss];
        let s = self.scaling.unwrap_or(Scaling {
            direct: base,
            indirect: base,
        });
        let result = [base, s.direct, s.indirect];
        ensure!(
            result.iter().flatten().all(|v| v.is_finite()),
            "nonfinite double-hybrid spin coefficient"
        );
        Ok(result)
    }
}

/// Contributions to a vertical gap and total electronic surface. The three
/// pairs are *unscaled*, with the opposite-spin term first. The reported
/// excitation excludes the ground PT2 energy, which cancels in a gap.
#[derive(Debug, Clone)]
pub struct State {
    pub root: usize,
    /// Uncorrected electronic reference including nuclear repulsion.
    pub reference: f64,
    /// Optional geometry-only energy, counted once on both surfaces.
    pub geometry: f64,
    pub parent: f64,
    pub ground_pairs: [f64; 2],
    pub direct: [f64; 2],
    pub indirect: [f64; 2],
    pub coefficients: [[f64; 2]; 3],
    pub ground: f64,
    pub excitation: f64,
    pub total: f64,
    pub frozen_occupied: usize,
    /// Smallest active ground doubles denominator D in Hartree.
    pub min_denominator: f64,
    /// Distance from a pole in the direct doubles correction (Hartree).
    pub min_shifted_denominator: f64,
    /// Closest *parent* pole on the same positive-frequency branch
    /// (Hartree), before truncating the printed list to the requested roots.
    pub nearest_parent: Option<f64>,
    /// Spin-adapted occupied-by-virtual blocks of the parent eigenvector.
    pub x: Mat,
    pub y: Mat,
}

#[cfg(test)]
mod tests;
