//! Interface for the extra terms in a Kohn–Sham molecular Hessian.
//!
//! The reference Fock matrix is always the full stationary operator.
//! Derivatives of the Hartree and weighted nonlocal exchange terms live
//! in the integral/response code shared with HF. A semilocal functional
//! supplies the remaining partial derivatives of the same energy.

use super::Reference;
use anyhow::Result;
use ndarray::Array2;

/// Matrix-free addition to the orbital Hessian. All arrays are in the
/// independent (a,i) rotation order of the stationary reference.
pub(crate) trait OrbitalAction {
    /// Add A_xc x (hartree) to out, without overwriting the HF-like part.
    fn apply(&self, r: &Reference, x: &[f64], out: &mut [f64]) -> Result<()>;
}

/// Either form is a derivative of the AO XC potential with respect to
/// orbital rotations, with the factor 2w from the density included.
pub(crate) enum OrbitalKernel {
    Dense(Array2<f64>),
    Direct(Box<dyn OrbitalAction>),
}

/// Partial derivatives not already accounted for by the integral engine
/// or by the metric terms in the full stationary Fock matrix.
pub(crate) struct XcBlocks {
    /// Fixed density partial derivative (hartree/bohr²).
    pub explicit: Array2<f64>,
    /// Remaining XC terms due to -P S_X P (hartree/bohr²).
    pub metric: Array2<f64>,
    /// Negative mixed derivative divided by 2w (hartree/bohr).
    pub rhs: Array2<f64>,
    /// Derivative of the XC part of the projected potential (hartree).
    pub orbital: OrbitalKernel,
    /// Storage kept during the solve, including workspace for a direct action.
    pub retained_bytes: usize,
}

/// Consume a grid builder once after the AO overlap derivatives have
/// been evaluated. It may keep its grid for later Krylov products.
pub(crate) trait XcDerivatives {
    fn assemble(
        self: Box<Self>,
        r: &Reference,
        overlap: &[Array2<f64>],
        available: usize,
    ) -> Result<XcBlocks>;
}
