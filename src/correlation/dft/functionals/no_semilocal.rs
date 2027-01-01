//! The empty semilocal functional. With full exact exchange a Kohn-Sham
//! determinant is then the Hartree-Fock one.

use super::gga::{GgaFunctional, GgaOutput};

/// `E_xc = 0` at every point.
#[derive(Clone, Copy, Debug, Default)]
pub struct NoSemilocal;

impl GgaFunctional for NoSemilocal {
    fn name(&self) -> &'static str {
        "HF"
    }

    #[inline]
    fn evaluate(&self, _: f64, _: f64, _: f64, _: f64, _: f64) -> GgaOutput {
        GgaOutput::default()
    }
}
