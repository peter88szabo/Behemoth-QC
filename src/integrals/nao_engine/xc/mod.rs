//! Exchange-correlation on the numerical atom-centered grid.
//!
//! The functional kernels themselves live in `crate::correlation::dft::
//! functionals` and are shared verbatim with the Gaussian engine. That module
//! deliberately knows nothing about grids or density matrices, so nothing here
//! reimplements a functional: this layer only evaluates the density on the NAO
//! grid, calls the kernel, and assembles the matrix.

pub mod density;
pub mod gga;
pub mod gradient;
pub mod lda;
pub mod mgga;
pub mod model;
pub mod unrestricted;
pub mod unrestricted_gradient;

pub use density::{batch_density, BatchDensity};
pub use gga::{gga_exchange_correlation, GgaXcResult};
pub use gradient::{gga_xc_gradient, lda_xc_gradient, mgga_xc_gradient};
pub use lda::{lda_exchange_correlation, XcResult};
pub use mgga::{mgga_exchange_correlation, MggaXcResult};
pub use model::{GgaModel, LdaModel, MggaModel, NaoXcModel, XcContribution};
pub use unrestricted::{
    uks_gga_exchange_correlation, uks_lda_exchange_correlation, uks_mgga_exchange_correlation,
    UksXcResult,
};
pub use unrestricted_gradient::{uks_gga_xc_gradient, uks_lda_xc_gradient, uks_mgga_xc_gradient};
