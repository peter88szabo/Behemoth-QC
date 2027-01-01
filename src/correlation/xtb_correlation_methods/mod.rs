//! Correlation and response models specialized for converged xTB references.
//!
//! This namespace keeps xTB-specific orbital adapters and atom-centred
//! interaction models separate from the conventional ab initio correlation
//! implementations in [`crate::correlation`]. CASCI, RPA/TDA, and both APSG
//! variants currently use xTB gamma/transition-charge or multipole
//! Hamiltonians, so they live here until method-independent orbital-reference
//! and interaction-provider interfaces are introduced.
//!
//! The numerical solvers may later be factored into generic modules, but an
//! xTB energy or interaction model must not be presented as an ab initio or
//! DFT correlation correction merely by changing its input adapter.

pub mod apsg_frozen;
pub mod apsg_rossolov;
pub mod casci;
pub mod rpa_xtb;

pub(crate) mod multipole_kernel;
pub(crate) mod transition_charges;
