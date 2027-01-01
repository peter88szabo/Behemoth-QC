//! Native Rust implementation of the DFT-D4 dispersion correction
//! (Caldeweyher, Ehlert, Hansen, Neugebauer, Spicher, Bannwarth, Grimme,
//! J. Chem. Phys. 150, 154122 (2019), doi:10.1063/1.5090222).
//!
//! Structured the same way as [`crate::dispersion::dft_d3`]: element/
//! reference data extracted verbatim into JSON (`data/`), a functional
//! parameter database, a coordination-number/charge-weighted C6 model, and
//! separate two-body (BJ) and three-body (ATM) damping kernels. Molecular
//! (non-periodic) energies and an analytic gradient.
//!
//! The gradient is the one place this module goes beyond a direct port of
//! D3's own machinery: D4's C6 coefficients depend on the EEQ partial
//! charges, which solve a linear system coupling *every* atom's position,
//! not just a pairwise coordination number the way D3's own CN does. That
//! `dq/dR` dependence is handled by
//! [`crate::properties::eeq_charges::eeq_charge_gradient`] via a
//! discrete-adjoint solve (one extra linear system, reusing the same EEQ
//! matrix); D4's own covalent coordination number is a second, independent
//! implicit variable propagated the same way D3 already propagates its own
//! CN gradient (see `ncoord::add_coordination_gradient`).
//!
//! D4's own atomic partial charges come from the electronegativity-
//! equilibration model in [`crate::properties::eeq_charges`], and its own
//! covalent radii / `r4/r2` values are reused directly from
//! [`crate::dispersion::dft_d3`] (both tables are confirmed, from dftd4's
//! own source comments, to be the identical D3 data).

mod atm;
mod damping;
mod element_data;
pub(crate) mod hessian;
mod model;
mod ncoord;
mod parameters;
mod reference;

mod molecular;
pub use molecular::{evaluate_molecule, D4Result};
pub use parameters::{D4Config, D4ModelParameters, D4Parameters};
