//! xTB Hamiltonians.
//!
//! GFN1-xTB, Grimme, Bannwarth and Shushkov (2017),
//! <https://doi.org/10.1021/acs.jctc.7b00118>.
//!
//! **Implemented models**
//! - `gfn1`: GFN1-xTB, closed-shell + ROHF/UHF, energy + analytic gradients.
//!
//! **Design**
//! - Model-specific code lives in `gfn1.rs`, `gfn2.rs`, … (future).
//! - Shared building blocks (SCF, density, overlap, etc.) will be factored into
//!   separate modules as more xTB variants are added.
//!
//! Today, the public API is kept backwards-compatible:
//! - `XtbParams::from_file(...)` loads the (exercise) parameter file.
//! - `xtb_energy_closed_shell(...)` runs **GFN1-xTB** (alias).

mod core;
pub(crate) mod embedding_point_charge;
mod fd_hessian;
mod gfn1;
mod gfn1_baked_params;
mod gfn1_rhf;
mod gfn1_rohf;
mod gfn1_spin_separated_charge_uhf;
mod gfn1_total_charge_uhf;
mod md_initial_guess;
mod params;
mod rhf_initial_guess;
mod scf_common;

pub use embedding_point_charge::{
    write_external_point_charge_gradient, ExternalPointCharge, PointChargeEmbedding,
    PointChargeEmbeddingMode, PointChargeHardness,
};
pub use fd_hessian::{gfn1_hessian_closed_shell, gfn1_hessian_fd, gfn1_hessian_fd_with};
pub use gfn1::{
    gfn1_energy_closed_shell, gfn1_energy_closed_shell_with_restart,
    gfn1_energy_gradient_closed_shell, gfn1_energy_gradient_closed_shell_with_restart,
    gfn1_energy_gradient_rohf, gfn1_energy_gradient_rohf_with_restart,
    gfn1_energy_gradient_spin_separated_charge_uhf,
    gfn1_energy_gradient_spin_separated_charge_uhf_with_restart,
    gfn1_energy_gradient_total_charge_uhf, gfn1_energy_gradient_total_charge_uhf_with_restart,
    xtb_energy_closed_shell, ScfInitialGuessKind, ScfReport, XtbEnergy, XtbGfn1Calculator,
    XtbLocalizationOptions, XtbLocalizedOccupiedOrbitals, XtbLocalizedSpinOrbitals, XtbScfRestart,
    XtbSpinCharges, XtbWavefunction,
};
pub use md_initial_guess::{
    XtbMdElectronicHistory, XtbMdInitialGuessCandidate, XtbMdInitialGuessKind,
    XtbMdInitialGuessOptions, XtbMdInitialGuessStrategy,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpinPol {
    Rhf,
    Rohf,
    Uhf,
    TotalChargeUhf,
}
pub use params::XtbParams;
pub(crate) use rhf_initial_guess::{gfn1_rhf_projection_data, Gfn1RhfProjectionData};
