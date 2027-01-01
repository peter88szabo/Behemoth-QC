//! Continuum solvation: the conductor-like screening models COSMO and C-PCM.
//!
//! The solute sits in a cavity carved out of a structureless dielectric. The
//! dielectric's response is represented by apparent point charges spread over
//! the cavity surface, chosen so that the total potential vanishes there (the
//! conductor condition) and then scaled to a finite dielectric constant.
//! Because those charges are ordinary point charges, everything downstream --
//! the one-electron operator they add to the Fock matrix, their interaction
//! with the nuclei, the gradients -- is the point-charge embedding machinery
//! that already exists.
//!
//! References:
//! * A. Klamt and G. Schüürmann, *J. Chem. Soc., Perkin Trans. 2* **1993**,
//!   799 -- COSMO; the conductor construction, the self-interaction diagonal,
//!   and the `f(eps)` scaling.
//! * M. Cossi, N. Rega, G. Scalmani and V. Barone, *J. Comput. Chem.* **24**,
//!   669 (2003) -- C-PCM as implemented; eqs. 1-7 are what this module solves.
//! * D. M. York and M. Karplus, *J. Phys. Chem. A* **103**, 11060 (1999) --
//!   smooth tessera switching for analytic gradients.
//!
//! Declarations only; each concern lives in its own file.

pub mod cavity;
pub mod cpcm;
#[cfg(test)]
mod self_consistency_tests;
pub mod excited_gradient;
pub mod gradient;
pub(crate) mod hessian;
pub mod conductor;
pub mod potential;
pub mod radii;
pub mod reaction_field;
pub mod response;
#[cfg(test)]
mod response_tests;
pub mod restricted_driver;
pub mod unrestricted_driver;
#[cfg(all(test, feature = "libxc"))]
mod unrestricted_driver_tests;
pub mod switching;

pub use cavity::{Cavity, Tessera};
pub use conductor::{ConductorSolver, Scaling, SurfaceElements};
pub use cpcm::{ContinuumResult, ContinuumSolvation, CpcmOptions};
pub use gradient::{conductor_matrix_gradient, project_tessera_forces};
pub use potential::solute_potential;
pub use radii::bondi_radius;
pub use switching::{switch_and_derivative, DEFAULT_SWITCHING_WIDTH};

#[cfg(test)]
mod tests;

pub use reaction_field::{install, PolarizableContinuum};
pub use excited_gradient::excited_state_solvation_gradient;
pub use response::{ReactionFieldResponse, SolventResponse};
pub use restricted_driver::{restricted_in_continuum, SolvatedRestrictedResult};
pub use unrestricted_driver::{
    unrestricted_gradient_in_continuum, unrestricted_in_continuum, SolvatedUnrestrictedGradient,
    SolvatedUnrestrictedResult,
};
