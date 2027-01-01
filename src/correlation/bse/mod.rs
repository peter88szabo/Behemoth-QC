//! The Bethe–Salpeter equation on a GW reference.
//!
//! The static electron–hole problem follows the screened-interaction
//! formalism of Rohlfing and Louie, Phys. Rev. B 62, 4927 (2000),
//! <https://doi.org/10.1103/PhysRevB.62.4927>. For the molecular spin
//! blocks and Tamm–Dancoff approximation see Blase, Duchemin, Jacquemin
//! and Loos, <https://doi.org/10.1021/acs.jpclett.0c01875>. For the
//! spin-conserving unrestricted blocks see Monino and Loos,
//! <https://doi.org/10.1021/acs.jctc.1c00074>.
//!
//! Tölle, Kitsaras and Loos, <https://doi.org/10.1021/acs.jpclett.5c02219>,
//! derive nuclear gradients for BSE@G₀W₀. The dynamical correction and
//! the cBSE kernel have separate references in their respective modules.

mod assignment;
mod bse_timings;
mod cbse;
#[cfg(all(test, feature = "libxc"))]
mod cbse_tests;
mod coupling;
mod dipole_response;
#[cfg(test)]
mod dipole_response_tests;
mod dynamical;
mod linear_response;
mod mp2_reference;
mod oscillator;
pub use mp2_reference::Mp2DensityReference;
#[cfg(test)]
mod coupling_tests;
#[cfg(test)]
mod dynamical_tests;
#[cfg(test)]
mod linear_response_tests;
#[cfg(test)]
mod oscillator_tests;
#[cfg(test)]
mod quack_reference_tests;
mod restricted_driver;
mod static_kernel;
#[cfg(test)]
mod static_kernel_tests;
mod static_kernel_unrestricted;
mod tda;
#[cfg(test)]
mod tda_tests;
mod tda_unrestricted;
#[cfg(test)]
mod tda_unrestricted_tests;
mod unrestricted_driver;

pub use assignment::{
    dominant_contributions, orbital_label, unrestricted_dominant_contributions, RootContribution,
    UnrestrictedRootContribution,
};
pub use bse_timings::BseTimings;
pub use coupling::{bse_coupling_matrix, unrestricted_bse_coupling_matrix};
pub use dipole_response::BseDipoleResponse;
pub use dynamical::{
    dynamical_corrections, dynamical_kernel, unrestricted_dynamical_corrections,
    unrestricted_dynamical_kernel, DynamicalCorrection, DynamicalKernel,
};
pub use linear_response::{solve_linear_response, LinearResponseSolution};
pub use oscillator::{
    configuration_dipoles, transition_properties, unrestricted_configuration_dipoles,
    TransitionProperties, SINGLET_FACTOR, TRIPLET_FACTOR, UNRESTRICTED_FACTOR,
};
pub use restricted_driver::{
    closed_shell_bse_tda, closed_shell_bse_tda_fitted, closed_shell_bse_tda_on_orbitals,
    closed_shell_bse_tda_on_orbitals_fitted, closed_shell_kohn_sham_bse_tda,
    closed_shell_kohn_sham_bse_tda_fitted, closed_shell_mp2_reference_bse,
    closed_shell_mp2_reference_bse_fitted, closed_shell_qsgw_cbse_fitted,
    local_reference_static_shift, BseOptions, BseResult,
};
pub use static_kernel::static_screened_kernel;
pub use static_kernel_unrestricted::unrestricted_static_screened_kernel;
pub use tda::{bse_tda_matrix, solve_bse_tda, BseSpin, BseTdaSolution};
pub use tda_unrestricted::{
    solve_unrestricted_bse_tda, unrestricted_bse_tda_matrix, UnrestrictedBseTdaSolution,
};
pub use unrestricted_driver::{
    open_shell_bse_tda, open_shell_bse_tda_fitted, open_shell_bse_tda_on_orbitals,
    open_shell_kohn_sham_bse_tda, open_shell_kohn_sham_bse_tda_fitted, UnrestrictedBseResult,
};
