//! Finite-basis restricted HF follows Roothaan, <https://doi.org/10.1103/RevModPhys.23.69>.
//! For unrestricted spin orbitals see Pople and Nesbet, <https://doi.org/10.1063/1.1740120>.
//! For restricted open shells see Roothaan, <https://doi.org/10.1103/RevModPhys.32.179>.

mod gradient;
mod gradient_result;
pub mod hessian;
pub(crate) mod initial_guess;
pub(crate) mod matrices;
mod options;
mod output;
mod packed_eri;
pub(crate) mod response;
mod result;
mod rohf_gradient;
mod rohf_gradient_result;
pub(crate) mod scf;
mod uhf_gradient;
mod uhf_gradient_result;
pub(crate) mod uniform_field;

pub(crate) use gradient::{
    build_nuclear_repulsion_gradient, build_one_electron_gradient, build_pulay_gradient,
    OneElectronGradientBuild,
};
pub use gradient::{
    restricted_hartree_fock_gradient, restricted_hartree_fock_gradient_from_result,
};
pub use gradient_result::RhfGradientResult;
pub use hessian::{
    restricted_hartree_fock_hessian, restricted_hartree_fock_hessian_from_result,
    restricted_open_shell_hartree_fock_hessian, restricted_open_shell_hartree_fock_hessian_from_result,
    unrestricted_hartree_fock_hessian, unrestricted_hartree_fock_hessian_from_result,
    CphfSolver, HfHessianResult,
};
pub(crate) use initial_guess::build_initial_density;
pub(crate) use matrices::build_fock_matrix_with_exact_exchange_fraction;
pub use options::{
    HartreeFockTwoElectronMode, RhfBasisRepresentation, RhfEriAlgorithm, RhfInitialGuess,
    RhfOptions, RhfScfAccelerator,
};
pub use packed_eri::{build_packed_eris_for_reference, build_packed_eris_for_representation, conventional_eris_after_rijk};
pub(crate) use packed_eri::correlation_scratch_mb;
pub use result::{RhfIteration, RhfResult};
pub use rohf_gradient::{
    restricted_open_shell_hartree_fock_gradient,
    restricted_open_shell_hartree_fock_gradient_from_result,
};
pub use rohf_gradient_result::RohfGradientResult;
pub(crate) use scf::uhf::build_open_shell_focks_with_exact_exchange_fraction;
pub(crate) use scf::{
    build_roothaan_effective_fock, canonicalize_within_rohf_spaces, occupy_rohf_orbitals,
    common_orbital_start, rohf_level_shift, rohf_stationarity_error,
};
pub(crate) use scf::uhf::one_spin_density;
pub use scf::{
    restricted_hartree_fock_os_z,
    restricted_hartree_fock, restricted_open_shell_hartree_fock, unrestricted_hartree_fock,
    RohfIteration, RohfResult, UhfIteration, UhfResult,
};
pub(crate) use uhf_gradient::OpenShellEriDerivativeDensity;
pub use uhf_gradient::{
    unrestricted_hartree_fock_gradient, unrestricted_hartree_fock_gradient_from_result,
};
pub use uhf_gradient_result::UhfGradientResult;

#[cfg(test)]
mod tests;
mod generalized;
pub use generalized::{generalized_hartree_fock, GeneralizedHfResult};
pub(crate) use generalized::generalized_scf;
#[cfg(test)]
mod generalized_tests;
