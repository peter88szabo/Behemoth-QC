//! Numerical machinery and self-consistent drivers for density-functional methods.
//!
//! Kohn–Sham equations, <https://doi.org/10.1103/PhysRev.140.A1133>.
//! For multicenter integration see Becke, <https://doi.org/10.1063/1.454033>.
//! For Libxc see Lehtola et al., <https://doi.org/10.1016/j.softx.2017.11.002>.
//! The functional-specific papers are listed in `docs/methods/dft.md`.
//!
//! The implementation is split by responsibility: angular and radial rules
//! generate atom-centred points, Becke partitioning combines them into a
//! molecular quadrature, AO batches evaluate the density, functional kernels
//! provide energy densities and potentials, and the RKS driver closes the SCF
//! cycle. Keeping these layers separate makes each numerical convention testable
//! without hiding calculation code in this module declaration file.

mod ao_grid;
#[cfg(feature = "libxc")]
pub mod hessian;
pub mod thermal_occupations;
mod constraint_weights;
mod orbital_response;
mod separated_integrals;
pub mod constrained;
#[cfg(feature = "libxc")]
pub mod finite_temperature;
#[cfg(feature = "libxc")]
pub mod hf_density;
#[cfg(feature = "libxc")]
pub mod range_tuning;
#[cfg(all(test, feature = "libxc"))]
mod range_tuning_tests;
#[cfg(all(test, feature = "libxc"))]
mod hf_density_tests;
pub mod vv10;
pub mod vv10_integrator;
pub mod range_separated_methods;
mod named_methods;
pub use named_methods::named_libxc_method;
#[cfg(test)]
mod vv10_tests;
mod coulomb;
pub(crate) mod direct_fock;
#[cfg(all(test, feature = "libxc"))]
mod direct_fock_tests;
pub mod functionals;
mod lda_third_derivative;
#[cfg(all(test, feature = "libxc"))]
mod lda_third_derivative_tests;
mod gga_third_derivative;
#[cfg(all(test, feature = "libxc"))]
mod gga_third_derivative_tests;
mod gga_ov_kernel_factor;
mod gga_ov_kernel_factor_unrestricted;
mod gga_xc_integrator;
pub(crate) mod correlation_kernel;
pub mod spin_flip_kernel;
#[cfg(all(test, feature = "libxc"))]
#[path = "spin_flip_kernel_tests.rs"]
mod spin_flip_kernel_tests;
mod spin_gga_third_derivative;
#[cfg(all(test, feature = "libxc"))]
mod spin_gga_third_derivative_tests;
mod grid_pruning;
mod grid_pruning_amg;
mod grid_trajectory_freeze;
mod grid_response;
mod lebedev;
mod lebedev_orbits;
mod lebedev_rules;
pub mod highspin_roks;
pub mod lowspin_roks;
mod mgga_xc_integrator;
#[cfg(all(test, feature = "libxc"))]
mod mgga_kernel_tests;
mod molecular_grid;
mod partition;
mod radial;
mod rks;
mod uks;
mod xc_integrator;

pub use ao_grid::{AoValuesAndGradient, PreparedAoBasis};
pub use coulomb::{build_coulomb_matrix, CoulombBuild};
pub use gga_xc_integrator::{
    response_kernel_profile, PreparedGgaXcIntegrator, PreparedRestrictedGgaKernelAction,
    PreparedUnrestrictedGgaKernelAction,
};
pub use mgga_xc_integrator::PreparedMggaXcIntegrator;

pub use grid_pruning::GridPruning;
pub use grid_trajectory_freeze::TrajectoryGridFreeze;
pub use lebedev::{
    LebedevGrid, LebedevGridError, LebedevPoint, LebedevWeightNormalization,
    SUPPORTED_LEBEDEV_RULES,
};
pub use molecular_grid::{
    GridLevel, MolecularGrid, MolecularGridBatch, MolecularGridOptions, MolecularGridStatistics,
};
pub use partition::{BeckePartition, BeckeRadiusAdjustment};
pub use radial::{radial_grid, RadialPoint, RadialScheme};
pub(crate) use rks::FittedExchangeReference;
#[cfg(feature = "libxc")]
pub(crate) use rks::scf::restricted_kohn_sham_range_separated_gga;
#[cfg(feature = "libxc")]
pub(crate) use uks::scf::unrestricted_kohn_sham_range_separated_gga;
pub use rks::{
    kernel_geometric_gradient, potential_geometric_gradient,
    restricted_mgga_kernel_geometric_gradient, restricted_mgga_potential_geometric_gradient,
    restricted_lda_kernel_geometric_gradient, restricted_lda_potential_geometric_gradient,
    restricted_kohn_sham_gga, restricted_kohn_sham_gga_gradient,
    restricted_kohn_sham_gga_gradient_from_result, restricted_kohn_sham_hybrid_gga,
    restricted_kohn_sham_hybrid_gga_gradient, restricted_kohn_sham_hybrid_mgga,
    restricted_kohn_sham_hybrid_mgga_gradient, restricted_kohn_sham_lda,
    restricted_kohn_sham_lda_gradient, restricted_kohn_sham_lda_gradient_from_result,
    restricted_kohn_sham_lda_gradient_with_functional,
    restricted_kohn_sham_mgga, restricted_kohn_sham_mgga_gradient,
    restricted_kohn_sham_mgga_gradient_from_result, restricted_kohn_sham_pbe, DftTwoElectronMode,
    CorrectedGrid, CorrectedGridStats, RksGradientResult, RksIteration, RksOptions, RksResult, RksTimings,
};
pub use uks::{
    unrestricted_kernel_geometric_gradient, unrestricted_lda_kernel_geometric_gradient,
    unrestricted_lda_potential_geometric_gradient, unrestricted_mgga_kernel_geometric_gradient,
    unrestricted_mgga_potential_geometric_gradient, unrestricted_potential_geometric_gradient,
    unrestricted_kohn_sham_gga, unrestricted_kohn_sham_gga_gradient,
    unrestricted_kohn_sham_hybrid_gga, unrestricted_kohn_sham_hybrid_gga_gradient,
    unrestricted_kohn_sham_hybrid_mgga, unrestricted_kohn_sham_hybrid_mgga_gradient,
    unrestricted_kohn_sham_lda, unrestricted_kohn_sham_lda_gradient,
    unrestricted_kohn_sham_lda_gradient_with_functional,
    unrestricted_kohn_sham_lda_with_functional, unrestricted_kohn_sham_mgga,
    unrestricted_kohn_sham_mgga_gradient, UksGradientResult, UksIteration, UksResult,
};
pub use xc_integrator::{
    PreparedXcIntegrator, SpinXcIntegrationResult, XcIntegrationResult, XcIntegrationTimings,
};

#[cfg(test)]
mod gga_integrator_tests;

#[cfg(test)]
mod mgga_integrator_tests;

#[cfg(test)]
mod tests;

#[cfg(test)]
mod grid_tests;
#[cfg(feature = "libxc")]
mod noncollinear;
#[cfg(feature = "libxc")]
mod noncollinear_lda;
#[cfg(feature = "libxc")]
pub use noncollinear::{noncollinear_lda_energy, NoncollinearLdaResult};
#[cfg(all(test, feature = "libxc"))]
mod noncollinear_lda_tests;
