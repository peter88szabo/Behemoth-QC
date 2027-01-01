//! GW quasiparticle theory.
//!
//! The original HF-based implementation was ported with permission from
//! [QuAcK](https://pfloos.github.io/QuAcK/) by P.-F. Loos and collaborators.
//! The molecular driver also supports Kohn–Sham starting orbitals.
//!
//! - GW self-energy, Hedin (1965), <https://doi.org/10.1103/PhysRev.139.A796>.
//! - Molecular eigenvalue updates, Blase, Attaccalite and Olevano (2011),
//!   <https://doi.org/10.1103/PhysRevB.83.115103>.
//! - Quasiparticle self-consistency, van Schilfgaarde, Kotani and Faleev
//!   (2006), <https://doi.org/10.1103/PhysRevLett.96.226402>.
//! - SRG regularization, Marie and Loos (2023),
//!   <https://doi.org/10.1021/acs.jctc.3c00281>.
//! - Analytical G₀W₀ gradients, Tölle (2025),
//!   <https://doi.org/10.1021/acs.jpclett.5c00046>.

mod clock;
pub use clock::total_gw_seconds;
mod coupling_constant_acfd;
mod drpa;
mod evgw;
mod evgw_drivers;
mod evgw_satellites;
mod evgw_unrestricted;
mod evgw_unrestricted_drivers;
mod excitation_density;
mod excitation_density_unrestricted;
mod galmig_g0wc;
mod g0w0;
mod g0w0_contour;
mod g0w0_unrestricted;
mod gradient;
mod gw_timings;
mod imaginary_quadrature;
mod integrals;
mod integrals_four_centre;
mod integrals_ri;
mod orbital_window;
mod orbital_windows;
mod orbital_window_selection;
mod qsgw;
mod qsgw_drivers;
mod qsgw_unrestricted;
mod quasiparticle;
mod quasiparticle_scan;
mod reference;
mod rpa_spectrum;
mod rpa_spectrum_drivers;
mod response_solver;
mod restricted_driver;
mod restricted_open_shell_driver;
mod unrestricted_driver;
mod screening;
mod total_energy;
mod semicanonical;
mod screening_imaginary;
mod screening_unrestricted;
mod spin_flip_response;
mod vxc_correction;
mod vxc_correction_unrestricted;
mod self_energy_matrix;
#[cfg(test)]
mod qsgw_tests;
#[cfg(test)]
mod evgw_tests;
#[cfg(test)]
mod self_energy_matrix_tests;
#[cfg(test)]
mod rpax_reference_tests;
mod self_energy;
mod self_energy_continuation;
mod self_energy_contour;
mod self_energy_unrestricted;
#[cfg(all(test, feature = "libxc"))]
mod drpa_tests;
#[cfg(test)]
mod excitation_density_tests;
#[cfg(test)]
mod g0w0_tests;
#[cfg(test)]
mod g0w0_unrestricted_tests;
#[cfg(test)]
mod imaginary_quadrature_tests;
#[cfg(test)]
mod integrals_four_centre_tests;
#[cfg(test)]
mod orbital_window_tests;
#[cfg(test)]
mod orbital_windows_tests;
#[cfg(test)]
mod orbital_window_selection_tests;
#[cfg(test)]
mod quasiparticle_scan_tests;
#[cfg(test)]
mod quasiparticle_tests;
#[cfg(test)]
mod restricted_driver_tests;
#[cfg(test)]
mod restricted_open_shell_driver_tests;
#[cfg(test)]
mod unrestricted_driver_tests;
#[cfg(test)]
mod screening_tests;
#[cfg(test)]
mod screening_unrestricted_tests;
#[cfg(all(test, feature = "libxc"))]
mod vxc_correction_tests;

#[cfg(test)]
mod self_energy_contour_tests;
#[cfg(test)]
mod self_energy_tests;
#[cfg(test)]
mod test_fixtures;
#[cfg(test)]
mod reference_tests;

pub use self_energy_matrix::QsRegularization;
pub use evgw_drivers::{
    closed_shell_evgw, closed_shell_evgw_fitted, closed_shell_kohn_sham_evgw,
    closed_shell_kohn_sham_evgw_fitted,
};
pub use qsgw::{restricted_qsgw, QsGwIntegralSource, QsGwMeanField, QsGwResult};
pub use qsgw_drivers::{FittedQsGwSource, FourCentreQsGwSource};
pub use qsgw_unrestricted::{
    unrestricted_qsgw, UnrestrictedQsGwIntegrals, UnrestrictedQsGwMeanField,
    UnrestrictedQsGwResult,
};
pub use qsgw_drivers::{
    closed_shell_kohn_sham_qsgw, closed_shell_qsgw, open_shell_kohn_sham_qsgw, open_shell_qsgw,
};
pub use evgw_unrestricted_drivers::{
    open_shell_evgw, open_shell_evgw_fitted, open_shell_kohn_sham_evgw,
    open_shell_kohn_sham_evgw_fitted,
};
pub use evgw_unrestricted::{unrestricted_evgw, UnrestrictedEvGwResult};
pub(crate) use restricted_driver::split_windows;
pub(crate) use evgw::restricted_evgw_with_modes;
pub(crate) use g0w0::restricted_g0w0_with_modes;
pub use evgw::{
    restricted_evgw, EvGwIteration, EvGwOptions, EvGwResult, EvGwTimings,
    DEFAULT_SATELLITE_WEIGHT};
pub use rpa_spectrum::{RpaManifold, RpaSpectrum, RpaSpectrumOptions};
pub use rpa_spectrum_drivers::{
    restricted_hartree_fock_rpa_spectrum, restricted_kohn_sham_rpa_spectrum,
    unrestricted_hartree_fock_rpa_spectrum, unrestricted_kohn_sham_rpa_spectrum,
    RpaSpectrumResult, RpaSpectrumTimings,
};
pub use coupling_constant_acfd::{
    coupling_constant_integral, AcfdKernel, CouplingConstantIntegral, CouplingConstantPoint,
};
pub use drpa::{
    direct_rpa_correlation_energy, DirectRpaTimings, restricted_hartree_fock_drpa, restricted_kohn_sham_drpa,
    unrestricted_hartree_fock_drpa, unrestricted_kohn_sham_drpa, DirectRpaIntegrals,
    DirectRpaOptions, RpaxChannel,
};
pub use excitation_density::excitation_density;
pub(crate) use excitation_density::excitation_density_split;
pub use excitation_density_unrestricted::{
    unrestricted_excitation_density, unrestricted_excitation_density_split,
};
pub use self_energy_unrestricted::UnrestrictedSpectralSelfEnergy;
pub use self_energy_continuation::{
    unrestricted_evgw_continuation, unrestricted_g0w0_continuation, ContinuedEvGwResult,
};
pub use self_energy_contour::ContourDeformationSelfEnergy;
pub use galmig_g0wc::{
    galmig_g0wc_correlation_energy, restricted_hartree_fock_galmig_g0wc,
    restricted_kohn_sham_galmig_g0wc, unrestricted_hartree_fock_galmig_g0wc,
    unrestricted_kohn_sham_galmig_g0wc, GalMigG0WcOptions, GalMigTimings, GalMigTotalEnergy,
    GalMigVariant,
};
pub use g0w0_contour::{
    closed_shell_g0w0_contour, closed_shell_kohn_sham_g0w0_contour, ContourG0W0Result,
};
pub use g0w0_unrestricted::{
    unrestricted_g0w0, unrestricted_g0w0_split, UnrestrictedG0W0Result,
};
pub use g0w0::{
    restricted_g0w0, restricted_g0w0_split, ExchangeCorrelationShift, G0W0Options, G0W0Result,
};
pub use gw_timings::GwTimings;
pub use gradient::{
    closed_shell_bse_gradient, closed_shell_evgw_gradient, closed_shell_g0w0_contour_gradient,
    closed_shell_g0w0_gradient,
    BseFollowStep, BseGradientResult, BseRootFollower, BseStateSelection,
    G0W0GradientResult, GwGradientOptions, GwIntegralSource, RelaxedGradient, QuasiparticleWindow,
    closed_shell_rpa_gradient, RpaGradientResult,
};
#[cfg(feature = "libxc")]
pub use gradient::{
    closed_shell_kohn_sham_bse_gradient, closed_shell_kohn_sham_evgw_gradient,
    closed_shell_kohn_sham_g0w0_contour_gradient, closed_shell_kohn_sham_g0w0_gradient,
    closed_shell_kohn_sham_rpa_gradient,
};
pub use imaginary_quadrature::{ImaginaryQuadrature, ImaginaryQuadratureOptions};
pub use integrals::GwIntegrals;
pub use integrals_four_centre::FourCentreGwIntegrals;
pub use integrals_ri::FittedGwIntegrals;
pub use orbital_window::OrbitalWindow;
pub use orbital_windows::GwOrbitalWindows;
pub use orbital_window_selection::{electronvolts_to_hartree, frozen_virtuals_above};
pub use restricted_open_shell_driver::{
    common_orbital_g0w0, common_orbital_g0w0_fitted,
    reference_from_restricted_open_shell_hartree_fock,
};
pub use semicanonical::{semicanonicalize, semicanonicalize_with_core, SemicanonicalOrbitals};
pub use total_energy::{
    check_hartree_fock_consistency, restricted_hartree_fock_reference_energy,
    restricted_kohn_sham_reference_energy, unrestricted_hartree_fock_reference_energy,
    unrestricted_kohn_sham_reference_energy, DirectRpaRoute, DirectRpaTotalEnergy,
    ExchangeOnlyReferenceEnergy,
};
pub use screening_imaginary::{
    active_pair_factors, spectral_diagonal_in_pairs, ImaginaryAxisScreening,
};
pub use screening_unrestricted::{
    unrestricted_direct_rpa_matrices, unrestricted_direct_rpa_screening,
    unrestricted_response_matrices,
    unrestricted_particle_hole_energies, UnrestrictedScreening,
};
pub use response_solver::{
    solve_response, solve_response_with_instability, ResponseSolution, ResponseStability,
};
pub use screening::{
    direct_rpa_matrices, direct_rpa_screening, response_matrices, ResponseKernel, Screening,
    ScreeningOptions,
};
pub use vxc_correction::{kohn_sham_diagonals, kohn_sham_static_shift, ExchangeCorrelationDiagonals};
pub use self_energy::{
    FrequencyDependentSelfEnergy, SelfEnergyDiagonal, SelfEnergyRegularisation, SpectralSelfEnergy,
    DEFAULT_BROADENING,
};
pub use quasiparticle_scan::{
    scan_for_quasiparticle_roots, QuasiparticleRoot, SpectralScanOptions,
};
pub use quasiparticle::{
    solve_quasiparticle_equation_seeded,
    no_static_shift, solve_quasiparticle_equation, QuasiparticleEnergies, QuasiparticleOptions,
    QuasiparticleSolver,
};
pub use reference::{GwReference, GwSpin};
pub use unrestricted_driver::{
    open_shell_g0w0, open_shell_g0w0_fitted, open_shell_kohn_sham_g0w0_fitted, open_shell_kohn_sham_g0w0, reference_from_unrestricted_hartree_fock,
    reference_from_unrestricted_kohn_sham, unrestricted_split_windows_for,
    unrestricted_windows_for,
};
pub use vxc_correction_unrestricted::{
    unrestricted_kohn_sham_diagonals, unrestricted_kohn_sham_static_shift,
};
pub use restricted_driver::{
    closed_shell_g0w0, closed_shell_g0w0_fitted, closed_shell_kohn_sham_g0w0_fitted, closed_shell_kohn_sham_g0w0, kohn_sham_window_for,
    kohn_sham_windows_for, reference_from_restricted_hartree_fock,
    reference_from_restricted_kohn_sham, window_for, windows_for,
    GwOptions,
};
