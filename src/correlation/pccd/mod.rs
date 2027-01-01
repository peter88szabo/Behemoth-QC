//! Pair coupled-cluster doubles (pCCD), equivalently AP1roG.
//!
//! The cluster operator is restricted to *pair* excitations: a doubly occupied
//! spatial orbital is excited to a doubly occupied spatial orbital.
//!
//! ```text
//! |pCCD> = exp( sum_ia t_i^a a+_a a+_abar a_ibar a_i ) |HF>
//! ```
//!
//! pCCD approximates the seniority-zero (DOCI) wave function with one
//! amplitude for each occupied–virtual orbital pair. The amplitude array
//! has shape `O x V`. Exact DOCI would assign independent coefficients to
//! all allowed paired determinants. For the comparison with DOCI see
//! Henderson et al., <https://doi.org/10.1063/1.4904384>.
//!
//! The pair ansatz is AP1roG (Limacher et al., <https://doi.org/10.1021/ct300902c>).
//! For the pCCD equations see Stein, Henderson and Scuseria,
//! <https://doi.org/10.1063/1.4880819>. The amplitude solver was ported
//! from [QuAcK](https://pfloos.github.io/QuAcK/) by P.-F. Loos and collaborators.
//!
//! The orbital optimization follows Boguslawski et al.,
//! <https://doi.org/10.1103/PhysRevB.89.201106> and
//! <https://doi.org/10.1021/ct500759q>, and their implementation in
//! [PyBEST](https://doi.org/10.1016/j.cpc.2021.107933).
//!
//! # Stage 1
//!
//! This module currently implements the `t` amplitudes and the correlation
//! energy on frozen reference orbitals, which corresponds to PyBEST's `RpCCD`
//! as distinct from its `ROOpCCD`. **That energy is not size consistent**; see
//! [`PccdResult`].
//!
//! This file carries declarations and re-exports only.

mod active_space_selection;
mod amplitudes;
mod driver;
mod integrals;
mod integral_assembly;
mod integral_set;
mod integrals_factors;
mod integrals_four_centre;
mod integrals_ri;
mod options;
mod output;
mod inactive_fock;
mod pccd_timings;
mod orbital_entanglement;
mod orbital_gradient;
mod orbital_hessian_diagonal;
mod orbital_trust_region;
mod rdm;
mod result;
mod z_amplitudes;

#[cfg(test)]
mod entanglement_tests;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod trust_region_tests;

pub use active_space_selection::{
    check_occupations, print_active_space_selection, select_active_space, subspace_cosines,
    threshold_sensitivity, ActiveSpaceSelectionOptions, PartnerWeight, SelectedActiveSpace,
    SelectionReason, DEFAULT_AUTO_LIMIT,
};
pub use driver::{
    closed_shell_oo_pccd, closed_shell_oo_pccd_fitted, closed_shell_oo_pccd_on_eris,
    closed_shell_oo_pccd_on_factors, closed_shell_pccd, closed_shell_pccd_fitted,
};
pub use integrals_factors::FactorPccdIntegrals;
pub use orbital_entanglement::PccdOrbitalEntanglement;
pub use integral_assembly::PccdGradientIntegrals;
pub use integral_set::PccdIntegralSet;
pub use integrals::{PccdIntegrals, PccdSlices};
pub use integrals_four_centre::FourCentrePccdIntegrals;
pub use integrals_ri::FittedPccdIntegrals;
pub use options::{PccdOptions, PccdOrbitalSolver};
pub use pccd_timings::PccdTimings;
pub use result::PccdResult;
