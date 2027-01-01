//! Multireference adiabatic connection (AC): dynamic correlation on top of a
//! CASSCF/CASCI reference from its one- and two-electron reduced density
//! matrices and the extended random-phase approximation (ERPA).
//!
//! Methods: phAC0 (linearised integrand), phACn (Taylor series in the coupling
//! constant, imaginary-frequency response; AC1n beside it), ffAC0 (AC0 with
//! its class-IIIa term replaced by the particle-particle dual), state-specific
//! excited roots and absorption spectra, spin-orbital AC for any multiplicity,
//! frozen core, and dense finite-alpha phAC as the development oracle.
//!
//! # References
//!
//! - Multireference AC and ERPA, Pernal (2018),
//!   <https://doi.org/10.1103/PhysRevLett.120.013001> and
//!   <https://doi.org/10.1063/1.5048988>.
//! - AC0 for complete active spaces, Pastorczak and Pernal (2018),
//!   <https://doi.org/10.1021/acs.jctc.8b00213>.
//! - Spinless AC0, Guo and Pernal (2024), <https://doi.org/10.1039/D4FD00054D>.
//! - ACn and AC1n, Drwal et al. (2022),
//!   <https://doi.org/10.1021/acs.jpclett.2c00993>.
//! - ffAC0 class IIIa replacement, Tucholska, Guo and Pernal (2024),
//!   <https://doi.org/10.1021/acs.jpclett.4c02788>, Eq. 21, and Tucholska
//!   and Pernal (2026), <https://doi.org/10.1021/acs.jctc.5c01759>, Eq. 87.
//!
//! # Module map
//!
//!   reference        the AC reference: natural active orbitals, semicanonical
//!                    inactive/virtual orbitals, occupations, RDMs, cumulant
//!   reference_spin   spin-orbital references (any multiplicity; UHF for the limits)
//!   spin_rdms        spin-resolved active 1-/2-RDMs of a CI vector
//!   reference_root   the AC reference of one root of a (state-averaged) CASSCF
//!   rdm_completion   full-space 1- and 2-RDM accessor (mean field + cumulant)
//!   pair_space       particle-hole pairs, metric, sectors, null-space screening
//!   mo_factors       natural-orbital three-index factors (Cholesky or RI)
//!   kernel_general   the general double commutator <[E_ab,[H,E_cd]]> from RDMs
//!   kernel_dense     dense K+-(0), K+-(1) over the pair space (Dyall split)
//!   response_dense   finite-alpha ERPA solve, covariance G (reuses gw's RPA solver)
//!   integrand        W(alpha) with the energy prime, subtracted and unsubtracted
//!   full_ac_dense    dense alpha integration (phAC) and the finite-difference AC0
//!   active_response  active-active alpha = 0 block for any root (GammCor's negative-excitation rule)
//!   zero_coupling    the block-diagonal alpha = 0 problem (EKT blocks, active block)
//!   ac0              analytic AC0 in the alpha = 0 mode basis, by sector
//!   kernel_sectors   production K+-[H] from Cholesky/RI factors (no 4-index array)
//!   mode_basis       first-order kernels and factors in the alpha = 0 mode basis (AC0 + ACn)
//!   acn              ACn / AC1n: Taylor series in alpha, pair-basis recursion (reference)
//!   acn_modes        ACn / AC1n production: mode basis, frequency-batched GEMMs
//!   ffac0            ffAC0: phAC0 with class IIIa from the pp channel (production, factors)
//!   ffac0_spin       ffAC0 pp replacement for spin-orbital references (any multiplicity)
//!   integral_classes the classes I-VIII of the ph/pp duality (JPCL 2024 Fig. 1)
//!   spectrum         absorption spectra: CASSCF transition dipoles, AC0/ffAC0/ACn/AC1n energies
//!   multi_spin       AC on the roots of a singlet+triplet (multi-spin) state average
//!   pp_dense         dense spin-orbital pp-ERPA at any alpha, ppAC0 (eq 79), class split
//!   pp_spin_orbital  dense spin-orbital pp-ERPA matrix (JPCL 2024 SI eq S.2), singlet
//!                    spin-orbital densities; development oracle path for ppAC0 / ffAC0
//!   options / result settings, per-stage timings, the result record
//!   driver           entry points `restricted_ac`, `rhf_ac` and the printed report

pub mod ac0;
pub mod active_response;
pub mod acn;
pub mod acn_modes;
pub mod driver;
pub mod ffac0;
pub mod ffac0_spin;
pub mod full_ac_dense;
pub mod integrand;
pub mod kernel_dense;
pub mod kernel_general;
pub mod kernel_sectors;
pub mod mo_factors;
pub mod mode_basis;
pub mod multi_spin;
pub mod integral_classes;
pub mod options;
pub mod pp_dense;
pub mod pp_spin_orbital;
pub mod pair_space;
pub mod rdm_completion;
pub mod spin_rdms;
pub mod reference;
pub mod reference_root;
pub mod reference_spin;
pub mod response_dense;
mod series_convergence;
pub mod result;
pub mod spectrum;
pub mod zero_coupling;

#[cfg(test)]
mod ac0_tests;
#[cfg(test)]
mod bench_tests;
#[cfg(test)]
mod dense_ac_tests;
#[cfg(test)]
mod determinant_oracle;
#[cfg(test)]
mod excited_tests;
#[cfg(test)]
mod ffac0_tests;
#[cfg(test)]
mod gammcor_tests;
#[cfg(test)]
mod oracle_tests;
#[cfg(test)]
mod pp_dense_tests;
#[cfg(test)]
mod pp_determinant_oracle;
#[cfg(test)]
mod pp_oracle_tests;
#[cfg(test)]
mod pp_reference_tests;
#[cfg(test)]
mod production_tests;
#[cfg(test)]
mod spin_tests;
#[cfg(test)]
mod spectrum_tests;
#[cfg(test)]
mod multi_spin_tests;
#[cfg(test)]
mod frozen_core_tests;
#[cfg(test)]
mod test_systems;

pub use acn::{AcnOptions, AcnResult};
pub use driver::{ac_from_reference, restricted_ac, restricted_ac_root, restricted_ac_roots, rhf_ac};
pub use kernel_dense::{dense_kernels, DenseKernels, HamiltonianPiece};
pub use options::AcOptions;
pub use result::{AcResult, AcTimings, AcnStatus};
pub use kernel_general::GeneralKernel;
pub use mo_factors::MoFactors;
pub use pair_space::{Pair, PairScreening, PairSpace, Sector};
pub use rdm_completion::CompletedRdms;
pub use reference::{AcReference, SpinConvention};
