//! Strongly contracted NEVPT2 (SC-NEVPT2) on a CASSCF or CASCI state.
//!
//! Dyall Hamiltonian, <https://doi.org/10.1063/1.469539>. Valence states
//! and contracted equations, Angeli et al., <https://doi.org/10.1063/1.1361246>
//! and <https://doi.org/10.1063/1.1515317>. For the quasi-degenerate
//! effective Hamiltonian see <https://doi.org/10.1063/1.1778711>.
//!
//!   options / result              settings, per-class energies and timings
//!   occupied_factors              MO three-index factors with an occupied index
//!   active_products               gamma, <EE>, <EEE>, normal-ordered and hole densities
//!   context                       everything the classes share
//!   class_ijrs, class_rsi, class_ijr, class_rs, class_ij, class_ir   six classes
//!   class_single_external         (-1)' and (+1)' by (N+-1)-electron vectors, no 4-RDM
//!   driver                        sc_nevpt2 (single state), the per-root kernel
//!   root_orbitals                 one root's canonical inactive/virtual orbitals, from the factors
//!   state_specific                sc_nevpt2_roots: the lowest roots of a state average
//!   active_transition             <bra|..|ket> densities up to two-body, for the QD couplings
//!   quasi_degenerate              qd_nevpt2: QD-NEVPT2 (Van Vleck) over the lowest roots
//!   pc_space                      PC-NEVPT2: one generalised eigenproblem per class (Angeli 2002 sec. IV)
//!   pc_class_*                    the PC classes, from the SC classes' metrics and Koopmans matrices
//!   spectrum                      transition dipoles and oscillator strengths, SC and QD
//!

pub mod active_products;
pub mod active_products_blocked;
pub mod active_transition;
pub mod class_ij;
pub mod class_ijr;
pub mod class_ijrs;
pub mod class_ir;
pub mod class_rs;
pub mod class_rsi;
pub mod class_single_external;
pub mod context;
pub mod driver;
pub mod occupied_factors;
pub mod options;
pub mod pc_class_ij;
pub mod pc_class_ijr;
pub mod pc_class_ir;
pub mod pc_class_rs;
pub mod pc_class_rsi;
pub mod pc_class_single_external;
pub mod pc_class_single_external_vectors;
pub mod pc_space;
pub mod quasi_degenerate;
pub mod result;
pub(crate) mod root_orbitals;
pub mod spectrum;
pub mod state_specific;

#[cfg(test)]
mod pc_tests;
#[cfg(test)]
mod quasi_degenerate_tests;
#[cfg(test)]
mod spectrum_tests;
#[cfg(test)]
mod state_specific_tests;
#[cfg(test)]
mod tests;

pub use driver::{sc_nevpt2, sc_nevpt2_with_factors};
pub use options::{DensityAlgorithm, FactorSource, NevptOptions, NevptVariant, OrbitalEnergyReference};
pub use quasi_degenerate::{qd_nevpt2, qd_nevpt2_from_eris, QdNevptResult};
pub use spectrum::{qd_nevpt2_spectrum, sc_nevpt2_spectrum};
pub use state_specific::{sc_nevpt2_roots, sc_nevpt2_roots_from_eris};
pub use result::{ClassEnergy, NevptResult};
