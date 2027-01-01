//! UNOSLGPT2: second-order geminal perturbation theory on UHF natural orbitals.
//!
//! Foldvari, Toth, Surjan and Szabados, J. Chem. Phys. 150, 034103 (2019).
//!
//! ```text
//!   partition    M_S = 0 UHF -> corresponding orbitals -> UNO pairs; split
//!                pairs are two-orbital geminal subspaces, the rest of the
//!                occupied space one-orbital subspaces, everything else V
//!   integrals    UNO-basis three-index factors (Cholesky or RI) and the
//!                dense (GG|GG), (VG|GG), (VG|VG) blocks; (VV|VV) for V2
//!   local        Fock spaces of one- and two-orbital subspaces: canonical
//!                determinants, signs, local Hamiltonian matrices
//!   reference    the coupled 4x4 geminal problems (strictly localized
//!                geminals, SLG) iterated to self-consistency
//!   orbitals     pseudo-canonical or Boys rotation of the doubly occupied
//!                one-orbital subspaces (the theory is not invariant there)
//!   pt2          the second-order correction: the paper's excitation cases,
//!                each block solved by local diagonalizations (Kronecker sum)
//! ```
//!
//! Only M_S = 0 states (singlets and the M_S = 0 component of triplets).

mod integrals;
mod local;
mod options;
mod orbitals;
mod partition;
mod pt2;
mod reference;
mod result;

#[cfg(test)]
mod brute_force;
#[cfg(test)]
mod tests;

pub use options::{OccupiedOrbitalChoice, UnoslgptIntegrals, UnoslgptOptions, VirtualPartitioning};
pub use result::{GeminalReport, SecondOrderParts, UnoslgptResult};

pub use driver::unoslgpt;

mod driver;
