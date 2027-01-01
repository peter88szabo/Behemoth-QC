//! Unrestricted (open-shell) coupled cluster singles and doubles, UCCSD.
//!
//! For the spin-block formulation see Stanton et al.,
//! <https://doi.org/10.1063/1.460620>. For semicanonical triples see
//! Watts, Gauss and Bartlett, <https://doi.org/10.1063/1.464480>.
//!
//! For UHF and ROHF references, on Cholesky or RI three-index factors. The
//! singles are folded into T1-dressed factors (`factors.rs`), which leaves the
//! Stanton–Gauss equations at `T1 = 0` (`residual.rs`); the ring terms run on
//! compound spin-pair spaces and the ladder is built from the dressed factors
//! block by block (`ladder.rs`). The perturbative triples (T) run in
//! semicanonical orbitals (`semicanonical.rs`, `triples*.rs`). This file
//! carries declarations and re-exports only.

mod amplitudes;
mod diis;
mod driver;
mod factors;
mod ladder;
mod options;
mod reference;
mod residual;
mod residual_stored;
mod result;
mod semicanonical;
mod spaces;
mod stored_blocks;
mod stored_ladder;
mod triples;
mod triples_mixed_spin;
mod triples_operands;
mod triples_same_spin;

#[cfg(test)]
mod reference_spin_orbital;
#[cfg(test)]
mod tests;

pub use driver::unrestricted_ccsd;
pub use options::UccsdOptions;
pub use reference::{uhf_triples_warning, OpenShellReference};
pub use result::{UccsdResult, UccsdTimings};
pub use triples::TriplesCorrection;
