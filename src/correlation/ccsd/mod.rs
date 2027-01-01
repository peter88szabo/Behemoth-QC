//! Closed-shell coupled cluster singles and doubles (CCSD).
//!
//! CCSD, Purvis and Bartlett (1982), <https://doi.org/10.1063/1.443164>.
//! For density fitting and Cholesky representations see DePrince and
//! Sherrill, <https://doi.org/10.1021/ct400250u>.
//!
//! Spin-adapted closed-shell equations ported from PySCF's production
//! `ccsd.py` (two ring intermediates, half-residual symmetrisation), laid out
//! QuAcK-style as a short driver loop over named terms. The particle-particle
//! ladder runs over packed symmetric/antisymmetric pairs; every `o^3 v^3`
//! term is one threaded GEMM. Frozen core is the default, as for every
//! correlation method in Behemoth.
//!
//! This file carries declarations and re-exports only.

mod amplitudes;
mod denominators;
pub(crate) use denominators::check_amplitude_denominators;
mod driver;
mod energy;
mod integrals;
mod integrals_exact;
mod integrals_factors;
mod intermediates;
mod ladder;
mod ladder_factor_direct;
mod ladder_triangle;
mod options;
mod output;
mod residual;
mod result;
mod rings;
mod tensor_ops;
mod timings;
mod triples_occupied_fused;
mod triples_virtual;

#[cfg(test)]
mod reference_residual;
#[cfg(test)]
mod convergence_tests;
#[cfg(test)]
mod reference_triples;
#[cfg(test)]
mod triples_occupied;
#[cfg(test)]
mod tests;

pub(crate) use integrals::axes;
pub(crate) use ladder_triangle::TriangleBlocks;
pub(crate) use tensor_ops::{add_permuted, flat, flat_mut, gemm, permuted};
pub use driver::{closed_shell_ccsd, closed_shell_ccsd_factors};
pub use options::{CcsdLadder, CcsdOptions, CcsdTriples};
pub use output::print_ccsd_result;
pub use result::CcsdResult;
pub use timings::CcsdTimings;
