//! Pivoted Cholesky decomposition of the AO electron-repulsion integrals.
//!
//!   factors        the Cholesky vectors B[pair, Q] and their accessors
//!   full_pivoted   LAPACK dpstrf on the full pair-pair supermatrix (validation, small systems)
//!   two_step       pivot selection + density fitting on the pivots (production; no supermatrix)
//!   direct         two_step with columns from the integral engine (no four-index array at all)
//!   from_ri        the same layout from RI three-centre integrals
//!
//! Three-index factors are the shared integral representation for CASSCF and
//! SC-NEVPT2: Cholesky is the default source (an error bound set by one
//! threshold, no auxiliary basis), RI the alternative.

#[cfg(any(feature = "openblas", feature = "intel-mkl"))]
pub mod direct;
pub mod factors;
pub mod from_ri;
#[cfg(any(feature = "openblas", feature = "intel-mkl"))]
pub mod two_step;
#[cfg(any(feature = "openblas", feature = "intel-mkl"))]
pub mod full_pivoted;

#[cfg(all(test, any(feature = "openblas", feature = "intel-mkl")))]
mod tests;

pub use factors::{ao_pair_index, CholeskyFactors};
