//! Seeding each molecular-dynamics step's SCF from the previous steps.
//!
//! Between two steps the nuclei move a fraction of a bohr, so the converged
//! electronic structure barely changes. Rebuilding a guess from atoms every
//! step throws that away, and it is most of the cost of an ab-initio
//! trajectory.
//!
//! Two choices are independent, and both matter:
//!
//! * **what** is extrapolated -- [`GuessTarget`];
//! * **how** the previous steps are combined -- [`Scheme`].
//!
//! Any scheme may be paired with any target, except where a combination is
//! meaningless and is refused (see [`Scheme::supports`]).
//!
//! # What to extrapolate
//!
//! | target | extrapolates | idempotent result | follows the moving basis |
//! |---|---|---|---|
//! | [`GuessTarget::Density`] | the AO density `P` | no | no |
//! | [`GuessTarget::Fock`] | the Fock matrix `F` | yes, after diagonalisation | no |
//! | [`GuessTarget::Orbitals`] | occupied MOs `C`, projected | yes | yes |
//!
//! `P` and `F` are gauge-free: each is uniquely determined by the geometry,
//! so consecutive ones may be combined directly. Pulay and Fogarasi prefer
//! `F` because extrapolating `P` "violates the idempotency of the density
//! matrix", whereas a Fock matrix has no such constraint to break -- and the
//! density that comes out of diagonalising a predicted `F` is idempotent by
//! construction.
//!
//! Occupied orbitals are **not** gauge-free: the occupied space is defined
//! only up to a unitary rotation among its own orbitals, so `C` from two
//! steps can differ completely while describing the same physics. Averaging
//! them directly is meaningless. CP2K's remedy, used here, is to project each
//! historical set onto the most recent one before combining,
//! `C_i (C_i^T S_i C_1)`, which fixes the gauge, and then to re-orthonormalise
//! the result against the *current* overlap. That last step is what makes
//! this the only target which follows the basis as it moves with the atoms.
//!
//! # How to combine them
//!
//! A better guess is not the whole story. If the predictor is not
//! time-reversible, the SCF's residual error enters the trajectory with a
//! preferred direction and the total energy drifts monotonically -- slowly,
//! undramatically, and fatally for a long run. Pulay and Fogarasi call this
//! **hysteresis**, show it is worst for plain reuse of the previous step, and
//! note that sharpening the SCF threshold reduces but never removes it. It is
//! measured on a trajectory, where plain reuse drifts
//! some three orders of magnitude faster than using no guess at all.
//!
//! The schemes differ in what they do about that:
//!
//! | [`Scheme`] | origin | idea |
//! |---|---|---|
//! | [`Scheme::Previous`] | -- | reuse the last matrix; Pulay's `(1-0)` |
//! | [`Scheme::Polynomial`] | FHI-aims, Kolafa | exact to `order`, then kill odd error orders |
//! | [`Scheme::LeastSquares`] | Pulay and Fogarasi | fit `points` matrices by degree `degree` |
//! | [`Scheme::Geometric`] | CP2K `GEXT_PROJ` | fit the *current overlap* from the old ones |
//! | [`Scheme::Niklasson`] | Niklasson | time-reversible propagation, not extrapolation |
//!
//! # References
//!
//! * P. Pulay and G. Fogarasi, "Fock matrix dynamics", *Chem. Phys. Lett.*
//!   **386**, 272 (2004).
//! * J. Kolafa, "Time-reversible always stable predictor-corrector method for
//!   dynamics of classical fluids", *J. Comput. Chem.* **25**, 335 (2004).
//! * A. M. N. Niklasson, C. J. Tymczak and M. Challacombe, "Time-reversible
//!   Born-Oppenheimer molecular dynamics", *Phys. Rev. Lett.* **97**, 123001
//!   (2006).
//! * T. D. Kuehne, M. Krack, F. R. Mohamed and M. Parrinello, *Phys. Rev.
//!   Lett.* **98**, 066401 (2007).
//! * FHI-aims `src/wf_extrapolation.f90` and CP2K
//!   `src/qs_wf_history_methods.F`, whose constructions are reproduced here.

mod aligned;
mod assemble;
mod dense;
mod geometric;
mod history;
pub mod hook;
mod least_squares;
mod niklasson;
mod polynomial;
mod scheme;
mod snapshot;
pub mod xl_bomd;
mod specification;

#[cfg(test)]
mod tests;

pub use history::{ChannelSpec, GuessContext, ScfGuessHistory, Wants};
pub use scheme::Scheme;
pub use snapshot::{ChannelMatrices, GuessTarget, Snapshot};
pub use specification::parse_specification;
