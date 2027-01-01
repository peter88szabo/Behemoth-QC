//! Periodic TASI — the per-TASI models.
//!
//! # Why this is easy for TASI and hard for almost everything else
//!
//! The SEOEM Hamiltonian is
//!
//! ```text
//! H_mu mu = -I_mu
//! H_mu nu = (1/2) K_AB(R_AB) (H_mu mu + H_nu nu) S_mu nu
//! ```
//!
//! There is **no Coulomb operator and no charge-dependent term anywhere in it**.
//! Consequently no lattice sum in the model is conditionally convergent:
//!
//! | term | decay | sum |
//! |------|-------|-----|
//! | overlap, and hence `H` | `exp(-zeta R)` | absolutely, exponentially |
//! | short-range repulsion | `exp(-delta R^phi)` | absolutely, exponentially |
//! | Tkatchenko-Scheffler pair dispersion | `R^-6` | absolutely |
//!
//! So periodic TASI needs **no Ewald summation** — every term is a plain
//! real-space sum over lattice images inside a cutoff. Contrast periodic DFT,
//! which needs Ewald for the Hartree term, or periodic GFN1-xTB, whose
//! Klopman-Ohno gamma goes as `1/R` at long range and does need one (which is
//! why Behemoth's GFN1 QM/MM carries an Ewald implementation and this module
//! does not).
//!
//! The dispersion treatment follows libmbd, which is the reference
//! implementation of Tkatchenko-Scheffler: for the *pair* term it does exactly
//! this, a real-space image sum with a distance cutoff
//! (`mbd_ts.F90`, `if (is_periodic .and. Rnij_norm > geom%real_space_cutoff) cycle`).
//! libmbd's reciprocal-space machinery is for the MBD dipole-coupling tensor,
//! which goes as `R^-3` and is conditionally convergent; TASI uses the pair
//! term, so it is not needed here.
//!
//! # Stages
//!
//! This module currently implements the **Gamma point**. At `k = 0` every phase
//! is one, so
//!
//! ```text
//! S(Gamma)_mu nu = sum_R S_mu nu(0, R)
//! ```
//!
//! is real and the existing real generalized eigensolver applies unchanged. That
//! validates the lattice sums, the cutoffs and the whole assembly without
//! introducing complex linear algebra, which has no precedent in this codebase.
//!
//! Full k-point sampling follows the same construction with
//! `S(k) = sum_R exp(i k.R) S(0, R)` and a complex Hermitian generalized
//! eigenproblem, as in yaehmop's `K_overlap_mat.c`. The real-space blocks this
//! module already builds are exactly what that needs.
//!
//! # A caution about `H`, not just `S`
//!
//! `H` cannot be assembled from `S(Gamma)`: the Wolfsberg-Helmholtz factor
//! `K_AB(R_AB)` depends on the *distance*, which differs per image. Both matrices
//! are therefore accumulated image by image, with `K` evaluated at that image's
//!
//! # Module map
//!
//!   options     the cutoffs, the lattice and the electronic temperature
//!   matrices    the shared image enumeration, and `S(Gamma)`/`H(Gamma)`
//!   bloch       `S(k)` and `H(k)` for a whole mesh in one pass over images
//!   repulsion   the classical lattice repulsion sum
//!   dispersion  Tkatchenko-Scheffler on the periodic density
//!   energy      the Gamma-point solve, Fermi occupations and the total energy
//!   gradient    the analytic nuclear gradient of that energy
//!   stress      the strain derivative, from the same pair enumeration
//!   optimizer   variable-cell relaxation of atoms and lattice together
//!   kpoints     Brillouin-zone sampling and time-reversal folding

pub mod bloch;
pub mod dispersion;
mod dispersion_response;
pub mod energy;
pub mod gradient;
pub mod kpoints;
pub mod matrices;
pub mod occupations;
pub mod optimizer;
pub mod options;
pub mod repulsion;
pub mod stress;

#[cfg(test)]
mod tests;

pub use energy::{periodic_tasi_energy, PeriodicTasiResult};
pub use gradient::{periodic_tasi_gradient, PeriodicTasiGradient};
pub use matrices::{gamma_point_matrices, GammaPointMatrices};
pub use optimizer::{optimize_cell, CellOptimizationOptions, CellOptimizationResult, RelaxationMode};
pub use options::PeriodicTasiOptions;
pub use repulsion::periodic_repulsion_energy;
