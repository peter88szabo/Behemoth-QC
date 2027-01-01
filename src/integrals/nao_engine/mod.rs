//! Numerical atom-centered orbital (NAO) molecular integral engine.
//!
//! This is a second, optional integral backend. It does not replace or modify
//! Behemoth's Gaussian machinery: both are intended to sit behind the same
//! integral-provider interfaces, and the mature Gaussian path stays the default
//! and the reference.
//!
//! An NAO is a tabulated reduced radial function times a real spherical
//! harmonic,
//!
//! ```text
//! phi(r) = u(r_A) / r_A * Y_lm(r_A_hat).
//! ```
//!
//! Only the radial factor is numerical; the angular part stays analytic and
//! exact. Because a general NAO product has no closed-form molecular integral,
//! every one-electron and local operator is evaluated with one partitioned,
//! batched atom-centered quadrature engine.
//!
//! # Status
//!
//! This module currently implements the one-electron stage of the staged plan:
//! conventions, radial interpolation, real solid harmonics, a numerical
//! Gaussian importer used as the numerical oracle, the atom-centered molecular
//! grid, and the overlap, kinetic-energy, and nuclear-attraction matrices.
//!
//! Electron repulsion is deliberately absent. The design calls for
//! Coulomb-metric resolution of the identity rather than direct
//! six-dimensional quadrature, and that stage is not started.

pub mod auxiliary;
pub mod auxiliary_basis;
pub mod basis;
pub mod bessel;
pub mod conventions;
pub mod eval;
pub mod gaunt;
pub mod generation;
mod gradient_batches;
pub mod grid;
pub mod hartree;
pub mod log_mesh;
pub mod numerical_gaussian;
pub mod one_electron;
pub mod one_electron_gradient;
pub mod poisson;
pub mod radial;
pub mod ri_lvl;
pub mod ri_v;
pub mod rks_gradient;
pub mod sbt;
pub mod scf;
pub mod scf_dft;
pub mod scf_uks;
pub mod solid_harmonics;
pub mod tolerances;
pub mod two_center;
pub(crate) mod two_center_one_electron;
pub mod uks_gradient;
pub mod xc;

pub use auxiliary::{generate_species_auxiliary, AuxiliaryOptions, SpeciesAuxiliary};
pub use auxiliary_basis::{AuxiliaryQuantity, MolecularAuxiliary};
pub use basis::{NaoBasis, NaoShell, SpeciesBasis};
pub use gaunt::{allowed_angular_momenta, product_expansion, ProductChannel};
pub use grid::molecular_grid::{NaoGrid, NaoGridOptions};
pub use one_electron::{kinetic_matrix, nuclear_attraction_matrix, overlap_matrix};
pub use poisson::RadialCoulomb;
pub use radial::{RadialSpline, ShapeEval};
pub use ri_v::{CoulombMetric, MetricOptions, ThreeCenterTensor};
pub use scf::{restricted_hartree_fock_nao, NaoRhfOptions, NaoRhfResult};
pub use tolerances::NaoTolerances;
