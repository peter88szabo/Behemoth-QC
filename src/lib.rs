//! Molecular electronic structure with a native calculation interface.
//!
//! Use [engine::Calculation] to run a job from a host program or to validate
//! a calculation file. [engine::CalculationResult] holds the structured result
//! in atomic units, with explicit field names for derived spectroscopic units.
//! The high-level driver owns the job's worker pool, serializes process-wide
//! BLAS settings, and returns errors on invalid input or nonconvergence.
//!
//! # Example
//!
//! ```no_run
//! use behemoth::engine::{Calculation, Method, Task};
//!
//! fn main() -> Result<(), Box<dyn std::error::Error>> {
//!     let xyz = "
//!         H  0.000  0.000  0.000
//!         H  0.000  0.000  0.740
//!     ";
//!     let mut job = Calculation::new(Method::HartreeFock, "def2-svp", xyz);
//!     job.task = Task::Gradient;
//!     job.control.threads = 2;
//!     let result = job.run()?;
//!     println!("Energy = {:.12} Eh", result.energy_hartree);
//!     Ok(())
//! }
//! ```
#![allow(
    dead_code,
    non_snake_case,
    unused_assignments,
    unused_imports,
    unused_mut,
    unused_parens,
    unused_variables
)]

#[cfg(feature = "openblas-src")]
extern crate openblas_src;

pub mod basis;
pub mod correlation;
pub mod dispersion;
pub mod driver;
pub mod embedding;
pub mod engine;
pub mod forcefield;
#[path = "solver/gendiag.rs"]
pub mod gendiag;
pub mod hamiltonian;
pub use utils::input_file;
pub mod integrals;
#[path = "solver/lowdin_gendiag.rs"]
pub mod lowdin_gendiag;
#[path = "solver/masamura_gendiag.rs"]
pub mod masamura_gendiag;
pub mod moldyn;
pub mod molecule;
mod molecule_ecp;
pub mod molecule_integrals;
pub mod molecule_loadbasis;
pub mod molecule_xtb;
pub mod normalmode;
pub mod numeric;
pub mod optimizer;
pub mod orbitals;
pub mod properties;
pub mod qmmm;
pub mod profile;
pub mod solvation;
pub mod reference;
pub mod rustfft;
pub mod solver;
pub mod symmetry;
pub mod utils;
pub mod writers;
pub mod parameterization;
pub mod workflows;
pub mod transport;
