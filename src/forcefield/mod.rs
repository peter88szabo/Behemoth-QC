//! Classical force-field kernels used by the QM/MM environment engine.
//!
//! Every kernel takes flat Cartesian coordinates in bohr and returns energies
//! in Hartree with gradients in Hartree/bohr, so callers never see the
//! kcal/mol and Angstrom units in which the published models are tabulated.
//! Unit conversion happens exactly once, when a parameter set is loaded.

pub mod dispersion_tail;
pub mod internal_coordinates;
pub mod lennard_jones;
pub mod opls;
pub mod pairs;
pub mod parallel;
pub mod periodic;
pub mod solute_nonbonded;
pub mod trappe;
pub mod water;

pub use dispersion_tail::dispersion_tail_energy;
pub use lennard_jones::{LennardJonesPair, MixingRule};
pub use parallel::striped_reduce;
pub use periodic::{ewald_energy_and_gradient, EwaldParameters, PeriodicCell};
pub use opls::{opls_energy_and_gradient, OplsEnergy, SolventTemplate, SolventTopology};
pub use trappe::{trappe_energy_and_gradient, TrappeEnergy, TrappeTemplate, TrappeTopology};
pub use water::{SpcFwEnergy, SpcFwParameters, WaterTopology, WaterTopologyError};
