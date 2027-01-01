//! OPLS-AA: the all-atom optimized potentials for liquid simulations of
//! W. L. Jorgensen, D. S. Maxwell and J. Tirado-Rives, *J. Am. Chem. Soc.*
//! **118**, 11225 (1996), as the organic-solvent engine.
//!
//! One evaluator serves every solvent; a solvent is a *template* naming its
//! OPLS atom types, its connectivity and a reference geometry, from which all
//! bonded terms and nonbonded exclusions are derived. Declarations only; each
//! concern lives in its own file.

mod bonded;
pub mod energy;
mod library;
mod parameters;
mod template;

pub use bonded::{AngleParameters, BondParameters, ImproperParameters, TorsionParameters};
pub use energy::{opls_energy_and_gradient, OplsEnergy};
pub use library::{solvent_template, SOLVENTS};
pub use parameters::{atom_type, AtomClass, AtomType, ATOM_TYPES};
pub use template::{Site, SolventTemplate, SolventTopology, SCALE_14};

#[cfg(test)]
mod opls_tests;
