//! TraPPE-UA: the united-atom Transferable Potentials for Phase Equilibria, as
//! a second organic-solvent engine alongside OPLS-AA.
//!
//! Where OPLS-AA places a site on every atom, TraPPE lumps each carbon with its
//! hydrogens into one pseudo-atom, so a hexane is 6 sites rather than 20. That
//! makes it much cheaper, at the cost of losing the hydrogens' own geometry.
//! Its bond lengths are rigid, its Lennard-Jones sigma combines arithmetically,
//! and it has no scaled 1-4 interactions -- three conventions that differ from
//! OPLS-AA and must not be interchanged. Declarations only.

mod bonded;
pub mod energy;
mod library;
mod parameters;
mod template;

pub use bonded::{AngleParameters, BondLength, TorsionParameters};
pub use energy::{trappe_energy_and_gradient, TrappeEnergy};
pub use library::{trappe_template, TRAPPE_SOLVENTS};
pub use parameters::{site_type, Attachment, SiteClass, SiteType, SITE_TYPES};
pub use template::{BondConstraint, Site, TrappeTemplate, TrappeTopology};

#[cfg(test)]
mod trappe_tests;
