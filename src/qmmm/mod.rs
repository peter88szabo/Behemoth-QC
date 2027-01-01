//! Electrostatic-embedding QM/MM for a quantum solute in classical solvent:
//! partition, solvent model, combined energy/gradient provider, and the
//! optimizer objective. The solvent is SPC/Fw water or any solvent of the
//! OPLS-AA library. Declarations only; each concern lives in its own file.

mod barostat;
mod boundary;
mod box_setup;
mod builder;
mod checkpoint;
mod driver;
mod objective;
mod partition;
mod pdb;
mod provider;
mod solvent;
mod system_input;

pub use barostat::{relax_volume, scale_system, BarostatOptions, VolumeRelaxation};
pub use boundary::DropletWall;
pub use box_setup::{plan_box, solute_volume, BoxPlan, BoxRequest};
pub use builder::{place_solvent, SolventPlacement};
pub use checkpoint::QmmmCheckpoint;
pub use driver::{relax, run_dynamics};
pub use partition::QmmmPartition;
pub use pdb::write_pdb;
pub use provider::{QmBackend, QmmmEnergy, QmmmEvaluation, QmmmSystem};
pub use solvent::{LjSite, SolventModel};
pub use system_input::{lattice_from_comment, read_system, ImportedSystem};

#[cfg(test)]
mod tests;
