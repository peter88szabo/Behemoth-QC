//! Denominator-dressed second-order Moller-Plesset theory (DY2 and MP2-MP2).
//!
//! Surjan, Szabados, and Kallay's DY2 and MP2-MP2 methods retain Hartree-Fock
//! orbitals and two-electron integrals but replace canonical orbital-energy
//! denominators in the MP2 expression by correlation-shifted one-particle
//! energies generated from a diagonal second-order self-energy. MP2-MP2
//! evaluates that self-energy once at the Hartree-Fock spectrum; DY2 solves the
//! nonlinear diagonal Dyson equation for each orbital.
//!
//! Only the closed-shell, conventional-integral, energy-only case is
//! implemented so far, matching the recommended implementation order in that
//! document: RI integrals, analytic gradients, and open-shell references are
//! later, separately defined stages, not automatic extensions of this code.

mod driver;
mod options;
mod output;
mod result;
mod self_energy;
mod solver;
mod spectrum;

pub use driver::closed_shell_dy2;
pub use options::{DenominatorModel, DressedOrbitalSelection, Dy2Options, DysonRootSolver};
pub use result::Dy2Result;
pub use self_energy::{ConventionalSelfEnergy, DiagonalSecondOrderSelfEnergy, SelfEnergyValues};
pub use spectrum::{QuasiparticleSpectrum, RootStatus};

#[cfg(test)]
mod tests;
