//! Fixed-charge electrostatic embedding, independent of SCF and J/K backends.
//!
//! The Gaussian provider evaluates the ordinary Coulomb operator
//! `V_mm(mu,nu) = -sum_I q_I <mu|1/|r-R_I||nu>` and the classical
//! QM-nucleus/MM-charge interaction. It does not evaluate MM internal energy,
//! MM-MM electrostatics, or short-range QM-MM interactions.
//!
//! Add [`PreparedGaussianEmbedding::potential`] to the core Hamiltonian before
//! SCF and add [`PreparedGaussianEmbedding::nuclear_energy`] once to the total
//! energy. [`EmbeddingEnergy`] is a diagnostic decomposition, not another
//! correction to an energy that already includes the embedded Hamiltonian.
//!
//! Gradient methods return explicit derivatives at a supplied, spin-summed AO
//! density. The host SCF gradient must still use its usual energy-weighted
//! overlap term, formed from the *embedded* orbitals. This provider does not run
//! SCF itself. The HF/DFT drivers add its explicit derivatives to the complete
//! host gradient. Rebuild a prepared provider when coordinates,
//! charges, or the basis change.
//!
//! The existing xTB shell-hardness damping remains a separate physical model.
//! See `README.md` here for the equations, reference implementations, and the
//! HF/DFT integration, command-line usage, and supported calculation scope.

mod gaussian;
mod scf;
mod types;
pub(crate) use scf::{prepare_scf, scf_gradient};

pub use gaussian::{EmbeddingEnergy, EmbeddingGradient, PreparedGaussianEmbedding};
pub use types::{LengthUnit, PointCharge, PointChargeEnvironment, BOHR_TO_ANGSTROM};

#[cfg(test)]
mod tests;

#[cfg(all(test, feature = "libxc"))]
mod scf_tests;

