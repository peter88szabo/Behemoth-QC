//! Assembling the excitation-energy gradient for an unrestricted reference.
//!
//! Furche Eq. (25) sums every term over spin:
//!
//! ```text
//! dOmega/dxi = sum_{mu nu sigma} h^xi P_{mu nu sigma}
//!            - sum_{mu nu sigma} S^xi W_{mu nu sigma}
//!            + sum_{mu nu kappa lambda sigma sigma'} (mu nu|kappa lambda)^xi Gamma
//!            + exchange-correlation terms
//! ```
//!
//! The one-electron and overlap terms are therefore contracted with the spin
//! **totals**: `h` and `S` are spin-independent operators, so summing the
//! densities before contracting is the same thing and costs one derivative
//! pass instead of two. The two-electron term is not, because its exchange
//! half carries `delta_{sigma sigma'}`; that structure lives in
//! [`UnrestrictedExcitedDensities`].

use anyhow::{ensure, Result};
use ndarray::Array2;

use super::driver::ExcitedStateGradient;
use super::unrestricted_two_particle::UnrestrictedExcitedDensities;
use crate::hamiltonian::hartree_fock::{build_one_electron_gradient, build_pulay_gradient};
use super::derivative_integrals::{DerivativeIntegrals, Terms};
use crate::molecule::Molecule;

/// Assembles the gradient of an excitation energy for an open-shell reference.
///
/// `relaxed` and `energy_weighted` are per spin, as are the transition
/// densities. `exchange_correlation` is the already-assembled sum of Eq. (25)'s
/// two exchange-correlation terms, or `None` for Hartree-Fock.
#[allow(clippy::too_many_arguments)]
pub(crate) fn unrestricted_excited_state_gradient<'a>(
    molecule: &Molecule,
    provider: impl Into<DerivativeIntegrals<'a>>,
    ground_densities: &[Array2<f64>],
    relaxed: &[Array2<f64>],
    energy_weighted: &[Array2<f64>],
    transition_plus: &[Array2<f64>],
    transition_minus: Option<&[(Array2<f64>, Array2<f64>)]>,
    exact_exchange_fraction: f64,
    exchange_correlation: Option<&[[f64; 3]]>,
) -> Result<ExcitedStateGradient> {
    let atoms = molecule.atom.len();
    ensure!(atoms > 0, "an excited-state gradient needs atoms");
    let channels = ground_densities.len();
    ensure!(
        channels > 0 && relaxed.len() == channels && energy_weighted.len() == channels,
        "the unrestricted gradient densities do not cover the same spin channels"
    );

    let sum = |blocks: &[Array2<f64>]| -> Array2<f64> {
        let mut total = blocks[0].clone();
        for block in &blocks[1..] {
            total = total + block;
        }
        total
    };

    // `h` and `S` are spin-independent, so the spin sum can be taken on the
    // densities rather than on the derivative passes.
    // The derivative integrals are Cartesian, so a spherical wavefunction's
    // densities are back-transformed first. Only these two terms: the RI-JK
    // engine below indexes AOs in the wavefunction basis.
    let cartesian_relaxed = super::driver::to_cartesian_ao(molecule, &sum(relaxed))?;
    let cartesian_weighted = super::driver::to_cartesian_ao(molecule, &sum(energy_weighted))?;
    let one_electron = build_one_electron_gradient(molecule, &cartesian_relaxed)?.gradient;
    let overlap = build_pulay_gradient(molecule, &cartesian_weighted)?;

    let densities = UnrestrictedExcitedDensities {
        ground: ground_densities,
        relaxed,
        transition_plus,
        transition_minus,
    };
    // The orbital response differentiates the SCF constraint, whereas
    // the transition terms differentiate the selected excitation model.
    let two_electron = provider.into().gradient(molecule, exact_exchange_fraction, |part| {
        Ok(Terms {
            coulomb: densities.coulomb_densities(part)?,
            exchange: if exact_exchange_fraction == 0.0 {
                Vec::new()
            } else {
                densities.exchange_channels_for(part)?
            },
        })
    })?;

    let exchange_correlation = match exchange_correlation {
        None => vec![[0.0; 3]; atoms],
        Some(values) => {
            ensure!(
                values.len() == atoms,
                "the exchange-correlation gradient covers {} atoms, expected {atoms}",
                values.len()
            );
            values.to_vec()
        }
    };
    let mut total = vec![[0.0; 3]; atoms];
    for atom in 0..atoms {
        for axis in 0..3 {
            total[atom][axis] = one_electron[atom][axis]
                + overlap[atom][axis]
                + two_electron[atom][axis]
                + exchange_correlation[atom][axis];
        }
    }

    Ok(ExcitedStateGradient {
        total,
        one_electron,
        overlap,
        two_electron,
        exchange_correlation,
    })
}
