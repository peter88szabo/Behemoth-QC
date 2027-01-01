//! Assembling the excitation-energy gradient.
//!
//! Furche Eq. (25):
//!
//! ```text
//! dOmega/dxi = sum h^xi P - sum S^xi W + sum V_xc^xi P
//!            + sum (mu nu|kappa lambda)^xi Gamma
//!            + sum f_xc^xi (X+Y)(X+Y)
//! ```
//!
//! Every term is a derivative integral contracted with a density, which is
//! what a ground-state gradient already does -- with `P` and `W` in place of
//! the SCF density and its energy-weighted counterpart, and `Gamma` in place
//! of the two-particle density. So the one-electron and overlap halves reuse
//! `build_one_electron_gradient` and `build_pulay_gradient` unchanged, and the
//! two-electron terms use the SCF integrals for the relaxed density and
//! the response integrals for the transition densities.
//!
//! The two exchange-correlation terms vanish for Hartree-Fock, which is why
//! that case is complete first: it exercises the whole assembly without
//! needing the third functional derivative.

use anyhow::{ensure, Result};
use ndarray::Array2;

use super::two_particle::ExcitedDensities;
use crate::hamiltonian::hartree_fock::{build_one_electron_gradient, build_pulay_gradient};
use super::derivative_integrals::{DerivativeIntegrals, Terms};
use crate::molecule::Molecule;

/// The pieces of an excited-state gradient, kept separate because each is
/// separately checkable against a finite difference.
pub(crate) struct ExcitedStateGradient {
    pub total: Vec<[f64; 3]>,
    pub one_electron: Vec<[f64; 3]>,
    pub overlap: Vec<[f64; 3]>,
    pub two_electron: Vec<[f64; 3]>,
    /// Eq. (25)'s two exchange-correlation terms, `V_xc^(xi) P` and
    /// `f_xc^(xi) (X+Y)(X+Y)`, summed. Zero for Hartree-Fock.
    ///
    /// Kept separate rather than folded into `total` alone because it is the
    /// piece a Kohn-Sham reference adds, and separating it is what makes a
    /// regression in it visible instead of showing up as a slightly wrong
    /// total.
    pub exchange_correlation: Vec<[f64; 3]>,
}

#[cfg(feature = "libxc")]
impl ExcitedStateGradient {
    /// Add the fixed-site part of dΩ/dR and return the explicit embedding
    /// part of d(E₀ + Ω)/dR in Eh/bohr, including one row per external site.
    ///
    /// The one-electron term in Furche and Ahlrichs, JCP 117, 7433 (2002),
    /// Eq. (25) contains Tr[P dV/dR] for every external potential. Here
    /// V(r) = −Σᵢ qᵢ/|r − Rᵢ|, and P = T + Z is the spin-summed relaxed
    /// AO difference density. Its derivative integrals include motion of
    /// both basis centres and the operator centre. The nuclear interaction
    /// with the charges is state independent and already in `ground`.
    /// No factor of 1/2 or polarization kernel appears for fixed charges.
    ///
    /// The QM part of `ground` is already in the ground-state gradient.
    /// Only the electronic difference is added to the excitation. Continuum
    /// surface charges have their own geometric and kernel derivatives and
    /// must never reach this routine.
    pub(super) fn add_fixed_charge_gradient(
        &mut self,
        field: Option<&crate::embedding::PreparedGaussianEmbedding>,
        ground: Option<&crate::embedding::EmbeddingGradient>,
        difference: &Array2<f64>,
    ) -> Result<Option<crate::embedding::EmbeddingGradient>> {
        let (field, ground) = match (field, ground) {
            (None, None) => return Ok(None),
            (Some(field), Some(ground)) => (field, ground),
            _ => anyhow::bail!("fixed-charge potential and reference gradient disagree"),
        };
        let mut embedding = field.electronic_gradient(difference)?;
        let atoms = self.total.len();
        ensure!(
            self.one_electron.len() == atoms
                && embedding.qm_gradient.len() == atoms
                && ground.qm_gradient.len() == atoms
                && embedding.point_charge_gradient.len() == ground.point_charge_gradient.len(),
            "fixed-charge gradient dimensions differ from the reference"
        );
        for (atom, row) in embedding.qm_gradient.iter_mut().enumerate() {
            for axis in 0..3 {
                self.one_electron[atom][axis] += row[axis];
                self.total[atom][axis] += row[axis];
                row[axis] += ground.qm_gradient[atom][axis];
            }
        }
        for (row, base) in embedding
            .point_charge_gradient
            .iter_mut()
            .zip(&ground.point_charge_gradient)
        {
            for axis in 0..3 {
                row[axis] += base[axis];
            }
        }
        ensure!(
            embedding
                .qm_gradient
                .iter()
                .chain(&embedding.point_charge_gradient)
                .flatten()
                .all(|v| v.is_finite()),
            "non-finite excited-state fixed-charge gradient"
        );
        Ok(Some(embedding))
    }
}

/// Assembles the gradient of an excitation energy.
/// `relaxed` is P and `energy_weighted` is W. All densities are in the
/// wavefunction AO representation. The one-electron and Pulay contractions
/// convert to Cartesian components as needed. Two-electron derivatives use
/// the integral model of their parent energy term and include the same
/// exact-exchange fraction. The output is in Hartree/bohr.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn excited_state_gradient<'a>(
    molecule: &Molecule,
    provider: impl Into<DerivativeIntegrals<'a>>,
    ground_density: &Array2<f64>,
    relaxed: &Array2<f64>,
    energy_weighted: &Array2<f64>,
    transition_plus: &Array2<f64>,
    transition_minus: Option<(&Array2<f64>, &Array2<f64>)>,
    exact_exchange_fraction: f64,
    exchange_correlation: Option<&[[f64; 3]]>,
) -> Result<ExcitedStateGradient> {
    spin_adapted_gradient(
        false,
        molecule,
        provider,
        ground_density,
        relaxed,
        energy_weighted,
        transition_plus,
        transition_minus,
        exact_exchange_fraction,
        exchange_correlation,
    )
}

/// Uniform restricted assembly for the singlet and triplet. A spin
/// transition carries no total charge. Only the transition Hartree
/// square vanishes, while both exchange terms and D.J(P) survive.
#[allow(clippy::too_many_arguments)]
pub(crate) fn spin_adapted_gradient<'a>(
    triplet: bool,
    molecule: &Molecule,
    provider: impl Into<DerivativeIntegrals<'a>>,
    ground_density: &Array2<f64>,
    relaxed: &Array2<f64>,
    energy_weighted: &Array2<f64>,
    transition_plus: &Array2<f64>,
    transition_minus: Option<(&Array2<f64>, &Array2<f64>)>,
    exact_exchange_fraction: f64,
    exchange_correlation: Option<&[[f64; 3]]>,
) -> Result<ExcitedStateGradient> {
    let atoms = molecule.atom.len();
    ensure!(atoms > 0, "an excited-state gradient needs atoms");

    // h^xi contracted with P. The derivative integrals are Cartesian, so a
    // spherical wavefunction's densities are back-transformed first.
    let cartesian_relaxed = to_cartesian_ao(molecule, relaxed)?;
    let one_electron = build_one_electron_gradient(molecule, &cartesian_relaxed)?.gradient;

    // S^xi contracted with W. Eq. (25) carries this with a minus sign, and
    // `build_pulay_gradient` returns the ground-state convention in which the
    // same sign is already applied, so it is added rather than subtracted --
    // the sign lives in one place, not two.
    let cartesian_weighted = to_cartesian_ao(molecule, energy_weighted)?;
    let overlap = build_pulay_gradient(molecule, &cartesian_weighted)?;

    let densities = ExcitedDensities {
        ground: ground_density,
        relaxed,
        transition_plus,
        transition_minus,
    };
    // The orbital response differentiates the SCF constraint, whereas
    // the transition terms differentiate the selected excitation model.
    let two_electron = provider.into().gradient(molecule, exact_exchange_fraction, |part| {
        Ok(Terms {
            coulomb: if triplet && part == super::derivative_integrals::Part::Transition {
                Vec::new()
            } else if triplet {
                densities.coulomb_densities(super::derivative_integrals::Part::Reference)
            } else {
                densities.coulomb_densities(part)
            },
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

/// Back-transforms a one-particle density to the Cartesian AO basis when the
/// wavefunction lives in a spherical one.
///
/// The one-electron and Pulay derivative integrals run over
/// `molecule.ao_data_flat`, which is always Cartesian, while the RI-JK engine
/// indexes AOs in the *wavefunction* basis. So exactly these two terms need
/// the transform and the two-electron half must not get it -- the same split
/// the ground-state gradient makes.
///
/// A basis with no shell above angular momentum one has equal Cartesian and
/// spherical counts and the transform is the identity, so comparing the counts
/// is a sufficient test and costs nothing when they agree.
pub(crate) fn to_cartesian_ao(molecule: &Molecule, density: &Array2<f64>) -> Result<Array2<f64>> {
    let cartesian = molecule.ao_data_flat.len();
    if density.nrows() == cartesian {
        return Ok(density.clone());
    }
    crate::integrals::molecular_spherical_basis::MolecularSphericalBasis::new(molecule)
        .back_transform_density(density)
}
