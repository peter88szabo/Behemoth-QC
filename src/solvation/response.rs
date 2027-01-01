//! The reaction field's response to a change in the electron density.
//!
//! This is the term a continuum contributes to a linear-response calculation:
//! the transition density polarizes the dielectric, and the induced surface
//! charges act back on it. Leaving it out does not fail -- it returns a
//! frozen-solvent answer with solvent-relaxed orbitals and a vacuum kernel --
//! which is why [`super::reaction_field`] exists to refuse that case until
//! this is wired in.
//!
//! # The chain
//!
//! ```text
//! transition density  ->  its potential at the tesserae  ->  induced charges
//!                     ->  the one-electron operator those charges exert
//! ```
//!
//! Every step already existed for the ground state. Two things differ:
//!
//! 1. **No nuclei.** The nuclei do not move with the density, so the response
//!    uses [`super::potential::electronic_potential`]. Including the nuclear
//!    term would add a large constant unrelated to the response.
//! 2. **A different dielectric, usually.** See [`SolventResponse`].
//!
//! # One tensor, both directions
//!
//! The potential of a density at the tesserae and the operator of charges on
//! the tesserae are the same three-index quantity, used forwards and
//! backwards:
//!
//! ```text
//! v_L     = sum_{mu nu} D_{mu nu} T_{L, mu nu}
//! V_mu nu = sum_L q_L T_{L, mu nu}
//! ```
//!
//! with `T_{L,mu nu} = -integral chi_mu chi_nu / |r - s_L|`, the ordinary
//! nuclear-attraction integral for a unit charge at tessera `L`. Building it
//! once turns every subsequent application into two matrix-vector products,
//! and -- the reason it is done this way here rather than by calling the
//! ground-state machinery per trial vector -- it removes the need for a
//! mutable molecule, so the result can be captured by a response operator.
//!
//! # Where it enters
//!
//! The term is Coulomb-like and symmetric in the density, so it enters `A` and
//! `B` identically: it contributes to `(A+B)` and cancels exactly in `(A-B)`.
//! One insertion point, in the symmetrised direction only. It is also
//! spin-independent -- a local potential the dielectric exerts -- so the same
//! operator is added to both spin blocks, driven by the spin-summed transition
//! density.

use anyhow::{bail, ensure, Context, Result};
use ndarray::Array2;
use rayon::prelude::*;

use super::cavity::Cavity;
use super::conductor::{ConductorSolver, Scaling};
use crate::hamiltonian::hartree_fock::RhfBasisRepresentation;
use crate::integrals::molecular_spherical_basis::MolecularSphericalBasis;
use crate::integrals::nuclear::nuclear_ao_pair_single_nucleus;
use crate::molecule::Molecule;

/// Which part of the solvent's polarization follows the excitation.
///
/// A vertical excitation is fast compared with nuclear motion in the solvent
/// but not compared with its electrons, so the two parts of the polarization
/// behave differently. Every code surveyed makes this distinction, and it is
/// worth 0.03 to 0.10 eV on the excitation energies.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SolventResponse {
    /// Only the solvent's electrons follow, which is the physically correct
    /// treatment of a vertical excitation. Uses the **optical** dielectric,
    /// `n^2`.
    ///
    /// The orientational polarization stays frozen at its ground-state value,
    /// where it already appears in the reference orbitals.
    NonEquilibrium { optical_epsilon: f64 },
    /// The whole polarization follows, using the **static** dielectric.
    ///
    /// Right for a state the solvent has had time to relax around, and the
    /// only treatment for which a nuclear gradient is defined -- a stable
    /// excited-state geometry implies a relaxed solvent. Of the codes
    /// surveyed, none implements a non-equilibrium gradient: PySCF refuses it
    /// and ORCA silently switches to this and warns.
    Equilibrium,
}

impl SolventResponse {
    /// The dielectric constant this treatment responds with.
    fn epsilon(self, static_epsilon: f64) -> f64 {
        match self {
            Self::NonEquilibrium { optical_epsilon } => optical_epsilon,
            Self::Equilibrium => static_epsilon,
        }
    }
}

/// A prepared map from a density change to the operator the dielectric exerts
/// back on it.
pub struct ReactionFieldResponse {
    /// `T_{L, mu nu}`, packed as `(tesserae, cartesian AO pairs)` in lower
    /// triangle order.
    tensor: Array2<f64>,
    solver: ConductorSolver,
    spherical: Option<MolecularSphericalBasis>,
    cartesian_aos: usize,
    representation: RhfBasisRepresentation,
    response: SolventResponse,
}

impl ReactionFieldResponse {
    /// Builds the tensor for one geometry and one response treatment.
    ///
    /// `static_epsilon` and `scaling` must be the ones the ground-state
    /// reaction field was converged with; the response may use a different
    /// dielectric but must use the same cavity and the same conductor scaling,
    /// or it is describing a different solvent.
    pub fn new(
        molecule: &mut Molecule,
        cavity: &Cavity,
        representation: RhfBasisRepresentation,
        static_epsilon: f64,
        scaling: Scaling,
        response: SolventResponse,
    ) -> Result<Self> {
        let epsilon = response.epsilon(static_epsilon);
        ensure!(
            epsilon >= 1.0 && epsilon.is_finite(),
            "a response dielectric constant must be finite and at least one, got {epsilon}"
        );
        let solver = ConductorSolver::new(cavity, epsilon, scaling)?;

        molecule.flatten_atom_orbital_info_for_hamiltonian();
        let aos = molecule.ao_data_flat.clone();
        ensure!(
            !aos.is_empty(),
            "the reaction-field response needs a molecular AO basis"
        );
        let points: Vec<[f64; 3]> = cavity.tesserae.iter().map(|t| t.position).collect();
        let pairs = aos.len() * (aos.len() + 1) / 2;
        let rows: Vec<Vec<f64>> = points
            .par_iter()
            .map(|&site| {
                let mut row = vec![0.0; pairs];
                let mut index = 0;
                for mu in 0..aos.len() {
                    let a = &aos[mu];
                    for nu in 0..=mu {
                        let b = &aos[nu];
                        // A unit charge at the tessera. The primitive returns
                        // `-znuc * integral(chi chi / |r - s|)`, so the sign is
                        // already the electronic one.
                        row[index] = nuclear_ao_pair_single_nucleus(
                            &a.lquant, &b.lquant, &a.exps, &b.exps, &a.coeffs, &b.coeffs,
                            &a.center, &b.center, &site, 1.0,
                        );
                        index += 1;
                    }
                }
                row
            })
            .collect();
        let mut tensor = Array2::<f64>::zeros((points.len(), pairs));
        for (mut target, source) in tensor.outer_iter_mut().zip(&rows) {
            for (slot, value) in target.iter_mut().zip(source) {
                *slot = *value;
            }
        }
        if tensor.iter().any(|value| !value.is_finite()) {
            bail!("the reaction-field response tensor contains a non-finite element");
        }

        let spherical = (representation == RhfBasisRepresentation::Spherical)
            .then(|| MolecularSphericalBasis::new(molecule));
        Ok(Self {
            tensor,
            solver,
            spherical,
            cartesian_aos: aos.len(),
            representation,
            response,
        })
    }

    /// Which treatment this was built for.
    pub fn treatment(&self) -> SolventResponse {
        self.response
    }

    /// The operator the dielectric exerts in response to `density`.
    ///
    /// `density` is a symmetric AO matrix in the representation this was built
    /// for -- for a response calculation, the spin-summed transition density.
    pub fn apply(&self, density: &Array2<f64>) -> Result<Array2<f64>> {
        let potential = self.electronic(density)?;
        let charges = self
            .solver
            .charges(&potential)
            .context("failed to solve for the induced surface charges")?;
        self.operator(&charges)
    }

    /// The electronic part of the potential at the tesserae in atomic
    /// units. The tensor includes the negative electronic charge.
    pub(super) fn electronic(&self, density: &Array2<f64>) -> Result<Vec<f64>> {
        let cartesian = match &self.spherical {
            Some(basis) => basis.fold_density_to_cartesian(density)?,
            None => density.clone(),
        };
        ensure!(
            cartesian.dim() == (self.cartesian_aos, self.cartesian_aos),
            "density dimension {:?} does not match the {} Cartesian AOs the reaction-field \
             response was built for",
            cartesian.dim(),
            self.cartesian_aos
        );

        // Pack the lower triangle, doubling the off-diagonal so the packed
        // contraction equals the full one over a symmetric matrix.
        let mut packed = vec![0.0; self.tensor.ncols()];
        let mut index = 0;
        for mu in 0..self.cartesian_aos {
            for nu in 0..=mu {
                let weight = if mu == nu { 1.0 } else { 2.0 };
                packed[index] = weight * cartesian[(mu, nu)];
                index += 1;
            }
        }

        // Forwards: the density's electronic potential at each tessera.
        let potential: Vec<f64> = self
            .tensor
            .outer_iter()
            .map(|row| row.iter().zip(&packed).map(|(t, d)| t * d).sum())
            .collect();
        Ok(potential)
    }

    /// Back-transform an arbitrary vector of charges (also q_x) to the
    /// molecular AO operator. No additional dielectric factor belongs here.
    pub(super) fn operator(&self, charges: &[f64]) -> Result<Array2<f64>> {
        ensure!(
            charges.len() == self.tensor.nrows(),
            "surface charge dimension mismatch"
        );
        // Backwards: the operator those charges exert. The same tensor, with
        // the off-diagonal doubling undone -- it belongs to the density
        // contraction, not to the operator.
        let mut operator = Array2::<f64>::zeros((self.cartesian_aos, self.cartesian_aos));
        for (row, &charge) in self.tensor.outer_iter().zip(charges) {
            if charge == 0.0 {
                continue;
            }
            let mut index = 0;
            for mu in 0..self.cartesian_aos {
                for nu in 0..=mu {
                    operator[(mu, nu)] += charge * row[index];
                    index += 1;
                }
            }
        }
        for mu in 0..self.cartesian_aos {
            for nu in 0..mu {
                operator[(nu, mu)] = operator[(mu, nu)];
            }
        }

        let operator = match &self.spherical {
            Some(basis) => basis.transform_operator(&operator)?,
            None => operator,
        };
        ensure!(
            operator.iter().all(|value| value.is_finite()),
            "the reaction-field response operator contains a non-finite element"
        );
        let _ = self.representation;
        Ok(operator)
    }
}
