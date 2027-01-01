use anyhow::{ensure, Result};
use ndarray::Array2;

use crate::hamiltonian::hartree_fock::RhfBasisRepresentation;
use crate::integrals::molecular_spherical_basis::MolecularSphericalBasis;
use crate::integrals::nuclear::nuclear_ao_pair;
use crate::integrals::nuclear_ao_pair_value_and_grad::nuclear_ao_pair_value_and_grad;
use crate::molecule::{AODataFlat, Molecule};
use crate::utils::generate_lshells::generate_lshells;

use super::PointChargeEnvironment;

/// Cross-interaction energy in Hartree, at the supplied total AO density.
#[derive(Clone, Copy, Debug, Default)]
pub struct EmbeddingEnergy {
    /// `Tr[P V_mm]`, with no factor of one half.
    pub electronic: f64,
    /// `sum_A,I Z_A q_I / |R_A-R_I|`.
    pub nuclear: f64,
}

impl EmbeddingEnergy {
    pub fn total(&self) -> f64 {
        self.electronic + self.nuclear
    }
}

/// Explicit derivatives of the embedding energy, in Hartree/bohr.
/// These are gradients (`dE/dR`), not forces, and exclude SCF overlap response.
#[derive(Clone, Debug)]
pub struct EmbeddingGradient {
    pub qm_gradient: Vec<[f64; 3]>,
    pub point_charge_gradient: Vec<[f64; 3]>,
}

/// Immutable snapshot of a Gaussian basis and an external point-charge field.
///
/// The potential and supplied density use `basis_representation`. Derivatives
/// reuse Cartesian AO kernels after the established spherical density transform.
/// No ERIs, fitting basis, XC functional, or SCF result is required.
#[derive(Clone, Debug)]
pub struct PreparedGaussianEmbedding {
    basis_representation: RhfBasisRepresentation,
    aos: Vec<AODataFlat>,
    spherical_basis: Option<MolecularSphericalBasis>,
    environment: PointChargeEnvironment,
    centers: Vec<[f64; 3]>,
    charges: Vec<f64>,
    potential: Array2<f64>,
    nuclear_energy: f64,
    qm_nuclei: Vec<([f64; 3], u8)>,
    nuclear_gradient: EmbeddingGradient,
}

impl PreparedGaussianEmbedding {
    /// Refreshes flattened AOs from `molecule.atom` and snapshots the geometry.
    /// Only the flattened AO cache is changed on the supplied molecule.
    pub fn new(
        molecule: &mut Molecule,
        environment: &PointChargeEnvironment,
        basis_representation: RhfBasisRepresentation,
    ) -> Result<Self> {
        validate_basis(molecule)?;
        let (nuclear_energy, nuclear_gradient) = nuclear_interaction(molecule, environment)?;
        molecule.flatten_atom_orbital_info_for_hamiltonian();
        let aos = molecule.ao_data_flat.clone();
        ensure!(
            !aos.is_empty(),
            "Gaussian embedding requires a molecular AO basis"
        );
        let centers = environment
            .charges()
            .iter()
            .map(|site| site.position_bohr())
            .collect::<Vec<_>>();
        let charges = environment
            .charges()
            .iter()
            .map(|site| site.charge())
            .collect::<Vec<_>>();
        let spherical_basis = (basis_representation == RhfBasisRepresentation::Spherical)
            .then(|| MolecularSphericalBasis::new(molecule));
        let mut potential = Array2::zeros((aos.len(), aos.len()));
        if charges.iter().any(|&charge| charge != 0.0) {
            for mu in 0..aos.len() {
                let a = &aos[mu];
                for nu in 0..=mu {
                    let b = &aos[nu];
                    let value = nuclear_ao_pair(
                        &a.lquant, &b.lquant, &a.exps, &b.exps, &a.coeffs, &b.coeffs, &a.center,
                        &b.center, &centers, &charges,
                    );
                    potential[(mu, nu)] = value;
                    potential[(nu, mu)] = value;
                }
            }
        }
        if let Some(basis) = &spherical_basis {
            potential = basis.transform_operator(&potential)?;
        }
        ensure!(
            potential.iter().all(|v| v.is_finite()),
            "non-finite Gaussian embedding potential"
        );
        Ok(Self {
            basis_representation,
            aos,
            spherical_basis,
            environment: environment.clone(),
            centers,
            charges,
            potential,
            nuclear_energy,
            qm_nuclei: molecule
                .atom
                .iter()
                .map(|atom| (atom.coord, atom.effective_nuclear_charge()))
                .collect(),
            nuclear_gradient,
        })
    }

    pub(crate) fn validate_molecule(&self, molecule: &mut Molecule) -> Result<()> {
        ensure!(
            self.qm_nuclei
                == molecule
                    .atom
                    .iter()
                    .map(|atom| (atom.coord, atom.effective_nuclear_charge()))
                    .collect::<Vec<_>>(),
            "embedding gradient geometry differs from the SCF reference"
        );
        molecule.flatten_atom_orbital_info_for_hamiltonian();
        ensure!(
            self.aos.len() == molecule.ao_data_flat.len()
                && self
                    .aos
                    .iter()
                    .zip(&molecule.ao_data_flat)
                    .all(|(a, b)| a.lquant == b.lquant
                        && a.exps == b.exps
                        && a.coeffs == b.coeffs
                        && a.center == b.center
                        && a.atomindex == b.atomindex),
            "embedding gradient basis differs from the SCF reference"
        );
        Ok(())
    }

    pub fn basis_representation(&self) -> RhfBasisRepresentation {
        self.basis_representation
    }

    pub fn environment(&self) -> &PointChargeEnvironment {
        &self.environment
    }

    /// Heap storage in bytes retained by this field during a post-SCF
    /// calculation. The site list, separate arrays for the integral kernels
    /// and stored nuclear derivatives all coexist, even for zero charges.
    /// Count the orbital snapshot and spherical transform as well as the
    /// potential. Exclude allocator bookkeeping and return None on overflow.
    pub(crate) fn resident_bytes(&self) -> Option<usize> {
        use crate::numeric::memory::array_bytes;
        let transform_len = self
            .spherical_basis
            .as_ref()
            .map_or(0, |basis| basis.transform_matrix().len());
        let fixed = [
            array_bytes::<f64>(self.potential.len())?,
            array_bytes::<f64>(transform_len)?,
            std::mem::size_of_val(self.environment.charges()),
            array_bytes::<[f64; 3]>(self.centers.capacity())?,
            array_bytes::<f64>(self.charges.capacity())?,
            array_bytes::<([f64; 3], u8)>(self.qm_nuclei.capacity())?,
            array_bytes::<[f64; 3]>(self.nuclear_gradient.qm_gradient.capacity())?,
            array_bytes::<[f64; 3]>(self.nuclear_gradient.point_charge_gradient.capacity())?,
            array_bytes::<AODataFlat>(self.aos.capacity())?,
        ]
        .into_iter()
        .try_fold(0usize, usize::checked_add)?;
        self.aos.iter().try_fold(fixed, |bytes, ao| {
            bytes
                .checked_add(array_bytes::<f64>(ao.exps.capacity())?)?
                .checked_add(array_bytes::<f64>(ao.coeffs.capacity())?)?
                .checked_add(ao.orbital.capacity())
        })
    }

    /// Add this operator once to the one-electron core Hamiltonian before SCF.
    pub fn potential(&self) -> &Array2<f64> {
        &self.potential
    }

    /// Add this scalar once alongside the ordinary QM nuclear repulsion.
    pub fn nuclear_energy(&self) -> f64 {
        self.nuclear_energy
    }

    /// Diagnostic embedding energy. For unrestricted references pass P_alpha + P_beta.
    /// It must not be added again to an already embedded SCF total energy.
    pub fn energy(&self, total_density: &Array2<f64>) -> Result<EmbeddingEnergy> {
        self.validate_density(total_density)?;
        let electronic = total_density
            .iter()
            .zip(self.potential.iter())
            .map(|(p, v)| p * v)
            .sum::<f64>();
        ensure!(
            electronic.is_finite() && (electronic + self.nuclear_energy).is_finite(),
            "non-finite embedding energy"
        );
        Ok(EmbeddingEnergy {
            electronic,
            nuclear: self.nuclear_energy,
        })
    }

    /// Contracts `P dV_mm/dR` and adds the nuclear cross-interaction derivative.
    ///
    /// Both AO centers contribute to the QM gradient; each operator center
    /// contributes to its own MM gradient. Density/orbital response is excluded.
    /// For a variational embedded HF/KS state, the usual host gradient and its
    /// embedded energy-weighted overlap term supply the remaining QM terms.
    pub fn gradient(&self, total_density: &Array2<f64>) -> Result<EmbeddingGradient> {
        self.gradient_with_nuclei(total_density, true)
    }

    /// As [`Self::gradient`], without the nucleus-charge interaction.
    ///
    /// What a *difference* density needs. `P` and a transition density are
    /// changes in the electron distribution; the nuclei do not change with
    /// them, so their interaction with the charges contributes nothing to the
    /// derivative and including it would add the whole ground-state nuclear
    /// term a second time.
    pub fn electronic_gradient(&self, density: &Array2<f64>) -> Result<EmbeddingGradient> {
        self.gradient_with_nuclei(density, false)
    }

    fn gradient_with_nuclei(
        &self,
        total_density: &Array2<f64>,
        include_nuclei: bool,
    ) -> Result<EmbeddingGradient> {
        self.validate_density(total_density)?;
        let mut result = if include_nuclei {
            self.nuclear_gradient.clone()
        } else {
            EmbeddingGradient {
                qm_gradient: vec![[0.0; 3]; self.nuclear_gradient.qm_gradient.len()],
                point_charge_gradient: vec![
                    [0.0; 3];
                    self.nuclear_gradient.point_charge_gradient.len()
                ],
            }
        };
        if !self.charges.iter().any(|&charge| charge != 0.0) {
            return Ok(result);
        }
        let cartesian_density = match &self.spherical_basis {
            Some(basis) => basis.back_transform_density(total_density)?,
            None => total_density.clone(),
        };
        for mu in 0..self.aos.len() {
            let a = &self.aos[mu];
            for nu in 0..=mu {
                let b = &self.aos[nu];
                let weight = if mu == nu {
                    cartesian_density[(mu, nu)]
                } else {
                    cartesian_density[(mu, nu)] + cartesian_density[(nu, mu)]
                };
                if weight == 0.0 {
                    continue;
                }
                let (_, da, db, dc) = nuclear_ao_pair_value_and_grad(
                    &a.lquant,
                    &b.lquant,
                    &a.exps,
                    &b.exps,
                    &a.coeffs,
                    &b.coeffs,
                    &a.center,
                    &b.center,
                    &self.centers,
                    &self.charges,
                );
                for axis in 0..3 {
                    result.qm_gradient[a.atomindex][axis] += weight * da[axis];
                    result.qm_gradient[b.atomindex][axis] += weight * db[axis];
                }
                for (gradient, derivative) in result.point_charge_gradient.iter_mut().zip(dc) {
                    for axis in 0..3 {
                        gradient[axis] += weight * derivative[axis];
                    }
                }
            }
        }
        ensure!(
            result
                .qm_gradient
                .iter()
                .chain(&result.point_charge_gradient)
                .flatten()
                .all(|v| v.is_finite()),
            "non-finite embedding gradient"
        );
        Ok(result)
    }

    fn validate_density(&self, density: &Array2<f64>) -> Result<()> {
        ensure!(
            density.dim() == self.potential.dim(),
            "embedding density must have shape {:?} in the {} representation; got {:?}",
            self.potential.dim(),
            self.basis_representation.name(),
            density.dim()
        );
        ensure!(
            density.iter().all(|v| v.is_finite()),
            "embedding density must be finite"
        );
        for mu in 0..density.nrows() {
            for nu in 0..mu {
                let a = density[(mu, nu)];
                let b = density[(nu, mu)];
                ensure!(
                    (a - b).abs() <= 1.0e-10 * a.abs().max(b.abs()).max(1.0),
                    "embedding density must be symmetric"
                );
            }
        }
        Ok(())
    }
}

/// Nuclear contribution Z_A q_I / r_AI in Eh and its opposite coordinate
/// gradients in Eh/bohr. An inline geometry specified in bohr passes through
/// an Angstrom XYZ representation. Two floating-point operations can put
/// its coordinate a few ulps from an identical direct bohr site. Require a
/// resolved displacement on at least one axis, using each axis's own scale
/// so a large offset on another axis cannot suppress a real separation.
/// Ghost centers and sites with zero charge have no classical interaction.
fn nuclear_interaction(
    molecule: &Molecule,
    environment: &PointChargeEnvironment,
) -> Result<(f64, EmbeddingGradient)> {
    let mut energy = 0.0;
    let mut gradient = EmbeddingGradient {
        qm_gradient: vec![[0.0; 3]; molecule.atom.len()],
        point_charge_gradient: vec![[0.0; 3]; environment.charges().len()],
    };
    for (atom_index, atom) in molecule.atom.iter().enumerate() {
        let nuclear_charge = atom.effective_nuclear_charge();
        for (site_index, site) in environment.charges().iter().enumerate() {
            if nuclear_charge == 0 || site.charge() == 0.0 {
                continue;
            }
            let position = site.position_bohr();
            let r = std::array::from_fn::<_, 3, _>(|axis| atom.coord[axis] - position[axis]);
            let distance = r[0].hypot(r[1]).hypot(r[2]);
            let resolved = (0..3).any(|axis| {
                let scale = atom.coord[axis].abs().max(position[axis].abs());
                r[axis].abs() > 2.0 * f64::EPSILON * scale
            });
            ensure!(distance.is_finite() && resolved,
                "Coulomb embedding is undefined for coincident QM nucleus {} and nonzero point charge {}, or a non-finite separation",
                atom_index + 1, site_index + 1);
            let pair_energy = (nuclear_charge as f64 * site.charge()) / distance;
            energy += pair_energy;
            for axis in 0..3 {
                let derivative = -pair_energy * (r[axis] / distance) / distance;
                gradient.qm_gradient[atom_index][axis] += derivative;
                gradient.point_charge_gradient[site_index][axis] -= derivative;
            }
        }
    }
    ensure!(
        energy.is_finite()
            && gradient
                .qm_gradient
                .iter()
                .chain(&gradient.point_charge_gradient)
                .flatten()
                .all(|v| v.is_finite()),
        "non-finite nuclear embedding interaction"
    );
    Ok((energy, gradient))
}

fn validate_basis(molecule: &Molecule) -> Result<()> {
    ensure!(
        !molecule.atom.is_empty(),
        "Gaussian embedding requires QM atoms"
    );
    for (atom_index, atom) in molecule.atom.iter().enumerate() {
        ensure!(
            atom.coord.iter().all(|v| v.is_finite()),
            "non-finite QM coordinates at atom {}",
            atom_index + 1
        );
        for shell in &atom.basis.shells {
            let components = generate_lshells(&shell.orbital);
            ensure!(
                !components.is_empty() && components == shell.lshells,
                "Gaussian embedding requires complete Cartesian shells in canonical order"
            );
            ensure!(
                !shell.exponents.is_empty() && shell.exponents.len() == shell.coefficients.len(),
                "Gaussian embedding requires matching nonempty exponents and coefficients"
            );
            ensure!(
                shell.exponents.iter().all(|v| v.is_finite() && *v > 0.0)
                    && shell.coefficients.iter().all(|v| v.is_finite()),
                "invalid Gaussian embedding basis parameters"
            );
        }
    }
    Ok(())
}
