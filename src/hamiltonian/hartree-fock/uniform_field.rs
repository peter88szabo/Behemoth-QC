//! A uniform external electric field, `H' = -F . mu`.
//!
//! `mu = sum_A Z_A R_A - sum_i r_i`: the electrons add `+F . r` to the
//! one-electron Hamiltonian and the nuclei the constant `-F . sum_A Z_A R_A`.
//! With both parts `dE/dF = -mu`, and the energy of a neutral molecule does
//! not depend on the origin.

use anyhow::Result;
use ndarray::Array2;

use crate::integrals::molecular_spherical_basis::MolecularSphericalBasis;
use crate::molecule::Molecule;

/// Add `F . r` to the core Hamiltonian, in the AO basis of the SCF.
pub(crate) fn add_uniform_field(
    molecule: &mut Molecule,
    spherical_basis: Option<&MolecularSphericalBasis>,
    core_hamiltonian: &mut Array2<f64>,
) -> Result<()> {
    let field = molecule.method.elec_field;
    if field == [0.0; 3] {
        return Ok(());
    }
    // Position integrals <mu|r|nu>, without the electron charge.
    let positions = molecule.build_dipole_matrices();
    for (position, strength) in positions.iter().zip(field) {
        if strength == 0.0 {
            continue;
        }
        match spherical_basis {
            Some(basis) => core_hamiltonian.scaled_add(strength, &basis.transform_operator(position)?),
            None => core_hamiltonian.scaled_add(strength, position),
        }
    }
    Ok(())
}

/// `-F . sum_A Z_A R_A` with the effective charges of the core potentials.
pub(crate) fn nuclear_uniform_field_energy(molecule: &Molecule) -> f64 {
    let field = molecule.method.elec_field;
    molecule
        .atom
        .iter()
        .map(|atom| {
            let along: f64 = field.iter().zip(&atom.coord).map(|(f, x)| f * x).sum();
            -(atom.effective_nuclear_charge() as f64) * along
        })
        .sum()
}

#[cfg(test)]
mod tests {
    use super::super::{restricted_hartree_fock, unrestricted_hartree_fock, RhfBasisRepresentation, RhfOptions};
    use super::*;
    use crate::correlation::dft::{functionals::Pbe, RksOptions};

    const WATER: &str = "3

O 0.0 0.0 0.1173
H 0.0 0.7572 -0.4692
H 0.0 -0.7572 -0.4692
";
    const SHIFTED: &str = "3

O 0.5 -0.3 1.1173
H 0.5 0.4572 0.5308
H 0.5 -1.0572 0.5308
";
    const HYDROXYL: &str = "2

O 0.0 0.0 0.0
H 0.0 0.0 0.9697
";

    /// Energy, density and dipole integrals of one SCF.
    type Scf = fn(&mut Molecule) -> (f64, Array2<f64>);

    fn options() -> RhfOptions {
        RhfOptions { energy_tolerance: 1.0e-12, density_tolerance: 1.0e-10, verbosity: 0, basis_representation: RhfBasisRepresentation::Spherical, ..RhfOptions::default() }
    }

    fn hartree_fock(molecule: &mut Molecule) -> (f64, Array2<f64>) {
        let result = restricted_hartree_fock(molecule, &options()).unwrap();
        (result.total_energy, result.density)
    }

    fn unrestricted(molecule: &mut Molecule) -> (f64, Array2<f64>) {
        let result = unrestricted_hartree_fock(molecule, &options()).unwrap();
        (result.total_energy, &result.alpha_density + &result.beta_density)
    }

    fn kohn_sham(molecule: &mut Molecule) -> (f64, Array2<f64>) {
        let options = RksOptions { basis_representation: RhfBasisRepresentation::Spherical, energy_tolerance: 1.0e-11, density_tolerance: 1.0e-9, verbosity: 0, ..Default::default() };
        let result = molecule.density_functional_closed_shell_gga(&options, Pbe, "PBE").unwrap();
        (result.total_energy, result.density)
    }

    fn molecule(xyz: &str, multiplicity: usize, field: f64) -> Molecule {
        let mut molecule = Molecule::new(xyz).charge(0).multi(multiplicity.try_into().unwrap()).basis("cc-pvdz");
        molecule.method.elec_field = [0.0, 0.0, field];
        molecule
    }

    /// `dE/dF = -mu`, nuclei included, for every driver that takes a field.
    #[test]
    fn the_field_derivative_is_minus_the_dipole_moment() {
        for (name, xyz, multiplicity, scf) in [
            ("RHF", WATER, 1, hartree_fock as Scf),
            ("RHF, shifted", SHIFTED, 1, hartree_fock as Scf),
            ("UHF", HYDROXYL, 2, unrestricted as Scf),
            ("RKS", WATER, 1, kohn_sham as Scf),
        ] {
            let mut free = molecule(xyz, multiplicity, 0.0);
            let (_, density) = scf(&mut free);
            let positions = crate::properties::dipolemoment::ao_dipole_matrices(&mut free, RhfBasisRepresentation::Spherical).unwrap();
            let nuclear: f64 = free.atom.iter().map(|atom| atom.effective_nuclear_charge() as f64 * atom.coord[2]).sum();
            let dipole = nuclear - (&density * &positions[2]).sum();
            let step = 1.0e-3;
            let energy = |field: f64| scf(&mut molecule(xyz, multiplicity, field)).0;
            let derivative = (energy(step) - energy(-step)) / (2.0 * step);
            println!("{name}: -dE/dF {:.7}, mu {dipole:.7}", -derivative);
            assert!(dipole.abs() > 0.1, "{name}");
            assert!((derivative + dipole).abs() < 1.0e-5, "{name}: {derivative} vs {}", -dipole);
        }
    }

    #[test]
    fn a_neutral_molecule_does_not_see_the_origin() {
        let energy = |xyz: &str| hartree_fock(&mut molecule(xyz, 1, 0.01)).0;
        let (here, there) = (energy(WATER), energy(SHIFTED));
        assert!((here - there).abs() < 1.0e-8, "{here} vs {there}");
    }
}
