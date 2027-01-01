//! Atom/angular contact selections in the actual native Gaussian AO ordering.

use super::calculation_input::NegfInput;
use crate::hamiltonian::hartree_fock::RhfBasisRepresentation;
use crate::integrals::cartesian_to_spherical::cartesian_to_spherical_transform;
use crate::molecule::Molecule;
use crate::reference::OrbitalReference;
use anyhow::{ensure, Context, Result};

/// Select every radial contraction of the requested angular shell. For px/py/pz
/// use the existing Cartesian-to-spherical coefficients, not an assumed m order.
/// Cartesian powers refer to the geometry's fixed laboratory axes. All other
/// matrices and contacts retain the original AO basis and ordering.
pub fn resolve(
    input: &NegfInput,
    molecule: &Molecule,
    reference: &OrbitalReference<'_>,
) -> Result<NegfInput> {
    let mut resolved = input.clone();
    for contact in &mut resolved.contacts {
        if contact.orbitals == "all" {
            continue;
        }
        let representation = reference
            .basis_representation
            .context("angular contact selection needs a Gaussian AO representation")?;
        let desired = match contact.orbitals.as_str() {
            "s" => 0,
            "p" | "px" | "py" | "pz" => 1,
            "d" => 2,
            "f" => 3,
            _ => unreachable!(),
        };
        let axis = match contact.orbitals.as_str() {
            "px" => Some(0),
            "py" => Some(1),
            "pz" => Some(2),
            _ => None,
        };
        let mut selected = Vec::new();
        let mut offset = 0;
        for (atom_index, atom) in molecule.atom.iter().enumerate() {
            for shell in &atom.basis.shells {
                let l = shell.lshells[0].iter().sum::<isize>() as usize;
                let count = if representation == RhfBasisRepresentation::Cartesian {
                    shell.lshells.len()
                } else {
                    2 * l + 1
                };
                if l == desired && contact.atoms.contains(&(atom_index + 1)) {
                    for component in 0..count {
                        let keep = if let Some(axis) = axis {
                            if representation == RhfBasisRepresentation::Cartesian {
                                shell.lshells[component][axis] == 1
                            } else {
                                let transform = cartesian_to_spherical_transform(l);
                                shell.lshells.iter().enumerate().any(|(c, powers)| {
                                    powers[axis] == 1
                                        && transform.coefficient(component, c).abs() > 1e-12
                                })
                            }
                        } else {
                            true
                        };
                        if keep {
                            selected.push(offset + component + 1);
                        }
                    }
                }
                offset += count;
            }
        }
        ensure!(
            offset == reference.overlap.nrows(),
            "contact shell ordering differs from the reference AO dimension"
        );
        ensure!(
            !selected.is_empty(),
            "{} contact selection contains no matching Gaussian AOs",
            contact.orbitals
        );
        contact.resolved_aos = Some(selected);
    }
    Ok(resolved)
}
