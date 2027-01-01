//! Fixtures shared by the TASI test files.
//!
//! Kept here rather than duplicated per test module, so that a change to how a
//! geometry is perturbed cannot silently apply to one finite-difference test
//! and not another.

use crate::molecule::Molecule;

/// Overwrite a molecule's geometry in bohr.
///
/// Both `xyz` and `atom[i].coord` have to move together: the TASI driver reads
/// positions off `atom`, while the finite-difference loops index `xyz`.
pub(super) fn set_coords_bohr(mol: &mut Molecule, x: &[f64]) {
    for i in 0..mol.natoms {
        let k = 3 * i;
        let c = [x[k], x[k + 1], x[k + 2]];
        mol.xyz[i] = c;
        mol.atom[i].coord = c;
    }
}
