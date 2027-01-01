//! Atom-resolved short-range repulsion, Tasi and Mizukami Eqs. (3) and (12).
//!
//! The shell-resolved TASI1 generalisation lives in [`super::shell_repulsion`];
//! this module dispatches to it when the model selects that resolution.

use anyhow::{anyhow, bail, Result};

use crate::molecule::Molecule;

use super::geometry::dist_bohr;
use super::params::{atom_type_label, TasiEhtParams, TasiRepulsionKind};
use super::shell_repulsion;

/// Compute the two-body repulsion energy `Erep` (Eqs. 3 and 12).
///
/// Working equations:
/// - Eq. (3): `Erep = 1/2 Σ_A Σ_{B≠A} EAB = Σ_{A<B} EAB`.
/// - Eq. (12): `EAB = (ZA ZB / RAB) · exp( -(δA+δB) · RAB^{(φA+φB)} )`.
pub(crate) fn repulsion_energy(mol: &Molecule, params: &TasiEhtParams) -> Result<f64> {
    if params.repulsion_kind == TasiRepulsionKind::ShellResolved {
        return shell_repulsion::shell_resolved_repulsion_energy(mol, params);
    }
    let nat = mol.atom.len();
    let mut erep = 0.0;
    for a in 0..nat {
        let la = atom_type_label(&mol.atom[a].element, params)?;
        let pa = params
            .atoms
            .get(&la)
            .ok_or_else(|| anyhow!("missing ATOM parameters for `{la}`"))?;
        for b in (a + 1)..nat {
            let lb = atom_type_label(&mol.atom[b].element, params)?;
            let pb = params
                .atoms
                .get(&lb)
                .ok_or_else(|| anyhow!("missing ATOM parameters for `{lb}`"))?;
            let rab = dist_bohr(mol.atom[a].coord, mol.atom[b].coord);
            if rab == 0.0 {
                bail!("zero interatomic distance between atoms {a} and {b}");
            }
            let za = mol.atom[a].nproton as f64;
            let zb = mol.atom[b].nproton as f64;
            let expo = -((pa.delta + pb.delta) * rab.powf(pa.phi + pb.phi));
            let eab = (za * zb / rab) * expo.exp();
            erep += eab;
        }
    }
    Ok(erep)
}
