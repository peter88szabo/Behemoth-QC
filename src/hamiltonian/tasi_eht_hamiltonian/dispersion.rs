//! Tkatchenko-Scheffler pair dispersion evaluated on the TASI density.
//!
//! Shared by both integral engines: dispersion depends on the density and the
//! nuclear positions, never on how an atomic orbital is represented.

use anyhow::Result;
use ndarray::Array2;

use crate::dispersion::ts_pair::ts_dispersion_corr::ts_pair_dispersion_from_density;
use crate::molecule::Molecule;

use super::params::TasiEhtParams;

pub(crate) fn tasi_ts_dispersion_energy(
    mol: &Molecule,
    ao_to_atom: &[usize],
    params: &TasiEhtParams,
    density: &Array2<f64>,
    overlap: &Array2<f64>,
) -> Result<f64> {
    let Some(dispersion) = params.dispersion.as_ref() else {
        return Ok(0.0);
    };
    if !dispersion.enabled {
        return Ok(0.0);
    }

    let damping = dispersion.ts_pair_damping_parameters()?;
    // Supplied by the caller: the Slater engine's AO list is its own, and is
    // longer than the Gaussian one whenever a shell has no STO-3G counterpart.
    let ao_to_atom = ao_to_atom.to_vec();
    let atom_z = mol
        .atom
        .iter()
        .map(|atom| atom.nproton as f64)
        .collect::<Vec<_>>();
    let atom_labels = mol
        .atom
        .iter()
        .map(|atom| atom.element.clone())
        .collect::<Vec<_>>();
    let atom_coords_bohr = mol.atom.iter().map(|atom| atom.coord).collect::<Vec<_>>();

    let ts = ts_pair_dispersion_from_density(
        density,
        &ao_to_atom,
        &atom_z,
        &atom_labels,
        &atom_coords_bohr,
        Some(overlap),
        &damping,
    )?;

    Ok(ts.energy)
}
