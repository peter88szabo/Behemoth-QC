//! Tkatchenko-Scheffler pair dispersion for the periodic model.
//!
//! # Why this is not optional for a molecular crystal
//!
//! SEOEM has no Coulomb term and no dispersion of its own. For a molecule the
//! covalent terms dominate and the TS correction is a small refinement; for a
//! molecular crystal it is the *entire* intermolecular binding. Without it,
//! per-TASI predicts that such a crystal does not bind at all -- not a small
//! error, a qualitative one.
//!
//! # The parameters come from the periodic density
//!
//! TS scales each free-atom reference by that atom's effective volume, taken
//! here from the origin-cell density exactly as the molecular path takes it
//! from the molecular density:
//!
//! ```text
//! s_A = h_A / Z_A,   alpha_A = alpha_A^free s_A,
//! C6_A = C6_A^free s_A^2,   R_A = R_A^free s_A^(1/3)
//! ```
//!
//! with `h_A = sum_{mu in A} P_mu mu(0, 0)` and
//! `P(0, 0) = sum_k w_k P(k)`. Using the origin-cell block is the right choice
//! and not merely the convenient one: `h_A` is a property of the atom, and the
//! origin cell is where that atom is.
//!
//! # Convergence, and the analytic tail
//!
//! The pair term falls as `R^-6`, so a real-space sum truncated at `R_c`
//! leaves a tail of order `R_c^-3` -- absolutely convergent, but slowly.
//! libmbd's own default cutoff is 400 angstrom, which for a molecular-crystal
//! cell is millions of images and far too slow to evaluate inside a gradient.
//!
//! Rather than pay for that, the neglected tail is added back in closed form.
//! Beyond `R_c` the surrounding images are dense enough to treat as a uniform
//! density `1/V`, and the remaining integral is elementary:
//!
//! ```text
//! E_tail = -(1/2) sum_ij (1/V) C6_ij int_Rc^inf R^-6 4 pi R^2 dR
//!        = -(2 pi / (3 V R_c^3)) sum_ij C6_ij
//! ```
//!
//! This is the standard long-range correction of a truncated `R^-6` sum. It
//! turns a cutoff that would otherwise be 1-2% short into one that is
//! converged, at no cost, and it is smooth in `R_c` so it cannot introduce a
//! discontinuity of its own.
//!
//! # A caution about commensurate cutoffs
//!
//! The truncated sum itself is *not* smooth: a pair crossing `R_c` removes its
//! term discontinuously. The steps are of order `C6 / R_c^6` and far below any
//! optimization threshold, but they are amplified by `1/2h` in a finite
//! difference. They become visible when the cutoff is commensurate with the
//! cell -- a cubic cell of side `a` puts an entire degenerate shell of images
//! at exactly `5a`, `6a`, and so on, so a cutoff there moves many pairs at
//! once. Tests finite-differencing this term should choose a cutoff that is
//! not an integer multiple of a lattice spacing.

use anyhow::Result;
use ndarray::Array2;

use super::options::PeriodicTasiOptions;
use crate::dispersion::ts_pair::periodic_ts::{
    combine_c6, periodic_ts_dispersion_with_scales, PeriodicTsResult, TsAtom, TsDamping,
};
use crate::hamiltonian::tasi_eht_hamiltonian::TasiEhtParams;
use crate::molecule::Molecule;
use crate::numeric::lattice::{determinant, Lattice};
use crate::utils::free_atoms::load_free_atoms;

/// Dispersion energy, forces and cell derivative for one cell.
#[derive(Debug, Clone, Default)]
pub struct PeriodicDispersion {
    pub energy: f64,
    /// Nuclear gradient, three entries per atom.
    pub gradient: Vec<f64>,
    /// Contribution to `dE/d(strain)`.
    pub virial: [[f64; 3]; 3],
    /// `dE/dh_A`: how the dispersion energy responds to each atom's population.
    ///
    /// The density is what sets the TS volume scales, so moving a nucleus
    /// changes the dispersion twice over: directly, through the distances, and
    /// indirectly, through the density it drags with it. This is the
    /// coefficient the second path needs.
    pub population_derivative: Vec<f64>,
    pub image_count: usize,
}

/// Effective TS parameters per atom, from the origin-cell populations.
///
/// An atom whose free-atom reference is missing is given zero polarizability,
/// which removes it from every pair sum rather than silently using a wrong
/// reference.
pub(super) fn ts_atoms_from_populations(
    mol: &Molecule,
    populations: &[f64],
) -> Result<Vec<TsAtom>> {
    let free = load_free_atoms()?;
    let mut atoms = Vec::with_capacity(mol.atom.len());
    for (index, atom) in mol.atom.iter().enumerate() {
        let charge = atom.nproton as f64;
        let Some(reference) = free.get(&atom.element) else {
            atoms.push(TsAtom {
                polarizability: 0.0,
                c6: 0.0,
                vdw_radius: 0.0,
            });
            continue;
        };
        let scale = if charge > 0.0 {
            (populations[index] / charge).max(0.0)
        } else {
            0.0
        };
        atoms.push(TsAtom {
            polarizability: reference.alpha0 * scale,
            c6: reference.c6 * scale * scale,
            vdw_radius: reference.r_vdw * scale.powf(1.0 / 3.0),
        });
    }
    Ok(atoms)
}

/// Per-atom populations from the origin-cell density.
pub(super) fn populations_from_density(
    density: &Array2<f64>,
    ao_to_atom: &[usize],
    atoms: usize,
) -> Vec<f64> {
    let mut populations = vec![0.0; atoms];
    for mu in 0..density.nrows() {
        populations[ao_to_atom[mu]] += density[(mu, mu)];
    }
    populations
}

/// The closed-form correction for pairs beyond the cutoff.
///
/// Returns the energy and `dE/d(strain)`. The tail depends on the cell only
/// through the volume, and `dV/d eps_ab = V delta_ab`, so with
/// `E_tail = -A / (V R_c^3)` the strain derivative is simply `-E_tail` on the
/// diagonal. It carries no nuclear gradient at all: at fixed `C6` it does not
/// know where the atoms are.
fn tail_correction(
    atoms: &[TsAtom],
    lattice: &Lattice,
    cutoff: f64,
    scales: &[f64],
) -> (f64, [[f64; 3]; 3], Vec<f64>) {
    let volume = determinant(lattice).abs();
    let mut scale_derivative = vec![0.0; atoms.len()];
    if volume < 1.0e-12 || cutoff <= 0.0 {
        return (0.0, [[0.0; 3]; 3], scale_derivative);
    }
    let prefactor = -2.0 * std::f64::consts::PI / (3.0 * volume * cutoff.powi(3));
    let mut c6_sum = 0.0;
    for (i, left) in atoms.iter().enumerate() {
        for (j, right) in atoms.iter().enumerate() {
            if left.polarizability <= 0.0 || right.polarizability <= 0.0 {
                continue;
            }
            let c6 = combine_c6(left, right);
            c6_sum += c6;
            // C6_ij = C6_ij^free s_i s_j, so each index contributes C6/s.
            for atom in [i, j] {
                if scales[atom] > 0.0 {
                    scale_derivative[atom] += prefactor * c6 / scales[atom];
                }
            }
        }
    }
    let energy = prefactor * c6_sum;
    let mut virial = [[0.0f64; 3]; 3];
    for axis in 0..3 {
        virial[axis][axis] = -energy;
    }
    (energy, virial, scale_derivative)
}

/// Periodic dispersion for one cell, or `None` when it is switched off.
pub fn periodic_dispersion(
    mol: &Molecule,
    params: &TasiEhtParams,
    options: &PeriodicTasiOptions,
    populations: &[f64],
) -> Result<Option<PeriodicDispersion>> {
    let Some(settings) = params
        .dispersion
        .as_ref()
        .filter(|d| d.enabled && d.s6 != 0.0)
    else {
        return Ok(None);
    };
    let atoms = ts_atoms_from_populations(mol, populations)?;
    let positions: Vec<[f64; 3]> = mol.atom.iter().map(|atom| atom.coord).collect();
    let damping = TsDamping {
        range_scaling: settings.ts_s_r,
        steepness: settings.ts_d,
    };
    let scales: Vec<f64> = mol
        .atom
        .iter()
        .zip(populations)
        .map(|(atom, population)| {
            let charge = atom.nproton as f64;
            if charge > 0.0 {
                (population / charge).max(0.0)
            } else {
                0.0
            }
        })
        .collect();
    let raw: PeriodicTsResult = periodic_ts_dispersion_with_scales(
        &positions,
        &atoms,
        Some(&options.lattice),
        options.dispersion_cutoff,
        &damping,
        Some(&scales),
    )?;

    // `periodic_ts_dispersion` is the bare TS sum; the model's s6 scales it.
    let scale = settings.s6;
    let gradient: Vec<f64> = raw.gradient.iter().map(|value| value * scale).collect();

    // Strain derivative: the cell term plus the atoms carried along with it.
    let mut virial = [[0.0f64; 3]; 3];
    if let Some(lattice_gradient) = raw.lattice_gradient {
        for vector in 0..3 {
            for axis in 0..3 {
                for component in 0..3 {
                    virial[axis][component] +=
                        scale * lattice_gradient[vector][axis] * options.lattice[vector][component];
                }
            }
        }
    }
    for (atom, position) in positions.iter().enumerate() {
        for axis in 0..3 {
            for component in 0..3 {
                virial[axis][component] += gradient[3 * atom + axis] * position[component];
            }
        }
    }

    // Pairs beyond the cutoff, added back in closed form.
    let (tail_energy, tail_virial, tail_scale_derivative) =
        tail_correction(&atoms, &options.lattice, options.dispersion_cutoff, &scales);
    for axis in 0..3 {
        for component in 0..3 {
            virial[axis][component] += scale * tail_virial[axis][component];
        }
    }

    // Chain dE/ds to dE/dh: s_A = h_A / Z_A.
    let population_derivative: Vec<f64> = mol
        .atom
        .iter()
        .enumerate()
        .map(|(index, atom)| {
            let charge = atom.nproton as f64;
            if charge > 0.0 {
                scale * (raw.scale_derivative[index] + tail_scale_derivative[index]) / charge
            } else {
                0.0
            }
        })
        .collect();

    Ok(Some(PeriodicDispersion {
        energy: (raw.energy + tail_energy) * scale,
        population_derivative,
        gradient,
        virial,
        image_count: raw.image_count,
    }))
}
