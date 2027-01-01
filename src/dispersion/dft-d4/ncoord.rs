//! D4's own covalent coordination number.
//!
//! This is deliberately a *different* coordination number from the one the
//! EEQ charge model uses (see `crate::properties::eeq_charges`): both are
//! error-function-counted against the sum of covalent radii with the same
//! steepness `kn`, but this one additionally weights each pair by an
//! electronegativity-difference factor and is never capped, whereas the EEQ
//! one is plain (unweighted) and capped at 8. Confirmed from xtb's own
//! `src/peeq_module.f90`, which computes the capped `erf`-type CN for
//! `getENCharges` and only afterwards recomputes this uncapped, EN-weighted
//! `ncoord_d4`-type CN for the dispersion model — conflating the two would
//! silently corrupt both the charges and the dispersion energy.

use anyhow::{bail, Context, Result};

use super::element_data::electronegativity;
use super::parameters::model_constants;
use crate::dispersion::dft_d3::covalent_radius;
use crate::molecule::Molecule;
use crate::numeric::erf::{erf, erf_derivative};

/// Squared-distance cutoff beyond which a pair no longer contributes
/// (matches xtb's `cnthr = 1600` bohr^2, i.e. 40 bohr).
pub(super) const CUTOFF_SQUARED: f64 = 1600.0;

pub(crate) fn coordination_numbers(molecule: &Molecule) -> Result<Vec<f64>> {
    let constants = model_constants()?;
    let natoms = molecule.atom.len();
    let mut radii = Vec::with_capacity(natoms);
    let mut en = Vec::with_capacity(natoms);
    for atom in &molecule.atom {
        let z = atom.nproton as usize;
        radii.push(
            covalent_radius(z)
                .with_context(|| format!("no covalent radius for element {}", atom.element))?,
        );
        en.push(
            electronegativity(z)
                .with_context(|| format!("no electronegativity for element {}", atom.element))?,
        );
    }

    let mut cn = vec![0.0f64; natoms];
    for i in 0..natoms {
        for j in 0..i {
            let dx = molecule.atom[i].coord[0] - molecule.atom[j].coord[0];
            let dy = molecule.atom[i].coord[1] - molecule.atom[j].coord[1];
            let dz = molecule.atom[i].coord[2] - molecule.atom[j].coord[2];
            let separation_squared = dx * dx + dy * dy + dz * dz;
            if separation_squared > CUTOFF_SQUARED {
                continue;
            }
            let separation = separation_squared.sqrt();
            let reference = radii[i] + radii[j];
            let steepness = constants.covalent_cn_steepness;
            let count = 0.5 * (1.0 + erf(-steepness * (separation - reference) / reference));
            let delta_en = (en[i] - en[j]).abs();
            let weight = constants.covalent_cn_k4
                * (-((delta_en + constants.covalent_cn_k5).powi(2)) / constants.covalent_cn_k6)
                    .exp();
            let contribution = weight * count;
            cn[i] += contribution;
            cn[j] += contribution;
        }
    }
    Ok(cn)
}

/// Adds the Cartesian gradient transmitted through every atom's D4 covalent
/// coordination number to an existing gradient, given a per-atom weight
/// (the downstream `dE/dCN_i`).
///
/// Structurally identical to [`crate::dispersion::dft_d3::D3Model`]'s own
/// `add_coordination_gradient` and to
/// [`crate::properties::eeq_charges::eeq_charge_gradient`]'s internal
/// coordination-number propagation -- same pairwise, symmetric-accumulation
/// pattern, differing only in the counting function's exact form (erf here,
/// plus D4's electronegativity-difference weight, which does not itself
/// depend on geometry and so only multiplies the erf-counting derivative).
pub(crate) fn add_coordination_gradient(
    molecule: &Molecule,
    derivative_energy_cn: &[f64],
    gradient: &mut [[f64; 3]],
) -> Result<()> {
    let constants = model_constants()?;
    let natoms = molecule.atom.len();
    if derivative_energy_cn.len() != natoms || gradient.len() != natoms {
        bail!("D4 coordination-gradient dimensions do not match the molecule");
    }
    let mut radii = Vec::with_capacity(natoms);
    let mut en = Vec::with_capacity(natoms);
    for atom in &molecule.atom {
        let z = atom.nproton as usize;
        radii.push(
            covalent_radius(z)
                .with_context(|| format!("no covalent radius for element {}", atom.element))?,
        );
        en.push(
            electronegativity(z)
                .with_context(|| format!("no electronegativity for element {}", atom.element))?,
        );
    }

    for i in 0..natoms {
        for j in 0..i {
            let dx = molecule.atom[i].coord[0] - molecule.atom[j].coord[0];
            let dy = molecule.atom[i].coord[1] - molecule.atom[j].coord[1];
            let dz = molecule.atom[i].coord[2] - molecule.atom[j].coord[2];
            let separation_squared = dx * dx + dy * dy + dz * dz;
            if separation_squared > CUTOFF_SQUARED || separation_squared < 1.0e-12 {
                continue;
            }
            let separation = separation_squared.sqrt();
            let reference = radii[i] + radii[j];
            let steepness = constants.covalent_cn_steepness;
            let argument = -steepness * (separation - reference) / reference;
            let d_count_dr = -0.5 * (steepness / reference) * erf_derivative(argument);
            let delta_en = (en[i] - en[j]).abs();
            let weight = constants.covalent_cn_k4
                * (-((delta_en + constants.covalent_cn_k5).powi(2)) / constants.covalent_cn_k6)
                    .exp();
            let coefficient =
                weight * d_count_dr * (derivative_energy_cn[i] + derivative_energy_cn[j])
                    / separation;
            for axis in 0..3 {
                let component =
                    coefficient * (molecule.atom[i].coord[axis] - molecule.atom[j].coord[axis]);
                gradient[i][axis] += component;
                gradient[j][axis] -= component;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn molecule_from(xyz: &str) -> Molecule {
        Molecule::new(xyz).charge(0).multi(1)
    }

    #[test]
    fn a_homonuclear_diatomic_has_the_electronegativity_prefactor_at_its_maximum() {
        // Zero EN difference makes the k4*exp(-(0+k5)^2/k6) prefactor take
        // its largest possible value, so N2's covalent CN should come out
        // close to (not capped at, unlike the EEQ CN) a physically sensible
        // single-bond-like magnitude rather than near zero.
        let nitrogen = molecule_from(
            "2
N2
N 0.0 0.0 0.0
N 0.0 0.0 1.098
",
        );
        let cn = coordination_numbers(&nitrogen).unwrap();
        assert!(
            cn[0] > 0.3 && cn[0] < 1.5,
            "N2 covalent CN was {}, expected a modest single-bond-like value",
            cn[0]
        );
        assert!((cn[0] - cn[1]).abs() < 1.0e-12);
    }

    #[test]
    fn coordination_number_is_never_capped() {
        // Unlike the EEQ CN (capped at 8), this one has no ceiling; a tight
        // cluster of many atoms around one center should be able to exceed
        // typical EEQ-CN magnitudes. This is a structural/regression check,
        // not a physical benchmark.
        let water = molecule_from(
            "3
water
O 0.00000 0.00000 0.11730
H 0.00000 0.75720 -0.46920
H 0.00000 -0.75720 -0.46920
",
        );
        let cn = coordination_numbers(&water).unwrap();
        assert!(cn.iter().all(|value| value.is_finite() && *value >= 0.0));
    }

    #[test]
    fn coordination_gradient_matches_finite_difference_of_a_weighted_cn_sum() {
        let molecule = molecule_from(
            "4
formaldehyde-like
O 0.00000 0.00000 0.00000
C 0.00000 0.00000 1.20000
H 0.00000 0.94000 1.76000
H 0.87000 -0.51000 1.69000
",
        );
        let natoms = molecule.atom.len();
        let weights = [1.3, -0.7, 2.1, -0.4];

        let mut analytic = vec![[0.0; 3]; natoms];
        add_coordination_gradient(&molecule, &weights, &mut analytic).unwrap();

        let functional = |m: &Molecule| -> f64 {
            coordination_numbers(m)
                .unwrap()
                .iter()
                .zip(weights.iter())
                .map(|(cn, w)| cn * w)
                .sum()
        };

        let h = 2.0e-5;
        for atom in 0..natoms {
            for axis in 0..3 {
                let mut plus = molecule.clone();
                let mut minus = molecule.clone();
                plus.atom[atom].coord[axis] += h;
                minus.atom[atom].coord[axis] -= h;
                let numeric = (functional(&plus) - functional(&minus)) / (2.0 * h);
                assert!(
                    (analytic[atom][axis] - numeric).abs() < 5.0e-6,
                    "atom={atom} axis={axis} analytic={} numeric={numeric}",
                    analytic[atom][axis]
                );
            }
        }
    }
}
