//! Original wB97X-D atom-pair dispersion (Chai–Head-Gordon), not D3.
//! E_AB=-sqrt(C6_A*C6_B)*R^6/[R^12+6*(R0_A+R0_B)^12].
//! This algebraic form avoids dividing by R at short distance. Element
//! coefficients are Grimme D2 values, but the damping is the published CHG
//! function (PCCP 10, 6615, DOI 10.1039/B810189B). Coordinates/radii are bohr,
//! energies hartree, gradients hartree/bohr; s6=1 and a=6 for wB97X-D.
use super::chg_data::{C6, RADII};
use crate::molecule::Molecule;
use anyhow::{ensure, Result};

/// Evaluate each distinct atom pair once; return energy and equal/opposite
/// analytic Cartesian derivatives. Original tabulated coverage is H–Xe.
/// Unsupported heavy elements are rejected rather than assigned zero C6.
pub fn evaluate_molecule(molecule: &Molecule) -> Result<(f64, Vec<[f64; 3]>)> {
    let atoms = &molecule.atom;
    ensure!(
        atoms.iter().all(|a| (a.nproton as usize) < C6.len()),
        "original wB97X-D/CHG dispersion has tabulated parameters only through Xe"
    );
    let mut energy = 0.0;
    let mut gradient = vec![[0.0; 3]; atoms.len()];
    for i in 0..atoms.len() {
        let zi = atoms[i].nproton as usize;
        for j in 0..i {
            let zj = atoms[j].nproton as usize;
            let c = (C6[zi] * C6[zj]).sqrt();
            if c == 0.0 {
                continue;
            }
            let delta: [f64; 3] = std::array::from_fn(|a| atoms[i].coord[a] - atoms[j].coord[a]);
            let r2 = delta.iter().map(|x| x * x).sum::<f64>();
            let r6 = r2 * r2 * r2;
            let damping = 6.0 * (RADII[zi] + RADII[zj]).powi(12);
            let denominator = r6 * r6 + damping;
            energy -= c * r6 / denominator;
            // dE/dR divided by R; finite and zero as R approaches zero.
            let factor = -6.0 * c * r2 * r2 * (damping - r6 * r6) / denominator.powi(2);
            for a in 0..3 {
                gradient[i][a] += factor * delta[a];
                gradient[j][a] -= factor * delta[a];
            }
        }
    }
    Ok((energy, gradient))
}

/// A central energy difference checks the damping derivative, including its
/// sign, and equal/opposite forces check translation invariance.
#[test]
fn chg_pair_gradient_matches_energy_difference() {
    let mut molecule = Molecule::new(
        "2
CHG pair
C 0 0 0
O 0.4 0.2 3.2
",
    );
    let (_, gradient) = evaluate_molecule(&molecule).unwrap();
    let step = 1e-5;
    for axis in 0..3 {
        let value = molecule.atom[1].coord[axis];
        molecule.atom[1].coord[axis] = value + step;
        let plus = evaluate_molecule(&molecule).unwrap().0;
        molecule.atom[1].coord[axis] = value - step;
        let minus = evaluate_molecule(&molecule).unwrap().0;
        molecule.atom[1].coord[axis] = value;
        assert!(((plus - minus) / (2.0 * step) - gradient[1][axis]).abs() < 1e-12);
        assert!((gradient[0][axis] + gradient[1][axis]).abs() < 1e-15);
    }
}
