//! Native Rust implementation of Grimme's D3 dispersion correction.
//!
//! The equations, element data, and functional parameter database follow
//! s-dftd3 1.6.0. Molecular (non-periodic) energies and analytical gradients
//! include the coordination-number response and optional ATM three-body term.
//! Pair and triple work is parallelized with Rayon; no OpenMP/MPI runtime is
//! used.

mod atm;
mod damping;
mod data;
pub(crate) mod hessian;
mod model;
mod parameters;

use anyhow::{bail, Result};
use rayon::prelude::*;

use crate::molecule::Molecule;

use atm::{evaluate_atm, smooth_cutoff};
use damping::evaluate as evaluate_damping;
use model::{dot, subtract, D3Model};

pub use parameters::{parameters_for, D3Config, D3Damping, D3Parameters};

pub(crate) fn pair_vdw_radius(z_i: usize, z_j: usize) -> Result<f64> {
    data::vdw_radius(z_i, z_j)
}

/// D3 covalent radius (bohr), i.e. the tabulated single-bond radius already
/// scaled by 4/3 and converted from Angstrom.
///
/// Re-exported because the EEQ charge model
/// ([`crate::properties::eeq_charges`]) counts coordination numbers with the
/// very same radii — DFT-D4 and the electronegativity-equilibration model it
/// draws its charges from both build on this D3 table, so sharing it keeps a
/// single source of truth instead of a second copy of 118 numbers.
pub(crate) fn covalent_radius(z: usize) -> Result<f64> {
    data::covalent_radius(z)
}

/// `<r^4>/<r^2>` expectation value (PBE0/def2-QZVP), used to build the `C8`
/// coefficient from `C6` in both D3 and D4's rational (BJ) damping.
///
/// Re-exported for the same reason as [`covalent_radius`]: dftd4's own
/// `data/r4r2.f90` documents this as literally the same table D3 uses, so
/// D4's damping module reuses it here instead of carrying a second copy.
pub(crate) fn r4r2(z: usize) -> Result<f64> {
    data::r4r2(z)
}

#[derive(Clone, Debug)]
pub struct D3PairContribution {
    pub atom_i: usize,
    pub atom_j: usize,
    pub distance_bohr: f64,
    pub c6: f64,
    pub c8: f64,
    pub energy: f64,
}

#[derive(Clone, Debug)]
pub struct D3Result {
    pub energy: f64,
    pub two_body_energy: f64,
    pub three_body_energy: f64,
    pub gradient: Vec<[f64; 3]>,
    pub atomic_energies: Vec<f64>,
    pub coordination_numbers: Vec<f64>,
    pub pairwise: Vec<D3PairContribution>,
}

pub fn evaluate_molecule(molecule: &Molecule, config: &D3Config) -> Result<D3Result> {
    let atomic_numbers = molecule
        .atom
        .iter()
        .map(|atom| atom.nproton as usize)
        .collect::<Vec<_>>();
    evaluate(&atomic_numbers, &molecule.xyz, config)
}

pub fn evaluate(
    atomic_numbers: &[usize],
    coordinates_bohr: &[[f64; 3]],
    config: &D3Config,
) -> Result<D3Result> {
    config.validate()?;
    if atomic_numbers.len() != coordinates_bohr.len() {
        bail!("D3 atomic numbers and coordinates have different lengths");
    }
    let parameters = config.parameters()?;
    let model = D3Model::new(atomic_numbers)?;
    let coordination =
        model.coordination_numbers(coordinates_bohr, config.coordination_cutoff_bohr)?;
    let c6 = model.atomic_c6(&coordination)?;
    let nat = atomic_numbers.len();
    let cutoff2 = config.two_body_cutoff_bohr.powi(2);

    let pair_rows = (0..nat)
        .into_par_iter()
        .map(|i| -> Result<Vec<D3PairContribution>> {
            let mut row = Vec::with_capacity(i);
            for j in 0..i {
                let vector = subtract(coordinates_bohr[i], coordinates_bohr[j]);
                let r2 = dot(vector, vector);
                if r2 > cutoff2 || r2 < f64::EPSILON {
                    continue;
                }
                let r = r2.sqrt();
                let (switch, _) = smooth_cutoff(
                    r,
                    config.two_body_cutoff_bohr,
                    config.cutoff_smoothing_width_bohr,
                );
                let c6ij = c6.values[i * nat + j];
                let kernel =
                    evaluate_damping(&parameters, atomic_numbers[i], atomic_numbers[j], r2, c6ij)?;
                let rr = 3.0 * data::r4r2(atomic_numbers[i])? * data::r4r2(atomic_numbers[j])?;
                row.push(D3PairContribution {
                    atom_i: i,
                    atom_j: j,
                    distance_bohr: r,
                    c6: c6ij,
                    c8: rr * c6ij,
                    energy: switch * kernel.energy,
                });
            }
            Ok(row)
        })
        .collect::<Result<Vec<_>>>()?;
    let pairwise = pair_rows.into_iter().flatten().collect::<Vec<_>>();
    let two_body_energy = pairwise.iter().map(|pair| pair.energy).sum::<f64>();

    // Each atom owns its output gradient and CN derivative. Evaluating a cheap
    // pair kernel twice avoids locks, thread-local O(N) buffers, and unordered
    // floating-point reductions.
    let atom_terms = (0..nat)
        .into_par_iter()
        .map(|i| -> Result<([f64; 3], f64, f64)> {
            let mut gradient = [0.0; 3];
            let mut derivative_cn = 0.0;
            let mut atomic_energy = 0.0;
            for j in 0..nat {
                if i == j {
                    continue;
                }
                let vector = subtract(coordinates_bohr[i], coordinates_bohr[j]);
                let r2 = dot(vector, vector);
                if r2 > cutoff2 || r2 < f64::EPSILON {
                    continue;
                }
                let r = r2.sqrt();
                let (switch, derivative_switch) = smooth_cutoff(
                    r,
                    config.two_body_cutoff_bohr,
                    config.cutoff_smoothing_width_bohr,
                );
                let kernel = evaluate_damping(
                    &parameters,
                    atomic_numbers[i],
                    atomic_numbers[j],
                    r2,
                    c6.values[i * nat + j],
                )?;
                let coefficient =
                    2.0 * switch * kernel.derivative_r2 + derivative_switch * kernel.energy / r;
                for axis in 0..3 {
                    gradient[axis] += coefficient * vector[axis];
                }
                derivative_cn += switch * kernel.derivative_c6 * c6.derivatives[i * nat + j];
                atomic_energy += 0.5 * switch * kernel.energy;
            }
            Ok((gradient, derivative_cn, atomic_energy))
        })
        .collect::<Result<Vec<_>>>()?;
    let mut gradient = atom_terms.iter().map(|term| term.0).collect::<Vec<_>>();
    let mut derivative_energy_cn = atom_terms.iter().map(|term| term.1).collect::<Vec<_>>();
    let mut atomic_energies = atom_terms.iter().map(|term| term.2).collect::<Vec<_>>();

    let atm = evaluate_atm(
        atomic_numbers,
        coordinates_bohr,
        &c6.values,
        &c6.derivatives,
        parameters.s9,
        parameters.alp + 2.0,
        config.three_body_cutoff_bohr,
        config.cutoff_smoothing_width_bohr,
    )?;
    for atom in 0..nat {
        atomic_energies[atom] += atm.atomic_energies[atom];
        derivative_energy_cn[atom] += atm.derivative_energy_cn[atom];
        for axis in 0..3 {
            gradient[atom][axis] += atm.gradient[atom][axis];
        }
    }
    model.add_coordination_gradient(
        coordinates_bohr,
        config.coordination_cutoff_bohr,
        &derivative_energy_cn,
        &mut gradient,
    )?;

    Ok(D3Result {
        energy: two_body_energy + atm.energy,
        two_body_energy,
        three_body_energy: atm.energy,
        gradient,
        atomic_energies,
        coordination_numbers: coordination,
        pairwise,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const BOHR_PER_ANGSTROM: f64 = 1.889_726_124_620_440_4;

    fn water() -> (Vec<usize>, Vec<[f64; 3]>) {
        (
            vec![8, 1, 1],
            vec![
                [0.0, 0.0, 0.0],
                [0.0, -1.432_336_73, 1.107_152_66],
                [0.0, 1.432_336_73, 1.107_152_66],
            ],
        )
    }

    fn atomic_number(symbol: &str) -> usize {
        match symbol {
            "H" => 1,
            "C" => 6,
            "N" => 7,
            "O" => 8,
            "F" => 9,
            "S" => 16,
            _ => panic!("element {symbol} is not used by this reference fixture"),
        }
    }

    fn parse_xyz(source: &str) -> (Vec<usize>, Vec<[f64; 3]>) {
        let mut lines = source.lines();
        let count = lines.next().unwrap().trim().parse::<usize>().unwrap();
        lines.next();
        let mut numbers = Vec::with_capacity(count);
        let mut coordinates = Vec::with_capacity(count);
        for line in lines.filter(|line| !line.trim().is_empty()).take(count) {
            let fields = line.split_whitespace().collect::<Vec<_>>();
            numbers.push(atomic_number(fields[0]));
            coordinates.push([
                fields[1].parse::<f64>().unwrap() * BOHR_PER_ANGSTROM,
                fields[2].parse::<f64>().unwrap() * BOHR_PER_ANGSTROM,
                fields[3].parse::<f64>().unwrap() * BOHR_PER_ANGSTROM,
            ]);
        }
        assert_eq!(numbers.len(), count);
        (numbers, coordinates)
    }

    #[test]
    fn analytical_gradient_matches_energy_finite_difference() {
        let (numbers, coordinates) = water();
        let config = D3Config::d3_bj("pbe").with_three_body(true);
        let analytic = evaluate(&numbers, &coordinates, &config).unwrap();
        let step = 2.0e-5;
        for atom in 0..coordinates.len() {
            for axis in 0..3 {
                let mut plus = coordinates.clone();
                let mut minus = coordinates.clone();
                plus[atom][axis] += step;
                minus[atom][axis] -= step;
                let numeric = (evaluate(&numbers, &plus, &config).unwrap().energy
                    - evaluate(&numbers, &minus, &config).unwrap().energy)
                    / (2.0 * step);
                assert!(
                    (analytic.gradient[atom][axis] - numeric).abs() < 2.0e-7,
                    "atom={atom} axis={axis} analytic={} numeric={numeric}",
                    analytic.gradient[atom][axis]
                );
            }
        }
    }

    #[test]
    fn force_and_atomic_energy_sums_are_consistent() {
        let (numbers, coordinates) = water();
        let result = evaluate(&numbers, &coordinates, &D3Config::d3_bj("pbe")).unwrap();
        for axis in 0..3 {
            assert!(
                result
                    .gradient
                    .iter()
                    .map(|gradient| gradient[axis])
                    .sum::<f64>()
                    .abs()
                    < 1.0e-12
            );
        }
        assert!((result.energy - result.atomic_energies.iter().sum::<f64>()).abs() < 1.0e-12);
    }

    #[test]
    fn reproduces_original_s_dftd3_pbe_bj_atm_energy_json() {
        let (numbers, coordinates) = parse_xyz(include_str!("reference/01-tyr-xab.xyz"));
        let expected: serde_json::Value =
            serde_json::from_str(include_str!("reference/01-energy-d3-bj.json")).unwrap();
        let reference = expected["energy"].as_f64().unwrap();
        let result = evaluate(
            &numbers,
            &coordinates,
            &D3Config::d3_bj("pbe").with_three_body(true),
        )
        .unwrap();
        // The bundled JSON was generated by s-dftd3 0.4.2 while the retained
        // tables and equations are from 1.6.0.  Their 1.2e-8 Eh difference is
        // below the upstream validation tolerance; keep the fixture unchanged.
        assert!(
            (result.energy - reference).abs() < 2.0e-8,
            "Rust={} reference={reference} delta={}",
            result.energy,
            result.energy - reference
        );
    }
}
