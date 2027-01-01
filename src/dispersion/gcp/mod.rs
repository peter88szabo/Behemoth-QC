//! Geometric counterpoise correction.
//!
//! The implementation lives separately from D3 because gCP corrects basis-set
//! superposition error rather than London dispersion.

mod data;
pub(crate) mod hessian;
mod overlap;
mod parameters;

use anyhow::{bail, Result};
use rayon::prelude::*;

use crate::molecule::Molecule;

use self::overlap::slater_overlap;
use self::parameters::{prepare, GcpParameters};
use super::dft_d3::pair_vdw_radius;

pub use self::parameters::GcpConfig;

#[derive(Clone, Debug)]
pub struct GcpPairContribution {
    pub atom_i: usize,
    pub atom_j: usize,
    pub distance_bohr: f64,
    pub energy: f64,
    pub counterpoise_energy: f64,
    pub short_range_energy: f64,
}

#[derive(Clone, Debug)]
pub struct GcpResult {
    pub energy: f64,
    pub counterpoise_energy: f64,
    pub short_range_energy: f64,
    pub gradient: Vec<[f64; 3]>,
    pub atomic_energies: Vec<f64>,
    pub pairwise: Vec<GcpPairContribution>,
}

#[derive(Clone, Debug)]
struct PairWork {
    public: GcpPairContribution,
    energy_i: f64,
    energy_j: f64,
    gradient_i: [f64; 3],
}

pub fn evaluate_molecule(molecule: &Molecule, config: &GcpConfig) -> Result<GcpResult> {
    let atomic_numbers = molecule
        .atom
        .iter()
        .map(|atom| atom.nproton as usize)
        .collect::<Vec<_>>();
    evaluate(&atomic_numbers, &molecule.xyz, config)
}

/// Evaluate molecular gCP energy and analytical Cartesian gradient.
///
/// Coordinates are Behemoth's internal bohr coordinates.  Energies and
/// gradients are returned in Hartree and Hartree/bohr, respectively.
pub fn evaluate(
    atomic_numbers: &[usize],
    coordinates_bohr: &[[f64; 3]],
    config: &GcpConfig,
) -> Result<GcpResult> {
    if atomic_numbers.len() != coordinates_bohr.len() {
        bail!("gCP atomic numbers and coordinates have different lengths");
    }
    let parameters = prepare(atomic_numbers, config)?;
    let natoms = atomic_numbers.len();

    // Work is parallel by owning upper-triangular rows, then merged in index
    // order.  This avoids locks/shared writes and keeps scheduling deterministic.
    let rows = (0..natoms)
        .into_par_iter()
        .map(|i| -> Result<Vec<PairWork>> {
            let mut row = Vec::with_capacity(i);
            for j in 0..i {
                let vector = subtract(coordinates_bohr[i], coordinates_bohr[j]);
                let distance_squared = dot(vector, vector);
                if distance_squared < f64::EPSILON {
                    bail!("gCP encountered coincident atoms {j} and {i}");
                }
                let distance = distance_squared.sqrt();
                let pair =
                    evaluate_pair(i, j, distance, vector, atomic_numbers, &parameters, config)?;
                if let Some(pair) = pair {
                    row.push(pair);
                }
            }
            Ok(row)
        })
        .collect::<Result<Vec<_>>>()?;

    let mut counterpoise_energy = 0.0;
    let mut short_range_energy = 0.0;
    let mut gradient = vec![[0.0; 3]; natoms];
    let mut atomic_energies = vec![0.0; natoms];
    let mut pairwise = Vec::new();
    for row in rows {
        for pair in row {
            let i = pair.public.atom_i;
            let j = pair.public.atom_j;
            counterpoise_energy += pair.public.counterpoise_energy;
            short_range_energy += pair.public.short_range_energy;
            atomic_energies[i] += pair.energy_i;
            atomic_energies[j] += pair.energy_j;
            for axis in 0..3 {
                gradient[i][axis] += pair.gradient_i[axis];
                gradient[j][axis] -= pair.gradient_i[axis];
            }
            pairwise.push(pair.public);
        }
    }
    let energy = counterpoise_energy + short_range_energy;
    Ok(GcpResult {
        energy,
        counterpoise_energy,
        short_range_energy,
        gradient,
        atomic_energies,
        pairwise,
    })
}

#[allow(clippy::too_many_arguments)]
fn evaluate_pair(
    i: usize,
    j: usize,
    distance: f64,
    vector: [f64; 3],
    atomic_numbers: &[usize],
    parameters: &GcpParameters,
    config: &GcpConfig,
) -> Result<Option<PairWork>> {
    let mut counterpoise_energy = 0.0;
    let mut short_range_energy = 0.0;
    let mut energy_i = 0.0;
    let mut energy_j = 0.0;
    let mut radial_derivative = 0.0;

    if distance <= config.cutoff && parameters.sigma != 0.0 {
        let inverse_virtual_i = inverse_sqrt_virtual(parameters.virtual_orbitals[i]);
        let inverse_virtual_j = inverse_sqrt_virtual(parameters.virtual_orbitals[j]);
        let emission_i = parameters.emiss[i] * inverse_virtual_j * parameters.sigma;
        let emission_j = parameters.emiss[j] * inverse_virtual_i * parameters.sigma;
        let emission = emission_i + emission_j;

        let (overlap, overlap_derivative) = slater_overlap(
            distance,
            parameters.effective_numbers[i],
            parameters.effective_numbers[j],
            parameters.slater[i],
            parameters.slater[j],
        )?;
        if !overlap.is_finite() || overlap <= 0.0 {
            bail!("invalid gCP Slater overlap {overlap} for atom pair {j}-{i}");
        }
        let exponential = (-parameters.alpha * distance.powf(parameters.beta)).exp();
        let undamped = exponential / overlap.sqrt();
        let undamped_derivative = undamped
            * (-parameters.alpha * parameters.beta * distance.powf(parameters.beta - 1.0)
                - 0.5 * overlap_derivative / overlap);

        let (damping, damping_derivative) = if parameters.damp {
            let radius = pair_vdw_radius(
                parameters.effective_numbers[i],
                parameters.effective_numbers[j],
            )?;
            let scaled = distance / radius;
            let powered = parameters.damping_scale * scaled.powf(parameters.damping_exponent);
            let value = 1.0 - 1.0 / (1.0 + powered);
            let derivative = parameters.damping_scale
                * parameters.damping_exponent
                * scaled.powf(parameters.damping_exponent - 1.0)
                / radius
                / (1.0 + powered).powi(2);
            (value, derivative)
        } else {
            (1.0, 0.0)
        };

        let shape = undamped * damping;
        let shape_derivative = undamped_derivative * damping + undamped * damping_derivative;
        counterpoise_energy = emission * shape;
        radial_derivative += emission * shape_derivative;
        energy_i += emission_i * shape;
        energy_j += emission_j * shape;
    }

    if distance <= config.short_range_cutoff && parameters.short_range_bond {
        let (energy, derivative) = short_range_pair(
            distance,
            atomic_numbers[i],
            atomic_numbers[j],
            parameters.radius_scale,
            parameters.charge_scale,
            -1.0,
            0.5,
        )?;
        short_range_energy += energy;
        radial_derivative += derivative;
        energy_i += 0.5 * energy;
        energy_j += 0.5 * energy;
    }
    if distance <= config.short_range_cutoff && parameters.hf3c_base {
        let (energy, derivative) = short_range_pair(
            distance,
            parameters.effective_numbers[i],
            parameters.effective_numbers[j],
            parameters.radius_scale,
            parameters.charge_scale,
            0.75,
            1.5,
        )?;
        short_range_energy += energy;
        radial_derivative += derivative;
        energy_i += 0.5 * energy;
        energy_j += 0.5 * energy;
    }

    let energy = counterpoise_energy + short_range_energy;
    if energy == 0.0 && radial_derivative == 0.0 {
        return Ok(None);
    }
    let gradient_i = scale(vector, radial_derivative / distance);
    Ok(Some(PairWork {
        public: GcpPairContribution {
            atom_i: i,
            atom_j: j,
            distance_bohr: distance,
            energy,
            counterpoise_energy,
            short_range_energy,
        },
        energy_i,
        energy_j,
        gradient_i,
    }))
}

fn short_range_pair(
    distance: f64,
    z_i: usize,
    z_j: usize,
    radius_scale: f64,
    charge_scale: f64,
    radius_exponent: f64,
    charge_exponent: f64,
) -> Result<(f64, f64)> {
    let radius = pair_vdw_radius(z_i, z_j)?;
    let exponent = radius_scale * radius.powf(radius_exponent);
    let charge = -((z_i * z_j) as f64).powf(charge_exponent);
    let exponential = (-exponent * distance).exp();
    let energy = charge_scale * charge * exponential;
    Ok((energy, -charge_scale * charge * exponent * exponential))
}

fn inverse_sqrt_virtual(value: f64) -> f64 {
    if value >= 0.5 {
        value.sqrt().recip()
    } else {
        0.0
    }
}

fn subtract(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn scale(vector: [f64; 3], factor: f64) -> [f64; 3] {
    [vector[0] * factor, vector[1] * factor, vector[2] * factor]
}

#[cfg(test)]
mod tests {
    use super::*;

    const ANGSTROM_TO_BOHR: f64 = 1.889_726_124_620_440_4;

    #[test]
    fn analytical_gradient_matches_energy_finite_difference() {
        let numbers = vec![8, 1, 1];
        let coordinates = vec![[0.0, 0.0, 0.0], [0.0, 1.4, 1.1], [0.0, -1.4, 1.1]];
        let config = GcpConfig::new("b3lyp", "6-31G(d)");
        let analytic = evaluate(&numbers, &coordinates, &config).unwrap();
        let step = 1.0e-5;
        for atom in 0..numbers.len() {
            for axis in 0..3 {
                let mut plus = coordinates.clone();
                let mut minus = coordinates.clone();
                plus[atom][axis] += step;
                minus[atom][axis] -= step;
                let numeric = (evaluate(&numbers, &plus, &config).unwrap().energy
                    - evaluate(&numbers, &minus, &config).unwrap().energy)
                    / (2.0 * step);
                assert!(
                    (analytic.gradient[atom][axis] - numeric).abs() < 2.0e-8,
                    "atom={atom} axis={axis} analytic={} numeric={numeric}",
                    analytic.gradient[atom][axis]
                );
            }
        }
    }

    #[test]
    fn reproduces_upstream_pbeh3c_fixture() {
        let (numbers, coordinates) = parse_turbomole_coord(include_str!("reference/21-ad3.coord"));
        let reference: serde_json::Value =
            serde_json::from_str(include_str!("reference/21-gcp-pbeh3c.json")).unwrap();
        let result = evaluate(&numbers, &coordinates, &GcpConfig::new("pbeh3c", "")).unwrap();
        let expected = reference["energy"].as_f64().unwrap();
        assert!(
            (result.energy - expected).abs() < 2.0e-8,
            "Rust={} reference={expected} delta={}",
            result.energy,
            result.energy - expected
        );
        let expected_gradient = reference["gradient"].as_array().unwrap();
        for (index, expected) in expected_gradient.iter().enumerate() {
            let atom = index / 3;
            let axis = index % 3;
            let expected = expected.as_f64().unwrap();
            assert!((result.gradient[atom][axis] - expected).abs() < 2.0e-8);
        }
    }

    #[test]
    fn reproduces_upstream_b3lyp_631gd_fixture() {
        let (numbers, coordinates) = parse_gen(include_str!("reference/25-g3.gen"));
        let reference: serde_json::Value =
            serde_json::from_str(include_str!("reference/25-gcp-b3lyp-631gd.json")).unwrap();
        let result =
            evaluate(&numbers, &coordinates, &GcpConfig::new("b3lyp", "6-31G(d)")).unwrap();
        let expected = reference["energy"].as_f64().unwrap();
        assert!(
            (result.energy - expected).abs() < 2.0e-8,
            "Rust={} reference={expected} delta={}",
            result.energy,
            result.energy - expected
        );
    }

    fn parse_turbomole_coord(source: &str) -> (Vec<usize>, Vec<[f64; 3]>) {
        let mut numbers = Vec::new();
        let mut coordinates = Vec::new();
        for line in source.lines().skip(1) {
            if line.trim_start().starts_with('$') {
                break;
            }
            let fields = line.split_whitespace().collect::<Vec<_>>();
            coordinates.push([
                fields[0].parse().unwrap(),
                fields[1].parse().unwrap(),
                fields[2].parse().unwrap(),
            ]);
            numbers.push(element_number(fields[3]));
        }
        (numbers, coordinates)
    }

    fn parse_gen(source: &str) -> (Vec<usize>, Vec<[f64; 3]>) {
        let mut lines = source.lines();
        let natoms: usize = lines
            .next()
            .unwrap()
            .split_whitespace()
            .next()
            .unwrap()
            .parse()
            .unwrap();
        let elements = lines.next().unwrap().split_whitespace().collect::<Vec<_>>();
        let mut numbers = Vec::with_capacity(natoms);
        let mut coordinates = Vec::with_capacity(natoms);
        for line in lines.take(natoms) {
            let fields = line.split_whitespace().collect::<Vec<_>>();
            let kind: usize = fields[1].parse().unwrap();
            numbers.push(element_number(elements[kind - 1]));
            coordinates.push([
                fields[2].parse::<f64>().unwrap() * ANGSTROM_TO_BOHR,
                fields[3].parse::<f64>().unwrap() * ANGSTROM_TO_BOHR,
                fields[4].parse::<f64>().unwrap() * ANGSTROM_TO_BOHR,
            ]);
        }
        (numbers, coordinates)
    }

    fn element_number(symbol: &str) -> usize {
        match symbol.to_ascii_lowercase().as_str() {
            "h" => 1,
            "c" => 6,
            "o" => 8,
            other => panic!("unsupported fixture element {other}"),
        }
    }
}
