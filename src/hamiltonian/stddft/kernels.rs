use std::collections::HashMap;

use anyhow::{ensure, Result};
use ndarray::Array2;
use serde::Deserialize;

use crate::utils::atomic_numbers::AtomicNumbers;

use super::types::{StddftHardnessSource, StddftInput, StddftOptions};

#[derive(Debug)]
pub(crate) struct StddftKernels {
    pub(crate) gamma_j: Array2<f64>,
    pub(crate) gamma_k: Array2<f64>,
    pub(crate) gamma_j_symmetry_error: f64,
    pub(crate) gamma_k_symmetry_error: f64,
}

#[derive(Debug, Deserialize)]
struct GlobalHardnessTable {
    hardness_by_z: HashMap<String, f64>,
}

pub(crate) fn build_kernels(
    input: &StddftInput<'_>,
    options: &StddftOptions,
) -> Result<StddftKernels> {
    validate_kernel_options(options)?;
    let natoms = input.atom_labels.len();
    ensure!(
        input.atom_coords_bohr.len() == natoms,
        "sTDA atom labels and coordinates have different lengths"
    );
    let hardnesses = atomic_hardnesses(input, options.hardness_source)?;

    let mut gamma_j = Array2::<f64>::zeros((natoms, natoms));
    let mut gamma_k = Array2::<f64>::zeros((natoms, natoms));
    for atom_a in 0..natoms {
        for atom_b in 0..=atom_a {
            let eta = 0.5 * (hardnesses[atom_a] + hardnesses[atom_b]);
            let distance = distance(
                input.atom_coords_bohr[atom_a],
                input.atom_coords_bohr[atom_b],
            );
            let value_j = damped_kernel(distance, options.exact_exchange * eta, options.y_j);
            let value_k = damped_kernel(distance, eta, options.y_k);
            gamma_j[(atom_a, atom_b)] = value_j;
            gamma_j[(atom_b, atom_a)] = value_j;
            gamma_k[(atom_a, atom_b)] = value_k;
            gamma_k[(atom_b, atom_a)] = value_k;
        }
    }

    Ok(StddftKernels {
        gamma_j_symmetry_error: symmetry_error(&gamma_j),
        gamma_k_symmetry_error: symmetry_error(&gamma_k),
        gamma_j,
        gamma_k,
    })
}

fn validate_kernel_options(options: &StddftOptions) -> Result<()> {
    ensure!(
        options.spectral_range_ev > 0.0,
        "sTDA Emax must be positive"
    );
    ensure!(
        options.perturbative_threshold >= 0.0,
        "sTDA perturbative threshold must be non-negative"
    );
    ensure!(
        options.exact_exchange >= 0.0,
        "sTDA exact-exchange fraction must be non-negative"
    );
    ensure!(
        options.y_j > 0.0 && options.y_k > 0.0,
        "sTDA kernel exponents must be positive"
    );
    ensure!(
        options.local_correction_sigma_ev > 0.0,
        "sTDA local-correction sigma must be positive"
    );
    Ok(())
}

fn atomic_hardnesses(input: &StddftInput<'_>, source: StddftHardnessSource) -> Result<Vec<f64>> {
    let natoms = input.atom_labels.len();
    match source {
        StddftHardnessSource::Input => {
            let values = input.atomic_hardnesses.ok_or_else(|| {
                anyhow::anyhow!(
                    "sTDA hardness source is Input, but StddftInput::atomic_hardnesses is absent"
                )
            })?;
            ensure!(
                values.len() == natoms,
                "sTDA input hardness count does not match atom count"
            );
            for (atom, &value) in values.iter().enumerate() {
                ensure!(
                    value > 0.0,
                    "non-positive sTDA hardness for atom {}",
                    atom + 1
                );
            }
            Ok(values.to_vec())
        }
        StddftHardnessSource::GlobalGhoshIslam => {
            let table: GlobalHardnessTable = serde_json::from_str(include_str!(
                "../../../parameters/rpa_stda_global_atomic_hardness.json"
            ))?;
            let atomic_numbers = AtomicNumbers::new();
            input
                .atom_labels
                .iter()
                .enumerate()
                .map(|(atom, label)| {
                    let z = atomic_numbers.get_nproton(label);
                    ensure!(z > 0, "unknown element `{label}` in sTDA atom {}", atom + 1);
                    let eta = *table.hardness_by_z.get(&z.to_string()).ok_or_else(|| {
                        anyhow::anyhow!("global sTDA hardness table has no value for Z={z}")
                    })?;
                    ensure!(eta > 0.0, "non-positive global sTDA hardness for Z={z}");
                    Ok(eta)
                })
                .collect()
        }
    }
}

fn damped_kernel(distance_bohr: f64, eta: f64, exponent: f64) -> f64 {
    (distance_bohr.powf(exponent) + eta.powf(-exponent)).powf(-1.0 / exponent)
}

fn distance(a: [f64; 3], b: [f64; 3]) -> f64 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    (dx * dx + dy * dy + dz * dz).sqrt()
}

fn symmetry_error(matrix: &Array2<f64>) -> f64 {
    let mut maximum = 0.0_f64;
    for i in 0..matrix.nrows() {
        for j in 0..matrix.ncols() {
            maximum = maximum.max((matrix[(i, j)] - matrix[(j, i)]).abs());
        }
    }
    maximum
}
