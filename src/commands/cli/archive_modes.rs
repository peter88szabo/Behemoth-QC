use anyhow::{ensure, Context, Result};
use serde::{Deserialize, Serialize};
use std::fs::OpenOptions;
use std::io::{BufWriter, Write};
use std::path::Path;
use behemoth::molecule::Molecule;
use behemoth::normalmode::NormalModeResult;

const AMU: f64 = 1_822.888_486_209;
const CM: f64 = 219_474.631_363_2;
const FORMAT: &str = "behemoth.modes.v1";

/// Positive modes in increasing frequency order. Directions are the
/// orthonormal mass-weighted vectors L, NOT unweighted displacements or
/// Cartesian vectors of unit length. The signed eigenvector convention
/// is immaterial as long as ±h consistently use the same vector.
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Modes {
    schema: String,
    elements: Vec<String>,
    coordinates_bohr: Vec<[f64; 3]>,
    masses_amu: Vec<f64>,
    charge: isize,
    multiplicity: usize,
    imaginary_cm: Vec<f64>,
    frequencies_cm: Vec<f64>,
    directions: Vec<Vec<[f64; 3]>>,
}

/// Record portable normal modes in the frame used by the frequency job.
/// Behemoth supplies M^{-1/2} L with mass in electron units. Converting
/// to L on output makes both normalization and further use explicit.
/// Write a new file only, and preserve the original frequency output.
pub(crate) fn save(path: &Path, mol: &Molecule, nm: &NormalModeResult) -> Result<()> {
    let n = mol.atom.len();
    ensure!(
        n == mol.mass.len() && n == mol.xyz.len() && nm.modes.dim() == (3 * n, 3 * n),
        "molecule and Cartesian modes differ"
    );
    let modes = Modes {
        schema: FORMAT.into(),
        elements: mol.atom.iter().map(|a| a.element.clone()).collect(),
        coordinates_bohr: mol.xyz.clone(),
        masses_amu: mol.mass.clone(),
        charge: mol.charge,
        multiplicity: mol.multi,
        imaginary_cm: nm
            .negative_indices
            .iter()
            .map(|&k| nm.frequencies_au[k] * CM)
            .collect(),
        frequencies_cm: nm
            .positive_indices
            .iter()
            .map(|&k| nm.frequencies_au[k] * CM)
            .collect(),
        directions: nm
            .positive_indices
            .iter()
            .map(|&k| {
                (0..n)
                    .map(|a| {
                        std::array::from_fn(|p| {
                            (AMU * mol.mass[a]).sqrt() * nm.modes[(3 * a + p, k)]
                        })
                    })
                    .collect()
            })
            .collect(),
    };
    modes.validate()?;
    let file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .with_context(|| format!("creating normal mode archive {}", path.display()))?;
    let mut buffer = BufWriter::new(file);
    serde_json::to_writer(&mut buffer, &modes)?;
    buffer.flush()?;
    println!(
        "Saved {} positive normal modes to {}. Mode 1 is the lowest positive frequency.",
        modes.frequencies_cm.len(),
        path.display()
    );
    Ok(())
}

impl Modes {
    /// Reject mismatched frames and malformed or unnormalised vectors.
    /// No numerical frequency floor is applied beyond normal_modes'
    /// existing translational/rotational classification.
    fn validate(&self) -> Result<()> {
        let n = self.elements.len();
        ensure!(
            self.schema == FORMAT
                && n > 0
                && self.coordinates_bohr.len() == n
                && self.masses_amu.len() == n
                && self.masses_amu.iter().all(|m| m.is_finite() && *m > 0.)
                && self
                    .coordinates_bohr
                    .iter()
                    .flatten()
                    .all(|x| x.is_finite())
                && self.frequencies_cm.len() == self.directions.len()
                && self.frequencies_cm.iter().all(|x| x.is_finite() && *x > 0.)
                && self.frequencies_cm.windows(2).all(|x| x[0] <= x[1])
                && self.imaginary_cm.iter().all(|x| x.is_finite() && *x < 0.)
                && self.directions.len() + self.imaginary_cm.len() <= 3 * n,
            "inconsistent normal mode record"
        );
        for (k, v) in self.directions.iter().enumerate() {
            let norm = v.iter().flatten().map(|x| x * x).sum::<f64>();
            ensure!(
                v.len() == n && (norm - 1.).abs() < 1e-8,
                "mode {} needs a unit mass-weighted vector for {n} atoms",
                k + 1
            );
        }
        Ok(())
    }
}
