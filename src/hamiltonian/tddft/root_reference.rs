//! Explicit restart of an initial transition-density reference.
//!
//! The stored object is the fixed anchor, not an optimizer trajectory.
//! The molecular topology and Hamiltonian must agree on restart. Coordinates
//! are deliberately independent of the current geometry. All matrix entries
//! and Cartesian coordinates in bohr are stored as exact binary64 bits.

use super::{validate_frame, ResponseWavefunction};
use anyhow::{ensure, Context, Result};
use ndarray::Array2;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::fs;
use std::io::Write;

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct Files {
    pub read: Option<String>,
    pub write: Option<String>,
    pub model: String,
}

#[derive(Serialize, Deserialize)]
struct Matrix {
    rows: usize,
    cols: usize,
    bits: Vec<u64>,
}

impl Matrix {
    /// Iterate in logical row-major order even for strided MO views.
    fn encode(data: &Array2<f64>) -> Self {
        Self {
            rows: data.nrows(),
            cols: data.ncols(),
            bits: data.iter().map(|x| x.to_bits()).collect(),
        }
    }

    /// The current solution establishes the allowed orbital dimensions.
    /// No unchecked shape supplied by the file is used for allocation.
    fn decode(self, shape: (usize, usize)) -> Result<Array2<f64>> {
        ensure!(
            (self.rows, self.cols) == shape
                && self.rows.checked_mul(self.cols) == Some(self.bits.len()),
            "incompatible orbital dimensions in TDDFT state reference"
        );
        Ok(Array2::from_shape_vec(
            shape,
            self.bits.into_iter().map(f64::from_bits).collect(),
        )?)
    }
}

#[derive(Serialize, Deserialize)]
struct Record {
    identity: [u8; 32],
    labels: Vec<usize>,
    window: usize,
    coordinates: Vec<[u64; 3]>,
    occupied: Vec<Matrix>,
    virtuals: Vec<Matrix>,
    roots: Vec<Vec<Matrix>>,
}

/// Include actual basis contractions and ECP terms as well as atom order.
/// The solver and requested number of roots can change independently.
/// A larger search window is safe, a narrower window may omit the winner.
fn identity(frame: &ResponseWavefunction, model: &str) -> [u8; 32] {
    let mol = &frame.molecule;
    let mut sha = Sha256::new();
    sha.update(format!(
        "Behemoth transition anchor v1 {:?}",
        (
            model,
            mol.charge,
            mol.multi,
            frame.spherical,
            frame.occupied.len()
        )
    ));
    for a in &mol.atom {
        sha.update(format!(
            "{:?}",
            (&a.element, a.ghost, a.nproton, &a.basis, &a.ecp)
        ));
    }
    sha.finalize().into()
}

/// Save one complete anchor. A second job must choose a new output name
/// or explicitly request a read. No existing restart file is overwritten.
pub(super) fn write(
    path: &str,
    model: &str,
    anchor: &ResponseWavefunction,
    labels: &[usize],
    window: usize,
) -> Result<()> {
    let matrices = |xs: &[Array2<f64>]| xs.iter().map(Matrix::encode).collect::<Vec<_>>();
    let data = Record {
        identity: identity(anchor, model),
        labels: labels.to_vec(),
        window,
        coordinates: anchor
            .molecule
            .atom
            .iter()
            .map(|a| a.coord.map(f64::to_bits))
            .collect(),
        occupied: matrices(&anchor.occupied),
        virtuals: matrices(&anchor.virtuals),
        roots: anchor.roots.iter().map(|root| matrices(root)).collect(),
    };
    let bytes = serde_json::to_vec(&data)?;
    let tmp = format!("{path}.{}.tmp", std::process::id());
    let mut file = fs::File::create_new(&tmp).with_context(|| format!("creating {tmp}"))?;
    let result = (|| -> Result<()> {
        writeln!(file, "behemoth-transition-v1 {:x}", Sha256::digest(&bytes))?;
        file.write_all(&bytes)?;
        file.sync_all()?;
        drop(file);
        fs::hard_link(&tmp, path).with_context(|| {
            format!("publishing {path} without replacing an existing state reference")
        })?;
        Ok(())
    })();
    let _ = fs::remove_file(tmp);
    result
}

/// Reconstruct the old AO centers in a clone of the compatible molecule.
/// Mixed-center integrals rebuild their AO data from those atom records.
pub(super) fn read(
    path: &str,
    model: &str,
    current: &ResponseWavefunction,
    labels: &[usize],
    window: usize,
) -> Result<(ResponseWavefunction, usize)> {
    let text = fs::read_to_string(path)
        .with_context(|| format!("reading TDDFT state reference {path}"))?;
    let (header, bytes) = text
        .split_once('\n')
        .context("missing TDDFT reference header")?;
    ensure!(
        header
            == format!(
                "behemoth-transition-v1 {:x}",
                Sha256::digest(bytes.as_bytes())
            ),
        "unrecognized or damaged TDDFT state reference"
    );
    let r: Record = serde_json::from_str(bytes)?;
    ensure!(
        r.identity == identity(current, model),
        "TDDFT state reference has a different electronic model, basis, spin or atom list"
    );
    ensure!(
        r.labels == labels && r.roots.len() == labels.len(),
        "TDDFT reference state labels differ from this request"
    );
    ensure!(
        window >= r.window,
        "TDDFT restart would narrow the reference root window from {} to {window}",
        r.window
    );
    let mut molecule = current.molecule.clone();
    ensure!(
        r.coordinates.len() == molecule.atom.len() && molecule.xyz.len() == molecule.atom.len(),
        "inconsistent geometry in TDDFT state reference"
    );
    for (i, xyz) in r.coordinates.into_iter().enumerate() {
        let position = xyz.map(f64::from_bits);
        ensure!(
            position.iter().all(|v| v.is_finite()),
            "non-finite reference geometry"
        );
        molecule.xyz[i] = position;
        molecule.atom[i].coord = position;
    }
    let decode = |values: Vec<Matrix>, example: &[Array2<f64>]| -> Result<Vec<Array2<f64>>> {
        ensure!(
            values.len() == example.len(),
            "inconsistent spin blocks in TDDFT state reference"
        );
        values
            .into_iter()
            .zip(example)
            .map(|(stored, x)| stored.decode(x.dim()))
            .collect()
    };
    let anchor = ResponseWavefunction {
        occupied: decode(r.occupied, &current.occupied)?,
        virtuals: decode(r.virtuals, &current.virtuals)?,
        roots: r
            .roots
            .into_iter()
            .map(|x| decode(x, &current.roots[0]))
            .collect::<Result<_>>()?,
        molecule,
        spherical: current.spherical,
    };
    validate_frame(&anchor)?;
    Ok((anchor, r.window))
}
