//! Reading a complete QM/MM system -- solute and solvent together -- from a
//! file, instead of building one.
//!
//! Three ways a periodic system can start, and this is the third:
//!
//! 1. give a molecule count and let the box follow from the liquid density;
//! 2. give a box length and let the count follow;
//! 3. **give the whole configuration**, from an earlier run, another program,
//!    or a crystal structure.
//!
//! Whichever way it starts, the volume is relaxed at constant pressure before
//! anything is measured. An imported configuration has no special claim to the
//! right density: it was equilibrated for *its* force field, at *its*
//! temperature, and usually with a different water model. Relaxing first costs
//! little and removes the question.
//!
//! # Where the box comes from
//!
//! In order of preference:
//!
//! * **Extended XYZ** -- a `Lattice="ax ay az bx by bz cx cy cz"` entry on the
//!   comment line, the convention ASE and many other tools write. Only a cubic
//!   lattice is accepted, and one that is not is rejected rather than silently
//!   approximated.
//! * **PDB `CRYST1`** -- its `a b c alpha beta gamma` fields, again cubic only.
//! * **Neither** -- estimated, and reported as an estimate. Two cases have to
//!   be told apart here, because one rule cannot serve both:
//!
//!   - A file whose atoms are no more spread out than a liquid of that many
//!     molecules would be. This is almost always a periodic box written
//!     without its lattice, so the box is taken from the solvent's liquid
//!     density -- which is close to right, and far better than padding.
//!   - A file more dilute than that: a cluster in vacuum, or a droplet. Here
//!     the liquid-density box would be smaller than the configuration, and
//!     wrapping it into that box would superimpose molecules. The bounding box
//!     plus a margin is used instead, and the barostat compresses it.

use anyhow::{bail, ensure, Context, Result};

use crate::forcefield::PeriodicCell;

const ANGSTROM_TO_BOHR: f64 = 1.0 / 0.529_177_210_903;

/// A complete system as read from a file.
#[derive(Clone, Debug)]
pub struct ImportedSystem {
    pub elements: Vec<String>,
    /// Flat `3N`, bohr.
    pub positions: Vec<f64>,
    /// The cell if the file declared one.
    pub cell: Option<PeriodicCell>,
    /// Where the cell came from, for the run's report.
    pub cell_source: &'static str,
}

impl ImportedSystem {
    pub fn natoms(&self) -> usize {
        self.elements.len()
    }

    /// Largest extent of the atoms along any axis, bohr.
    pub fn extent(&self) -> f64 {
        let mut low = [f64::INFINITY; 3];
        let mut high = [f64::NEG_INFINITY; 3];
        for i in 0..self.natoms() {
            for k in 0..3 {
                low[k] = low[k].min(self.positions[3 * i + k]);
                high[k] = high[k].max(self.positions[3 * i + k]);
            }
        }
        (0..3).fold(0.0f64, |m, k| m.max(high[k] - low[k]))
    }

    /// The cell the file declared, or an estimate of it.
    ///
    /// `liquid_volume` is what this system would occupy at the solvent's
    /// tabulated liquid density, solute included. It decides which of the two
    /// fallbacks applies: a configuration no more spread out than that is a
    /// periodic box that lost its lattice, and is given the liquid-density
    /// box; a more dilute one is a cluster, and is given its own bounding box
    /// plus `margin` so that wrapping cannot superimpose molecules.
    ///
    /// Both are starting points. The constant-pressure phase is what makes
    /// either of them a density.
    pub fn cell_or_estimate(&self, liquid_volume: f64, margin: f64) -> Result<(PeriodicCell, &'static str)> {
        if let Some(cell) = self.cell {
            return Ok((cell, self.cell_source));
        }
        ensure!(liquid_volume > 0.0, "the liquid-density volume must be positive");
        let liquid_length = liquid_volume.cbrt();
        let extent = self.extent();
        if extent <= liquid_length {
            Ok((
                PeriodicCell::cubic(liquid_length)?,
                "no cell declared; sized from the solvent's liquid density",
            ))
        } else {
            Ok((
                PeriodicCell::cubic(extent + margin)?,
                "no cell declared and the atoms are more dilute than the liquid; bounding box plus a margin",
            ))
        }
    }
}

/// Reads a system from an XYZ or PDB file, chosen by extension.
pub fn read_system(path: &str) -> Result<ImportedSystem> {
    let text = std::fs::read_to_string(path).with_context(|| format!("could not read {path}"))?;
    if path.to_ascii_lowercase().ends_with(".pdb") {
        read_pdb(&text)
    } else {
        read_xyz(&text)
    }
}

/// XYZ, with an optional extended-XYZ `Lattice="..."` on the comment line.
pub fn read_xyz(text: &str) -> Result<ImportedSystem> {
    let mut lines = text.lines();
    let count: usize = lines
        .next()
        .context("an XYZ file starts with an atom count")?
        .trim()
        .parse()
        .context("the first line of an XYZ file must be an atom count")?;
    let comment = lines.next().unwrap_or("");
    let (cell, cell_source) = match lattice_from_comment(comment)? {
        Some(cell) => (Some(cell), "Lattice on the XYZ comment line"),
        None => (None, "not declared"),
    };
    let mut elements = Vec::with_capacity(count);
    let mut positions = Vec::with_capacity(3 * count);
    for (index, line) in lines.take(count).enumerate() {
        let mut fields = line.split_whitespace();
        let element = fields
            .next()
            .with_context(|| format!("atom {} has no element", index + 1))?;
        let mut coordinate = || -> Result<f64> {
            Ok(fields
                .next()
                .with_context(|| format!("atom {} is missing a coordinate", index + 1))?
                .parse::<f64>()?
                * ANGSTROM_TO_BOHR)
        };
        elements.push(normalise_element(element));
        for _ in 0..3 {
            positions.push(coordinate()?);
        }
    }
    ensure!(
        elements.len() == count,
        "the XYZ declares {count} atoms but lists {}",
        elements.len()
    );
    Ok(ImportedSystem { elements, positions, cell, cell_source })
}

/// PDB `ATOM`/`HETATM` records, with the cell from `CRYST1` when present.
pub fn read_pdb(text: &str) -> Result<ImportedSystem> {
    let mut elements = Vec::new();
    let mut positions = Vec::new();
    let mut cell = None;
    let mut cell_source = "not declared";
    for line in text.lines() {
        if line.starts_with("CRYST1") {
            let fields: Vec<&str> = line[6..].split_whitespace().collect();
            ensure!(fields.len() >= 6, "a CRYST1 record needs a, b, c and three angles");
            let a: f64 = fields[0].parse().context("CRYST1 a")?;
            let b: f64 = fields[1].parse().context("CRYST1 b")?;
            let c: f64 = fields[2].parse().context("CRYST1 c")?;
            let angles: Vec<f64> = fields[3..6]
                .iter()
                .map(|v| v.parse::<f64>())
                .collect::<std::result::Result<_, _>>()
                .context("CRYST1 angles")?;
            ensure!(
                angles.iter().all(|angle| (angle - 90.0).abs() < 1e-3),
                "CRYST1 declares a non-orthogonal cell ({angles:?} degrees); only cubic cells are supported"
            );
            ensure!(
                (a - b).abs() < 1e-3 && (a - c).abs() < 1e-3,
                "CRYST1 declares a {a} x {b} x {c} cell; only cubic cells are supported"
            );
            cell = Some(PeriodicCell::cubic(a * ANGSTROM_TO_BOHR)?);
            cell_source = "PDB CRYST1 record";
        } else if line.starts_with("ATOM") || line.starts_with("HETATM") {
            ensure!(line.len() >= 54, "a PDB atom record is too short to hold coordinates: `{line}`");
            for (start, end) in [(30, 38), (38, 46), (46, 54)] {
                positions.push(line[start..end].trim().parse::<f64>().context("PDB coordinate")? * ANGSTROM_TO_BOHR);
            }
            // Columns 77-78 hold the element; fall back to the atom name.
            let element = if line.len() >= 78 && !line[76..78].trim().is_empty() {
                line[76..78].trim().to_string()
            } else {
                line[12..16].trim().trim_matches(|c: char| c.is_ascii_digit()).to_string()
            };
            ensure!(!element.is_empty(), "a PDB atom record has no element: `{line}`");
            elements.push(normalise_element(&element));
        }
    }
    ensure!(!elements.is_empty(), "the PDB file contains no ATOM or HETATM records");
    Ok(ImportedSystem { elements, positions, cell, cell_source })
}

/// `Lattice="ax ay az bx by bz cx cy cz"` from an extended-XYZ comment line.
///
/// Public because trajectory frames carry the same entry: a periodic frame is
/// uninterpretable without its box, and one parser for the convention is
/// better than two that can disagree.
pub fn lattice_from_comment(comment: &str) -> Result<Option<PeriodicCell>> {
    let lower = comment.to_ascii_lowercase();
    let Some(start) = lower.find("lattice=\"") else {
        return Ok(None);
    };
    let rest = &comment[start + "lattice=\"".len()..];
    let end = rest.find('"').context("an unterminated Lattice entry")?;
    let values: Vec<f64> = rest[..end]
        .split_whitespace()
        .map(|v| v.parse::<f64>())
        .collect::<std::result::Result<_, _>>()
        .context("a Lattice entry must be nine numbers")?;
    ensure!(values.len() == 9, "a Lattice entry must be nine numbers, found {}", values.len());
    let (a, b, c) = (values[0], values[4], values[8]);
    let off_diagonal = [values[1], values[2], values[3], values[5], values[6], values[7]];
    ensure!(
        off_diagonal.iter().all(|v| v.abs() < 1e-6),
        "the Lattice is not orthogonal; only cubic cells are supported"
    );
    ensure!(
        (a - b).abs() < 1e-6 && (a - c).abs() < 1e-6,
        "the Lattice is {a} x {b} x {c}; only cubic cells are supported"
    );
    Ok(Some(PeriodicCell::cubic(a * ANGSTROM_TO_BOHR)?))
}

/// `NA` and `na` both mean sodium; `HW` from a water model means hydrogen.
fn normalise_element(raw: &str) -> String {
    let trimmed = raw.trim();
    let mut characters = trimmed.chars();
    match characters.next() {
        Some(first) => {
            let rest: String = characters.take(1).collect::<String>().to_ascii_lowercase();
            let rest = if rest.chars().all(|c| c.is_ascii_alphabetic()) { rest } else { String::new() };
            format!("{}{}", first.to_ascii_uppercase(), rest)
        }
        None => String::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const BOHR: f64 = 0.529_177_210_903;

    #[test]
    fn an_extended_xyz_lattice_is_read() {
        let text = "3
Lattice=\"12.0 0.0 0.0 0.0 12.0 0.0 0.0 0.0 12.0\" Properties=species:S:1:pos:R:3
O 1.0 2.0 3.0
H 1.5 2.0 3.0
H 1.0 2.5 3.0
";
        let system = read_xyz(text).unwrap();
        assert_eq!(system.elements, ["O", "H", "H"]);
        assert!((system.positions[0] - 1.0 / BOHR).abs() < 1e-9);
        let cell = system.cell.expect("the lattice should have been read");
        assert!((cell.length() * BOHR - 12.0).abs() < 1e-9);
        assert_eq!(system.cell_source, "Lattice on the XYZ comment line");
    }

    /// A configuration as compact as the liquid is a periodic box that lost
    /// its lattice line, and must be sized from the density -- padding it
    /// would leave the run at a fraction of the right density, which the
    /// barostat's one-percent volume steps would take a very long time to
    /// undo.
    #[test]
    fn a_compact_configuration_is_sized_from_the_liquid_density() {
        let text = "2
just a comment
O 0.0 0.0 0.0
O 5.0 0.0 0.0
";
        let system = read_xyz(text).unwrap();
        assert!(system.cell.is_none());
        // A liquid box of 7 A a side; the atoms span only 5 A.
        let liquid_volume = (7.0 / BOHR).powi(3);
        let (cell, source) = system.cell_or_estimate(liquid_volume, 4.0 / BOHR).unwrap();
        assert!((cell.length() * BOHR - 7.0).abs() < 1e-9, "the density sets the box, not the extent");
        assert!(source.contains("liquid density"), "{source}");
    }

    /// A cluster in vacuum is the other case: the liquid-density box would be
    /// smaller than the configuration, and wrapping into it would superimpose
    /// molecules. It gets its own bounding box plus the margin instead.
    #[test]
    fn a_dilute_configuration_falls_back_to_a_bounding_box() {
        let text = "2
just a comment
O 0.0 0.0 0.0
O 20.0 0.0 0.0
";
        let system = read_xyz(text).unwrap();
        let liquid_volume = (7.0 / BOHR).powi(3);
        let (cell, source) = system.cell_or_estimate(liquid_volume, 4.0 / BOHR).unwrap();
        assert!((cell.length() * BOHR - 24.0).abs() < 1e-9, "20 A extent plus a 4 A margin");
        assert!(source.contains("bounding box"), "{source}");
    }

    /// A non-cubic cell must be refused, not quietly squared off: silently
    /// changing someone's lattice would corrupt every subsequent number.
    #[test]
    fn non_cubic_lattices_are_rejected() {
        let skewed = "1
Lattice=\"12.0 0.0 0.0 1.0 12.0 0.0 0.0 0.0 12.0\"
O 0 0 0
";
        assert!(read_xyz(skewed).is_err(), "a skewed lattice must be refused");
        let oblong = "1
Lattice=\"12.0 0.0 0.0 0.0 14.0 0.0 0.0 0.0 12.0\"
O 0 0 0
";
        assert!(read_xyz(oblong).is_err(), "an orthorhombic lattice must be refused");
    }

    #[test]
    fn a_pdb_cryst1_record_is_read() {
        let text = "CRYST1   18.650   18.650   18.650  90.00  90.00  90.00 P 1           1
ATOM      1  OW  SOL     1       1.000   2.000   3.000  1.00  0.00           O
ATOM      2  HW1 SOL     1       1.500   2.000   3.000  1.00  0.00           H
END
";
        let system = read_pdb(text).unwrap();
        assert_eq!(system.elements, ["O", "H"]);
        let cell = system.cell.expect("CRYST1 should have been read");
        assert!((cell.length() * BOHR - 18.650).abs() < 1e-6);
        assert!((system.positions[0] - 1.0 / BOHR).abs() < 1e-9);
        assert_eq!(system.cell_source, "PDB CRYST1 record");
    }

    #[test]
    fn a_non_orthogonal_cryst1_is_rejected() {
        let text = "CRYST1   18.650   18.650   18.650  90.00  90.00 120.00 P 1           1
ATOM      1  OW  SOL     1       1.000   2.000   3.000  1.00  0.00           O
";
        assert!(read_pdb(text).is_err(), "a hexagonal cell must be refused");
    }

    /// Water-model atom names like OW and HW1 have to resolve to real
    /// elements, or every downstream mass and radius lookup fails.
    #[test]
    fn water_model_atom_names_resolve_to_elements() {
        assert_eq!(normalise_element("OW"), "Ow");
        assert_eq!(normalise_element("O"), "O");
        assert_eq!(normalise_element("na"), "Na");
        assert_eq!(normalise_element("CL"), "Cl");
        // The PDB reader prefers columns 77-78, which carry the real element.
        let text = "ATOM      1  OW  SOL     1       1.000   2.000   3.000  1.00  0.00           O
";
        assert_eq!(read_pdb(text).unwrap().elements, ["O"]);
    }
}
