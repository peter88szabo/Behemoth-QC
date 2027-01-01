//! Writing a QM/MM system as a PDB.
//!
//! The checkpoint is what a restart reads: it carries velocities and full
//! double precision, and a PDB carries neither. This is for everything else --
//! opening the system in PyMOL or VMD, handing it to another program, or just
//! looking at it -- and it is written alongside the checkpoint rather than
//! instead of it.
//!
//! Two things a plain XYZ cannot express are the reason this exists:
//!
//! * the **cell**, through `CRYST1`, so a periodic system opens as a periodic
//!   system rather than a cluster that happens to be box-shaped;
//! * the **partition**, through residue names and numbers, so the quantum
//!   solute is visibly one molecule and each solvent molecule is its own.
//!
//! Precision is the format's, not ours: PDB coordinates are fixed at three
//! decimals in Angstrom, about 1e-3 Angstrom, which is far coarser than the
//! checkpoint. A PDB is a picture of the system, never the state of a run.

use anyhow::{Context, Result};

use super::partition::QmmmPartition;
use crate::forcefield::PeriodicCell;

const BOHR_TO_ANGSTROM: f64 = 0.529_177_210_903;

/// Writes `x` (bohr) as a PDB, with the cell as a `CRYST1` record when given.
///
/// The solute becomes residue `QM`, numbered 1; each solvent molecule becomes
/// a residue of its own named after the solvent, numbered from 2.
pub fn write_pdb(
    path: &str,
    partition: &QmmmPartition,
    x: &[f64],
    cell: Option<PeriodicCell>,
    comment: &str,
) -> Result<()> {
    let mut text = String::new();
    text.push_str(&format!("REMARK   1 {comment}\n"));
    text.push_str(&format!(
        "REMARK   2 {} QM atoms, {} {} molecules\n",
        partition.qm_atoms().len(),
        partition.solvent().count(),
        partition.solvent().name()
    ));
    if let Some(cell) = cell {
        let a = cell.length() * BOHR_TO_ANGSTROM;
        // P 1 with one molecule per cell: the periodicity is the simulation
        // box, not a crystallographic space group, and claiming a symmetry the
        // configuration does not have would mislead anything that reads it.
        text.push_str(&format!(
            "CRYST1{a:9.3}{a:9.3}{a:9.3}{:7.2}{:7.2}{:7.2} P 1           1\n",
            90.0, 90.0, 90.0
        ));
    }

    // Residue 1 is the solute; solvent molecules follow. A residue number has
    // four columns, so it wraps past 9999 -- which a box of a few thousand
    // molecules reaches. Wrapping is what every other program does here, and
    // the alternative (a number that overruns its field) corrupts the columns
    // after it.
    let solvent_name = residue_name(partition.solvent().name());
    let mut residue_of = vec![(0usize, "QM  ".to_string()); partition.natoms()];
    for &i in partition.qm_atoms() {
        residue_of[i] = (1, "QM ".to_string());
    }
    for (index, molecule) in partition.solvent().molecules().iter().enumerate() {
        for &atom in molecule {
            residue_of[atom] = (index + 2, solvent_name.clone());
        }
    }

    for i in 0..partition.natoms() {
        let element = &partition.elements()[i];
        let (residue_number, residue) = &residue_of[i];
        text.push_str(&format!(
            "ATOM  {:>5} {:<4}{:1}{:>3} {:1}{:>4}{:1}   {:8.3}{:8.3}{:8.3}{:6.2}{:6.2}          {:>2}\n",
            (i + 1) % 100_000,
            atom_name(element, i),
            ' ',
            residue,
            'A',
            residue_number % 10_000,
            ' ',
            x[3 * i] * BOHR_TO_ANGSTROM,
            x[3 * i + 1] * BOHR_TO_ANGSTROM,
            x[3 * i + 2] * BOHR_TO_ANGSTROM,
            1.0,
            0.0,
            element,
        ));
    }
    text.push_str("END\n");
    std::fs::write(path, text).with_context(|| format!("could not write {path}"))
}

/// A residue name is three columns. Solvent names here are long ("dimethyl
/// sulfoxide"), so this takes the leading alphanumerics and upper-cases them.
fn residue_name(solvent: &str) -> String {
    let compact: String = solvent
        .chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .take(3)
        .collect::<String>()
        .to_ascii_uppercase();
    if compact.is_empty() {
        "SOL".to_string()
    } else {
        compact
    }
}

/// An atom name is four columns and must be unique enough within a residue to
/// be readable. Element plus a per-atom index is not the PDB convention, but
/// it is unambiguous, which matters more for a simulation box than matching
/// the naming of a crystallographic entry.
fn atom_name(element: &str, index: usize) -> String {
    let short: String = element.chars().take(2).collect();
    let tag = index % 100;
    format!("{short}{tag}")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::qmmm::{QmmmPartition, SolventModel};

    fn three_waters() -> (Vec<String>, Vec<f64>) {
        let elements: Vec<String> = ["O", "H", "H", "O", "H", "H", "O", "H", "H"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        let angstrom: [f64; 27] = [
            1.000, 2.000, 3.000, 1.957, 2.000, 3.000, 0.760, 2.927, 3.000,
            5.000, 2.000, 3.000, 5.957, 2.000, 3.000, 4.760, 2.927, 3.000,
            9.000, 2.000, 3.000, 9.957, 2.000, 3.000, 8.760, 2.927, 3.000,
        ];
        (elements, angstrom.iter().map(|v| v / BOHR_TO_ANGSTROM).collect())
    }

    /// The point of writing a PDB is that something else can read it back.
    /// Behemoth's own reader is that something, so the round trip is the test:
    /// the cell must survive through CRYST1 and the coordinates to the three
    /// decimals the format carries.
    #[test]
    fn a_written_pdb_reads_back_with_its_cell_and_coordinates() {
        let (elements, x) = three_waters();
        let solvent = SolventModel::consecutive("water", 0, 3, &elements).unwrap();
        let partition = QmmmPartition::new(elements.clone(), Vec::new(), solvent).unwrap();
        let cell = PeriodicCell::cubic(12.5 / BOHR_TO_ANGSTROM).unwrap();
        let path = std::env::temp_dir().join(format!("behemoth-pdb-{}.pdb", std::process::id()));
        let path = path.to_str().unwrap();
        write_pdb(path, &partition, &x, Some(cell), "round-trip test").unwrap();

        let back = crate::qmmm::read_system(path).unwrap();
        std::fs::remove_file(path).ok();
        assert_eq!(back.elements, elements, "elements must survive columns 77-78");
        let read_cell = back.cell.expect("CRYST1 must be written and read");
        assert!((read_cell.length() - cell.length()).abs() < 1e-6);
        for (i, expected) in x.iter().enumerate() {
            // Three decimals in Angstrom is the format's precision, and all it
            // claims to be.
            assert!(
                (back.positions[i] - expected).abs() < 1.0e-3 / BOHR_TO_ANGSTROM,
                "coordinate {i} moved by more than the format's precision"
            );
        }
    }

    /// A PDB of a droplet must not claim a cell it does not have.
    #[test]
    fn a_droplet_pdb_carries_no_cryst1_record() {
        let (elements, x) = three_waters();
        let solvent = SolventModel::consecutive("water", 0, 3, &elements).unwrap();
        let partition = QmmmPartition::new(elements, Vec::new(), solvent).unwrap();
        let path = std::env::temp_dir().join(format!("behemoth-pdb-drop-{}.pdb", std::process::id()));
        let path = path.to_str().unwrap();
        write_pdb(path, &partition, &x, None, "droplet").unwrap();
        let text = std::fs::read_to_string(path).unwrap();
        std::fs::remove_file(path).ok();
        assert!(!text.contains("CRYST1"), "a droplet is not periodic");
        assert!(text.contains("ATOM  "), "but it still has its atoms");
    }

    /// Each solvent molecule must be its own residue, and the solute its own,
    /// or a viewer draws bonds between neighbouring molecules.
    #[test]
    fn every_molecule_is_its_own_residue() {
        let (elements, x) = three_waters();
        let solvent = SolventModel::consecutive("water", 0, 3, &elements).unwrap();
        let partition = QmmmPartition::new(elements, Vec::new(), solvent).unwrap();
        let path = std::env::temp_dir().join(format!("behemoth-pdb-res-{}.pdb", std::process::id()));
        let path = path.to_str().unwrap();
        write_pdb(path, &partition, &x, None, "residues").unwrap();
        let text = std::fs::read_to_string(path).unwrap();
        std::fs::remove_file(path).ok();
        let residues: Vec<&str> = text
            .lines()
            .filter(|l| l.starts_with("ATOM"))
            .map(|l| &l[22..26])
            .collect();
        assert_eq!(residues.len(), 9);
        assert_eq!(residues[0], residues[2], "one water is one residue");
        assert_ne!(residues[0], residues[3], "different waters are different residues");
        assert!(text.contains("WAT"), "the residue should be named after the solvent");
    }
}
