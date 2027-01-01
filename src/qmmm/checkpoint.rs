//! Restart state of a QM/MM run: geometry, velocities and enough topology to
//! rebuild the partition without the original input.
//!
//! Plain text, atomic units throughout (bohr, bohr per atomic time unit).
//! One line per atom: element, three positions, three velocities. The header
//! records the QM atom count and water count so the reader can validate the
//! partition it reconstructs.

use anyhow::{bail, ensure, Context, Result};

#[derive(Clone, Debug, PartialEq)]
pub struct QmmmCheckpoint {
    pub elements: Vec<String>,
    pub qm_atoms: usize,
    /// How many solvent molecules, and which solvent they are; production
    /// rebuilds the partition from these rather than from its own flags.
    pub molecules: usize,
    pub solvent: String,
    pub positions: Vec<f64>,
    pub velocities: Vec<f64>,
    /// Flat-bottom droplet wall in force at the time of writing, as
    /// `(radius in bohr, force constant)`. The wall is part of the potential,
    /// so a continuation has to reuse it rather than re-derive it from
    /// whatever flags the second run happens to carry.
    pub wall: Option<(f64, f64)>,
    /// Cubic periodic cell length in bohr, when the run is periodic. Like the
    /// wall, this is part of the potential the stored velocities belong to,
    /// so a continuation takes it from here rather than from its own flags --
    /// which matters most after a volume relaxation, whose whole output is a
    /// box length that later phases must hold fixed.
    pub cell: Option<f64>,
    /// True once a constant-pressure phase has settled the box. A periodic
    /// run always relaxes its volume before anything is measured, and this is
    /// how a later stage knows whether that has happened: a box that came
    /// from a density estimate, a bounding box, or another program's
    /// equilibration is not yet this run's equilibrium box.
    pub volume_relaxed: bool,
    /// Steps completed by the run that wrote this state.
    pub step: usize,
    pub timestep_fs: f64,
    pub comment: String,
}

impl QmmmCheckpoint {
    pub fn write(&self, path: &str) -> Result<()> {
        let n = self.elements.len();
        ensure!(self.positions.len() == 3 * n && self.velocities.len() == 3 * n, "checkpoint arrays disagree");
        let mut text = String::from("# behemoth qmmm checkpoint v1; units bohr, bohr/atomic-time\n");
        text.push_str(&format!("natoms {n}\nqm_atoms {}\nsolvent {}\nmolecules {}\nstep {}\ntimestep_fs {}\n",
            self.qm_atoms, self.solvent, self.molecules, self.step, self.timestep_fs));
        if let Some((radius, force_constant)) = self.wall {
            text.push_str(&format!("wall {radius:e} {force_constant:e}\n"));
        }
        if let Some(length) = self.cell {
            text.push_str(&format!("cell {length:e}\n"));
            text.push_str(&format!("volume_relaxed {}\n", u8::from(self.volume_relaxed)));
        }
        text.push_str(&format!("comment {}\n", self.comment));
        for i in 0..n {
            // `{:e}` with no precision is Rust's shortest representation that
            // parses back to the identical f64. A fixed precision would not:
            // 15 significant digits silently loses the last bits, and a
            // restart that claims to continue exactly then does not.
            text.push_str(&format!(
                "{:>2} {:>24e} {:>24e} {:>24e} {:>24e} {:>24e} {:>24e}\n",
                self.elements[i],
                self.positions[3 * i], self.positions[3 * i + 1], self.positions[3 * i + 2],
                self.velocities[3 * i], self.velocities[3 * i + 1], self.velocities[3 * i + 2],
            ));
        }
        std::fs::write(path, text).with_context(|| format!("could not write checkpoint {path}"))
    }

    pub fn read(path: &str) -> Result<Self> {
        let text = std::fs::read_to_string(path).with_context(|| format!("could not read checkpoint {path}"))?;
        let mut natoms = None;
        let mut qm_atoms = None;
        let mut molecules = None;
        let mut solvent = String::new();
        let mut step = 0;
        let mut timestep_fs = 0.0;
        let mut comment = String::new();
        let mut wall = None;
        let mut cell = None;
        let mut volume_relaxed = false;
        let mut elements = Vec::new();
        let mut positions = Vec::new();
        let mut velocities = Vec::new();
        for line in text.lines() {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let mut fields = line.split_whitespace();
            let head = fields.next().unwrap();
            match head {
                "natoms" => natoms = Some(fields.next().context("natoms value")?.parse::<usize>()?),
                "qm_atoms" => qm_atoms = Some(fields.next().context("qm_atoms value")?.parse::<usize>()?),
                "molecules" | "waters" => molecules = Some(fields.next().context("molecule count")?.parse::<usize>()?),
                "solvent" => solvent = fields.next().context("solvent name")?.to_string(),
                "step" => step = fields.next().context("step value")?.parse()?,
                "timestep_fs" => timestep_fs = fields.next().context("timestep value")?.parse()?,
                "wall" => {
                    let radius = fields.next().context("wall radius")?.parse()?;
                    let force_constant = fields.next().context("wall force constant")?.parse()?;
                    wall = Some((radius, force_constant));
                }
                "cell" => cell = Some(fields.next().context("cell length")?.parse()?),
                "volume_relaxed" => volume_relaxed = fields.next().context("volume_relaxed value")? != "0",
                "comment" => comment = fields.collect::<Vec<_>>().join(" "),
                element => {
                    let values: Vec<f64> = fields.map(|v| v.parse::<f64>()).collect::<std::result::Result<_, _>>()?;
                    if values.len() != 6 {
                        bail!("checkpoint atom line must have element plus six numbers: `{line}`");
                    }
                    elements.push(element.to_string());
                    positions.extend_from_slice(&values[..3]);
                    velocities.extend_from_slice(&values[3..]);
                }
            }
        }
        let natoms = natoms.context("checkpoint lacks natoms")?;
        ensure!(elements.len() == natoms, "checkpoint declares {natoms} atoms but lists {}", elements.len());
        let qm_atoms = qm_atoms.context("checkpoint lacks qm_atoms")?;
        let molecules = molecules.context("checkpoint lacks a molecule count")?;
        // Older checkpoints predate the solvent field and were water-only.
        if solvent.is_empty() {
            solvent = "water".to_string();
        }
        ensure!(
            molecules == 0 || (natoms - qm_atoms) % molecules == 0,
            "checkpoint partition does not divide into {molecules} whole solvent molecules"
        );
        ensure!(
            !(wall.is_some() && cell.is_some()),
            "a checkpoint carries both a droplet wall and a periodic cell, which are alternatives"
        );
        Ok(Self { elements, qm_atoms, molecules, solvent, positions, velocities, wall, cell, volume_relaxed, step, timestep_fs, comment })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checkpoint_round_trips_exactly() {
        let chk = QmmmCheckpoint {
            elements: vec!["C".into(), "O".into(), "H".into(), "H".into()],
            qm_atoms: 1,
            molecules: 1,
            solvent: "water".into(),
            wall: Some((9.5, 0.005)),
            cell: None,
            volume_relaxed: false,
            positions: (0..12).map(|i| i as f64 * 0.1234567890123).collect(),
            velocities: (0..12).map(|i| -(i as f64) * 1.0e-4).collect(),
            step: 400,
            timestep_fs: 0.5,
            comment: "equilibration seed 7".into(),
        };
        let path = std::env::temp_dir().join(format!("behemoth-chk-{}.chk", std::process::id()));
        chk.write(path.to_str().unwrap()).unwrap();
        let back = QmmmCheckpoint::read(path.to_str().unwrap()).unwrap();
        std::fs::remove_file(&path).ok();
        assert_eq!(back, chk);
    }

    /// A periodic checkpoint has to carry its cell, because the box length a
    /// volume relaxation produces is the one thing later phases must not
    /// recompute for themselves.
    #[test]
    fn a_periodic_checkpoint_round_trips_its_cell() {
        let chk = QmmmCheckpoint {
            elements: vec!["O".into(), "H".into(), "H".into()],
            qm_atoms: 0,
            molecules: 1,
            solvent: "water".into(),
            positions: (0..9).map(|i| i as f64 * 0.3).collect(),
            velocities: vec![0.0; 9],
            wall: None,
            volume_relaxed: true,
            cell: Some(35.241_123_456_789),
            step: 1000,
            timestep_fs: 1.0,
            comment: "volume relaxation".into(),
        };
        let path = std::env::temp_dir().join(format!("behemoth-pbc-{}.chk", std::process::id()));
        chk.write(path.to_str().unwrap()).unwrap();
        let back = QmmmCheckpoint::read(path.to_str().unwrap()).unwrap();
        std::fs::remove_file(&path).ok();
        assert_eq!(back, chk);
        assert_eq!(back.cell, Some(35.241_123_456_789), "the relaxed box must survive exactly");
    }
}
