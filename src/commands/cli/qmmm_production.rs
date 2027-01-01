//! Safe restart of a QM/MM or classical production trajectory.
//!
//! The molecular dynamics engine emits step zero and samples a *local*
//! clock. The ensemble consumes the *production* clock, which excludes
//! equilibration and volume relaxation. Keep both distinct from the total
//! step count stored with positions (bohr) and velocities (bohr / a.u.).

use super::*;
use sha2::{Digest, Sha256};
use std::fs::File;
use std::io::{self, BufRead, BufReader, BufWriter, Write};
use behemoth::moldyn::{MdConfig, MdResult};

#[path = "qmmm_output.rs"]
mod output;
use output::{publish, Pending};

/// Link the trajectory digest, production clock and sampling interval to
/// the exact restart state. Keep this data in the v1 comment field so
/// older readers can still recover the full-precision phase-space point.
fn state_key(state: &QmmmCheckpoint) -> String {
    format!("{:x}", Sha256::digest(format!("production v1 {state:?}")))
}

/// Compute the digest in a bounded buffer even for long solvent trajectories.
fn xyz_key(path: &str) -> Result<String> {
    let mut sha = Sha256::new();
    io::copy(&mut File::open(path)?, &mut sha)?;
    Ok(format!("{:x}", sha.finalize()))
}

/// Check both the checkpoint and the byte stream being extended. A legacy
/// production checkpoint has only an all-stage counter. Its old trajectory
/// cannot be identified safely, so allow it only with a new filename.
fn production_offset(state: &QmmmCheckpoint, xyz: &Pending, stride: usize) -> Result<usize> {
    if let Some((meta, key)) = state.comment.rsplit_once(" state-sha256 ") {
        let mut bare = state.clone();
        bare.comment = meta.into();
        ensure!(
            state_key(&bare) == key,
            "production checkpoint state checksum mismatch"
        );
        let (_, record) = meta
            .split_once(" xyz-v1 ")
            .context("invalid production checkpoint")?;
        let parts: Vec<_> = record.split_whitespace().collect();
        ensure!(parts.len() == 3, "invalid production trajectory metadata");
        let offset: usize = parts[0].parse()?;
        ensure!(
            offset <= state.step,
            "production counter exceeds total MD steps"
        );
        if xyz.existed {
            ensure!(
                parts[1].parse::<usize>()? == stride,
                "trajectory sampling interval changed, use a new trajectory path"
            );
            ensure!(xyz_key(&xyz.original)? == parts[2], "trajectory {} does not match the production checkpoint, check for a truncated or different file",xyz.original);
        }
        Ok(offset)
    } else {
        ensure!(
            !state.comment.contains("xyz-v1"),
            "incomplete production checkpoint metadata"
        );
        ensure!(!xyz.existed, "refusing to overwrite {} without its matching production checkpoint, use a fresh trajectory path",xyz.original);
        if state.comment.starts_with("production,") {
            eprintln!(
                "Legacy production restart, using the all-stage counter {} for the new trajectory",
                state.step
            );
            Ok(state.step)
        } else {
            Ok(0)
        }
    }
}

/// For a restart at step b, only local steps k with (b+k) mod s = 0
/// belong in the trajectory sampled every s steps. Their common divisor
/// gcd(b,s) is the largest safe local stride for the existing MD engine.
/// No extra frames are generated when a segment ends on the sampling grid.
fn local_stride(mut b: usize, mut s: usize) -> usize {
    while s != 0 {
        (b, s) = (s, b % s);
    }
    b
}

struct Production {
    xyz: Pending,
    segment: Pending,
    chk: Pending,
    pdb: Pending,
    offset: usize,
    stride: usize,
    local: usize,
    steps: usize,
}

impl Production {
    /// Reserve all outputs before evaluating a force. The MD engine is given
    /// only the path of a disposable segment, never the existing trajectory.
    fn begin(
        prefix: &str,
        trajectory: String,
        state: &QmmmCheckpoint,
        config: &mut MdConfig,
    ) -> Result<Self> {
        let xyz = Pending::new(trajectory)?;
        let chk = Pending::new(format!("{prefix}_production.chk"))?;
        let pdb = Pending::new(format!("{prefix}_production.pdb"))?;
        ensure!(!pdb.existed || chk.existed, "structure {} already exists without the matching production checkpoint, choose a fresh prefix",pdb.original);
        let segment = Pending::new(format!("{}.segment", xyz.path))?;
        ensure!(!segment.existed, "reserved segment path already exists");
        let stride = config.trajectory_interval.max(1);
        let offset = production_offset(state, &xyz, stride)?;
        if offset > 0 && !xyz.existed {
            println!("  starting a new trajectory at production step {offset}, earlier frames are absent from this file");
        }
        if chk.existed {
            ensure!(
                state.comment.starts_with("production,")
                    && QmmmCheckpoint::read(&chk.original)? == *state,
                "destination {} belongs to a different restart, choose a new production prefix",
                chk.original
            );
        }
        let steps = config.steps;
        state
            .step
            .checked_add(steps)
            .context("MD step counter overflow")?;
        let local = local_stride(offset, stride);
        config.trajectory_path = segment.path.clone();
        config.trajectory_interval = local;
        Ok(Self {
            xyz,
            segment,
            chk,
            pdb,
            offset,
            stride,
            local,
            steps,
        })
    }

    /// Stream previous bytes and the new local XYZ frames into the reserved
    /// destination. Preserve all cell metadata and coordinate precision.
    /// Drop step zero on append even if the boundary is a sampled frame.
    fn assemble(&self, state: &QmmmCheckpoint) -> Result<String> {
        let mut dest = BufWriter::new(File::create(&self.xyz.path)?);
        if self.xyz.existed {
            io::copy(&mut File::open(&self.xyz.original)?, &mut dest)?;
            dest.flush()?;
            // Check the actual prefix we copied, including modifications
            // made while the integrator ran.
            let (_, record) = state
                .comment
                .split_once(" xyz-v1 ")
                .context("missing trajectory checksum")?;
            ensure!(
                record.split_whitespace().nth(2) == Some(xyz_key(&self.xyz.path)?.as_str()),
                "trajectory changed during production"
            );
        }
        let mut lines = BufReader::new(File::open(&self.segment.path)?).lines();
        for local in (0..=self.steps).step_by(self.local) {
            let count = lines.next().context("missing production frame")??;
            ensure!(
                count.trim().parse::<usize>()? == state.elements.len(),
                "production frame atom count changed"
            );
            let title = lines.next().context("missing frame title")??;
            let number = title.strip_prefix("step ").context("missing MD step")?;
            let (step, suffix) = number.split_at(number.find(' ').unwrap_or(number.len()));
            ensure!(step.parse::<usize>()? == local, "unexpected segment step");
            let global = self.offset + local;
            let keep = if local == 0 {
                !self.xyz.existed
            } else {
                global % self.stride == 0
            };
            if keep {
                writeln!(dest, "{count}\nstep {global}{suffix}")?;
            }
            for _ in &state.elements {
                let atom = lines.next().context("truncated XYZ coordinates")??;
                if keep {
                    writeln!(dest, "{atom}")?;
                }
            }
        }
        ensure!(lines.next().is_none(), "unexpected extra production frame");
        dest.flush()?;
        xyz_key(&self.xyz.path)
    }

    /// Commit only after dynamics, XYZ assembly and structure generation all
    /// succeeded. A failed operation leaves the input state available.
    fn finish(
        mut self,
        mut state: QmmmCheckpoint,
        result: MdResult,
        dt: f64,
        write_pdb: impl FnOnce(&str, &QmmmCheckpoint) -> Result<()>,
    ) -> Result<()> {
        ensure!(
            result.steps == self.steps
                && result
                    .final_positions
                    .iter()
                    .chain(&result.final_velocities)
                    .all(|x| x.is_finite()),
            "incomplete or non-finite final production state"
        );
        let digest = self.assemble(&state)?;
        state.positions = result.final_positions;
        state.velocities = result.final_velocities;
        state.step += self.steps;
        state.timestep_fs = dt;
        state.comment = format!("production, {} steps this run", self.steps);
        write_pdb(&self.pdb.path, &state)?;
        state.comment.push_str(&format!(
            " xyz-v1 {} {} {digest}",
            self.offset + self.steps,
            self.stride
        ));
        let key = state_key(&state);
        state.comment.push_str(&format!(" state-sha256 {key}"));
        state.write(&self.chk.path)?;
        publish(&mut [&mut self.xyz, &mut self.pdb, &mut self.chk])?;
        println!(
            "  trajectory        : {}\n  checkpoint        : {}\n  structure         : {}",
            self.xyz.original, self.chk.original, self.pdb.original
        );
        Ok(())
    }
}

/// Drive the production stage for an equilibrated box or a continuation.
/// A checkpoint can have exactly zero velocities in a true restart. Only
/// a relaxed (motionless) initial structure needs a fresh thermal draw.
pub(super) fn run(cli: &Cli) -> Result<()> {
    let input = cli
        .qmmm
        .checkpoint
        .as_ref()
        .map(|p| p.to_string_lossy().into_owned())
        .unwrap_or_else(|| equilibration_checkpoint(cli));
    let state = QmmmCheckpoint::read(&input)?;
    println!("QM/MM restart from {input} after step {}", state.step);
    let mut system = system_from_checkpoint(cli, &state)?;
    require_relaxed_volume(cli, &system, state.volume_relaxed)?;
    let trajectory = cli
        .qmmm
        .trajectory
        .as_ref()
        .map(|p| p.to_string_lossy().into_owned())
        .unwrap_or_else(|| production_trajectory(cli));
    let mut config = crate::advanced::md_config(cli)?;
    config.remove_center_of_mass = system.droplet_wall().is_none();
    if state.comment.starts_with("production,") || state.velocities.iter().any(|v| *v != 0.0) {
        config.initial_velocities = Some(state.velocities.clone());
    }
    let job = Production::begin(&cli.qmmm.prefix, trajectory.clone(), &state, &mut config)?;
    println!("Molecular dynamics: production ({})", engine_label(cli));
    println!(
        "  steps {}  dt {} fs  ensemble {:?}  thermostat {:?}  COM removal {}  velocities {}",
        config.steps,
        config.timestep_fs,
        config.ensemble,
        config.thermostat,
        config.remove_center_of_mass,
        if config.initial_velocities.is_some() {
            "from checkpoint"
        } else {
            "Maxwell draw"
        }
    );
    println!(
        "  production steps  : {} through {} every {} steps",
        job.offset,
        job.offset + job.steps,
        job.stride
    );
    let result = run_dynamics(&mut system, &state.elements, &state.positions, &config)?;
    job.finish(state, result, config.timestep_fs, |path, chk| {
        behemoth::qmmm::write_pdb(
            path,
            system.partition(),
            &chk.positions,
            system.periodic_cell(),
            &chk.comment,
        )
    })?;
    println!("  next stage        : todo = qmmm-spectra with trajectory = {trajectory}");
    Ok(())
}

#[cfg(test)]
#[path = "qmmm_production_tests.rs"]
mod tests;
