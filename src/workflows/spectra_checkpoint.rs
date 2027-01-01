//! Restart a spectrum only when the physical frame and electronic
//! calculation match. A path or step alone cannot establish either.
//! V1 files had no such information and are deliberately recomputed.

use super::embedded_spectra::FrameSpectrum;
use super::frame_identity::FrameIdentity;
use anyhow::{ensure, Context, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs;
use std::io::Write;
use std::path::Path;

/// Encode binary64 values as integer bit patterns for exact round trips
/// independent of a JSON parser's decimal-to-binary conversion.
#[derive(Clone, Debug, Serialize, Deserialize)]
struct Record {
    key: [u8; 32],
    step: Option<usize>,
    energy_eh: u64,
    roots_ev_f: Vec<(u64, u64)>,
}

impl Record {
    /// A valid spectrum carries one finite strength per excitation.
    fn validate(&self) -> Result<()> {
        ensure!(
            f64::from_bits(self.energy_eh).is_finite()
                && !self.roots_ev_f.is_empty()
                && self
                    .roots_ev_f
                    .iter()
                    .all(|&(e, f)| f64::from_bits(e).is_finite() && f64::from_bits(f).is_finite()),
            "invalid ground energy or excitation data in spectrum checkpoint"
        );
        Ok(())
    }
}

/// Records are indexed by the ordinal in the selected frames, then
/// authenticated against the actual frame and calculation at every lookup.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SpectraCheckpoint {
    pub trajectory: String,
    pub discard: usize,
    pub stride: usize,
    frames: BTreeMap<usize, Record>,
}

const HEADER: &str = "behemoth-spectra-v2";

impl SpectraCheckpoint {
    pub fn new(trajectory: &str, discard: usize, stride: usize) -> Self {
        Self {
            trajectory: trajectory.to_string(),
            discard,
            stride,
            frames: BTreeMap::new(),
        }
    }

    /// Selection metadata is an inexpensive first check. The individual
    /// fingerprints are mandatory even when this header matches.
    pub fn resume_or_new(path: &str, trajectory: &str, discard: usize, stride: usize) -> Self {
        match Self::read(path) {
            Ok(previous)
                if previous.trajectory == trajectory
                    && previous.discard == discard
                    && previous.stride == stride =>
            {
                previous
            }
            Err(error) if Path::new(path).exists() => {
                eprintln!("Recomputing spectra because {path} is unusable ({error:#})");
                Self::new(trajectory, discard, stride)
            }
            _ => Self::new(trajectory, discard, stride),
        }
    }

    /// Detect truncation or changes to the saved energies as well as a
    /// change in inputs. The checksum covers the exact serialized payload.
    pub fn read(path: &str) -> Result<Self> {
        let text = fs::read_to_string(path).with_context(|| format!("could not read {path}"))?;
        let (header, data) = text.split_once('\n').context("missing spectrum header")?;
        ensure!(
            header == format!("{HEADER} {:x}", Sha256::digest(data.as_bytes())),
            "old format or invalid spectrum checksum"
        );
        let checkpoint: Self = serde_json::from_str(data)?;
        for record in checkpoint.frames.values() {
            record.validate()?;
        }
        Ok(checkpoint)
    }

    /// Publish an entire checkpoint with one rename. A failed write must
    /// leave the last complete record available for the next invocation.
    pub fn write(&self, path: &str) -> Result<()> {
        let data = serde_json::to_string(self)?;
        let text = format!("{HEADER} {:x}\n{data}", Sha256::digest(data.as_bytes()));
        atomic_write(path, text.as_bytes())
    }

    /// Restore the full precision energies and strengths, never a partial
    /// result or a record from another geometry with the same step number.
    pub fn completed(&self, frame: &FrameIdentity) -> Option<FrameSpectrum> {
        let record = self.frames.get(&frame.index)?;
        if record.key != frame.spectrum || record.step != frame.step {
            return None;
        }
        let (excitation_ev, oscillator_strengths) = record
            .roots_ev_f
            .iter()
            .map(|&(e, f)| (f64::from_bits(e), f64::from_bits(f)))
            .unzip();
        Some(FrameSpectrum {
            step: record.step,
            ground_state_energy: f64::from_bits(record.energy_eh),
            excitation_ev,
            oscillator_strengths,
        })
    }

    /// Drop incompatible or no-longer-selected records before progress
    /// reporting and incremental writes. Growing a trajectory preserves its
    /// unchanged prefix. An altered frame invalidates just its own entry.
    pub fn retain_matching(&mut self, selected: &[FrameIdentity]) -> usize {
        self.frames.retain(|index, record| {
            selected.get(*index).is_some_and(|id| {
                id.index == *index && id.spectrum == record.key && id.step == record.step
            })
        });
        self.frames.len()
    }

    /// Recomputing a frame replaces its previous entry. Check cardinality
    /// before zipping so a missing oscillator strength cannot hide a root.
    pub fn record(&mut self, id: &FrameIdentity, result: &FrameSpectrum) -> Result<()> {
        ensure!(
            id.step == result.step,
            "spectrum step does not match the sampled frame"
        );
        ensure!(
            result.excitation_ev.len() == result.oscillator_strengths.len(),
            "spectrum strength count differs from root count"
        );
        let record = Record {
            key: id.spectrum,
            step: id.step,
            energy_eh: result.ground_state_energy.to_bits(),
            roots_ev_f: result
                .excitation_ev
                .iter()
                .zip(&result.oscillator_strengths)
                .map(|(e, f)| (e.to_bits(), f.to_bits()))
                .collect(),
        };
        record.validate()?;
        self.frames.insert(id.index, record);
        Ok(())
    }
}

/// Keep interrupted writes out of the public filename. The temporary
/// file is private to this process and created in the same directory.
pub(crate) fn atomic_write(path: &str, data: &[u8]) -> Result<()> {
    let temporary = format!("{path}.{}.tmp", std::process::id());
    let mut file =
        fs::File::create_new(&temporary).with_context(|| format!("creating {temporary}"))?;
    let result = (|| -> Result<()> {
        file.write_all(data)?;
        file.sync_all()?;
        drop(file);
        fs::rename(&temporary, path)?;
        Ok(())
    })();
    if result.is_err() {
        let _ = fs::remove_file(&temporary);
    }
    result.with_context(|| format!("writing {path}"))
}

#[cfg(all(test, feature = "libxc"))]
#[path = "spectra_checkpoint_tests.rs"]
mod tests;
