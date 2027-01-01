//! Staging for one production segment. Reserving destinations with
//! create_new prevents two Behemoth runs from using the same scratch names.
//! Keep old files in place throughout MD and back them up before promotion.

use anyhow::{ensure, Context, Result};
use std::fs::{self, File};
use std::io::ErrorKind;
use std::path::Path;

/// A private file in the same directory as the public destination. A
/// failed force evaluation drops only the scratch file owned by this run.
pub(super) struct Pending {
    pub path: String,
    pub original: String,
    pub existed: bool,
    backup: String,
    reserved: bool,
}

impl Pending {
    /// Refuse directories, symlinks, and remains of an interrupted promotion.
    /// The caller can inspect those files before attempting recovery.
    pub fn new(path: String) -> Result<Self> {
        let existed = match fs::symlink_metadata(&path) {
            Ok(m) => {
                ensure!(m.is_file(), "{path} is not a regular production file");
                true
            }
            Err(e) if e.kind() == ErrorKind::NotFound => false,
            Err(e) => return Err(e.into()),
        };
        let backup = format!("{path}.production-backup");
        ensure!(
            !Path::new(&backup).try_exists()?,
            "inspect previous production backup {backup} before restarting"
        );
        let pending = format!("{path}.production-pending");
        File::create_new(&pending)
            .with_context(|| format!("reserving {pending} for production"))?;
        Ok(Self {
            path: pending,
            original: path,
            existed,
            backup,
            reserved: true,
        })
    }
}

impl Drop for Pending {
    fn drop(&mut self) {
        if self.reserved {
            let _ = fs::remove_file(&self.path);
        }
    }
}

/// Publish a matched trajectory, structure and restart in that order.
/// Preserve hard links to the old files for rollback on any rename error.
/// A power loss cannot make three renames atomic. In that case the backup
/// files and checkpoint checksums make the interruption detectable.
pub(super) fn publish(outputs: &mut [&mut Pending]) -> Result<()> {
    for output in outputs.iter() {
        File::open(&output.path)?.sync_all()?;
    }
    for (i, output) in outputs.iter().enumerate() {
        if output.existed {
            if let Err(e) = fs::hard_link(&output.original, &output.backup) {
                for prev in &outputs[..i] {
                    if prev.existed {
                        let _ = fs::remove_file(&prev.backup);
                    }
                }
                return Err(e).context("protecting previous production files");
            }
        }
    }
    for i in 0..outputs.len() {
        let file = &outputs[i];
        // Never replace a file another process created during the run.
        let result = if file.existed {
            fs::rename(&file.path, &file.original)
        } else {
            fs::hard_link(&file.path, &file.original)
        };
        if let Err(e) = result {
            for (j, f) in outputs.iter().enumerate().rev() {
                let rollback = match (j < i, f.existed) {
                    (true, true) => fs::rename(&f.backup, &f.original),
                    (true, false) => fs::remove_file(&f.original),
                    (false, true) => fs::remove_file(&f.backup),
                    (false, false) => Ok(()),
                };
                if let Err(err) = rollback {
                    eprintln!(
                        "Check {} and {} after rollback failure ({err})",
                        f.original, f.backup
                    );
                }
            }
            return Err(e).with_context(|| format!("publishing {}", outputs[i].original));
        }
        if file.existed {
            outputs[i].reserved = false;
        }
    }
    for output in outputs.iter().filter(|o| o.existed) {
        fs::remove_file(&output.backup).with_context(|| {
            format!("production completed, remove old backup {}", output.backup)
        })?;
    }
    Ok(())
}
