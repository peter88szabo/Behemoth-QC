//! Publish fixed-name photochemistry outputs only after the calculation
//! and all writes succeed. A run interrupted before the final status update
//! is incomplete. Consumers should check the status before reading results.
use anyhow::{ensure, Context, Result};
use std::fs;
use std::path::Path;
use behemoth::optimizer::conical_intersection::ConicalIntersectionResult;

/// A small gap alone leaves motion along the seam unconstrained. Check
/// both flags on the final iterate, even when printing a library result.
pub(super) fn require_intersection(
    result: &ConicalIntersectionResult,
    tolerance: f64,
) -> Result<()> {
    let stationary = result
        .macro_iterations
        .last()
        .is_some_and(|step| step.inner_converged);
    ensure!(
        result.converged && stationary && result.gap <= tolerance,
        "MECI search failed after {} macro-iterations (gap {:.9e} Eh, tolerance {:.9e} Eh, inner convergence {stationary})",
        result.macro_iterations.len(), result.gap, tolerance
    );
    Ok(())
}

/// Frequencies are already classified after rigid-motion projection. Any
/// imaginary vibrational mode invalidates the minimum-based band model.
/// Suppressing the zero-point energy does not change this prerequisite.
pub(super) fn require_minima(ground: &[f64], excited: &[f64]) -> Result<()> {
    ensure!(
        ground.is_empty() && excited.is_empty(),
        "cannot publish vibronic bands for a saddle point (imaginary modes in cm^-1, ground {ground:?}, excited {excited:?})"
    );
    Ok(())
}

/// Stick, thermal and electronic-only reruns publish different sets in
/// the same folder. Carry forward only *known* products of this task
/// which actually belonged to its last successful run. Never trust a
/// filename read from a user-editable JSON manifest for a filesystem move.
fn previous_names<'a>(dir: &Path, task: &str, files: &[&'a str]) -> Result<Vec<&'a str>> {
    let optional: &[&str] = match task {
        "adiabatic" => &[
            "vibronic.json",
            "raman.dat",
            "resonance_raman.dat",
            "absorption_band.dat",
            "emission_band.dat",
            "absorption_profile.dat",
            "emission_profile.dat",
        ],
        "spectrum" => &[
            "resonance_raman.dat",
            "absorption_band.dat",
            "emission_band.dat",
            "absorption_profile.dat",
            "emission_profile.dat",
        ],
        _ => return Ok(files.to_vec()),
    };
    let mut names = files.to_vec();
    let marker = dir.join(format!("{task}_status.json"));
    if marker.try_exists()? {
        ensure!(
            marker.symlink_metadata()?.is_file(),
            "expected a regular status file"
        );
        let v: serde_json::Value = serde_json::from_slice(&fs::read(&marker)?)
            .with_context(|| format!("invalid {task} output manifest"))?;
        if v["task"] == task && v["status"] == "complete" {
            if let Some(old) = v["outputs"].as_array() {
                for &name in optional {
                    if !names.contains(&name) && old.iter().any(|v| v.as_str() == Some(name)) {
                        names.push(name);
                    }
                }
            }
        }
    }
    Ok(names)
}

/// Reject a conflicting job directory before a different workflow can
/// replace part of the output set named by an existing success marker.
/// For example, Raman-only and two-surface jobs both use vibronic.json.
fn check_directory(dir: &Path, task: &str, files: &[&str]) -> Result<()> {
    if !matches!(task, "adiabatic" | "emission" | "raman" | "spectrum") {
        return Ok(());
    }
    for other in ["adiabatic", "emission", "raman", "spectrum"] {
        if other == task {
            continue;
        }
        let marker = dir.join(format!("{other}_status.json"));
        if !marker.try_exists()? {
            continue;
        }
        let v: serde_json::Value = serde_json::from_slice(&fs::read(&marker)?)?;
        ensure!(v["status"] != "running" && !(v["status"] == "complete" &&
            v["outputs"].as_array().is_some_and(|old| old.iter().any(|item|
                item.as_str().is_some_and(|s| files.contains(&s))))),
            "this directory has {other} results with overlapping names or an active job. Use a separate directory for {task}");
    }
    Ok(())
}

/// The names are local to the job directory. Stage output files on the
/// same filesystem so readers never encounter a half-written band.
/// Keep previous results under a unique name when another attempt starts.
/// A status of 'complete' is the commit point for all files in a set.
pub(crate) fn publish(
    dir: &Path,
    task: &str,
    files: &[&str],
    run: impl FnOnce(&Path) -> Result<()>,
) -> Result<()> {
    let prior = previous_names(dir, task, files)?;
    check_directory(dir, task, &prior)?;
    let stage = dir.join(format!(".{task}.{}.tmp", std::process::id()));
    fs::create_dir(&stage).context("could not create the photochemistry output directory")?;
    let status = |state: &str, error: Option<String>| -> Result<()> {
        let marker = stage.join("status.json");
        let record = serde_json::json!({
            "task": task, "status": state, "error": error,
            "outputs": if state == "complete" { files } else { &[] },
        });
        fs::write(&marker, serde_json::to_vec_pretty(&record)?)?;
        fs::rename(marker, dir.join(format!("{task}_status.json")))?;
        Ok(())
    };
    status("running", None)?;
    let result = (|| -> Result<()> {
        let mut previous = None;
        for &name in &prior {
            let path = dir.join(name);
            if path.try_exists()? {
                ensure!(
                    path.symlink_metadata()?.is_file(),
                    "expected a regular output file at {}",
                    path.display()
                );
                if previous.is_none() {
                    let mut revision = 1u64;
                    loop {
                        let backup = dir.join(format!("{task}.previous.{revision}"));
                        match fs::create_dir(&backup) {
                            Ok(()) => {
                                println!("  previous {task} results saved in {}", backup.display());
                                previous = Some(backup);
                                break;
                            }
                            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                                revision += 1
                            }
                            Err(e) => return Err(e.into()),
                        }
                    }
                }
                fs::rename(path, previous.as_ref().unwrap().join(name))?;
            }
        }
        run(&stage)?;
        for &name in files {
            ensure!(stage.join(name).is_file(), "missing {task} output {name}");
        }
        for &name in files {
            fs::rename(stage.join(name), dir.join(name))?;
        }
        Ok(())
    })();
    match &result {
        Ok(_) => status("complete", None)?,
        Err(e) => status("failed", Some(format!("{e:#}")))?,
    }
    // A failed writer may have left an incomplete file. Only clean up
    // this invocation's private staging files, never a previous result.
    if result.is_err() {
        for &name in files {
            let _ = fs::remove_file(stage.join(name));
        }
    }
    let _ = fs::remove_dir(stage);
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use behemoth::optimizer::conical_intersection::MacroIteration;

    /// A failed new run cannot inherit the last successful output. Test
    /// exhaustion with a large gap and a small gap with a failed minimizer.
    #[test]
    fn meci_requires_both_checks_before_publishing() -> Result<()> {
        let dir = std::env::temp_dir().join(format!("behemoth_meci_{}", std::process::id()));
        fs::create_dir(&dir)?;
        let name = "meci_geometry.xyz";
        for (i, gap, stationary, ok) in [
            (0, 0.1, true, false),
            (1, 0.0, false, false),
            (2, 1.0e-6, true, true),
        ] {
            fs::write(dir.join(name), "previous geometry")?;
            let result = ConicalIntersectionResult {
                converged: stationary && gap <= 1.0e-4,
                coordinates: vec![0.0; 3],
                gap,
                mean_energy: 0.0,
                evaluations: 1,
                ground_state_warning: false,
                macro_iterations: vec![MacroIteration {
                    sigma: 3.5,
                    gap,
                    mean_energy: 0.0,
                    inner_converged: stationary,
                }],
            };
            let run = publish(&dir, "meci", &[name], |stage| {
                require_intersection(&result, 1.0e-4)?;
                fs::write(stage.join(name), "new geometry")?;
                Ok(())
            });
            assert_eq!(run.is_ok(), ok);
            assert_eq!(dir.join(name).exists(), ok);
            let record: serde_json::Value =
                serde_json::from_slice(&fs::read(dir.join("meci_status.json"))?)?;
            assert_eq!(record["status"], if ok { "complete" } else { "failed" });
            assert_eq!(
                fs::read_to_string(dir.join(format!("meci.previous.{}", i + 1)).join(name))?,
                "previous geometry"
            );
        }
        fs::remove_dir_all(dir)?;
        Ok(())
    }

    /// Check both surfaces, and simulate a failure after writing only
    /// the first band. No partial pair may appear under the normal names.
    #[test]
    fn rerun_preserves_old_optional_outputs_and_ignores_foreign_names() -> Result<()> {
        let dir = std::env::temp_dir().join(format!("behemoth_bands_{}", std::process::id()));
        fs::create_dir(&dir)?;
        let write = |files: &[&str]| {
            publish(&dir, "spectrum", files, |stage| {
                for name in files {
                    fs::write(stage.join(name), "value")?;
                }
                Ok(())
            })
        };
        write(&["spectrum.json", "absorption_band.dat"])?;
        assert!(publish(&dir, "emission", &["absorption_band.dat"], |_| Ok(())).is_err());
        let marker = dir.join("spectrum_status.json");
        let mut v: serde_json::Value = serde_json::from_slice(&fs::read(&marker)?)?;
        fs::write(dir.join("notes"), "user")?;
        v["outputs"]
            .as_array_mut()
            .unwrap()
            .push(serde_json::json!("notes"));
        fs::write(&marker, serde_json::to_vec_pretty(&v)?)?;
        write(&["spectrum.json", "emission_profile.dat"])?;
        assert!(!dir.join("absorption_band.dat").exists());
        assert_eq!(
            fs::read_to_string(dir.join("spectrum.previous.1/absorption_band.dat"))?,
            "value"
        );
        assert_eq!(fs::read_to_string(dir.join("notes"))?, "user");
        assert!(dir.join("emission_profile.dat").is_file());
        fs::remove_dir_all(dir)?;
        Ok(())
    }

    #[test]
    fn failed_emission_publishes_neither_stale_nor_partial_bands() -> Result<()> {
        let dir = std::env::temp_dir().join(format!("behemoth_emission_{}", std::process::id()));
        fs::create_dir(&dir)?;
        let names = ["absorption_band.dat", "emission_band.dat"];
        for name in names {
            fs::write(dir.join(name), "old data")?;
        }
        assert!(require_minima(&[-30.0], &[]).is_err());
        assert!(publish(&dir, "emission", &names, |_| require_minima(&[], &[-120.0])).is_err());
        assert!(publish(&dir, "emission", &names, |stage| {
            require_minima(&[], &[])?;
            fs::write(stage.join(names[0]), "absorption")?;
            anyhow::bail!("second writer failed")
        })
        .is_err());
        for name in names {
            assert!(!dir.join(name).exists());
            assert_eq!(
                fs::read_to_string(dir.join("emission.previous.1").join(name))?,
                "old data"
            );
        }
        fs::remove_dir_all(dir)?;
        Ok(())
    }
}
