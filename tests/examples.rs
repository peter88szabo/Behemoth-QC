//! Treat the shipped calculation inputs as part of the user interface.
//! Fast checks run by default. The opt-in numerical test also solves each job.

#[cfg(feature = "libxc")]
use anyhow::Context;
use anyhow::{ensure, Result};
use behemoth::engine::Calculation;
use std::collections::BTreeSet;
use std::fs;
#[cfg(feature = "libxc")]
use std::path::Component;
use std::path::{Path, PathBuf};

fn inspect(
    directory: &Path,
    jobs: &mut Vec<PathBuf>,
    geometries: &mut BTreeSet<PathBuf>,
) -> Result<()> {
    for entry in fs::read_dir(directory)? {
        let entry = entry?;
        let path = entry.path();
        let kind = entry.file_type()?;
        if kind.is_dir() {
            inspect(&path, jobs, geometries)?;
            continue;
        }
        ensure!(kind.is_file(), "not a regular input {}", path.display());
        match path.extension().and_then(|v| v.to_str()) {
            Some("inp") => jobs.push(path),
            Some("json") if path.ends_with("transport/resonant_level.json") => {
                let _: behemoth::transport::input::TransportInput =
                    serde_json::from_slice(&fs::read(path)?)?;
            }
            Some("xyz") => {
                geometries.insert(path);
            }
            _ => anyhow::bail!("unexpected file in examples {}", path.display()),
        }
    }
    Ok(())
}

#[test]
#[cfg(feature = "libxc")]
fn all_example_inputs_are_self_contained_and_valid() -> Result<()> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("examples");
    let mut jobs = Vec::new();
    let mut coordinates = BTreeSet::new();
    let mut used = BTreeSet::new();
    inspect(&dir, &mut jobs, &mut coordinates)?;
    ensure!(!jobs.is_empty(), "missing calculation examples");
    jobs.sort();
    for input in &jobs {
        let text = fs::read_to_string(input)?;
        for line in text.lines() {
            let Some((key, value)) = line.split_once('=') else {
                continue;
            };
            if !["xyzfile", "excited_guess"]
                .iter()
                .any(|name| key.trim().eq_ignore_ascii_case(name))
            {
                continue;
            }
            let name = Path::new(value.trim().trim_matches('"'));
            let mut parts = name.components();
            ensure!(
                matches!(parts.next(), Some(Component::Normal(_))) && parts.next().is_none(),
                "XYZ must be a sibling of {}",
                input.display()
            );
            let xyz = input.with_file_name(name);
            ensure!(
                coordinates.contains(&xyz),
                "{} is missing {}",
                input.display(),
                xyz.display()
            );
            used.insert(xyz);
        }
        if uses_text_driver(input) {
            run_native_file(input, true)?;
        } else {
            let job = Calculation::from_file(input)?;
            job.validate()
                .with_context(|| input.display().to_string())?;
        }
    }
    assert_eq!(coordinates, used, "unused coordinate files");
    Ok(())
}

#[test]
#[cfg(feature = "libxc")]
fn method_guides_contain_runnable_examples() -> Result<()> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    // Follow the reader's route. Rows such as CIS / TDHF link twice to one
    // page. Check each link but run the page's examples only once.
    let (_, methods) = include_str!("../README.md")
        .split_once("\n## Methods\n")
        .context("missing methods section")?;
    let mut pages = BTreeSet::new();
    for row in methods.split("\n## ").next().unwrap().lines() {
        let Some(cell) = row.strip_prefix("| ").and_then(|s| s.split('|').next()) else {
            continue;
        };
        if cell.trim() == "Method" {
            continue;
        }
        ensure!(cell.starts_with('['), "unlinked method {cell}");
        for link in cell.split("](").skip(1) {
            let (target, _) = link.split_once(')').context("invalid method link")?;
            ensure!(
                target.starts_with("docs/methods/"),
                "expected a guide for {cell}"
            );
            pages.insert(root.join(target));
        }
    }
    ensure!(!pages.is_empty(), "missing method guides");
    let tmp = std::env::temp_dir().join(format!("behemoth-guides-{}", std::process::id()));
    fs::create_dir(&tmp)?;
    let result = (|| -> Result<()> {
        for path in pages {
            let guide = fs::read_to_string(&path).with_context(|| path.display().to_string())?;
            ensure!(
                guide
                    .lines()
                    .take(5)
                    .any(|s| s.contains("](../../examples/")),
                "missing example link at the top of {}",
                path.display()
            );
            let (_, references) = guide
                .split_once("\n## References\n")
                .with_context(|| format!("missing References in {}", path.display()))?;
            ensure!(
                references.contains("](https://doi.org/10.") && !references.contains("\n## "),
                "expected linked papers in the last section of {}",
                path.display()
            );
            let name = path.file_name().unwrap().to_string_lossy();
            ensure!(
                include_str!("../docs/validation.md")
                    .contains(&format!("](methods/{name}#references)")),
                "missing validation report link to {name} references"
            );
            let mut count = 0;
            for block in guide.split("```text\n").skip(1) {
                let (job, _) = block.split_once("\n```").context("unclosed example")?;
                let name = path.with_extension("inp");
                let input = tmp.join(name.file_name().unwrap());
                fs::write(&input, job)?;
                count += 1;
                run_native_file(&input, true)
                    .with_context(|| format!("{} example {count}", path.display()))?;
            }
            ensure!(
                (1..=2).contains(&count),
                "expected one or two examples in {}",
                path.display()
            );
        }
        Ok(())
    })();
    fs::remove_dir_all(&tmp)?;
    result
}

#[test]
#[cfg(feature = "libxc")]
fn scf_guide_is_linked_and_its_inputs_are_valid() -> Result<()> {
    let (_, ground) = include_str!("../README.md")
        .split_once("### Ground-state methods")
        .context("missing ground-state table")?;
    let (ground, _) = ground
        .split_once("### Excited-state methods")
        .context("missing excited-state table")?;
    ensure!(
        ground
            .rsplit_once('|')
            .is_some_and(|(_, text)| text.contains("](docs/scf.md)")),
        "link the SCF guide between the two method tables"
    );

    let dir = std::env::temp_dir().join(format!("behemoth-scf-guide-{}", std::process::id()));
    fs::create_dir(&dir)?;
    let result = (|| -> Result<()> {
        // Only complete jobs are marked as text. The ini blocks are fragments.
        let mut count = 0;
        for block in include_str!("../docs/scf.md").split("```text\n").skip(1) {
            let (job, _) = block.split_once("\n```").context("unclosed SCF input")?;
            count += 1;
            let file = dir.join(format!("scf-guide-{count}.inp"));
            fs::write(&file, job)?;
            run_native_file(&file, true)?;
        }
        ensure!(count > 0, "missing worked SCF examples");
        Ok(())
    })();
    fs::remove_dir_all(&dir)?;
    result
}

#[test]
fn xyzfile_paths_resolve_next_to_the_input() -> Result<()> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/hf");
    let job = Calculation::from_file(dir.join("water_energy.inp"))?;
    job.validate()?;
    assert_eq!(job.multiplicity, 1);
    assert_eq!(
        job.xyz
            .lines()
            .filter(|l| l.trim().starts_with('H'))
            .count(),
        2
    );
    assert!(Calculation::from_text(
        "method = HF
basis = def2-SVP
xyzfile = missing.xyz
",
        dir.join("absent.inp")
    )
    .is_err());
    Ok(())
}

#[test]
fn stale_input_is_rejected_instead_of_changing_the_calculation() -> Result<()> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/hf");
    let path = dir.join("water_energy.inp");
    let example = fs::read_to_string(&path)?;
    for s in [
        example.replace("def2-SVP", "unknown-basis-123"),
        example.replace("HF", "no-such-method"),
        example.replace("Energy Dipole", "Energy Nonsense"),
        example.replace("multi = 1", "multi = 2"),
        format!(
            "{example}
foo = 44
"
        ),
        format!(
            "{example}
@unknown
value = true
@end
"
        ),
    ] {
        ensure!(
            Calculation::from_text(&s, &path)
                .and_then(|j| j.validate())
                .is_err(),
            "a stale setting was silently ignored in {s}"
        );
    }
    Ok(())
}

#[test]
#[cfg(feature = "libxc")]
fn request_for_unsupported_density_update_fails_preflight() -> Result<()> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/dft");
    for name in [
        "isoprene_oh_uks_b3lyp_gradient",
        "isoprene_oh_uks_pbe_gradient",
        "double_hybrid/b2gpplyp_nh2",
    ] {
        let path = root.join(format!("{name}.inp"));
        let text = fs::read_to_string(&path)?.replace("NoRIJK", "RIJK");
        let bad = Calculation::from_text(&text, &path)?;
        ensure!(
            bad.validate().is_err(),
            "unsupported fit in {name} passed preflight"
        );
    }
    Ok(())
}

/// Optional end-to-end pass. An input may still parse after an update but
/// fail at integration, SCF convergence or a method-specific derivative.
#[test]
#[cfg(feature = "libxc")]
#[ignore = "runs every example, including geometry searches and force constants"]
fn run_shipped_inputs() -> Result<()> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("examples");
    let mut inputs = Vec::new();
    inspect(&dir, &mut inputs, &mut BTreeSet::new())?;
    ensure!(!inputs.is_empty(), "missing calculation examples");
    inputs.sort();
    for (number, path) in inputs.iter().enumerate() {
        let rel = path.strip_prefix(&dir)?;
        eprintln!("{}/{}  {}", number + 1, inputs.len(), rel.display());
        if uses_text_driver(path) {
            run_native_file(path, false)?;
        } else {
            let job = Calculation::from_file(path)?;
            verify_job(&job).with_context(|| rel.display().to_string())?;
        }
    }
    Ok(())
}

#[cfg(feature = "libxc")]
fn uses_text_driver(path: &Path) -> bool {
    matches!(
        path.parent()
            .and_then(Path::file_name)
            .and_then(|p| p.to_str()),
        Some(
            "multireference"
                | "gw"
                | "extended"
                | "excited_states"
                | "dynamics"
                | "workflows"
                | "transport"
        )
    )
}

/// Use the executable for input families with their own native control
/// blocks and output files. Never write results next to the shipped inputs.
#[cfg(feature = "libxc")]
fn run_native_file(path: &Path, check: bool) -> Result<()> {
    let dir = std::env::temp_dir().join(format!(
        "behemoth-example-{}-{}",
        std::process::id(),
        path.file_stem().unwrap().to_string_lossy()
    ));
    fs::create_dir(&dir)?;
    let result = (|| -> Result<()> {
        let mut cmd = std::process::Command::new(env!("CARGO_BIN_EXE_behemoth"));
        cmd.current_dir(&dir);
        if check {
            cmd.arg("--check");
        }
        let result = cmd.arg(path.canonicalize()?).output()?;
        ensure!(
            result.status.success(),
            "{} failed ({})\n{}\n{}",
            path.display(),
            result.status,
            String::from_utf8_lossy(&result.stdout),
            String::from_utf8_lossy(&result.stderr)
        );
        if check {
            ensure!(
                String::from_utf8_lossy(&result.stdout).contains("Valid input"),
                "missing validation for {}",
                path.display()
            );
            ensure!(
                fs::read_dir(&dir)?.next().is_none(),
                "--check created calculation files"
            );
        }
        Ok(())
    })();
    fs::remove_dir_all(&dir)?;
    result
}

#[cfg(feature = "libxc")]
fn verify_job(job: &Calculation) -> Result<()> {
    use behemoth::engine::Task;
    let r = job.run()?;
    ensure!(r.task == job.task, "returned a different property");
    ensure!(
        r.energy_hartree.is_finite() && r.electrons > 0,
        "invalid energy or electron count"
    );
    let n = r.geometry.symbols.len();
    let coordinates = &r.geometry.coordinates_bohr;
    ensure!(
        n > 0 && coordinates.len() == n && coordinates.iter().flatten().all(|v| v.is_finite()),
        "invalid geometry"
    );
    if job.control.dipole {
        ensure!(
            r.dipole_au
                .context("missing dipole")?
                .iter()
                .all(|v| v.is_finite()),
            "invalid dipole"
        );
    }
    if job.control.relax.is_some()
        || matches!(job.task, Task::Optimize | Task::TransitionState | Task::Irc)
    {
        ensure!(!r.trajectory.is_empty(), "missing geometry history");
    }
    if matches!(
        job.task,
        Task::Gradient | Task::Optimize | Task::TransitionState
    ) {
        let g = r
            .gradient_hartree_per_bohr
            .as_ref()
            .context("missing gradient")?;
        ensure!(
            g.len() == n && g.iter().flatten().all(|v| v.is_finite()),
            "invalid gradient"
        );
    }
    if matches!(job.task, Task::Hessian | Task::Frequencies) {
        let h = r
            .hessian_hartree_per_bohr2
            .as_ref()
            .context("missing Hessian")?;
        ensure!(
            h.len() == 3 * n && h.iter().all(|row| row.len() == 3 * n),
            "wrong Hessian shape"
        );
        for (i, row) in h.iter().enumerate() {
            for (j, &x) in row.iter().enumerate() {
                ensure!(
                    x.is_finite() && (x - h[j][i]).abs() < 1e-5,
                    "invalid or asymmetric force constants at ({i},{j})"
                );
            }
        }
        if job.task == Task::Frequencies {
            let v = r.vibrations.as_ref().context("missing vibrations")?;
            let k = v.frequencies_cm1.len();
            ensure!(
                [5, 6].contains(&(3 * n).saturating_sub(k))
                    && v.frequencies_cm1.iter().all(|x| x.is_finite())
                    && v.zero_point_hartree.is_finite(),
                "invalid projected modes"
            );
            if job.control.thermochemistry {
                let t = v
                    .thermochemistry
                    .as_ref()
                    .context("missing thermal corrections")?;
                ensure!(
                    t.enthalpy_correction_hartree.is_finite()
                        && t.gibbs_correction_hartree.is_finite(),
                    "invalid thermal corrections"
                );
            }
        }
    }
    if job.task.is_spectroscopy() {
        use behemoth::engine::{BandSolver, VibrationalAnalysis};
        let s = r.spectroscopy.as_ref().context("missing spectra")?;
        let opts = job.spectroscopy_options();
        let d = s.ground.frequencies_cm1.len();
        if opts.static_raman {
            ensure!(
                d > 0 && s.static_raman.len() == d,
                "missing static Raman activities"
            );
        }
        if job.task != Task::Raman {
            ensure!(
                s.excited.is_some()
                    && s.vertical_emission_ev.is_some_and(f64::is_finite)
                    && s.adiabatic_ev.is_some_and(f64::is_finite),
                "missing electronic transitions"
            );
            ensure!(
                s.zero_zero_ev.is_some() == (opts.vibrations != VibrationalAnalysis::Off),
                "wrong vibrational analysis"
            );
        }
        if opts.vibrations == VibrationalAnalysis::Bands {
            ensure!(
                d > 0
                    && s.duschinsky
                        .as_ref()
                        .is_some_and(|x| (0.0..=1.00000001).contains(&x.origin_fc)),
                "invalid FC overlap"
            );
            for b in [&s.absorption, &s.emission] {
                let band = b.as_ref().context("missing optical band")?;
                ensure!(
                    band.sum.is_some() == (opts.solver != BandSolver::Correlation),
                    "missing stick sum"
                );
                ensure!(
                    band.profile.is_some() == (opts.solver != BandSolver::Sticks),
                    "missing thermal profile"
                );
                ensure!(
                    band.derivatives_au.is_some() == opts.herzberg_teller,
                    "wrong optical model"
                );
            }
            ensure!(
                s.intermediate_coverage.is_some() == !opts.laser_ev.is_empty(),
                "wrong Raman model"
            );
        }
    }
    if let Some(request) = &job.excitations {
        ensure!(!r.excitations.is_empty(), "missing spectrum");
        if request.target.is_none() {
            ensure!(
                r.excitations.len() == request.roots,
                "missing requested electronic roots"
            );
        }
        for state in &r.excitations {
            ensure!(
                state.energy_ev.is_finite() && state.oscillator_strength.is_finite(),
                "invalid excitation {}",
                state.root
            );
        }
        // An overlap-followed state can change its ordinal between minima.
        let wanted = if job.task.is_spectroscopy() && job.spectroscopy_options().follow_overlap {
            Some(r.target_root.context("missing final root label")?)
        } else {
            request.target
        };
        if let Some(root) = wanted {
            let x = r
                .excitations
                .iter()
                .find(|x| x.root == root)
                .context("missing requested root")?;
            let e0 = r
                .reference_energy_hartree
                .context("missing reference energy")?;
            ensure!(
                (r.energy_hartree - e0 - x.energy_hartree).abs() < 1e-9,
                "inconsistent excited-state energy"
            );
        }
    }
    Ok(())
}

/// A usable example teaches input syntax as well as a method. Check the
/// order of the sections independently of the order-insensitive parser.
#[test]
fn examples_start_with_a_description_and_group_related_fields() -> Result<()> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("examples");
    let mut inputs = Vec::new();
    inspect(&dir, &mut inputs, &mut BTreeSet::new())?;
    for path in inputs {
        let text = fs::read_to_string(&path)?;
        let sections: Vec<_> = text.trim().split("\n\n").collect();
        let correct = sections.len() >= 4
            && sections[0]
                .lines()
                .all(|l| l.starts_with("# ") && !l[2..].trim().is_empty())
            && sections[1].lines().count() == 2
            && sections[1].starts_with("nproc = ")
            && sections[1].contains("\nmemory = ")
            && sections[2].starts_with("method = ")
            && sections[3].starts_with("charge = ")
            && sections[3]
                .lines()
                .nth(1)
                .is_some_and(|s| s.starts_with("multi = "))
            && sections[3]
                .lines()
                .nth(2)
                .is_some_and(|s| s.starts_with("xyz"))
            && sections[4..].iter().all(|s| {
                !s.starts_with('@')
                    || (s.ends_with("\nend")
                        && s.lines().skip(1).all(|l| l == "end" || l.starts_with("  ")))
            })
            && !sections[4..].iter().any(|s| {
                s.lines()
                    .any(|l| l.starts_with("todo = ") || l.starts_with("basis = "))
            });
        ensure!(
            correct,
            "check the description and section order in {}",
            path.display()
        );
    }
    Ok(())
}

/// For a single level with wide-band contacts, T(0) = 4 ΓL ΓR / (ΓL + ΓR)².
/// Both lead broadenings are given in eV. This also checks the separately
/// installed JSON entry point, its units and the sign of the bias.
#[test]
fn resonant_level_recovers_the_analytic_transmission() -> Result<()> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/transport/resonant_level.json");
    let result = std::process::Command::new(env!("CARGO_BIN_EXE_behemoth-negf"))
        .arg(path)
        .output()?;
    ensure!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let out: serde_json::Value = serde_json::from_slice(&result.stdout)?;
    let table = out["spectra"].as_array().expect("spectrum");
    assert_eq!(table.len(), 3);
    for v in table {
        let energy = v["energy"].as_f64().unwrap();
        let exact = 0.08 * 0.02 / (energy.powi(2) + 0.05_f64.powi(2));
        for key in ["transmission_per_spin", "reverse_transmission_per_spin"] {
            assert!((v[key].as_f64().unwrap() - exact).abs() < 1e-12);
        }
    }
    assert!(out["current_microampere"].as_f64().unwrap() > 0.);
    Ok(())
}
