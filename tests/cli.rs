//! End-to-end checks for consumers of the installed command.
use anyhow::{ensure, Result};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

fn cli() -> Command {
    Command::new(env!("CARGO_BIN_EXE_behemoth"))
}

fn example() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/hf/water_energy.inp")
}

#[test]
fn check_does_not_start_the_solver() -> Result<()> {
    let output = cli().arg("--check").arg(example()).output()?;
    ensure!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let text = String::from_utf8(output.stdout)?;
    assert!(text.contains("Valid input"));
    assert!(!text.contains("Total energy"));
    Ok(())
}

#[test]
fn uhf_triples_reports_reference_spin_in_both_input_drivers() -> Result<()> {
    let examples = Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/coupled_cluster");
    let dir = std::env::temp_dir().join(format!("behemoth-oh-spin-{}", std::process::id()));
    fs::create_dir(&dir)?;
    let result = (|| -> Result<()> {
        fs::copy(examples.join("oh_radical.xyz"), dir.join("oh_radical.xyz"))?;
        for (reference, warn) in [("radical", true), ("rohf", false)] {
            let input = fs::read_to_string(examples.join(format!("oh_{reference}_uccsd_t.inp")))?;
            // Explicit amplitude-solver controls select the specialized CLI driver.
            let detailed = input.replace("@ccsd", "@ccsd\n  energy_tolerance = 1e-8");
            for text in [input, detailed] {
                fs::write(dir.join("oh.inp"), text)?;
                let out = cli().current_dir(&dir).arg("oh.inp").output()?;
                ensure!(
                    out.status.success(),
                    "{}",
                    String::from_utf8_lossy(&out.stderr)
                );
                let stdout = String::from_utf8(out.stdout)?;
                assert_eq!(stdout.contains("spin contamination"), warn, "{stdout}");
                if warn {
                    assert!(stdout.contains("Reference <S^2> = 0.754603"), "{stdout}");
                    assert!(stdout.contains("target = 0.750000"), "{stdout}");
                }
            }
        }
        Ok(())
    })();
    fs::remove_dir_all(&dir)?;
    result
}

#[test]
fn scf_controls_are_scoped_in_both_input_drivers() -> Result<()> {
    let dir = std::env::temp_dir().join(format!("behemoth-scf-input-{}", std::process::id()));
    fs::create_dir(&dir)?;
    let result = (|| -> Result<()> {
        let water = include_str!("../examples/hf/water_hf_direct_scf.inp");
        let (base, _) = water.split_once("@scf").unwrap();
        let run = |text: &str, check: bool| -> Result<_> {
            fs::write(dir.join("job.inp"), text)?;
            let mut cmd = cli();
            if check {
                cmd.arg("--check");
            }
            Ok(cmd.current_dir(&dir).arg("job.inp").output()?)
        };
        for key in [
            "direct_scf",
            "minus_1electron_guess",
            "minus_1electron_guess_basis",
            "scf_fallback",
            "scf_stall_detection",
            "scf_stall_window",
            "jk_basis",
            "eri_engine",
            "ecp_backend",
            "two_electron",
            "norijk",
            "guess",
            "level_shift",
        ] {
            let out = run(&format!("{base}{key} = true\n"), true)?;
            let err = String::from_utf8_lossy(&out.stderr);
            assert!(
                !out.status.success() && err.contains("@scf") && err.contains(key),
                "{err}"
            );
        }

        // An explicit guess selects the detailed driver. Verify the actual Fock build.
        let details = water.replace(
            "  max_iterations = 150",
            "  guess = sad\n  scf_fallback = false\n  scf_stall_detection = false\n  scf_stall_window = 12",
        );
        let out = run(&details, false)?;
        ensure!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        let report = String::from_utf8(out.stdout)?;
        assert!(report.contains("integral-direct, incremental"), "{report}");
        assert!(report.contains("integrals not stored"), "{report}");
        for invalid in [
            "scf_stall_window = 0",
            "scf_stall_detection = wrong",
            "scf_stall_typo = 4",
            "rijk = true",
            "jk_basis = def2-universal-jkfit",
        ] {
            let bad = details.replace("scf_stall_window = 12", invalid);
            assert!(!run(&bad, true)?.status.success(), "{invalid}");
        }
        #[cfg(feature = "libxc")]
        for job in [water, details.as_str()] {
            for method in ["RKS CAM-B3LYP", "RKS PBE0 TDDFT"] {
                let unsupported = job.replace("method = HF", &format!("method = {method}"));
                let out = run(&unsupported, true)?;
                let error = String::from_utf8_lossy(&out.stderr);
                assert!(
                    !out.status.success() && error.contains("direct_scf"),
                    "{error}"
                );
            }
        }
        let radical = include_str!("../examples/extended/nh2_rohf_cation_guess.inp");
        let out = run(radical, false)?;
        ensure!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        let report = String::from_utf8(out.stdout)?;
        assert!(report.contains("RHF on the cation"), "{report}");
        assert!(report.contains("minus-one-electron cation (def2-SVP), projected"));

        let out = cli()
            .current_dir(&dir)
            .args([
                "--check",
                "--method",
                "HF",
                "--basis",
                "def2-SVP",
                "--direct-scf",
                "--xyz",
            ])
            .arg(example().with_file_name("water.xyz"))
            .output()?;
        ensure!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        Ok(())
    })();
    fs::remove_dir_all(&dir)?;
    result
}

#[test]
fn invalid_options_exit_with_a_diagnostic() -> Result<()> {
    for flags in [
        &["--xyz", "nonexistent.xyz", "--typo"][..],
        &["--xyz", "no-file.xyz", "--nproc", "-1"],
        &["--method", "rhf", "--extra"],
        &["--xyz"],
    ] {
        let o = cli().args(flags).output()?;
        assert!(!o.status.success());
        let err = String::from_utf8(o.stderr)?;
        assert!(err.contains("behemoth: "), "{err}");
        assert!(!err.contains("panicked"), "{err}");
    }
    assert!(!cli().arg(example()).arg("--opt").output()?.status.success());
    Ok(())
}

#[test]
fn command_line_matches_input_file_and_protects_existing_results() -> Result<()> {
    let tmp = std::env::temp_dir().join(format!("behemoth-qc-test-{}", std::process::id()));
    fs::create_dir(&tmp)?;
    let xyz = tmp.join("water sample.xyz");
    fs::copy(example().with_file_name("water.xyz"), &xyz)?;
    let from_file = cli()
        .current_dir(&tmp)
        .arg(example())
        .args(["--json", "file.json"])
        .output()?;
    ensure!(
        from_file.status.success(),
        "{}",
        String::from_utf8_lossy(&from_file.stderr)
    );
    let from_cli = cli()
        .current_dir(&tmp)
        .args([
            "--xyz",
            "water sample.xyz",
            "--basis",
            "def2-SVP",
            "--method",
            "rhf",
            "--nproc",
            "2",
            "--dipole",
            "--json",
            "cli.json",
        ])
        .output()?;
    ensure!(
        from_cli.status.success(),
        "{}",
        String::from_utf8_lossy(&from_cli.stderr)
    );
    let saved = fs::read(tmp.join("file.json"))?;
    let a: serde_json::Value = serde_json::from_slice(&saved)?;
    let b: serde_json::Value = serde_json::from_slice(&fs::read(tmp.join("cli.json"))?)?;
    assert!(
        (a["energy_hartree"].as_f64().unwrap() - b["energy_hartree"].as_f64().unwrap()).abs()
            < 1e-10
    );
    assert_eq!(a["geometry"], b["geometry"]);
    let second = cli()
        .current_dir(&tmp)
        .arg(example())
        .args(["--json", "file.json"])
        .output()?;
    assert!(!second.status.success());
    assert_eq!(fs::read(tmp.join("file.json"))?, saved);
    for f in [xyz, tmp.join("cli.json"), tmp.join("file.json")] {
        fs::remove_file(f)?;
    }
    fs::remove_dir(&tmp)?;
    Ok(())
}

#[test]
fn catalogue_queries_use_embedded_data() -> Result<()> {
    for (topic, keyword) in [
        ("basis", "def2-svp"),
        ("basis", "cc-pvtz-unc"),
        ("aux", "def2-universal-jkfit"),
        ("aux", "aug-cc-pvtz-rifit"),
        ("aux", "cc-pvdz-ri-jk_mrcc"),
    ] {
        let o = cli()
            .env_remove("BEHEMOTH_MRCC_BASIS")
            .args(["--list", topic])
            .output()?;
        assert!(o.status.success());
        let menu = String::from_utf8(o.stdout)?;
        assert!(menu.lines().any(|name| name == keyword));
        assert!(!menu.contains("jk-dual_mrcc"));
    }
    assert!(!cli().args(["--list", "other"]).output()?.status.success());
    assert!(!cli()
        .args(["--list", "basis", "--opt"])
        .output()?
        .status
        .success());
    Ok(())
}

#[test]
#[cfg(feature = "libxc")]
fn local_fits_require_the_named_records_without_disabling_embedded_elements() -> Result<()> {
    let dir = std::env::temp_dir().join(format!("behemoth-local-fit-{}", std::process::id()));
    fs::create_dir(&dir)?;
    let input = dir.join("water.inp");
    let check = |fit: &str, use_local: bool| -> Result<_> {
        fs::write(
            &input,
            format!(
                "# Check an explicit fit on water.

nproc = 1
memory = 1024

method = RKS-RIJK PBE0
basis = cc-pVDZ

charge = 0
multi = 1
xyzfile = \"{}\"

@scf
  jk_basis = {fit}
end
",
                example().with_file_name("water.xyz").display()
            ),
        )?;
        let mut cmd = cli();
        if use_local {
            cmd.env("BEHEMOTH_MRCC_BASIS", &dir);
        } else {
            cmd.env_remove("BEHEMOTH_MRCC_BASIS");
        }
        Ok(cmd.current_dir(&dir).arg("--check").arg(&input).output()?)
    };
    let dual = "cc-pvtz-ri-jk-dual_mrcc";
    for configured in [false, true] {
        let output = check(dual, configured)?;
        assert!(!output.status.success());
        assert!(String::from_utf8_lossy(&output.stderr).contains("BEHEMOTH_MRCC_BASIS"));
    }
    // Synthetic one-primitive records exercise the local reader without
    // distributing any installation-dependent fitting data.
    for element in ["H", "C", "N", "O", "F", "P", "S", "Cl"] {
        fs::write(
            dir.join(element),
            format!(
                "{element}:cc-pVTZ-RI-JK-dual
synthetic
1 0 1 1 1.0 1.0
"
            ),
        )?;
    }
    assert!(check(dual, true)?.status.success());
    // An incomplete local directory has no effect on a bundled CO fit.
    fs::write(
        &input,
        "# Test the embedded correlation fit on carbon monoxide.

nproc = 1
memory = 1024

method = HF RI-MP2
basis = cc-pVDZ
auxbasis = aug-cc-pwcvdz-ri_mrcc

charge = 0
multi = 1
xyz = [
  C  0.000  0.000  0.000
  O  0.000  0.000  1.128
]
",
    )?;
    let probe = || {
        cli()
            .env("BEHEMOTH_MRCC_BASIS", &dir)
            .current_dir(&dir)
            .arg("--check")
            .arg(&input)
            .output()
    };
    assert!(probe()?.status.success());
    let lif = fs::read_to_string(&input)?
        .replace("  C  ", "  Li ")
        .replace("  O  ", "  F  ");
    fs::write(&input, lif)?;
    let output = probe()?;
    assert!(!output.status.success());
    let message = String::from_utf8(output.stderr)?;
    assert!(
        message.contains("BEHEMOTH_MRCC_BASIS") && message.contains("Li"),
        "{message}"
    );
    fs::remove_dir_all(dir)?;
    Ok(())
}

#[test]
#[cfg(feature = "libxc")]
fn functional_catalogue_includes_specialist_and_engine_recipes() -> Result<()> {
    let output = cli().args(["--list", "func"]).output()?;
    ensure!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let text = String::from_utf8(output.stdout)?;
    let menu: Vec<_> = text.lines().collect();
    let targets: Vec<_> = FUNCTIONAL_ENERGIES
        .lines()
        .skip(1)
        .map(|line| line.split_once(',').unwrap().0)
        .collect();
    assert_eq!(menu, targets, "every listed keyword needs a water energy");
    let guide = include_str!("../docs/methods/dft.md");
    for name in &menu {
        assert!(
            guide.contains(&format!("`{name}`")),
            "missing {name} in the DFT guide"
        );
    }
    assert!(menu
        .windows(2)
        .all(|p| p[0].to_ascii_lowercase() < p[1].to_ascii_lowercase()));
    for item in behemoth::engine::Method::named_functionals()
        .into_iter()
        .chain([
            "svwn5-legacy",
            "spw92-lda",
            "spw92-legacy",
            "pbe-legacy",
            "pbe50",
            "m08-so",
            "wb2gp-plyp",
        ])
    {
        assert!(menu.contains(&item), "missing {item}");
    }
    let detail = cli().args(["--list", "xc"]).output()?;
    assert!(detail.status.success());
    let detail = String::from_utf8(detail.stdout)?;
    assert!(detail.contains("Double hybrids") && detail.contains("pbe0"));
    Ok(())
}

#[cfg(feature = "libxc")]
const FUNCTIONAL_ENERGIES: &str = include_str!("../validation/molecular/functional_energies.csv");

/// Run every spelling through the installed command, including the native
/// functionals that cannot be constructed with the high-level Rust API.
#[test]
#[cfg(feature = "libxc")]
#[ignore = "one water single point per named functional spelling"]
fn functional_catalogue_water_energies() -> Result<()> {
    let dir = std::env::temp_dir().join(format!("behemoth-catalogue-{}", std::process::id()));
    fs::create_dir(&dir)?;
    for row in FUNCTIONAL_ENERGIES.lines().skip(1) {
        let fields: Vec<_> = row.split(',').collect();
        let [name, basis, reference] = fields.as_slice() else {
            anyhow::bail!("malformed functional reference {row}");
        };
        let mut job = cli();
        job.current_dir(&dir)
            .arg("--xyz")
            .arg(example().with_file_name("water.xyz"))
            .args(["--nproc", "2"]);
        if *name == "hf-3c" {
            job.args(["--method", "hf-3c"]);
        } else {
            job.args(["--method", "rks", "--functional", name]);
        }
        if *basis != "composite" {
            job.args(["--basis", basis]);
        }
        let output = job.output()?;
        ensure!(
            output.status.success(),
            "{name} failed. {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let stdout = String::from_utf8(output.stdout)?;
        let energy = stdout
            .lines()
            .rev()
            .find_map(|line| {
                let (field, value) = line.split_once(':')?;
                if matches!(field.trim(), "Total energy" | "Total energy (all terms)") {
                    value.split_whitespace().next()?.parse::<f64>().ok()
                } else {
                    None
                }
            })
            .ok_or_else(|| anyhow::anyhow!("missing total energy for {name}"))?;
        let error = energy - reference.parse::<f64>()?;
        ensure!(
            error.abs() < 1e-8,
            "{name} water energy deviates by {error:.3e} Eh"
        );
    }
    fs::remove_dir_all(dir)?;
    Ok(())
}

#[test]
fn an_existing_trajectory_stops_optimization_before_electronic_work() -> Result<()> {
    let dir = std::env::temp_dir().join(format!("behemoth-qc-output-test-{}", std::process::id()));
    fs::create_dir(&dir)?;
    let trajectory = dir.join("optimization_trajectory.xyz");
    fs::write(&trajectory, "older coordinates")?;
    let out = cli()
        .current_dir(&dir)
        .arg(example().with_file_name("water_opt.inp"))
        .output()?;
    assert!(!out.status.success());
    assert!(String::from_utf8(out.stderr)?.contains("optimization_trajectory.xyz"));
    assert!(out.stdout.is_empty());
    assert_eq!(fs::read_to_string(&trajectory)?, "older coordinates");
    assert!(!dir.join("optimized_geometry.xyz").exists());
    fs::remove_file(trajectory)?;
    fs::remove_dir(dir)?;
    Ok(())
}
