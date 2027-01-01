//! Small, deterministic public jobs. Inspect measured quantities as well as
//! input keywords, file protections and energy bookkeeping.
use anyhow::Result;
use behemoth::engine::Calculation;
use std::path::PathBuf;
use std::process::Command;

fn input(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("examples/spectroscopy")
        .join(name)
}

#[test]
fn raman_does_not_replace_an_input_or_json_file() -> Result<()> {
    let dir = std::env::temp_dir().join(format!("behemoth-qc-raman-{}", std::process::id()));
    std::fs::create_dir(&dir)?;
    let run = |json: &str| {
        Command::new(env!("CARGO_BIN_EXE_behemoth"))
            .current_dir(&dir)
            .arg("--json")
            .arg(json)
            .arg(input("water_static_raman.inp"))
            .output()
    };
    let clash = run("raman.dat")?;
    assert!(!clash.status.success());
    assert!(String::from_utf8_lossy(&clash.stderr).contains("JSON would replace"));
    assert_eq!(std::fs::read_dir(&dir)?.count(), 0);
    let path = dir.join("raman.dat");
    std::fs::write(&path, "previous job")?;
    let existing = run("other.json")?;
    assert!(!existing.status.success());
    assert!(String::from_utf8_lossy(&existing.stderr).contains("already exists"));
    assert_eq!(std::fs::read_to_string(&path)?, "previous job");
    assert_eq!(std::fs::read_dir(&dir)?.count(), 1);
    std::fs::remove_file(path)?;
    std::fs::remove_dir(dir)?;
    Ok(())
}

#[test]
fn water_static_raman_uses_one_ground_well() -> Result<()> {
    let job = Calculation::from_file(input("water_static_raman.inp"))?;
    let out = job.run()?;
    let s = out.spectroscopy.unwrap();
    assert_eq!(s.ground.hessian_kind.as_deref(), Some("analytical"));
    assert!(s.ground.optimized && s.excited.is_none() && s.absorption.is_none());
    assert!(s.zero_zero_ev.is_none() && s.resonance_raman.is_empty());
    assert_eq!(s.static_raman.len(), 3);
    for (m, f) in s.static_raman.iter().zip(s.ground.frequencies_cm1) {
        assert_eq!(m.frequency_cm1, f);
        assert!(
            m.activity_angstrom4_amu > 0.0 && (0.0..=0.7500001).contains(&m.depolarisation_ratio)
        );
        for i in 0..3 {
            for j in 0..i {
                assert!(
                    (m.polarizability_derivative[i][j] - m.polarizability_derivative[j][i]).abs()
                        < 1e-10
                );
            }
        }
    }
    Ok(())
}

#[cfg(feature = "libxc")]
mod optical {
    use super::*;
    use behemoth::engine::{BandSolver, SpinChannel, Task, VibrationalAnalysis};

    fn check_replay(result: &behemoth::engine::CalculationResult, quanta: usize) -> Result<()> {
        use behemoth::engine::VibronicReplay;
        let dir = std::env::temp_dir().join(format!(
            "behemoth-live-bands-{}-{quanta}",
            std::process::id()
        ));
        std::fs::create_dir(&dir)?;
        std::fs::write(dir.join("job.json"), serde_json::to_vec(result)?)?;
        let control = dir.join("bands.vibronic.toml");
        std::fs::write(
            &control,
            format!(
                "archive = 'job.json'
directory = 'output'
max_quanta = {quanta}
"
            ),
        )?;
        let replay = VibronicReplay::from_file(&control)?.run()?;
        assert!(!dir.join("output").exists());
        std::fs::remove_dir_all(&dir)?;
        let live = result.spectroscopy.as_ref().unwrap();
        assert_eq!(Some(replay.channel), live.channel);
        for (saved, fresh) in [
            (&replay.absorption, live.absorption.as_ref().unwrap()),
            (&replay.emission, live.emission.as_ref().unwrap()),
        ] {
            assert_eq!(saved.sticks.len(), fresh.sticks.len());
            for (a, b) in saved.sticks.iter().zip(&fresh.sticks) {
                assert_eq!(a.final_quanta, b.final_quanta);
                assert!((a.optical.energy - b.optical.energy).abs() < 1e-12);
                assert!((a.optical.fc - b.optical.fc).abs() < 1e-12);
                assert!(
                    (a.optical.strength - b.optical.strength).abs()
                        < 1e-11 * b.optical.strength.abs().max(1.)
                );
            }
        }
        Ok(())
    }

    #[test]
    fn triplet_surface_workflows_select_only_requested_derivatives() -> Result<()> {
        let path = input("lih_adiabatic.inp");
        let text = std::fs::read_to_string(&path)?.replace("spin = singlet", "spin = triplet");
        for response in ["TDDFT", "TDDFT-TDA"] {
            let electronic = text.replace("TDDFT-TDA", response);
            let job = Calculation::from_text(&electronic, &path)?;
            job.validate()?;
            assert!(job
                .derivative_plan()?
                .iter()
                .all(|l| !l.contains("Hessian")));
            let zpe = electronic.replace(
                "@adiabatic",
                "@adiabatic
  vibrations = zpe",
            );
            let bands = electronic.replace("todo = Adiabatic", "todo = Vibronic");
            for deck in [&zpe, &bands] {
                let job = Calculation::from_text(deck, &path)?;
                job.validate()?;
                let plan = job.derivative_plan()?.join(" ");
                assert!(
                    plan.contains("Ground-state Hessian    analytical"),
                    "{plan}"
                );
                assert!(
                    plan.contains("Excited-state Hessian    analytical"),
                    "{plan}"
                );
                assert!(!plan.contains("Transition dipole derivatives"));
            }
            for option in [
                "herzberg_teller = on",
                "solver = correlation",
                "static_raman = on",
            ] {
                let bad = format!(
                    "{bands}
@vibronic
  {option}
end"
                );
                assert!(Calculation::from_text(&bad, &path)
                    .and_then(|j| j.validate())
                    .is_err());
            }
        }
        Ok(())
    }

    #[test]
    fn hno_triplet_has_fc_probabilities_and_zero_electric_strength() -> Result<()> {
        let job = Calculation::from_file(input("hno_triplet_tda.inp"))?;
        let result = job.run()?;
        check_replay(&result, job.spectroscopy_options().max_quanta)?;
        let s = result.spectroscopy.unwrap();
        assert_eq!(s.channel, Some(SpinChannel::Triplet));
        let upper = s.excited.unwrap();
        for endpoint in [&s.ground, &upper] {
            assert_eq!(endpoint.hessian_kind.as_deref(), Some("analytical"));
            assert_eq!(endpoint.frequencies_cm1.len(), 3);
        }
        let zpe = upper.zero_point_hartree.unwrap() - s.ground.zero_point_hartree.unwrap();
        let gap = s.zero_zero_ev.unwrap();
        assert!((gap - s.adiabatic_ev.unwrap() - 27.211_386_245_988 * zpe).abs() < 1e-10);
        assert!((gap - 0.26049).abs() < 0.001);
        let origin = s.duschinsky.unwrap().origin_fc;
        assert!((origin - 0.35835).abs() < 0.004);
        for band in [s.absorption.unwrap(), s.emission.unwrap()] {
            assert!(band.derivatives_au.is_none());
            assert!((band.sticks[0].optical.fc - origin).abs() < 1e-12);
            assert!(band.sticks.iter().all(|line| line.optical.strength == 0.0));
            assert_eq!(band.sum.unwrap().observable, 0.0);
        }
        Ok(())
    }

    #[test]
    fn reject_unsupported_physics_and_unbounded_ladders_before_scf() -> Result<()> {
        let path = input("lih_bands.inp");
        let text = std::fs::read_to_string(&path)?;
        let bad = [
            text.replace("PBE0", "B2PLYP"),
            text.replace("singlet", "triplet"), // This deck requests electric HT terms.
            text.replace("Vibronic", "Energy"),
            text.replace("Vibronic", "Raman"),
            text.replace("Vibronic", "ResonanceRaman"),
            text.replace("excited = optimize", "excited = input"),
            text.replace("follow = overlap", "root = 2"),
            text.replace("max_states = 2000", "max_states = 8"),
            text.replace("max_quanta = 8", "max_quanta = 513"),
            text.replace("max_quanta = 8", "solver = correlation"),
            text.replace("max_quanta = 8", "step_bohr = 0"),
            text.replace("max_quanta = 8", "temperature_k = 300"),
            text.replace("max_quanta = 8", "hwhm_ev = 0.1"),
            text.replace("max_quanta = 8", "laser_ev = 2.5"),
            text.replace("max_quanta = 8", "field_au = 0.1"),
            text.replace(
                "max_quanta = 8",
                "laser_ev = 3.2
 hwhm_ev = -0.02",
            ),
            text.replace("max_quanta = 8", "unknown_setting = true"),
            text.replace(
                "H    0.0000  0.0000  1.6000",
                "\
C 0 0 1.1
H 0 1 1.3",
            )
            .replace("max_states = 2000", "max_states = 20"),
        ];
        for (case, t) in bad.iter().enumerate() {
            assert!(
                Calculation::from_text(t, &path)
                    .and_then(|j| j.validate())
                    .is_err(),
                "unexpectedly valid case {case}"
            );
        }
        let j = Calculation::from_file(input("lih_resonance_raman.inp"))?;
        j.validate()?;
        let o = j.spectroscopy_options();
        assert_eq!(o.solver, BandSolver::Both);
        assert_eq!(o.vibrations, VibrationalAnalysis::Bands);
        assert_eq!(o.laser_ev, [3.4, 3.55, 3.70]);
        Ok(())
    }

    #[test]
    fn adiabatic_is_electronic_unless_vibrations_are_requested() -> Result<()> {
        let path = input("lih_adiabatic.inp");
        let job = Calculation::from_file(&path)?;
        let r = job.run()?;
        let s = r.spectroscopy.unwrap();
        assert!(s.ground.frequencies_cm1.is_empty() && s.ground.zero_point_hartree.is_none());
        assert!(s.excited.as_ref().unwrap().hessian_kind.is_none());
        assert!(s.absorption.is_none() && s.zero_zero_ev.is_none());
        let delta = s.adiabatic_ev.unwrap();
        assert!((delta - 3.59345671).abs() < 2e-5);
        assert!(
            (s.vertical_absorption_ev.unwrap() - delta - s.excited_relaxation_ev.unwrap()).abs()
                < 1e-9
        );
        assert!(
            (delta - s.vertical_emission_ev.unwrap() - s.ground_deformation_ev.unwrap()).abs()
                < 1e-9
        );
        let text = std::fs::read_to_string(&path)?.replace(
            "@adiabatic",
            "@adiabatic
 vibrations = zpe",
        );
        let z = Calculation::from_text(&text, &path)?;
        z.validate()?;
        assert_eq!(
            z.spectroscopy_options().vibrations,
            VibrationalAnalysis::ZeroPoint
        );
        Ok(())
    }

    #[test]
    fn lih_reports_both_ladders_with_signed_interference() -> Result<()> {
        let job = Calculation::from_file(input("lih_bands.inp"))?;
        let r = job.run()?;
        check_replay(&r, job.spectroscopy_options().max_quanta)?;
        assert_eq!(r.task, Task::Vibronic);
        let s = r.spectroscopy.unwrap();
        let gap = s.zero_zero_ev.unwrap();
        let excited = s.excited.as_ref().unwrap();
        assert_eq!(s.ground.hessian_kind.as_deref(), Some("analytical"));
        assert_eq!(excited.hessian_kind.as_deref(), Some("analytical"));
        let zpe = excited.zero_point_hartree.unwrap() - s.ground.zero_point_hartree.unwrap();
        assert!((gap - s.adiabatic_ev.unwrap() - 27.211_386_245_988 * zpe).abs() < 1e-10);
        assert!((gap - 3.553315285).abs() < 8e-5);
        let d = s.duschinsky.as_ref().unwrap();
        assert_eq!(d.displacement.len(), 1);
        assert!((d.origin_fc - 0.3943154).abs() < 3e-4);
        assert!((d.matrix[0][0].abs() - 1.).abs() < 1e-7);
        let absorption = s.absorption.unwrap();
        let emission = s.emission.unwrap();
        assert!((absorption.sum.as_ref().unwrap().observable - 0.069482105).abs() < 1e-5);
        assert!((emission.sum.as_ref().unwrap().observable / 45_144_284.6 - 1.).abs() < 5e-4);
        for (b, sign) in [(&absorption, 1.), (&emission, -1.)] {
            assert!(b.derivatives_au.is_some() && b.profile.is_none());
            assert_eq!(b.sticks.len(), 9);
            assert!((b.sticks[0].optical.fc - d.origin_fc).abs() < 1e-12);
            assert!((b.sticks[0].optical.energy * 27.211_386_245_988 - gap).abs() < 1e-10);
            for (i, line) in b.sticks.iter().enumerate() {
                assert_eq!(line.final_quanta, vec![1; i]);
                let l = &line.optical;
                assert!((l.condon + l.ht + l.interference - l.strength).abs() < 1e-12);
                if i > 0 {
                    assert!(sign * (l.energy - b.sticks[i - 1].optical.energy) > 0.)
                }
            }
        }
        assert!(absorption.sticks[0].optical.interference > 0.04);
        assert!(absorption.sticks[1].optical.interference < -0.005);
        Ok(())
    }
}

#[test]
fn analytical_ground_hessian_is_the_default_and_numfreq_overrides_it() -> Result<()> {
    let path = input("water_static_raman.inp");
    let base = std::fs::read_to_string(&path)?;
    // The control block follows the inline coordinates.
    let plain = base.split_once("@adiabatic").unwrap().0;
    for (task, kind) in [
        ("Freq", "analytical"),
        ("NumFreq", "numerical"),
        ("Hessian", "analytical"),
        ("NumHessian", "numerical"),
    ] {
        let job = Calculation::from_text(
            &plain.replace("todo = Raman", &format!("todo = {task}")),
            &path,
        )?;
        let plan = job.derivative_plan()?;
        assert!(plan[0].contains(kind), "{task}: {plan:?}");
        let r = job.run()?;
        assert_eq!(r.hessian_kind.as_deref(), Some(kind));
    }
    Ok(())
}

#[test]
#[cfg(feature = "libxc")]
fn preflight_resolves_analytical_spectroscopy_and_numerical_override() -> Result<()> {
    let path = input("lih_bands.inp");
    let out = Command::new(env!("CARGO_BIN_EXE_behemoth"))
        .arg("--check")
        .arg(&path)
        .output()?;
    assert!(out.status.success());
    let text = String::from_utf8(out.stdout)?;
    assert!(text.contains("Ground-state Hessian    analytical"));
    assert!(text.contains("Excited-state Hessian    analytical"));
    assert!(text.contains("Transition dipole derivatives    analytical"));
    assert!(!text.contains("Total energy"));
    let e = Calculation::from_file(input("lih_adiabatic.inp"))?;
    assert!(e.derivative_plan()?.iter().all(|l| !l.contains("Hessian")));
    let v = Calculation::from_file(&path)?;
    let mut job = v.clone();
    job.spectroscopy.as_mut().unwrap().static_raman = true;
    assert!(job
        .derivative_plan()?
        .iter()
        .any(|l| l.contains("Static Raman    analytical")));
    job.spectroscopy.as_mut().unwrap().numerical_response = true;
    let fallback = job.derivative_plan()?.join("\n");
    assert!(fallback.contains("Static Raman    numerical"));
    assert!(fallback.contains("Excited-state Hessian    numerical differences"));
    assert!(fallback.contains("Transition dipole derivatives    numerical differences"));
    Ok(())
}

/// Fixed endpoints decouple the response and overlap check from geometry
/// convergence. Both optima were prepared with the reference executable.
#[test]
#[cfg(feature = "libxc")]
fn triplet_band_origins_at_matched_geometries() -> Result<()> {
    use behemoth::engine::SpinChannel;
    let base =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("validation/response/triplet_surfaces");
    for (name, method, adiabatic, origin, fc) in [
        (
            "hno",
            "TDDFT-TDA",
            0.26462817,
            0.26035818,
            0.3582913934602869,
        ),
        (
            "formaldehyde",
            "TDDFT",
            2.75771432,
            2.63855751,
            0.00113594064455212,
        ),
    ] {
        let job = Calculation::from_text(
            &format!(
                "# Evaluate the triplet vibrational overlaps at two fixed geometries.

nproc = 2
memory = 2048

method = RKS PBE0 {method}
basis = def2-SVP
todo = Vibronic

charge = 0
multi = 1
xyzfile = {name}_s0.xyz

@tddft
  spin = triplet
  roots = 3
  root = 1
end

@grid
  radial_points = 50
  angular_points = 194
  pruning = none
end

@adiabatic
  ground = input
  excited = input
  excited_guess = {name}_t1.xyz
  follow = overlap
end

@vibronic
  max_quanta = 6
  max_states = 2000
end
"
            ),
            &base.join("fixed.inp"),
        )?;
        let s = job.run()?.spectroscopy.unwrap();
        assert_eq!(s.channel, Some(SpinChannel::Triplet));
        for well in [&s.ground, s.excited.as_ref().unwrap()] {
            assert!(!well.optimized);
            assert_eq!(well.hessian_kind.as_deref(), Some("analytical"));
        }
        assert!((s.adiabatic_ev.unwrap() - adiabatic).abs() < 2e-6, "{name}");
        assert!((s.zero_zero_ev.unwrap() - origin).abs() < 2e-6, "{name}");
        assert!(
            (s.duschinsky.unwrap().origin_fc - fc).abs() < 2e-7,
            "{name}"
        );
        for band in [s.absorption.unwrap(), s.emission.unwrap()] {
            assert!(band.sticks.iter().all(|l| l.optical.strength == 0.));
            assert!((band.sticks[0].optical.fc - fc).abs() < 2e-7);
        }
    }
    Ok(())
}
