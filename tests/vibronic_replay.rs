//! Archive compatibility, optical consistency and protection of earlier runs.
use anyhow::{ensure, Result};
use behemoth::engine::VibronicReplay;
use serde_json::{json, Value};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

fn working_dir(test: &str) -> Result<PathBuf> {
    let path = std::env::temp_dir().join(format!("behemoth-replay-{test}-{}", std::process::id()));
    fs::create_dir(&path)?;
    Ok(path)
}

fn legacy() -> Value {
    // One undisplaced oscillator whose frequency doubles. The vacuum
    // probability and both zero-point energies are known analytically.
    let vertex = json!({"model":"electric Condon","dipole_au":[1.,0.,0.]});
    json!({
        "method":"PBE0", "basis":"def2-svp",
        "ground":{"modes":[{"mode":1,"frequency_cm-1":1000.}]},
        "excited":{"name":"S1","modes":[{"mode":1,"frequency_cm-1":2000.}]},
        "electronic":{"energies":{"adiabatic":{"eh":0.1},
            "zero_zero":{"eh":0.1+500./219_474.631_363_20}}},
        "duschinsky":{"J":[[1.]],"rows":"excited","columns":"ground",
            "K_dimensionless":[0.],"origin_fc":2.*2_f64.sqrt()/3.},
        "local_vertices":{"ground":vertex, "excited":vertex}
    })
}

fn settings(dir: &Path, extra: &str) -> Result<PathBuf> {
    let file = dir.join("bands.vibronic.toml");
    fs::write(
        &file,
        format!(
            "archive = 'vibronic.json'
directory = 'spectrum'
{extra}
"
        ),
    )?;
    Ok(file)
}

#[test]
fn legacy_archive_checks_and_replays_both_solvers() -> Result<()> {
    let dir = working_dir("legacy")?;
    let file = dir.join("vibronic.json");
    fs::write(&file, serde_json::to_vec(&legacy())?)?;
    let path = settings(
        &dir,
        "solver = 'both'
max_quanta = 6
gaussian_cm1 = 60
temperature_k = 77
laser_ev = [2.4, 2.5]
hwhm_ev = 0.1
write_sticks = false",
    )?;
    let invoke = |check| {
        let mut command = Command::new(env!("CARGO_BIN_EXE_behemoth"));
        if check {
            command.arg("--check");
        }
        command.arg(&path).output()
    };
    let check = invoke(true)?;
    ensure!(
        check.status.success(),
        "{}",
        String::from_utf8_lossy(&check.stderr)
    );
    let out = dir.join("spectrum");
    assert!(!out.exists());
    let run = invoke(false)?;
    ensure!(
        run.status.success(),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
    for name in [
        "absorption_profile.dat",
        "emission_profile.dat",
        "resonance_raman.dat",
    ] {
        assert!(out.join(name).is_file());
    }
    assert!(!out.join("absorption_band.dat").exists());
    let status: Value = serde_json::from_slice(&fs::read(out.join("spectrum_status.json"))?)?;
    assert_eq!(status["status"], "complete");
    let files = status["outputs"].as_array().unwrap();
    assert_eq!(files.len(), 4);
    assert!(files
        .iter()
        .all(|name| out.join(name.as_str().unwrap()).is_file()));
    let summary = fs::read(out.join("spectrum.json"))?;
    let v: Value = serde_json::from_slice(&summary)?;
    assert!((v["origin_fc"].as_f64().unwrap() - 2. * 2_f64.sqrt() / 3.).abs() < 1e-12);
    assert_eq!(v["absorption"]["sticks"], json!([]));
    assert!(v["absorption"]["sum"].is_object());
    assert_eq!(v["resonance_raman"].as_array().unwrap().len(), 2);
    assert!(!invoke(false)?.status.success());
    assert_eq!(fs::read(out.join("spectrum.json"))?, summary);
    fs::remove_dir_all(dir)?;
    Ok(())
}

#[test]
fn replay_rejects_bad_data_before_writing() -> Result<()> {
    let dir = working_dir("invalid")?;
    let source = dir.join("vibronic.json");
    let path = settings(&dir, "max_quanta = 4")?;
    for (field, invalid) in [
        ("/excited/modes/0/mode", json!(2)),
        ("/ground/modes/0/frequency_cm-1", json!(-1.)),
        ("/duschinsky/J", json!([[1., 0.]])),
        ("/duschinsky/rows", json!("ground")),
        ("/duschinsky/origin_fc", json!(0.999)),
        ("/electronic/energies/zero_zero/eh", json!(0.12)),
        ("/excited/name", json!("T1")),
    ] {
        let mut data = legacy();
        *data.pointer_mut(field).unwrap() = invalid;
        fs::write(&source, serde_json::to_vec(&data)?)?;
        assert!(
            VibronicReplay::from_file(&path).is_err(),
            "accepted {field}"
        );
    }
    fs::write(&source, serde_json::to_vec(&legacy())?)?;
    assert!(VibronicReplay::from_file(&path).is_ok());
    for line in [
        "herzberg_teller=true",
        "laser_ev=[2.5]",
        "max_states=2",
        "extra_key=42",
    ] {
        let path = settings(
            &dir,
            &format!(
                "max_quanta = 4
{line}"
            ),
        )?;
        assert!(VibronicReplay::from_file(path).is_err(), "accepted {line}");
    }
    let path = settings(&dir, "max_quanta = 4")?;
    let manifest = dir.join("adiabatic_status.json");
    for status in ["running", "complete"] {
        fs::write(
            &manifest,
            serde_json::to_vec(
                &json!({"task":"adiabatic","status":status,"outputs":["other.json"]}),
            )?,
        )?;
        assert!(VibronicReplay::from_file(&path).is_err());
    }
    assert!(!dir.join("spectrum").exists());
    fs::remove_dir_all(dir)?;
    Ok(())
}

#[test]
fn final_expansion_uses_the_opposite_well_and_its_slopes() -> Result<()> {
    let dir = working_dir("expansion")?;
    let mut data = legacy();
    for (well, dipole) in [("ground", 1.), ("excited", 2.)] {
        data["local_vertices"][well] = json!({"model":"electric FC+HT","dipole_au":[dipole,0.,0.],"dimensionless_derivatives":[[1.,0.,0.]]});
    }
    fs::write(dir.join("vibronic.json"), serde_json::to_vec(&data)?)?;
    let result = VibronicReplay::from_file(settings(
        &dir,
        "max_quanta = 4
expansion = 'final'",
    )?)?
    .run()?;
    assert_eq!(result.absorption.transition_dipole_au, [2., 0., 0.]);
    assert_eq!(result.emission.transition_dipole_au, [1., 0., 0.]);
    let slope = result.absorption.derivatives_au.unwrap()[0][0];
    assert!((slope - 2_f64.sqrt()).abs() < 1e-12);
    let result = VibronicReplay::from_file(settings(
        &dir,
        "max_quanta = 4
expansion = 'final'
herzberg_teller = false",
    )?)?
    .run()?;
    assert_eq!(result.absorption.transition_dipole_au, [2., 0., 0.]);
    assert!(result.absorption.derivatives_au.is_none());
    fs::remove_dir_all(dir)?;
    Ok(())
}
