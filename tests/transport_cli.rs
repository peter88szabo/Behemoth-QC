//! Exercise the public command with a standalone matrix input.
use anyhow::{ensure, Result};
use std::path::Path;
use std::process::Command;

/// For a single level with wide-band contacts, T(0) = 4 ΓL ΓR / (ΓL + ΓR)².
/// Check the JSON-only output of the main command and the spin-degenerate current.
#[test]
fn resonant_level_recovers_the_analytic_transmission() -> Result<()> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/transport/resonant_level.json");
    let result = Command::new(env!("CARGO_BIN_EXE_behemoth"))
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
    // Integrate the Lorentzian from -0.05 to +0.05 eV and include both spins.
    let conductance_us = 2.0 * (1.602_176_634e-19_f64).powi(2) / 6.626_070_15e-34 * 1e6;
    let area_ev = 0.08 * 0.02 / 0.05 * std::f64::consts::FRAC_PI_2;
    let current = out["current_microampere"].as_f64().unwrap();
    assert!((current - conductance_us * area_ev).abs() < 1e-9);
    Ok(())
}

#[test]
fn invalid_transport_input_fails_without_emitting_a_result() -> Result<()> {
    let path = std::env::temp_dir().join(format!(
        "behemoth invalid transport {}.JSON",
        std::process::id()
    ));
    let mut bad_version: serde_json::Value =
        serde_json::from_str(include_str!("../examples/transport/resonant_level.json"))?;
    bad_version["format_version"] = 99.into();
    for (bytes, diagnostic) in [
        (b"{".to_vec(), "invalid transport model"),
        (
            serde_json::to_vec(&bad_version)?,
            "unsupported transport format version",
        ),
    ] {
        let mut file = std::fs::File::create_new(&path)?;
        std::io::Write::write_all(&mut file, &bytes)?;
        drop(file);
        let result = Command::new(env!("CARGO_BIN_EXE_behemoth"))
            .arg(&path)
            .output();
        std::fs::remove_file(&path)?;
        let result = result?;
        assert!(!result.status.success());
        assert!(result.stdout.is_empty());
        let error = String::from_utf8_lossy(&result.stderr);
        assert!(error.contains(diagnostic), "{error}");
        assert!(error.contains(&*path.to_string_lossy()), "{error}");
    }
    Ok(())
}
