//! End-to-end replay of a property job upgraded to an ensemble spectrum.
//! The fixture is a single embedded H2 with one classical water molecule.
//! It needs no MD run and never shares an output path with another test.

use super::*;
use std::fs;
use behemoth::correlation::dft::GridPruning;
use behemoth::workflows::frame_properties::read_frame_properties;

struct Scratch(PathBuf);

impl Drop for Scratch {
    /// Clean up only the unique directory successfully created by this test.
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// A changed list requires new properties even at an identical geometry.
/// A missing stick export is reproducible from the checkpoint. Failure
/// publishing it must leave the corresponding frame uncommitted. Finally
/// moving a nucleus at fixed step and filename must invalidate both caches.
#[test]
fn properties_and_spectra_replay_as_one_embedded_reference() -> Result<()> {
    let path = std::env::temp_dir().join(format!("behemoth-frame-replay-{}", std::process::id()));
    fs::create_dir(&path)?;
    let dir = Scratch(path);
    let solute = dir.0.join("h2.xyz");
    let trajectory = dir.0.join("trajectory.xyz");
    let prefix = dir.0.join("sample");
    fs::write(
        &solute,
        "2
solute
H 0 0 0
H 0 0 0.74
",
    )?;
    let xyz = "5
step 42
H 0 0 0
H 0 0 0.74
O 3.0 0 0
H 3.95 0 0
H 2.8 0.90 0
";
    fs::write(&trajectory, xyz)?;
    let args = [
        "--xyz",
        solute.to_str().unwrap(),
        "--method",
        "rks",
        "--xc",
        "PBE",
        "--basis",
        "6-31g",
        "--nproc",
        "1",
        "--qmmm-trajectory",
        trajectory.to_str().unwrap(),
        "--qmmm-prefix",
        prefix.to_str().unwrap(),
        "--qmmm-properties-list",
        "dipole",
        "--qmmm-properties",
    ];
    let mut cli = Cli::parse(args.iter().map(|s| s.to_string()).collect())?;
    cli.dft_grid.pruning = GridPruning::None;
    cli.dft_grid.radial_points = 22;
    cli.dft_grid.angular_points = 50;
    cli.exact_response.options.number_of_roots = Some(1);

    let properties = dir.0.join("sample_properties/frame_00000042.dat");
    let summary = dir.0.join("sample_properties.dat");
    let stick = dir.0.join("sample_frames/frame_00000042.dat");
    let index = dir.0.join("sample_frames/index.dat");
    let checkpoint = dir.0.join("sample_spectra.chk");
    let read = || read_frame_properties(properties.to_str().unwrap());
    run_spectra(&cli)?;
    let dipole = read()?;
    assert_eq!(dipole.step, Some(42));
    assert!(dipole.dipole_debye.is_some() && dipole.c6.is_none());
    assert!(!checkpoint.exists() && !stick.exists());

    cli.qmmm.task = Some(QmmmTask::Spectra);
    cli.qmmm.properties = FrameProperty::all().to_vec();
    fs::create_dir_all(&stick)?;
    let failure = run_spectra(&cli);
    assert!(failure.is_err() && !checkpoint.exists() && !index.exists());
    fs::remove_dir(&stick)?;
    run_spectra(&cli)?;
    let all = read()?;
    assert_eq!(all.c6.as_ref().unwrap().len(), 2);
    assert_eq!(all.lowdin_charges.as_ref().unwrap().len(), 2);
    assert!(all.bond_orders.is_some() && all.dipole_debye.is_some());
    assert!((all.ground_state_energy - dipole.ground_state_energy).abs() < 1e-10);
    let expected_summary = fs::read(&summary)?;
    let expected_properties = fs::read(&properties)?;
    let expected_stick = fs::read(&stick)?;
    let expected_checkpoint = fs::read(&checkpoint)?;
    assert!(fs::read_to_string(&index)?.contains("frame_00000042.dat"));
    fs::remove_file(&stick)?;
    fs::remove_file(&summary)?;
    run_spectra(&cli)?;
    assert_eq!(fs::read(&properties)?, expected_properties);
    assert_eq!(fs::read(&summary)?, expected_summary);
    assert_eq!(fs::read(&stick)?, expected_stick);
    assert_eq!(fs::read(&checkpoint)?, expected_checkpoint);

    fs::write(&properties, "")?;
    run_spectra(&cli)?;
    let recovered = read()?;
    assert!((recovered.ground_state_energy - all.ground_state_energy).abs() < 1e-10);
    assert!(recovered.c6.is_some());
    fs::write(&trajectory, xyz.replace("0.74", "0.87"))?;
    run_spectra(&cli)?;
    assert!((read()?.ground_state_energy - all.ground_state_energy).abs() > 1e-5);
    assert_ne!(fs::read(&stick)?, expected_stick);
    assert_ne!(fs::read(&checkpoint)?, expected_checkpoint);

    // An equal atom count cannot identify a different solute.
    let moved = fs::read(&properties)?;
    fs::write(&trajectory, xyz.replacen("H 0", "He 0", 1))?;
    assert!(run_spectra(&cli)
        .unwrap_err()
        .to_string()
        .contains("solute elements"));
    assert_eq!(fs::read(&properties)?, moved);
    Ok(())
}
