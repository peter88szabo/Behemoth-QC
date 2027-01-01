//! Exercise the real NVE integrator and file promotion with a three-site
//! classical water box. No electronic energies are needed for this test.
use super::*;
use std::fs;

struct Fixture(String);

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// A periodic equilibrated checkpoint with a nonzero all-stage count.
/// Deliberately keep more significant figures than an XYZ file can carry.
fn setup(tag: &str) -> Result<(Fixture, Cli)> {
    let dir = std::env::temp_dir().join(format!("behemoth-prod-{tag}-{}", std::process::id()));
    fs::create_dir(&dir)?;
    let dir = Fixture(dir.to_str().unwrap().into());
    let path = format!("{}/prior.chk", dir.0);
    QmmmCheckpoint {
        elements: vec!["O".into(), "H".into(), "H".into()],
        qm_atoms: 0,
        molecules: 1,
        solvent: "water".into(),
        positions: vec![3.123456789012345, 3., 3., 4.93, 3., 3., 2.67, 4.75, 3.],
        velocities: vec![0.00001, 0., 0., 0., 0.0001, 0., 0., -0.0001, 0.],
        wall: None,
        cell: Some(24.0),
        volume_relaxed: true,
        step: 101,
        timestep_fs: 0.1,
        comment: "equilibration seed 1".into(),
    }
    .write(&path)?;
    let mut cli = Cli::parse(
        [
            "--xyz",
            "solute.xyz",
            "--method",
            "xtb",
            "--mm-production",
            "--moldyn",
            "nve",
            "--qmmm-checkpoint",
            &path,
        ]
        .into_iter()
        .map(String::from)
        .collect(),
    )?;
    cli.timestep_fs = 0.1;
    cli.integrator = behemoth::moldyn::MdIntegrator::VelocityVerlet;
    cli.trajectory_interval = 3;
    cli.maxstep = 5;
    cli.qmmm.prefix = format!("{}/split", dir.0);
    Ok((dir, cli))
}

/// Segment boundaries at 5 and 6 test a restart between samples and a
/// restart on a sample. Both must give precisely one frame per grid point.
#[test]
fn segmented_production_matches_uninterrupted_nve() -> Result<()> {
    let (dir, mut cli) = setup("split")?;
    let split = production_trajectory(&cli);
    let restart = format!("{}_production.chk", cli.qmmm.prefix);
    let equil = cli.qmmm.checkpoint.clone();
    run(&cli)?;
    cli.qmmm.checkpoint = Some((&restart).into());
    cli.maxstep = 1;
    run(&cli)?;
    cli.maxstep = 4;
    run(&cli)?;
    let final_state = QmmmCheckpoint::read(&restart)?;
    assert_eq!(final_state.step, 111);
    let text = fs::read_to_string(&split)?;
    let lines: Vec<_> = text
        .lines()
        .filter(|line| line.starts_with("step "))
        .collect();
    assert_eq!(lines.len(), 4);
    for (title, step) in lines.iter().zip([0, 3, 6, 9]) {
        assert!(title.starts_with(&format!("step {step} Lattice=")));
    }
    cli.qmmm.prefix = format!("{}/whole", dir.0);
    cli.qmmm.checkpoint = equil;
    cli.maxstep = 10;
    run(&cli)?;
    let whole = QmmmCheckpoint::read(&format!("{}_production.chk", cli.qmmm.prefix))?;
    assert_eq!(whole.positions, final_state.positions);
    assert_eq!(whole.velocities, final_state.velocities);
    assert_eq!(text, fs::read_to_string(production_trajectory(&cli))?);
    Ok(())
}

/// The MD engine creates its trajectory before the first force. Inject
/// failure at exactly that point and then at the final publication step.
#[test]
fn failed_force_and_failed_structure_preserve_originals() -> Result<()> {
    let (_dir, cli) = setup("failure")?;
    run(&cli)?;
    let files = [
        production_trajectory(&cli),
        format!("{}_production.chk", cli.qmmm.prefix),
        format!("{}_production.pdb", cli.qmmm.prefix),
    ];
    let prior = files.each_ref().map(|p| fs::read(p).unwrap());
    let chk = QmmmCheckpoint::read(&files[1])?;
    for fail_force in [true, false] {
        let mut config = crate::advanced::md_config(&cli)?;
        config.initial_velocities = Some(chk.velocities.clone());
        let job = Production::begin(&cli.qmmm.prefix, files[0].clone(), &chk, &mut config)?;
        let mut mol = Molecule::new(
            "3
water
O 0 0 0
H 0 1 0
H 1 0 0
",
        );
        let result = behemoth::moldyn::run_nve(&mut mol, &config, |_| {
            ensure!(!fail_force, "first force failed");
            Ok(behemoth::moldyn::MdForceResult::new(0.0, vec![0.0; 9]))
        });
        if fail_force {
            assert!(result
                .unwrap_err()
                .to_string()
                .contains("first force failed"));
            drop(job);
        } else {
            let error = job
                .finish(chk.clone(), result?, config.timestep_fs, |_, _| {
                    bail!("PDB failure")
                })
                .unwrap_err();
            assert!(error.to_string().contains("PDB failure"));
        }
        assert_eq!(files.each_ref().map(|p| fs::read(p).unwrap()), prior);
    }
    Ok(())
}

/// A label alone cannot authorize extension. Cover old checkpoints, changed
/// state and stride, reordered edits to the XYZ, and a fresh destination.
#[test]
fn production_refuses_unrelated_or_modified_files() -> Result<()> {
    let (_dir, mut cli) = setup("identity")?;
    run(&cli)?;
    let trajectory = production_trajectory(&cli);
    let text = fs::read_to_string(&trajectory)?;
    assert!(run(&cli).is_err());
    let mut chk = QmmmCheckpoint::read(&format!("{}_production.chk", cli.qmmm.prefix))?;
    let mut config = crate::advanced::md_config(&cli)?;
    let mut check = |state: &QmmmCheckpoint, stride| {
        config.trajectory_interval = stride;
        Production::begin(&cli.qmmm.prefix, trajectory.clone(), state, &mut config)
    };
    assert!(check(&chk, 2).is_err());
    chk.positions[0] += 0.125;
    assert!(check(&chk, 3).is_err());
    let original = QmmmCheckpoint::read(&format!("{}_production.chk", cli.qmmm.prefix))?;
    fs::write(&trajectory, &text[..text.len() - 1])?;
    assert!(check(&original, 3).is_err());
    assert_eq!(fs::read_to_string(&trajectory)?, &text[..text.len() - 1]);
    fs::write(&trajectory, &text)?;
    chk.comment = "production, 5 steps this run".into();
    assert!(check(&chk, 3).is_err());
    cli.qmmm.checkpoint = Some(format!("{}_production.chk", cli.qmmm.prefix).into());
    cli.qmmm.trajectory = Some(format!("{}.new", trajectory).into());
    run(&cli)?;
    let next = fs::read_to_string(cli.qmmm.trajectory.unwrap())?;
    assert!(next.lines().nth(1).unwrap().starts_with("step 5 "));
    assert_eq!(fs::read_to_string(trajectory)?, text);
    Ok(())
}

/// Simulate a destination acquired by someone else during the run, after
/// the first file was promoted. Publication must undo its earlier rename.
#[test]
fn promotion_failure_rolls_back_replaced_outputs() -> Result<()> {
    let (dir, _) = setup("rollback")?;
    let a = format!("{}/prior.chk", dir.0);
    let b = format!("{}/new-target", dir.0);
    let old = fs::read(&a)?;
    let mut existing = Pending::new(a.clone())?;
    let mut new = Pending::new(b.clone())?;
    fs::write(&existing.path, b"staged")?;
    fs::write(&new.path, b"also staged")?;
    fs::write(&b, b"unrelated file")?;
    assert!(publish(&mut [&mut existing, &mut new]).is_err());
    assert_eq!(fs::read(&a)?, old);
    assert_eq!(fs::read(&b)?, b"unrelated file");
    Ok(())
}
