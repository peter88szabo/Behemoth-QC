//! End-to-end regressions for the solvent dispatch, including input aliases,
//! the external engrad protocol and outer convergence errors.

use super::*;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Keep each input and optional engrad in a newly created directory.
/// These tests never use the program's fixed spectrum or geometry outputs.
struct Fixture(PathBuf);

impl Fixture {
    fn new() -> Result<Self> {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        let dir =
            std::env::temp_dir().join(format!("behemoth_solvation_{}_{id}", std::process::id()));
        fs::create_dir(&dir)?;
        Ok(Self(dir.join("job.inp")))
    }

    /// Build a small polar diatomic with two separated transitions. R is
    /// in angstrom. All three calculations on the displacement stencil use
    /// the same unpruned quadrature, functional, dielectric and state index.
    fn parse(&self, method: &str, task: &str, root: usize, r: f64, solvent: &str) -> Result<Cli> {
        let response = if root > 0 {
            format!(
                "@tddft
 roots = 2
 root = {root}
 integrals = fitted
end
"
            )
        } else {
            String::new()
        };
        let (charge, multi) = if method.starts_with("UKS") {
            (0, 2)
        } else {
            (1, 1)
        };
        fs::write(
            &self.0,
            format!(
                "method = {method}
basis = 6-31g
todo = {task}
charge = {charge}
multi = {multi}
@grid
 radial_points = 22
 angular_points = 50
 pruning = none
end
{response}{solvent}
xyz = [
He 0 0 0
H 0 0 {r}
]
"
            ),
        )?;
        Cli::from_input_file(self.0.to_str().unwrap())
    }

    /// Invoke the regular frontend. Omit nproc and memory so the test
    /// inherits the process limits and never resets global resource settings.
    /// Require a newly written energy (Eh) and six derivatives (Eh/bohr).
    fn energy_and_gradient(&self, cli: Cli) -> Result<Vec<f64>> {
        assert!(cli.nproc.is_none() && cli.max_memory_mb.is_none());
        let output = self.0.with_extension("engrad");
        assert!(!output.exists());
        crate::advanced::run(cli)?;
        let data = fs::read_to_string(&output)?;
        fs::remove_file(output)?;
        let values = data
            .lines()
            .filter(|s| !s.trim().is_empty() && !s.starts_with('#'))
            .map(|s| s.trim().parse::<f64>())
            .collect::<Result<Vec<_>, _>>()?;
        assert_eq!(values.len(), 7);
        assert!(values.iter().all(|v| v.is_finite()));
        for i in 1..=3 {
            assert!((values[i] + values[i + 3]).abs() < 5e-7);
        }
        Ok(values)
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
        let _ = fs::remove_file(self.0.with_extension("engrad"));
        let _ = fs::remove_dir(self.0.parent().unwrap());
    }
}

const WATER: &str = "@cpcm
 solvent = water
 points = 50
end
";
const ALIAS: &str = "@solvation
 epsilon = 78.39
 points = 50
end
";

/// The former early return wrote the *same* G_0 and gradient for every
/// root. A vacuum derivative would also be wrong. Check the shifts, the
/// energy order and the actual derivative of each exported solution energy.
#[test]
fn engrad_uses_both_the_selected_root_and_the_solvent() -> Result<()> {
    let file = Fixture::new()?;
    let ground = file.energy_and_gradient(file.parse("RKS PBE0", "engrad", 0, 1.0, WATER)?)?;
    let mut previous = ground[0];
    for (root, section) in [(1, WATER), (2, ALIAS)] {
        let sample = |r: f64, solvent: &str| {
            file.energy_and_gradient(file.parse("RKS PBE0 TDDFT", "engrad", root, r, solvent)?)
        };
        let values = sample(1.0, section)?;
        let vacuum = sample(1.0, "")?;
        assert!(values[0] > previous + 0.1);
        assert!((values[6] - ground[6]).abs() > 0.05);
        assert!((values[0] - vacuum[0]).abs() > 0.05);
        assert!((values[6] - vacuum[6]).abs() > 1e-3);
        previous = values[0];
        let h = 1e-4;
        let fd = (sample(1.0 + h, section)?[0] - sample(1.0 - h, section)?[0])
            / (2.0 * h * 1.889_725_988_6);
        assert!(
            (values[6] - fd).abs() < 2e-6,
            "root {root}, {values:?} vs {fd}"
        );
    }
    Ok(())
}

/// A failed outer loop can still contain converged Kohn-Sham determinants.
/// Neither spin channel may publish that field as a stationary solution.
#[test]
fn failed_continuum_never_creates_or_overwrites_engrad() -> Result<()> {
    let file = Fixture::new()?;
    let output = file.0.with_extension("engrad");
    let field = "@cpcm
 solvent = water
 points = 50
 max_iterations = 1
end
";
    for (method, root) in [
        ("RKS PBE0", 0),
        ("RKS PBE0 TDDFT", 1),
        ("UKS PBE0 TDDFT-TDA", 2),
    ] {
        let cli = file.parse(method, "engrad", root, 1.0, field)?;
        if root > 0 {
            fs::write(&output, "unchanged")?;
        }
        let err = crate::advanced::run(cli).unwrap_err();
        assert!(
            err.to_string().contains("reaction field did not converge"),
            "{err}"
        );
        if root > 0 {
            assert_eq!(fs::read_to_string(&output)?, "unchanged");
        } else {
            assert!(!output.exists());
        }
    }
    Ok(())
}

/// Validate after assembling the input section, including tasks that have
/// separate early-return drivers. The ground-state dispatcher also guards
/// its own boundary if a future caller bypasses the normal method selection.
#[test]
fn validate_the_complete_input_before_solvent_dispatch() -> Result<()> {
    let file = Fixture::new()?;
    let method = "RKS PBE0 TDDFT";
    for section in [WATER, ALIAS] {
        for task in [
            "freq",
            "hessian",
            "grad freq",
            "opt freq",
            "numfreq",
            "numhessian",
        ] {
            let excited = file.parse(method, task, 1, 1.0, section)?;
            assert!(excited.freq || excited.hessian);
            assert!(file.parse("RKS PBE0", task, 0, 1.0, section).is_err());
        }
        for task in [
            "energy",
            "emission",
            "meci",
        ] {
            let err = file.parse(method, task, 1, 1.0, section).err().unwrap();
            assert!(err.to_string().contains("continuum"), "{task} {err}");
        }
        let cli = file.parse(method, "engrad", 2, 1.0, section)?;
        let mut molecule = Molecule::new(
            "2
HeH+
He 0 0 0
H 0 0 1
",
        )
        .charge(1)
        .basis("6-31g");
        assert!(run(&cli, &mut molecule)
            .unwrap_err()
            .to_string()
            .contains("ground-state"));
        assert!(!file.0.with_extension("engrad").exists());
    }
    assert!(file
        .parse(method, "gradient", 1, 1.0, &format!("{WATER}{ALIAS}"))
        .is_err());
    assert!(file.parse("UKS PBE0", "energy", 0, 1.0, WATER).is_err());
    assert!(file
        .parse("RKS PBE0 G0W0", "energy", 0, 1.0, WATER)
        .is_err());
    Ok(())
}

/// The CLI uses the same equilibrium restriction for flags and input files.
/// No explicit environment can be discarded to make room for surface charges.
#[test]
fn solvent_flags_reject_incompatible_tasks_and_external_charges() -> Result<()> {
    let parse = |extra: &[&str]| {
        let common = [
            "--xyz",
            "unused.xyz",
            "--basis",
            "6-31g",
            "--method",
            "rks",
            "--xc",
            "PBE0",
            "--tddft",
            "--tddft-ri",
            "--tddft-roots",
            "2",
            "--solvent",
            "water",
        ];
        Cli::parse(common.iter().chain(extra).map(|s| s.to_string()).collect())
    };
    assert!(parse(&["--freq"])?.freq);
    for extra in [
        &[][..],
        &["--gradient", "--point-charges", "external.pc"],
        &["--gradient", "--cpcm-epsilon", "inf"],
        &["--gradient", "--cpcm-max-iterations", "0"],
        &["--gradient", "--cpcm-radius-scale", "NaN"],
    ] {
        assert!(parse(extra).is_err(), "{extra:?}");
    }
    let cli = parse(&[
        "--engrad",
        "--cosmo",
        "--cpcm-epsilon",
        "4.71",
        "--cpcm-energy-tolerance",
        "1e-9",
        "--cpcm-charge-tolerance",
        "2e-9",
        "--cpcm-potential-tolerance",
        "3e-8",
    ])?;
    let options = cli.solvation.options()?;
    assert_eq!(options.scaling, Scaling::Cosmo);
    assert_eq!(options.epsilon, 4.71);
    assert_eq!(
        (
            options.energy_tolerance,
            options.charge_tolerance,
            options.potential_tolerance
        ),
        (1e-9, 2e-9, 3e-8)
    );
    let file = Fixture::new()?;
    let section = "@cpcm
 solvent = water
 energy_tolerance = 1e-9
 charge_tolerance = 2e-9
 potential_tolerance = 3e-8
end
";
    let resolved = file
        .parse("RKS PBE0", "engrad", 0, 1.0, section)?
        .solvation
        .options()?;
    assert_eq!(
        (
            resolved.energy_tolerance,
            resolved.charge_tolerance,
            resolved.potential_tolerance
        ),
        (1e-9, 2e-9, 3e-8)
    );
    for option in [
        "--cpcm-energy-tolerance",
        "--cpcm-charge-tolerance",
        "--cpcm-potential-tolerance",
    ] {
        for value in ["NaN", "0", "-1", "inf"] {
            assert!(parse(&["--engrad", option, value]).is_err());
        }
    }
    Ok(())
}

/// Closed-shell and open-shell optimization evaluations must not leave the
/// converged field installed. A later geometry has a different cavity even
/// when the basis and the ordering of the nuclei are unchanged.
#[test]
fn optimization_uses_a_fresh_cavity_and_restores_the_input() -> Result<()> {
    for (method, charge, multi) in [("RKS PBE0 TDDFT", 1, 1), ("UKS PBE0 TDDFT-TDA", 0, 2)] {
        let file = Fixture::new()?;
        let section = "@solvation
 epsilon = 4.7
 scaling = cosmo
 points = 50
end
";
        let cli = file.parse(method, "opt", 1, 1.0, section)?;
        let (label, mut eval) =
            super::super::optimization::build_ao_evaluator(&cli, "optimization")?;
        assert!(label.contains("equilibrium COSMO"));
        let mut mol = Molecule::new(
            "2
HeH
He 0 0 0
H 0 0 1
",
        )
        .charge(charge)
        .multi(multi)
        .basis("6-31g");
        let (energy, gradient) = eval(&mut mol)?;
        assert!(
            mol.method.coulomb_embedding.is_none() && mol.method.polarizable_continuum.is_none()
        );
        let mut displaced = |dz: f64| -> Result<f64> {
            let mut xyz: Vec<_> = mol.xyz.iter().flatten().copied().collect();
            xyz[5] += dz;
            Ok(eval(&mut crate::advanced::displaced_molecule(&mol, &xyz))?.0)
        };
        let h = 0.0004;
        let fd = (displaced(h)? - displaced(-h)?) / (2.0 * h);
        assert!(
            (gradient[1][2] - fd).abs() < 2e-5,
            "{method} {} vs {fd}",
            gradient[1][2]
        );
        assert!((eval(&mut mol)?.0 - energy).abs() < 1e-10);
    }
    Ok(())
}
