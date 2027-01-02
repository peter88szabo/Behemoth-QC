//! End-to-end tests for EOM fitting, state selection and the vibrational driver.
use std::fs;
use std::path::PathBuf;
use std::process::Command;

struct Sandbox(PathBuf);

impl Drop for Sandbox {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

impl Sandbox {
    /// Isolate the executable's reports and checkpoints from user files.
    fn new() -> Self {
        let path = std::env::temp_dir().join(format!("ri-eom-ccsd-{}", std::process::id()));
        fs::create_dir(&path).unwrap();
        Self(path)
    }

    /// Check both exit status and reported surface. A successful calculation
    /// on a fallback Hamiltonian is also a regression.
    fn run(&self, name: &str, text: &str, ok: bool) -> String {
        let dir = self.0.join(name);
        fs::create_dir(&dir).unwrap();
        fs::write(dir.join("job.inp"), text).unwrap();
        let reply = Command::new(env!("CARGO_BIN_EXE_behemoth"))
            .current_dir(dir)
            .arg("job.inp")
            .env("OMP_NUM_THREADS", "1")
            .env("OPENBLAS_NUM_THREADS", "1")
            .output()
            .unwrap();
        let out = String::from_utf8_lossy(&reply.stdout);
        let err = String::from_utf8_lossy(&reply.stderr);
        let log = format!("{name}\n{out}\n{err}");
        assert_eq!(reply.status.success(), ok, "{log}");
        log
    }
}

/// Run the distributed example with direct RHF and its stored-integral
/// control, an automatic-fit job, and invalid combinations.
#[test]
fn ri_eom_input_and_vibrational_route() {
    let dir = Sandbox::new();
    let input = include_str!("../examples/excited_states/water_ri_eom_ccsd_gradient.inp");
    let stored = input.replace("@scf\n  direct_scf = true\n  ri_aux = false\nend\n", "");
    assert_ne!(stored, input);
    let energy = |output: &str| {
        let row = output
            .lines()
            .find(|line| line.trim_start().starts_with("RI-EOM-CCSD total energy"))
            .unwrap();
        row.split_whitespace()
            .nth(3)
            .unwrap()
            .parse::<f64>()
            .unwrap()
    };
    let direct = dir.run("direct", input, true);
    for marker in [
        "RI-EOM-CCSD correlation metric rank",
        "Analytical RI-EOM-CCSD nuclear gradient",
        "RI-EOM-CCSD selected Triplet root 1",
    ] {
        assert!(direct.contains(marker), "{direct}");
    }
    let control = dir.run("stored", &stored, true);
    assert!((energy(&control) - energy(&direct)).abs() < 2e-8);
    let auto = stored
        .replace(
            "basis = sto-3g\nauxbasis = cc-pvdz-rifit",
            "basis = cc-pvdz",
        )
        .replace("todo = Gradient", "")
        .replace("roots = 2", "roots = 1");
    let log = dir.run("auto", &auto, true);
    assert!(
        log.contains("cc-pvdz-rifit") && log.contains("RI-EOM-CCSD selected Triplet root 1"),
        "{log}"
    );
    for (name, bad) in [
        ("star", stored.replace("HF RI-EOM-CCSD", "HF RI-EOM-CCSD*")),
        (
            "legacy",
            stored.replace("@eom", "@eom\n  algorithm = legacy"),
        ),
        ("wrong_fit", stored.replace("HF RI-EOM-CCSD", "HF EOM-CCSD")),
        ("cd", stored.replace("HF RI-EOM-CCSD", "HF CD-EOM-CCSD")),
        (
            "rijk",
            stored.replace("HF RI-EOM-CCSD", "HF-RIJK RI-EOM-CCSD"),
        ),
    ] {
        dir.run(name, &bad, false);
    }
    let conventional = stored
        .replace("HF RI-EOM-CCSD", "HF EOM-CCSD")
        .replace("auxbasis = cc-pvdz-rifit\n", "");
    // Hessian/Freq and their explicitly numerical spellings must use
    // the same gradient stencil, both for conventional and fitted EOM.
    for (label, src, task) in [
        ("EOM-CCSD", conventional.as_str(), "Hessian"),
        ("RI-EOM-CCSD", input, "Freq"),
    ] {
        for todo in [task.to_owned(), format!("Num{task}")] {
            let text = src.replace("todo = Gradient", &format!("todo = {todo}"));
            let out = dir.run(&todo, &text, true);
            assert!(
                out.contains(&format!(
                    "{label} Hessian from central finite differences of analytical gradients."
                )),
                "{out}"
            );
            let diagnostic = if task == "Freq" {
                "IR intensities from finite differences"
            } else {
                "Numerical Hessian from central differences"
            };
            assert!(out.contains(diagnostic), "{out}");
        }
    }

    // Check an observable at a minimum as well as the solver label.
    // The energy includes the CCSD reference. Use the final geometry
    // and follow the same excited state for the vibration and dipole.
    let lih = include_str!("../examples/excited_states/lih_ri_eom_ccsd_opt_freq.inp");
    let out = dir.run("lih_s1", lih, true);
    assert!(out.contains("converged   : true"), "{out}");
    assert!(out.contains("RI-EOM-CCSD selected Singlet root 1"), "{out}");
    assert!(
        out.contains("RI-EOM-CCSD Hessian from central finite differences of analytical gradients"),
        "{out}"
    );
    let line = out
        .lines()
        .find(|line| {
            let mut fields = line.split_whitespace();
            fields.next() == Some("5") && fields.next() == Some("0")
        })
        .expect("LiH has one internal mode after projecting five rigid modes");
    let values: Vec<_> = line.split_whitespace().collect();
    let w: f64 = values[2].parse().unwrap();
    let ir: f64 = values[4].parse().unwrap();
    assert!((w - 912.03).abs() < 0.3, "{out}");
    assert!((ir - 41.9058).abs() < 0.1, "{out}");
}
