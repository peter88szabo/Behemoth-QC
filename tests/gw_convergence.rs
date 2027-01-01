//! Exit status and downstream output are part of the batch interface.
use std::fs;
use std::path::PathBuf;
use std::process::Command;

struct WorkDir(PathBuf);

impl Drop for WorkDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn unfinished_gw_cannot_produce_a_final_spectrum() {
    let path = std::env::temp_dir().join(format!("gw-convergence-{}", std::process::id()));
    fs::create_dir(&path).unwrap();
    let dir = WorkDir(path);
    fs::write(
        dir.0.join("water.xyz"),
        "3
Water
O 0.0000  0.0000 0.0000
H 0.0000  0.7570 0.5860
H 0.0000 -0.7570 0.5860
",
    )
    .unwrap();
    let mut spectra = [None::<String>, None];
    for (i, method) in [
        "HF evGW BSE",
        "BSE-TDA@evGW@HF",
        "HF evGW0 BSE",
        "HF qsGW BSE",
        "HF evGW",
        "HF qsGW",
        "HF G0W0 BSE",
        "BSE@G0W0@HF",
        "HF G0W0 BSE-full",
        "HF G0W0 BSE-TDA",
        "BSE-TDA@G0W0@HF",
    ]
    .iter()
    .enumerate()
    {
        let source = format!(
            "# Deliberately exhaust the outer GW iteration.
nproc = 1
memory = 1024

method = {method}
basis = sto-3g

charge = 0
multi = 1
xyzfile = water.xyz

@gw
  sc_iterations = 1
end
"
        );
        let input = format!("case{i}.inp");
        fs::write(dir.0.join(&input), source).unwrap();
        let reply = Command::new(env!("CARGO_BIN_EXE_behemoth"))
            .current_dir(&dir.0)
            .arg(input)
            .output()
            .unwrap();
        let out = String::from_utf8_lossy(&reply.stdout);
        let err = String::from_utf8_lossy(&reply.stderr);
        let log = format!("{method}\n{out}\n{err}");
        if method.contains("G0W0") {
            assert!(reply.status.success(), "{log}");
            let tda = method.contains("BSE-TDA");
            let mode = if tda { "TDA" } else { "full" };
            assert!(
                out.contains(&format!("BSE@G0W0-{mode} excitation spectrum")),
                "{log}"
            );
            let roots = out
                .lines()
                .filter(|row| {
                    row.split_whitespace().nth(1).is_some_and(|s| {
                        s.strip_prefix('S')
                            .is_some_and(|i| i.parse::<usize>().is_ok())
                    })
                })
                .collect::<Vec<_>>()
                .join("\n");
            assert!(!roots.is_empty(), "{log}");
            let expected = spectra[usize::from(tda)].get_or_insert_with(|| roots.clone());
            assert_eq!(expected, &roots, "{method}");
        } else {
            assert!(!reply.status.success(), "{log}");
            assert!(err.contains("did not converge after 1 cycle"), "{log}");
            assert!(
                err.contains("Final residual") && err.contains("target"),
                "{log}"
            );
            assert!(!out.contains("excitation spectrum"), "{log}");
            assert!(
                !out.contains("Orbital energies: reference against"),
                "{log}"
            );
            assert!(!dir.0.join(format!("case{i}.bse_orbitals.molden")).exists());
        }
    }
}
