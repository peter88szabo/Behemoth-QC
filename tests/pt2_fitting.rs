//! Exercise the input parser, the ordinary executable and the library path
//! used for JSON. All water jobs freeze the oxygen 1s pair. Vary only the
//! approximation being checked, keeping the geometry and quadrature fixed.
#![cfg(feature = "libxc")]

use anyhow::{ensure, Context, Result};
use behemoth::engine::Calculation;
use std::path::Path;
use std::process::Command;

const FIT: &str = include_str!("../examples/dft/double_hybrid/water_b2plyp_gradient_ri.inp");
const BARE: &str =
    include_str!("../examples/dft/double_hybrid/water_b2plyp_gradient_conventional.inp");
const JK: &str = "cc-pvdz-ri-jk_mrcc";
const AUX: &str = "cc-pvdz-rifit";

/// The coupled SCF equations and the PT2 pair energy can use different
/// fitting domains. Check all four combinations against the tabulated
/// energies (E_h), including the explicitly disabled correlation fit.
#[test]
fn independent_scf_and_pt2_fits() -> Result<()> {
    for (input, jk, pt2, expected) in [
        (FIT, true, true, -76.353102228336),
        (BARE, true, false, -76.353106422571),
        (FIT, false, true, -76.353103304452),
        (BARE, false, false, -76.353107496259),
    ] {
        let text = if jk {
            input.to_string()
        } else {
            format!("{input}\n@scf\n  ri_aux = false\nend\n")
        };
        let job = Calculation::from_text(&text, "water.inp")?;
        job.validate()?;
        let result = job.run()?;
        assert_eq!(result.jk_basis.as_deref(), jk.then_some(JK));
        assert_eq!(result.correlation_basis.as_deref(), pt2.then_some(AUX));
        assert_eq!(result.frozen_occupied_orbitals, Some(1));
        assert!(result.scf_cycles.is_some_and(|count| count > 0));
        assert!(result.grid_points.is_some_and(|count| count > 0));
        ensure!(
            (result.energy_hartree - expected).abs() < 1e-8,
            "JK={jk}, PT2={pt2}, energy = {}",
            result.energy_hartree
        );
        let gradient = result
            .gradient_hartree_per_bohr
            .context("missing water gradient")?;
        ensure!(gradient.len() == 3 && gradient.iter().flatten().all(|v| v.is_finite()));
    }
    Ok(())
}

/// The CLI and JSON engine must agree on each fitting basis. A mismatch
/// in the reference changes the water energy by several microhartree.
#[test]
fn both_input_routes_give_the_same_water_gradient() -> Result<()> {
    for (file, input) in [("ri", FIT), ("conventional", BARE)] {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("examples/dft/double_hybrid")
            .join(format!("water_b2plyp_gradient_{file}.inp"));
        let result = Calculation::from_text(input, &path)?.run()?;
        let process = Command::new(env!("CARGO_BIN_EXE_behemoth"))
            .arg(path)
            .current_dir(std::env::temp_dir())
            .output()?;
        ensure!(
            process.status.success(),
            "{}",
            String::from_utf8_lossy(&process.stderr)
        );
        let text = String::from_utf8(process.stdout)?;
        ensure!(text.contains(JK) && text.contains("RI basis for ground PT2") == (file == "ri"));
        let total: f64 = text
            .lines()
            .find_map(|line| {
                line.trim()
                    .strip_prefix("B2PLYP total energy")?
                    .split_whitespace()
                    .next()?
                    .parse()
                    .ok()
            })
            .context("missing B2PLYP energy")?;
        ensure!((total - result.energy_hartree).abs() < 1e-9);
        let (_, table) = text
            .split_once("Analytical B2PLYP nuclear gradient")
            .context("missing B2PLYP gradient")?;
        let rows: Vec<_> = table
            .lines()
            .filter(|row| row.trim().starts_with("atom "))
            .take(3)
            .collect();
        let grad = result
            .gradient_hartree_per_bohr
            .context("missing library gradient")?;
        ensure!(rows.len() == 3 && grad.len() == 3);
        for (row, expected) in rows.iter().zip(grad) {
            let xyz: Vec<_> = row
                .split_whitespace()
                .skip(2)
                .map(str::parse::<f64>)
                .collect::<Result<_, _>>()?;
            ensure!(xyz.len() == 3);
            for (g, reference) in xyz.iter().zip(expected) {
                ensure!(
                    (g - reference).abs() < 1e-8,
                    "gradient {g} vs {reference} Eh/bohr"
                );
            }
        }
    }
    Ok(())
}

/// Check automatic coverage on every centre, mandatory named fits and
/// the warning when automatic matching must fall back for the molecule.
#[test]
fn automatic_and_explicit_correlation_basis_selection() -> Result<()> {
    let run = |input: &str| Calculation::from_text(input, "water.inp")?.run();
    let explicit = BARE.replace("ri_aux = false", "ri_basis = cc-pvdz-rifit");
    let named = run(&explicit)?;
    let automatic = run(&BARE.replace("ri_aux = false", "ri_aux = true"))?;
    assert_eq!(named.correlation_basis.as_deref(), Some(AUX));
    ensure!((named.energy_hartree - automatic.energy_hartree).abs() < 1e-10);
    let custom = run(&format!(
        "{FIT}
@scf
  jk_basis = def2-universal-jkfit
end
"
    ))?;
    assert_eq!(custom.jk_basis.as_deref(), Some("def2-universal-jkfit"));
    assert_eq!(custom.correlation_basis.as_deref(), Some(AUX));
    let mixed = run(&FIT.replace(
        "basis = cc-pVDZ",
        "basis = cc-pVDZ
basis[H] = def2-SVP",
    ))?;
    assert_eq!(
        mixed.correlation_basis.as_deref(),
        Some("atomwise:cc-pvdz-rifit|def2-svp-rifit|def2-svp-rifit")
    );
    let fallback = run(&FIT.replace("cc-pVDZ", "sto-3g"))?;
    assert!(fallback.correlation_basis.is_none());
    assert!(fallback
        .warnings
        .iter()
        .any(|w| w.contains("conventional pair integrals")));
    let invalid = BARE.replace("ri_aux = false", "ri_basis = missing-test-rifit");
    assert!(Calculation::from_text(&invalid, "water.inp")
        .and_then(|job| job.validate())
        .is_err());
    Ok(())
}

/// Ground-state analytical B2PLYP force constants in hartree/bohr².
/// The reference values come from the full Cartesian AO-panel/ordered-pair
/// implementation at this fixed (unoptimised) geometry. A small input
/// budget exercises the lifetime accounting for integral and PT2 histories.
/// It is a solver budget, not an operating-system limit on process RSS.
#[test]
fn fitted_b2plyp_force_constants_with_a_small_workspace() -> Result<()> {
    let source = r#"
nproc = 4
memory = 163

method = RKS B2PLYP
basis = cc-pVDZ
todo = Hessian

charge = 0
multi = 1
xyz = [
  C    0.00000000    0.00000000   -0.60298508
  O    0.00000000    0.00000000    0.60539399
  H    0.00000000    0.93467313   -1.18217476
  H    0.00000000   -0.93467313   -1.18217476
]

@scf
  max_iterations = 150
  energy_threshold = 1e-10
  density_threshold = 1e-8
end
"#;
    let out = Calculation::from_text(source, "formaldehyde.inp")?.run()?;
    ensure!(out.hessian_kind.as_deref() == Some("analytical"));
    ensure!(out.jk_basis.as_deref() == Some(JK));
    ensure!(out.correlation_basis.as_deref() == Some(AUX));
    ensure!(out.frozen_occupied_orbitals == Some(2));
    ensure!((out.energy_hartree + 114.40023514934).abs() < 1e-8);
    let h = out.hessian_hartree_per_bohr2.context("missing Hessian")?;
    ensure!(h.len() == 12 && h.iter().all(|row| row.len() == 12));
    let norm = h.iter().flatten().map(|x| x * x).sum::<f64>().sqrt();
    ensure!((norm - 2.03498809669743).abs() < 2e-7);
    ensure!((h[0][0] - 0.16619543003533).abs() < 2e-7);
    ensure!((h[2][5] + 0.78738895953897).abs() < 2e-7);
    for (i, row) in h.iter().enumerate() {
        for (j, v) in row.iter().enumerate() {
            ensure!((v - h[j][i]).abs() < 1e-10);
        }
        for axis in 0..3 {
            ensure!(row.iter().skip(axis).step_by(3).sum::<f64>().abs() < 1e-8);
        }
    }
    Ok(())
}
