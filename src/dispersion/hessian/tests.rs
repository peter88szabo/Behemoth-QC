//! Independent checks against the production molecular gradients. The
//! geometry is asymmetric and non-planar to exercise all Cartesian blocks.
use super::*;
use crate::dispersion::{
    dft_d3::{D3Config, D3Damping::*},
    dft_d4::D4Config,
    evaluate_molecular_corrections,
    gcp::GcpConfig,
};

/// Compare every column with central differences of the existing forces,
/// plus the independent energy, gradient, symmetry and translation checks.
fn compare(o: MolecularCorrectionOptions, charge: isize) -> Result<()> {
    let m = Molecule::new(
        "4
CH2O
C 0.1 0.0 0.1
O 0.17 0.11 1.31
H 0.92 -0.02 -0.57
H -0.84 0.24 -0.37
",
    )
    .charge(charge);
    on_molecule(o, m)
}

/// Check full Cartesian blocks even on a line, where angle-based ATM
/// formulas can have singular intermediate derivatives.
fn on_molecule(o: MolecularCorrectionOptions, m: Molecule) -> Result<()> {
    let charge = m.charge;
    let r = evaluate_molecular_corrections(&m, &o)?;
    let h = checked(&m, &o, &r)?.unwrap();
    let mut err: f64 = 0.;
    let dx = 2e-5;
    for x in 0..h.nrows() {
        let gradient = |delta: f64| -> Result<Vec<[f64; 3]>> {
            let mut d = m.clone();
            d.atom[x / 3].coord[x % 3] += delta;
            d.xyz[x / 3][x % 3] += delta;
            Ok(evaluate_molecular_corrections(&d, &o)?.gradient)
        };
        let p = gradient(dx)?;
        let q = gradient(-dx)?;
        for y in 0..h.ncols() {
            let diff = (p[y / 3][y % 3] - q[y / 3][y % 3]) / (2. * dx);
            err = err.max((diff - h[[y, x]]).abs());
            assert!((h[[x, y]] - h[[y, x]]).abs() < 2e-12);
        }
        for a in 0..3 {
            let sum: f64 = (a..h.ncols()).step_by(3).map(|y| h[[x, y]]).sum();
            assert!(sum.abs() < 2e-12);
        }
    }
    eprintln!("correction {o:?} q={charge} max |dG - H|={err:.3e}");
    assert!(err < 3e-9);
    Ok(())
}

/// Include a third-row gCP pair, a straight ATM triangle and an isolated
/// atom. Check the joint correction on the same geometry and total charge.
#[test]
fn linear_and_isolated_corrections() -> Result<()> {
    for (xyz, net) in [
        (
            "3
linear
O 0.0 0.0 -1.16
C 0.0 0.0 0.0
O 0.0 0.0 1.16
",
            0,
        ),
        (
            "3
bent
S 0.0 0.0 0.0
Cl 1.92 0.1 0.0
Cl -0.5 1.87 0.2
",
            -1,
        ),
        (
            "1
isolated
Ne 0.0 0.0 0.0
",
            0,
        ),
    ] {
        let m = Molecule::new(xyz).charge(net);
        for use_d4 in [false, true] {
            let o = MolecularCorrectionOptions {
                d3: (!use_d4).then(|| D3Config::new("pbe", Rational).with_three_body(true)),
                d4: use_d4.then(|| D4Config::new("pbe0").with_three_body(true)),
                gcp: Some(GcpConfig::new("pbeh3c", "")),
                ..Default::default()
            };
            on_molecule(o, m.clone())?;
        }
    }
    Ok(())
}

#[test]
fn d3_damping_and_three_body() -> Result<()> {
    // These are all the damping families with published PBE parameters
    // in the bundled database. Include the interior of a smooth cutoff.
    for family in [
        Rational,
        Zero,
        ModifiedRational,
        ModifiedZero,
        OptimizedPower,
        Cso,
    ] {
        let mut d3 = D3Config::new("pbe", family).with_three_body(true);
        d3.two_body_cutoff_bohr = 4.5;
        d3.three_body_cutoff_bohr = 4.5;
        d3.cutoff_smoothing_width_bohr = 2.;
        compare(
            MolecularCorrectionOptions {
                d3: Some(d3),
                ..Default::default()
            },
            0,
        )?;
    }
    Ok(())
}

#[test]
fn d4_eeq_and_neutral_three_body() -> Result<()> {
    for charge in [-1, 0, 1] {
        let mut d4 = D4Config::new("pbe0").with_three_body(charge != 0);
        if charge == 1 {
            d4.two_body_cutoff_bohr = 4.5;
            d4.three_body_cutoff_bohr = 4.5;
            d4.cutoff_smoothing_width_bohr = 2.;
        }
        compare(
            MolecularCorrectionOptions {
                d4: Some(d4),
                ..Default::default()
            },
            charge,
        )?;
    }
    Ok(())
}

#[test]
fn chg_counterpoise_and_short_range_terms() -> Result<()> {
    compare(
        MolecularCorrectionOptions {
            chg: true,
            ..Default::default()
        },
        0,
    )?;
    for method in [
        "hf3c", "pbeh3c", "hse3c", "b973c", "b3pbe3c", "r2scan3c", "b3lyp",
    ] {
        let gcp = GcpConfig::new(method, if method == "b3lyp" { "6-31G(d)" } else { "" });
        compare(
            MolecularCorrectionOptions {
                gcp: Some(gcp),
                ..Default::default()
            },
            0,
        )?;
    }
    Ok(())
}
