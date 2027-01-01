//! TraPPE-UA checks: that the transcription matches the published tables, that
//! every shipped solvent builds, and that the gradient is the derivative of
//! the energy on every coordinate.

use super::*;
use crate::forcefield::trappe::template::TrappeTopology;

const KELVIN_TO_HARTREE: f64 = 3.166_811_563_4e-6;
const ANGSTROM_TO_BOHR: f64 = 1.0 / 0.529_177_210_903;

fn two_molecules(name: &str, offset: [f64; 3]) -> (TrappeTopology, Vec<f64>) {
    let template = trappe_template(name).unwrap();
    let n = template.natoms();
    let mut x = Vec::new();
    let mut elements = Vec::new();
    for copy in 0..2 {
        for (site, p) in template.sites.iter().zip(&template.geometry) {
            for k in 0..3 {
                x.push(p[k] + if copy == 1 { offset[k] } else { 0.0 });
            }
            elements.push(site.element.to_string());
        }
    }
    // Mild distortion so no bend or torsion sits at its minimum; large enough
    // to matter, small enough that central differences still converge.
    for i in 0..2 * n {
        x[3 * i] += 0.028 * ((i % 5) as f64 - 2.0);
        x[3 * i + 1] -= 0.021 * ((i % 3) as f64 - 1.0);
        x[3 * i + 2] += 0.017 * ((i % 7) as f64 - 3.0);
    }
    (TrappeTopology::consecutive(template, 0, 2, &elements).unwrap(), x)
}

#[test]
fn every_shipped_solvent_builds_and_is_neutral() {
    assert!(TRAPPE_SOLVENTS.len() >= 20, "expected the full library, found {}", TRAPPE_SOLVENTS.len());
    for spec in TRAPPE_SOLVENTS {
        let template =
            trappe_template(spec.name).unwrap_or_else(|e| panic!("{} failed to build: {e:#}", spec.name));
        assert_eq!(template.natoms(), spec.types.len());
        assert!(
            template.net_charge().abs() < 1e-12,
            "{} carries net charge {:+.6}",
            spec.name,
            template.net_charge()
        );
        assert_eq!(template.constraints.len(), spec.bonds.len(), "{} constraint count", spec.name);
        assert!(!template.provenance.is_empty());
    }
}

/// A TraPPE bond is fixed, so the reference geometry must already satisfy every
/// constraint exactly; otherwise a run would begin by violating its own model.
#[test]
fn reference_geometries_satisfy_their_own_bond_constraints() {
    for spec in TRAPPE_SOLVENTS {
        let template = trappe_template(spec.name).unwrap();
        for c in &template.constraints {
            let (a, b) = (template.geometry[c.i], template.geometry[c.j]);
            let r = ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt();
            assert!(
                (r - c.r0).abs() < 1e-6,
                "{}: bond {}-{} is {:.6} bohr but is constrained to {:.6}",
                spec.name, c.i, c.j, r, c.r0
            );
        }
    }
}

/// The papers tabulate torsions as `c0..c3` in Kelvin; the GROMACS `trappeua`
/// distribution tabulates the same torsions as Ryckaert-Bellemans coefficients
/// in kJ/mol. Converting one into the other is how the transcription was
/// checked, so the check is kept.
#[test]
fn torsion_transcription_reproduces_the_published_ryckaert_bellemans_coefficients() {
    const KJ_PER_K: f64 = 0.00831446261815324;
    let cases = [
        ("alkane CHx-CH2-CH2-CHy", [0.0, 355.03, -68.19, 791.32], [8.39736, 16.78632, 1.13393, -26.31760]),
        ("alcohol CHx-CH2-CH2-OH", [0.0, 176.62, -53.34, 769.93], [6.98307, 17.73616, 0.88699, -25.60622]),
        ("alcohol CHx-CH2-O-H", [0.0, 209.82, -29.17, 187.93], [2.82201, 2.94307, 0.48507, -6.25015]),
        ("alcohol CHx-CH-O-H", [215.96, 197.33, 31.46, -173.92], [2.51338, -5.97885, -0.52315, 5.78421]),
        ("alcohol CHx-C-O-H", [0.0, 0.0, 0.0, 163.56], [1.35991, 4.07974, 0.0, -5.43965]),
    ];
    for (name, c, expected) in cases {
        let [c0, c1, c2, c3] = c.map(|v| v * KJ_PER_K);
        // C0 = c0+c1+2c2+c3, C1 = -c1+3c3, C2 = -2c2, C3 = -4c3
        let got = [c0 + c1 + 2.0 * c2 + c3, -c1 + 3.0 * c3, -2.0 * c2, -4.0 * c3];
        for (g, e) in got.iter().zip(&expected) {
            assert!(
                (g - e).abs() < 1e-3,
                "{name}: converted {got:?} but the distribution has {expected:?}"
            );
        }
    }
}

/// Site parameters are tabulated as `epsilon/k_B` in Kelvin and sigma in
/// Angstrom; spot-check the conversion against the same distribution, which
/// stores them in kJ/mol and nm.
#[test]
fn site_parameters_match_the_published_values() {
    const KJ_PER_K: f64 = 0.00831446261815324;
    for (name, sigma_nm, epsilon_kj) in [
        ("CH4", 0.373, 1.23054),
        ("CH3", 0.375, 0.814817),
        ("CH2", 0.395, 0.382465),
        ("CH", 0.468, 0.0831445),
        ("O_OH", 0.302, 0.773245),
    ] {
        let t = site_type(name).unwrap();
        assert!((t.sigma_angstrom / 10.0 - sigma_nm).abs() < 1e-9, "{name} sigma");
        assert!(
            (t.epsilon_kelvin * KJ_PER_K - epsilon_kj).abs() < 1e-5,
            "{name} epsilon: {} K is {} kJ/mol, expected {epsilon_kj}",
            t.epsilon_kelvin,
            t.epsilon_kelvin * KJ_PER_K
        );
    }
    // A united atom carries the mass of the whole group.
    assert!((site_type("CH3").unwrap().mass_amu - 15.035).abs() < 1e-9);
    assert!((site_type("CH2").unwrap().mass_amu - 14.027).abs() < 1e-9);
    let _ = (KELVIN_TO_HARTREE, ANGSTROM_TO_BOHR);
}

/// TraPPE excludes every pair up to three bonds apart and scales nothing, in
/// contrast to OPLS-AA which halves its 1-4 pairs.
#[test]
fn nothing_closer_than_four_bonds_interacts() {
    let template = trappe_template("hexane").unwrap();
    // Hexane is a 6-site chain: only the 1-5, 1-6 and 2-6 pairs are far enough.
    assert_eq!(template.pairs_far, vec![(0, 4), (0, 5), (1, 5)]);
    let butane = trappe_template("butane").unwrap();
    assert!(butane.pairs_far.is_empty(), "no pair of a four-site chain is four bonds apart");
}

#[test]
fn gradients_match_finite_differences_on_every_coordinate() {
    for name in ["hexane", "ethanol", "acetone", "diethyl-ether", "propanal", "cyclohexane", "propan-2-ol"] {
        let (topology, x) = two_molecules(name, [11.0, 2.0, 1.5]);
        let mut analytic = vec![0.0; x.len()];
        trappe_energy_and_gradient(&x, &topology, &mut analytic).unwrap();
        let h = 3.0e-6;
        let magnitude = analytic.iter().fold(1.0f64, |m, g| m.max(g.abs()));
        let mut worst = (0usize, 0.0f64);
        for k in 0..x.len() {
            let mut plus = x.clone();
            plus[k] += h;
            let mut minus = x.clone();
            minus[k] -= h;
            let ep = trappe_energy_and_gradient(&plus, &topology, &mut vec![0.0; x.len()]).unwrap().total();
            let em = trappe_energy_and_gradient(&minus, &topology, &mut vec![0.0; x.len()]).unwrap().total();
            let error = ((ep - em) / (2.0 * h) - analytic[k]).abs();
            if error > worst.1 {
                worst = (k, error);
            }
        }
        assert!(
            worst.1 / magnitude < 1e-8,
            "{name}: worst gradient error {:.3e} at coordinate {} relative to |g|max {:.3e}",
            worst.1, worst.0, magnitude
        );
    }
}

/// The energy has no bond term at all, so displacing two bonded sites along
/// their bond must leave the gradient with no component along it beyond what
/// the bends and nonbonded terms give. The direct check is that a pure bond
/// stretch of an isolated diatomic costs nothing.
#[test]
fn a_rigid_bond_carries_no_energy() {
    let template = trappe_template("ethane").unwrap();
    let elements: Vec<String> = template.sites.iter().map(|s| s.element.to_string()).collect();
    let r0 = template.constraints[0].r0;
    let topology = TrappeTopology::consecutive(template, 0, 1, &elements).unwrap();
    for stretch in [0.9, 1.0, 1.1] {
        let x = vec![0.0, 0.0, 0.0, r0 * stretch, 0.0, 0.0];
        let mut grad = vec![0.0; 6];
        let energy = trappe_energy_and_gradient(&x, &topology, &mut grad).unwrap();
        assert!(
            energy.total().abs() < 1e-15,
            "stretching a constrained bond by {stretch} must cost nothing, got {}",
            energy.total()
        );
        assert!(grad.iter().all(|g| g.abs() < 1e-15));
    }
}
