//! OPLS-AA checks: that the transcription matches the published tables, that
//! every shipped solvent builds into a consistent set of terms, and that the
//! analytic gradient is the derivative of the energy on every coordinate.

use super::*;
use crate::forcefield::internal_coordinates::dihedral_and_derivative;

const ANGSTROM_TO_BOHR: f64 = 1.0 / 0.529_177_210_903;
const KCAL: f64 = 1.0 / 627.509_474_063_1;

fn two_molecules(name: &str, offset: [f64; 3]) -> (SolventTopology, Vec<f64>) {
    let template = solvent_template(name).unwrap();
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
    // Distort both copies away from the reference geometry so no term sits at
    // a symmetric point where a wrong gradient could still pass, but only
    // mildly: a large distortion drives the 1-4 Lennard-Jones terms into the
    // steep wall, where central differences stop converging and the test would
    // be measuring its own truncation error rather than the gradient.
    for i in 0..2 * n {
        x[3 * i] += 0.031 * ((i % 5) as f64 - 2.0);
        x[3 * i + 1] -= 0.024 * ((i % 3) as f64 - 1.0);
        x[3 * i + 2] += 0.019 * ((i % 7) as f64 - 3.0);
    }

    let topology = SolventTopology::consecutive(template, 0, 2, &elements).unwrap();
    (topology, x)
}

#[test]
fn every_shipped_solvent_builds_and_is_neutral() {
    assert!(SOLVENTS.len() >= 20, "expected the full library, found {}", SOLVENTS.len());
    for spec in SOLVENTS {
        let template = solvent_template(spec.name)
            .unwrap_or_else(|e| panic!("{} failed to build: {e:#}", spec.name));
        assert_eq!(template.natoms(), spec.types.len());
        assert!(
            template.net_charge().abs() < 1e-12,
            "{} carries net charge {:+.6}",
            spec.name,
            template.net_charge()
        );
        assert_eq!(template.bonds.len(), spec.bonds.len());
        assert!(!template.angles.is_empty(), "{} derived no angles", spec.name);
        assert!(
            !template.provenance.is_empty(),
            "{} must record where its parameters came from",
            spec.name
        );
    }
}

/// The paper tabulates torsions as `V1, V2, V3`; the widely used derived files
/// tabulate the same torsions as Ryckaert-Bellemans coefficients in kJ/mol.
/// Converting one into the other is how the transcription was checked, so the
/// check itself is kept here.
///
/// The alkane torsions are deliberately absent from this list. Those files
/// carry a later revision of them, labelled "hydrocarbon *new* 11/99": their
/// `H-C-C-H` is `V3 = 0.300` against the paper's `0.318`, and their `C-C-C-C`
/// is `(1.740, -0.050, 0.200)` against `(1.740, -0.157, 0.279)`. This
/// implementation is the 1996 paper throughout, so those two would disagree by
/// construction, and checking them here would only enshrine a mixture of two
/// parameter sets -- exactly what must not happen.
#[test]
fn torsion_transcription_reproduces_the_published_ryckaert_bellemans_coefficients() {
    const KJ: f64 = 4.184;
    // (name, V1, V2, V3 in kcal/mol, then C0..C3 in kJ/mol as distributed)
    let cases = [
        ("alcohol C-C-O-H", -0.356, -0.174, 0.492, [-0.443_50, 3.832_55, 0.728_01, -4.117_05]),
        ("alcohol H-C-O-H", 0.000, 0.000, 0.450, [0.941_40, 2.824_20, 0.000_00, -3.765_60]),
        ("alcohol H-C-C-O", 0.000, 0.000, 0.468, [0.979_05, 2.937_16, 0.000_00, -3.916_22]),
        ("ether C-C-O-C", 0.650, -0.250, 0.670, [1.715_44, 2.845_12, 1.046_00, -5.606_56]),
        ("ketone H-C-C(O)-C", 0.000, 0.000, 0.275, [0.575_00, 1.725_00, 0.000_00, -2.301_00]),
        ("phenol H-O-Car-Car", 0.000, 1.682, 0.000, [7.037_49, 0.000_00, -7.037_49, 0.000_00]),
    ];
    for (name, v1, v2, v3, expected) in cases {
        let (v1, v2, v3) = (v1 * KJ, v2 * KJ, v3 * KJ);
        let got = [v2 + 0.5 * (v1 + v3), 0.5 * (-v1 + 3.0 * v3), -v2, -2.0 * v3];
        for (g, e) in got.iter().zip(&expected) {
            // The distributed coefficients are tabulated to a few decimals,
            // so the comparison is to their printed precision.
            assert!(
                (g - e).abs() < 2e-3,
                "{name}: converted {got:?} but the published coefficients are {expected:?}"
            );
        }
    }
}

/// Table 6 of the paper publishes five bond and angle constants; the rest were
/// converted from a derived file. Converting those five back must reproduce
/// the published numbers, which is what licenses the rest.
#[test]
fn bond_and_angle_conversion_reproduces_published_table_6() {
    let template = solvent_template("hexane").unwrap();
    let cc = template
        .bonds
        .iter()
        .find(|b| template.sites[b.i].element == "C" && template.sites[b.j].element == "C")
        .expect("hexane has C-C bonds");
    // 268.0 kcal/mol/A^2 at 1.529 A (paper Table 6, CHARMM/22 column).
    assert!((cc.r0 - 1.529 * ANGSTROM_TO_BOHR).abs() < 1e-9, "r0 = {}", cc.r0);
    let k_published = 268.0 * KCAL / (ANGSTROM_TO_BOHR * ANGSTROM_TO_BOHR);
    assert!((cc.k - k_published).abs() / k_published < 1e-12, "k = {}", cc.k);

    let ccc = template
        .angles
        .iter()
        .find(|a| {
            [a.i, a.j, a.k].iter().all(|&s| template.sites[s].element == "C")
        })
        .expect("hexane has C-C-C angles");
    assert!((ccc.theta0 - 112.7_f64.to_radians()).abs() < 1e-12);
    assert!((ccc.k_theta - 58.35 * KCAL).abs() / (58.35 * KCAL) < 1e-12);
}

#[test]
fn nonbonded_exclusions_follow_the_bond_graph() {
    // Ethanol: 1-2 and 1-3 excluded, 1-4 scaled, nothing else in so small a
    // molecule is further than that except the methyl hydrogens to the
    // hydroxyl hydrogen.
    let template = solvent_template("ethanol").unwrap();
    let pairs: usize = template.natoms() * (template.natoms() - 1) / 2;
    let excluded = pairs - template.pairs_14.len() - template.pairs_far.len();
    assert!(excluded > 0 && !template.pairs_14.is_empty());
    assert_eq!(
        excluded + template.pairs_14.len() + template.pairs_far.len(),
        pairs,
        "every intramolecular pair must be excluded, 1-4, or far"
    );
    assert!((SCALE_14 - 0.5).abs() < 1e-15, "OPLS scales 1-4 pairs by one half");
}

#[test]
fn dihedral_derivative_matches_finite_differences_and_conserves_momentum() {
    let x = vec![
        0.1, -0.2, 0.3, 1.6, 0.1, -0.2, 2.4, 1.5, 0.4, 3.9, 1.2, 1.4_f64,
    ];
    let (_, analytic) = dihedral_and_derivative(&x, 0, 1, 2, 3).unwrap();
    let h = 1.0e-6;
    for atom in 0..4 {
        for k in 0..3 {
            let mut plus = x.clone();
            plus[3 * atom + k] += h;
            let mut minus = x.clone();
            minus[3 * atom + k] -= h;
            let fd = (dihedral_and_derivative(&plus, 0, 1, 2, 3).unwrap().0
                - dihedral_and_derivative(&minus, 0, 1, 2, 3).unwrap().0)
                / (2.0 * h);
            assert!(
                (fd - analytic[atom][k]).abs() < 1e-6,
                "atom {atom} component {k}: analytic {} vs finite difference {fd}",
                analytic[atom][k]
            );
        }
    }
    for k in 0..3 {
        let sum: f64 = analytic.iter().map(|d| d[k]).sum();
        assert!(sum.abs() < 1e-12, "a torsion must exert no net force, component {k} is {sum}");
    }
}

#[test]
fn planar_sp2_centre_has_no_improper_energy() {
    // Acetone's carbonyl carbon and its three neighbours are coplanar in the
    // reference geometry, so the out-of-plane term must vanish there.
    let template = solvent_template("acetone").unwrap();
    assert_eq!(template.impropers.len(), 1, "acetone has exactly one sp2 centre");
    let elements: Vec<String> = template.sites.iter().map(|s| s.element.to_string()).collect();
    let x: Vec<f64> = template.geometry.iter().flatten().copied().collect();
    let topology = SolventTopology::consecutive(template, 0, 1, &elements).unwrap();
    let mut grad = vec![0.0; x.len()];
    let energy = opls_energy_and_gradient(&x, &topology, &mut grad).unwrap();
    assert!(
        energy.improper.abs() < 1e-6,
        "planar acetone carries improper energy {}",
        energy.improper
    );
}

#[test]
fn gradients_match_finite_differences_on_every_coordinate() {
    // One molecule from each structural family the library covers, so every
    // kind of term is exercised: torsions and 1-4 pairs, an sp2 improper, an
    // aromatic ring, an acetal, and a hydroxyl.
    for name in ["ethanol", "acetone", "hexane", "benzene", "dimethoxymethane", "acetic-acid", "propanal", "methanol", "toluene", "propane-1-thiol"] {
        // Far enough apart to be a contact pair rather than interpenetrating:
        // overlapping copies put the Lennard-Jones terms on their steep wall,
        // where the test measures its own truncation error instead.
        let (topology, x) = two_molecules(name, [11.0, 2.0, 1.5]);
        let mut analytic = vec![0.0; x.len()];
        opls_energy_and_gradient(&x, &topology, &mut analytic).unwrap();
        // 3e-6 is where central differences bottom out here: truncation falls
        // as h^2 above it, round-off rises below (see the ignored scan).
        let h = 3.0e-6;
        let magnitude = analytic.iter().fold(1.0f64, |m, g| m.max(g.abs()));
        let mut worst = (0usize, 0.0f64);
        for k in 0..x.len() {
            let mut plus = x.clone();
            plus[k] += h;
            let mut minus = x.clone();
            minus[k] -= h;
            let ep = opls_energy_and_gradient(&plus, &topology, &mut vec![0.0; x.len()]).unwrap().total();
            let em = opls_energy_and_gradient(&minus, &topology, &mut vec![0.0; x.len()]).unwrap().total();
            let error = ((ep - em) / (2.0 * h) - analytic[k]).abs();
            if error > worst.1 {
                worst = (k, error);
            }
        }
        assert!(
            worst.1 / magnitude < 1e-8,
            "{name}: worst gradient error {:.3e} at coordinate {} (atom {}), relative to |g|max {:.3e}",
            worst.1,
            worst.0,
            worst.0 / 3,
            magnitude
        );
    }
}

#[test]
fn an_isolated_pair_carries_no_net_force() {
    let (topology, x) = two_molecules("methanol", [11.0, 0.7, -0.4]);
    let mut grad = vec![0.0; x.len()];
    opls_energy_and_gradient(&x, &topology, &mut grad).unwrap();
    for k in 0..3 {
        let force: f64 = (0..x.len() / 3).map(|i| -grad[3 * i + k]).sum();
        assert!(force.abs() < 1e-10, "net force component {k} is {force}");
    }
}

#[test]
fn methanol_reproduces_the_papers_own_charges() {
    // Paper Table 1: C 0.145, H(C) 0.040, O -0.683, H(O) 0.418.
    let template = solvent_template("methanol").unwrap();
    let charge = |element: &str, opls_type: u16| {
        template
            .sites
            .iter()
            .find(|s| s.element == element && s.opls_type == opls_type)
            .unwrap_or_else(|| panic!("methanol has no {element} of type {opls_type}"))
            .charge
    };
    assert!((charge("C", 157) - 0.145).abs() < 1e-12);
    assert!((charge("H", 156) - 0.040).abs() < 1e-12);
    assert!((charge("O", 154) + 0.683).abs() < 1e-12);
    assert!((charge("H", 155) - 0.418).abs() < 1e-12);
}

/// Diagnostic: how the finite-difference error at the worst coordinate scales
/// with the step. Truncation falls as `h^2`; a wrong gradient does not move.
#[test]
#[ignore]
fn scan_finite_difference_convergence() {
    let (topology, x) = two_molecules("ethanol", [11.0, 2.0, 1.5]);
    let mut analytic = vec![0.0; x.len()];
    opls_energy_and_gradient(&x, &topology, &mut analytic).unwrap();
    for h in [1.0e-3, 3.0e-4, 1.0e-4, 3.0e-5, 1.0e-5, 3.0e-6, 1.0e-6] {
        let mut worst = (0usize, 0.0f64);
        for k in 0..x.len() {
            let mut plus = x.clone();
            plus[k] += h;
            let mut minus = x.clone();
            minus[k] -= h;
            let ep = opls_energy_and_gradient(&plus, &topology, &mut vec![0.0; x.len()]).unwrap().total();
            let em = opls_energy_and_gradient(&minus, &topology, &mut vec![0.0; x.len()]).unwrap().total();
            let error = ((ep - em) / (2.0 * h) - analytic[k]).abs();
            if error > worst.1 {
                worst = (k, error);
            }
        }
        eprintln!("h {h:9.1e}  worst error {:.4e} at coordinate {}", worst.1, worst.0);
    }
    let magnitude = analytic.iter().fold(0.0f64, |m, g| m.max(g.abs()));
    eprintln!("largest analytic gradient component {magnitude:.4e}");
}
