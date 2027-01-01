use ndarray::Array2;
use serde::Deserialize;

use super::*;
use crate::hamiltonian::hartree_fock::RhfBasisRepresentation::{self, Cartesian, Spherical};
use crate::molecule::{Molecule, Primitive};
use crate::utils::orbitaltype::OrbitalType;

const WATER: &str = "3
water
O 0.08 -0.12 0.03
H 0.24 0.19 0.93
H 0.94 -0.23 -0.19
";
const SITES: [[f64; 3]; 2] = [[4.2, 1.3, 0.7], [-3.1, 1.8, 3.6]];
const CHARGES: [f64; 2] = [0.4, -0.3];

fn environment(positions: &[[f64; 3]], charges: &[f64]) -> PointChargeEnvironment {
    assert_eq!(positions.len(), charges.len());
    PointChargeEnvironment::new(
        positions
            .iter()
            .zip(charges)
            .map(|(&r, &q)| PointCharge::new(q, r, LengthUnit::Bohr).unwrap())
            .collect(),
    )
}

fn water() -> Molecule {
    Molecule::new(WATER).basis("def2-svp")
}

fn matrix(rows: &[Vec<f64>]) -> Array2<f64> {
    let n = rows.len();
    assert!(rows.iter().all(|row| row.len() == n));
    Array2::from_shape_vec((n, n), rows.iter().flatten().copied().collect()).unwrap()
}

fn max_error<'a>(
    a: impl IntoIterator<Item = &'a f64>,
    b: impl IntoIterator<Item = &'a f64>,
) -> f64 {
    a.into_iter()
        .zip(b)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max)
}

fn set_position(mol: &mut Molecule, atom: usize, position: [f64; 3]) {
    mol.atom[atom].coord = position;
    mol.xyz[atom] = position;
}

#[test]
fn parser_preserves_site_order_and_converts_explicit_units() {
    // Independent reciprocal of the established XYZ factor 1.8897259886.
    // A one-bohr external site must agree with the corresponding QM atom.
    let e = PointChargeEnvironment::from_text(
        "# external field
3
0.5 0.5291772489940979 0 0 # site 1

-0.2 0 0 1.0583544979881958
0 1 2 3
",
        LengthUnit::Angstrom,
    )
    .unwrap();
    assert_eq!(e.charges().len(), 3);
    assert!((e.charges()[0].position_bohr()[0] - 1.0).abs() < 1e-14);
    assert!((e.charges()[1].position_bohr()[2] - 2.0).abs() < 1e-14);
    assert_eq!(
        e.charges()[2].position_bohr(),
        Molecule::new("H 1 2 3").atom[0].coord
    );
    assert_eq!(BOHR_TO_ANGSTROM, 1.0 / 1.889_725_988_6);
    assert_eq!(e.charges()[1].charge(), -0.2);
    assert_eq!(e.charges()[2].charge(), 0.0);
    let bohr = PointChargeEnvironment::from_text(
        "1
-0.5 1 2 3
",
        LengthUnit::Bohr,
    )
    .unwrap();
    assert_eq!(bohr.charges()[0].position_bohr(), [1.0, 2.0, 3.0]);
    assert!(PointChargeEnvironment::from_text(
        "0
# empty field
",
        LengthUnit::Bohr
    )
    .unwrap()
    .charges()
    .is_empty());
}

#[test]
fn parser_rejects_nonfinite_truncated_and_ambiguous_input() {
    for text in [
        "",
        "2
0.5 1 2 3
",
        "0
0.5 1 2 3
",
        "-1
",
        "1 2\n",
        "1
0.5 1 2
",
        "1
0.5 1 2 3 N
",
        "1
0.5 1 2 3 99
",
        "1
NaN 1 2 3
",
        "1
0.5 inf 2 3
",
        "1
0.5 a 2 3
",
    ] {
        assert!(
            PointChargeEnvironment::from_text(text, LengthUnit::Bohr).is_err(),
            "accepted {text:?}"
        );
    }
    assert!(PointCharge::new(f64::INFINITY, [0.0; 3], LengthUnit::Bohr).is_err());
    assert!(PointCharge::new(1.0, [f64::NAN; 3], LengthUnit::Bohr).is_err());
}

#[test]
fn single_normalized_gaussian_has_correct_sign_and_full_density_factor() {
    let alpha = 0.7;
    let charge = 0.4;
    let mut mol = Molecule::new(
        "1
ghost basis
H 0 0 0
",
    );
    mol.atom[0].nproton = 0;
    mol.atom[0].basis.shells = vec![Primitive {
        orbital: OrbitalType::S,
        exponents: vec![alpha],
        coefficients: vec![1.0],
        ..Primitive::default()
    }];
    // A charge at a basis center is integrable; only a nonzero nuclear charge
    // would make the classical contribution singular here.
    let prepared =
        PreparedGaussianEmbedding::new(&mut mol, &environment(&[[0.0; 3]], &[charge]), Cartesian)
            .unwrap();
    let expected = -2.0 * charge * (2.0 * alpha / std::f64::consts::PI).sqrt();
    assert!((prepared.potential()[(0, 0)] - expected).abs() < 1e-13);
    let density = Array2::from_elem((1, 1), 2.0);
    let energy = prepared.energy(&density).unwrap();
    assert!((energy.electronic - 2.0 * expected).abs() < 1e-13);
    assert_eq!(energy.nuclear, 0.0);
    let g = prepared.gradient(&density).unwrap();
    assert_eq!(g.qm_gradient, vec![[0.0; 3]]);
    assert_eq!(g.point_charge_gradient, vec![[0.0; 3]]);
}

#[test]
fn empty_and_zero_fields_are_exactly_zero_and_singular_nuclear_pairs_are_rejected() {
    let mut mol = water();
    let r = mol.atom[0].coord;
    for env in [PointChargeEnvironment::default(), environment(&[r], &[0.0])] {
        let prepared = PreparedGaussianEmbedding::new(&mut mol, &env, Spherical).unwrap();
        assert!(prepared.potential().iter().all(|v| *v == 0.0));
        let p = Array2::eye(prepared.potential().nrows());
        assert_eq!(prepared.energy(&p).unwrap().total(), 0.0);
        let g = prepared.gradient(&p).unwrap();
        assert_eq!(g.point_charge_gradient.len(), env.charges().len());
        assert!(g
            .qm_gradient
            .iter()
            .chain(&g.point_charge_gradient)
            .flatten()
            .all(|v| *v == 0.0));
    }
    for q in [0.5, -0.5] {
        assert!(
            PreparedGaussianEmbedding::new(&mut mol, &environment(&[r], &[q]), Cartesian).is_err()
        );
    }
}

/// Identical Angstrom coordinates must trigger the same classical pole
/// check at every origin. The inline input path used to round the QM side
/// of the pair to twelve fractional digits before the XYZ reader saw it.
#[test]
fn translated_angstrom_coincidences_are_rejected_in_xyz_and_inline_input() {
    use crate::utils::input_file::BehemothInput;

    for coordinates in [
        "0 0 0",
        "1 0 0",
        "10 0 0",
        "-3.141592653589793 0.000000000000501 12.345678901234567",
    ] {
        let atom = format!("H {coordinates}");
        let input = BehemothInput::parse_str(
            &format!(
                "method = HF
basis = sto-3g
xyz = [
{atom}
]
"
            ),
            "coincident.inp",
        )
        .unwrap();
        for geometry in [atom.as_str(), input.geometry.xyz_angstrom.as_str()] {
            let mut mol = Molecule::new(geometry).basis("sto-3g");
            let sites = PointChargeEnvironment::from_text(
                &format!(
                    "1
1 {coordinates}
"
                ),
                LengthUnit::Angstrom,
            )
            .unwrap();
            let result = PreparedGaussianEmbedding::new(&mut mol, &sites, Cartesian);
            match result {
                Err(error) => assert!(error.to_string().contains("coincident QM nucleus 1")),
                Ok(field) => panic!(
                    "coincident {coordinates} accepted with energy {:.8} Eh",
                    field.nuclear_energy()
                ),
            }
            assert_eq!(mol.atom[0].coord, sites.charges()[0].position_bohr());
        }
    }
}

/// Reject the whole environment before modifying the HF/DFT Hamiltonian.
/// The first site is valid, while the second shares the second nucleus's
/// nonzero Angstrom coordinates. Both indices in the error are one-based.
#[test]
fn scf_rejects_translated_pole_before_changing_the_core() {
    let mut mol = Molecule::new(
        "\
H 2 3 4
H 2 3 4.75",
    )
    .basis("sto-3g");
    mol.method.coulomb_embedding = Some(
        PointChargeEnvironment::from_text(
            "2
0.1 0 0 0
-0.1 2 3 4.75
",
            LengthUnit::Angstrom,
        )
        .unwrap(),
    );
    let original = Array2::eye(2);
    let mut core = original.clone();
    let error = match prepare_scf(&mut mol, Spherical, &mut core) {
        Err(error) => error,
        Ok(_) => panic!("SCF accepted a nonzero site at the second nucleus"),
    };
    assert!(error
        .to_string()
        .contains("coincident QM nucleus 2 and nonzero point charge 2"));
    assert_eq!(core, original);
}

/// A bohr geometry serialized via the input reader may be one ulp away
/// from the identical site supplied directly in bohr. Such a pair is
/// singular. A real short displacement on a different axis remains valid.
#[test]
fn inline_bohr_geometry_and_direct_bohr_site_agree_to_roundoff() {
    use crate::utils::input_file::BehemothInput;
    let input = BehemothInput::parse_str(
        "method = HF
basis = sto-3g
xyz[bohr] = [
H 1.9 -3.8 0
]
",
        "bohr.inp",
    )
    .unwrap();
    let mut mol = Molecule::new(&input.geometry.xyz_angstrom).basis("sto-3g");
    let r = [1.9, -3.8, 0.0];
    assert!(max_error(&mol.atom[0].coord, &r) < 1.0e-15);
    let site = environment(&[r], &[-1.0]);
    assert_eq!(site.charges()[0].position_bohr(), r);
    assert!(PreparedGaussianEmbedding::new(&mut mol, &site, Cartesian).is_err());
    let far = [1.0e6, 0.0, 0.0];
    set_position(&mut mol, 0, far);
    let near = environment(&[[far[0], 1.0e-10, 0.0]], &[1.0]);
    let field = PreparedGaussianEmbedding::new(&mut mol, &near, Cartesian).unwrap();
    assert!((field.nuclear_energy() / 1.0e10 - 1.0).abs() < 1.0e-14);
}

/// A short but distinguishable Angstrom displacement is not a pole.
/// A zero-charge site at the nucleus and a nonzero site at a ghost are
/// permitted. Their electronic interaction is finite at a basis center.
#[test]
fn translated_ghost_zero_charge_and_close_sites_remain_valid() {
    let mut mol = Molecule::new(
        "\
H 10 0 0
Gh(H) 12 0 0
",
    )
    .basis("sto-3g");
    let sites = PointChargeEnvironment::from_text(
        "2
0 10 0 0
-1 12 0 0
",
        LengthUnit::Angstrom,
    )
    .unwrap();
    let field = PreparedGaussianEmbedding::new(&mut mol, &sites, Cartesian).unwrap();
    assert!((field.nuclear_energy() + 0.5 * BOHR_TO_ANGSTROM).abs() < 1.0e-14);
    let nearby = PointChargeEnvironment::from_text(
        "1
1 10.000000001 0 0
",
        LengthUnit::Angstrom,
    )
    .unwrap();
    let separation = nearby.charges()[0].position_bohr()[0] - mol.atom[0].coord[0];
    let close = PreparedGaussianEmbedding::new(&mut mol, &nearby, Cartesian).unwrap();
    assert!((separation / 1.8897259886e-9 - 1.0).abs() < 2.0e-6);
    assert!((close.nuclear_energy() * separation - 1.0).abs() < 1.0e-14);
}

/// A common translation leaves the Coulomb energy, Gaussian one-electron
/// integral and analytic gradients invariant at a fixed density. Check both
/// the nuclear and electronic terms to catch any split coordinate handling.
#[test]
fn translated_angstrom_field_preserves_both_energies_and_gradients() {
    let prepare = |x: f64| {
        let mut mol = Molecule::new(&format!("H {x} {} {}", -x, 0.5 * x)).basis("sto-3g");
        let site = PointCharge::new(
            -0.75,
            [x + 1.25, 0.75 - x, 0.5 * x - 0.25],
            LengthUnit::Angstrom,
        )
        .unwrap();
        let field = PointChargeEnvironment::new(vec![site]);
        let prepared = PreparedGaussianEmbedding::new(&mut mol, &field, Spherical).unwrap();
        let density = Array2::eye(1);
        (
            prepared.energy(&density).unwrap(),
            prepared.gradient(&density).unwrap(),
        )
    };
    let (energy, gradient) = prepare(0.0);
    for offset in [1.0, -10.0, 1000.0] {
        let (shifted, g) = prepare(offset);
        assert!((energy.nuclear - shifted.nuclear).abs() < 1.0e-12);
        assert!((energy.electronic - shifted.electronic).abs() < 1.0e-12);
        assert!(
            max_error(
                gradient.qm_gradient.iter().flatten(),
                g.qm_gradient.iter().flatten()
            ) < 1.0e-12
        );
        assert!(
            max_error(
                gradient.point_charge_gradient.iter().flatten(),
                g.point_charge_gradient.iter().flatten()
            ) < 1.0e-12
        );
    }
}

#[test]
fn classical_energy_excludes_mm_self_interactions_and_preserves_zero_sites() {
    let mut mol = Molecule::new(
        "1
H
H 0 0 0
",
    )
    .basis("sto-3g");
    let env = environment(
        &[[2.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0; 3]],
        &[0.4, -0.1, 0.0],
    );
    // Coincident MM sites must not cause a singularity or be merged/reordered.
    let prepared = PreparedGaussianEmbedding::new(&mut mol, &env, Cartesian).unwrap();
    let p = Array2::zeros(prepared.potential().dim());
    let e = prepared.energy(&p).unwrap();
    assert!((e.total() - 0.15).abs() < 1e-14);
    let g = prepared.gradient(&p).unwrap();
    assert!((g.qm_gradient[0][0] - 0.075).abs() < 1e-14);
    assert!((g.point_charge_gradient[0][0] + 0.1).abs() < 1e-14);
    assert!((g.point_charge_gradient[1][0] - 0.025).abs() < 1e-14);
    assert_eq!(g.point_charge_gradient[2], [0.0; 3]);
}

#[test]
fn gradients_match_all_qm_and_mm_finite_differences_through_d_shells() {
    for representation in [Cartesian, Spherical] {
        let mut mol = water();
        let env = environment(&SITES, &CHARGES);
        let prepared = PreparedGaussianEmbedding::new(&mut mol, &env, representation).unwrap();
        let n = prepared.potential().nrows();
        // Dense, positive-semidefinite frozen density that exercises cross-AO terms.
        let p = Array2::from_shape_fn((n, n), |(i, j)| {
            (1..=3)
                .map(|k| {
                    0.03 * ((i + 1) as f64 * k as f64).sin() * ((j + 1) as f64 * k as f64).sin()
                })
                .sum::<f64>()
        });
        let g = prepared.gradient(&p).unwrap();
        let step = 1e-4;
        let mut error: f64 = 0.0;
        for atom in 0..mol.atom.len() {
            for axis in 0..3 {
                let mut values = [0.0; 2];
                for (slot, sign) in [1.0, -1.0].into_iter().enumerate() {
                    let mut displaced = mol.clone();
                    let mut position = displaced.atom[atom].coord;
                    position[axis] += sign * step;
                    set_position(&mut displaced, atom, position);
                    values[slot] =
                        PreparedGaussianEmbedding::new(&mut displaced, &env, representation)
                            .unwrap()
                            .energy(&p)
                            .unwrap()
                            .total();
                }
                error = error.max(
                    (g.qm_gradient[atom][axis] - (values[0] - values[1]) / (2.0 * step)).abs(),
                );
            }
        }
        for site in 0..SITES.len() {
            for axis in 0..3 {
                let mut values = [0.0; 2];
                for (slot, sign) in [1.0, -1.0].into_iter().enumerate() {
                    let mut sites = SITES;
                    sites[site][axis] += sign * step;
                    values[slot] = PreparedGaussianEmbedding::new(
                        &mut mol,
                        &environment(&sites, &CHARGES),
                        representation,
                    )
                    .unwrap()
                    .energy(&p)
                    .unwrap()
                    .total();
                }
                error = error.max(
                    (g.point_charge_gradient[site][axis] - (values[0] - values[1]) / (2.0 * step))
                        .abs(),
                );
            }
        }
        println!(
            "{representation:?} all-coordinate frozen-density gradient max error: {error:.3e}"
        );
        assert!(error < 2e-8, "{representation:?}: {error:e}");
        for axis in 0..3 {
            let net: f64 = g
                .qm_gradient
                .iter()
                .chain(&g.point_charge_gradient)
                .map(|r| r[axis])
                .sum();
            assert!(net.abs() < 1e-11, "translation derivative {net:e}");
        }
        let shift = [2.7, -1.4, 0.8];
        for atom in 0..mol.atom.len() {
            let r = std::array::from_fn(|k| mol.atom[atom].coord[k] + shift[k]);
            set_position(&mut mol, atom, r);
        }
        let sites = SITES.map(|r| std::array::from_fn(|k| r[k] + shift[k]));
        let translated = PreparedGaussianEmbedding::new(
            &mut mol,
            &environment(&sites, &CHARGES),
            representation,
        )
        .unwrap();
        assert!(max_error(prepared.potential(), translated.potential()) < 1e-12);
    }
}

#[test]
fn invalid_density_and_basis_are_rejected_before_contraction() {
    let mut mol = water();
    let env = environment(&SITES, &CHARGES);
    let prepared = PreparedGaussianEmbedding::new(&mut mol, &env, Spherical).unwrap();
    assert!(prepared.energy(&Array2::zeros((1, 1))).is_err());
    assert!(prepared.gradient(&Array2::zeros((1, 1))).is_err());
    let mut p = Array2::eye(prepared.potential().nrows());
    p[(0, 1)] = 0.1;
    assert!(prepared.energy(&p).is_err());
    assert!(prepared.gradient(&p).is_err());
    p[(0, 1)] = 0.0;
    p[(0, 0)] = f64::NAN;
    assert!(prepared.gradient(&p).is_err());
    mol.atom[0].basis.shells[0].exponents[0] = -1.0;
    assert!(PreparedGaussianEmbedding::new(&mut mol, &env, Spherical).is_err());
    assert!(PreparedGaussianEmbedding::new(&mut Molecule::new(WATER), &env, Cartesian).is_err());
}

#[derive(Deserialize)]
struct ReferenceData {
    pyscf_version: String,
    cases: Vec<ReferenceCase>,
}

#[derive(Deserialize)]
struct ReferenceCase {
    name: String,
    xyz_angstrom: Vec<String>,
    basis: String,
    representation: String,
    qm_positions_bohr: Vec<[f64; 3]>,
    mm_positions_bohr: Vec<[f64; 3]>,
    charges: Vec<f64>,
    density: Vec<Vec<f64>>,
    potential: Vec<Vec<f64>>,
    electronic_energy: f64,
    nuclear_energy: f64,
    qm_gradient: Vec<[f64; 3]>,
    mm_gradient: Vec<[f64; 3]>,
}

#[test]
fn operator_and_explicit_gradients_match_pyscf_hf_and_dft_references() {
    let data: ReferenceData =
        serde_json::from_str(include_str!("reference/pyscf_point_charges.json")).unwrap();
    assert_eq!(data.pyscf_version, "2.12.1");
    check_reference_cases(data.cases);
}

#[derive(Deserialize)]
struct Psi4ReferenceData {
    psi4_version: String,
    cases: Vec<ReferenceCase>,
}

#[test]
fn operator_and_explicit_gradients_match_psi4_hf_and_dft_references() {
    let data: Psi4ReferenceData =
        serde_json::from_str(include_str!("reference/psi4_point_charges.json")).unwrap();
    assert_eq!(data.psi4_version, "1.11");
    check_reference_cases(data.cases);
}

fn check_reference_cases(cases: Vec<ReferenceCase>) {
    assert_eq!(cases.len(), 4);
    for case in cases {
        let mut mol = Molecule::new(&case.xyz_angstrom.join("\n")).basis(&case.basis);
        for (atom, position) in case.qm_positions_bohr.iter().enumerate() {
            set_position(&mut mol, atom, *position);
        }
        let representation = match case.representation.as_str() {
            "cartesian" => Cartesian,
            "spherical" => Spherical,
            other => panic!("unknown representation {other}"),
        };
        let prepared = PreparedGaussianEmbedding::new(
            &mut mol,
            &environment(&case.mm_positions_bohr, &case.charges),
            representation,
        )
        .unwrap();
        let potential = matrix(&case.potential);
        let potential_error = max_error(prepared.potential(), &potential);
        let p = matrix(&case.density);
        let energy = prepared.energy(&p).unwrap();
        let gradient = prepared.gradient(&p).unwrap();
        let qm_error = max_error(
            gradient.qm_gradient.iter().flatten(),
            case.qm_gradient.iter().flatten(),
        );
        let mm_error = max_error(
            gradient.point_charge_gradient.iter().flatten(),
            case.mm_gradient.iter().flatten(),
        );
        println!("{}: V {potential_error:.3e}, E_e {:.3e}, E_n {:.3e}, QM gradient {qm_error:.3e}, MM gradient {mm_error:.3e}",
            case.name,(energy.electronic-case.electronic_energy).abs(),(energy.nuclear-case.nuclear_energy).abs());
        assert!(
            potential_error < 2e-9,
            "{} V: {potential_error:e}",
            case.name
        );
        assert!(
            (energy.electronic - case.electronic_energy).abs() < 2e-9,
            "{} electronic energy",
            case.name
        );
        assert!(
            (energy.nuclear - case.nuclear_energy).abs() < 1e-12,
            "{} nuclear energy",
            case.name
        );
        assert!(qm_error < 2e-9, "{} QM gradient: {qm_error:e}", case.name);
        assert!(mm_error < 2e-9, "{} MM gradient: {mm_error:e}", case.name);
    }
}
