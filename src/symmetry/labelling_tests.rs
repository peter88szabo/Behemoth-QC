//! Mulliken frames and the characters-to-label rules.

use std::f64::consts::PI;

use super::detection::{detect_point_group, Framework};
use super::geometry::{dot, Vector3};
use super::labelling::{labelling_group, LabelRules, Parity};

fn labelling_for(atoms: &[(usize, Vector3)]) -> super::labelling::LabellingGroup {
    let kinds: Vec<usize> = atoms.iter().map(|a| a.0).collect();
    let positions: Vec<Vector3> = atoms.iter().map(|a| a.1).collect();
    let weights: Vec<f64> = kinds.iter().map(|&k| k as f64 + 1.0).collect();
    let framework = Framework::new(&kinds, &positions, &weights);
    let group = detect_point_group(&framework, 2.0e-3);
    labelling_group(&framework, &group)
}

fn assert_parallel(a: Vector3, b: Vector3) {
    assert!((dot(a, b).abs() - 1.0).abs() < 1.0e-6, "{a:?} is not along {b:?}");
}

#[test]
fn planar_c2v_puts_x_perpendicular_to_the_molecular_plane() {
    // Water in the xy plane, C2 along y: Mulliken z = C2 (y), x = plane normal (z).
    let water = [(8, [0.0, 0.22, 0.0]), (1, [1.43, -0.89, 0.0]), (1, [-1.43, -0.89, 0.0])];
    let group = labelling_for(&water);
    assert_eq!(group.name, "C2v");
    assert_parallel(group.frame[2], [0.0, 1.0, 0.0]);
    assert_parallel(group.frame[0], [0.0, 0.0, 1.0]);
}

#[test]
fn planar_d2h_puts_z_through_most_atoms_and_x_out_of_plane() {
    // Ethylene in the xy plane with C=C along x.
    let ethylene = [(6, [1.26, 0.0, 0.0]), (6, [-1.26, 0.0, 0.0]), (1, [2.33, 1.75, 0.0]), (1, [2.33, -1.75, 0.0]), (1, [-2.33, 1.75, 0.0]), (1, [-2.33, -1.75, 0.0])];
    let group = labelling_for(&ethylene);
    assert_eq!(group.name, "D2h");
    assert_parallel(group.frame[2], [1.0, 0.0, 0.0]);
    assert_parallel(group.frame[0], [0.0, 0.0, 1.0]);
}

#[test]
fn axial_and_linear_groups_label_in_the_full_group() {
    let mut benzene: Vec<(usize, Vector3)> = (0..6).map(|k| (6, [2.64 * (PI * k as f64 / 3.0).cos(), 2.64 * (PI * k as f64 / 3.0).sin(), 0.0])).collect();
    benzene.extend((0..6).map(|k| (1, [4.69 * (PI * k as f64 / 3.0).cos(), 4.69 * (PI * k as f64 / 3.0).sin(), 0.0])));
    let group = labelling_for(&benzene);
    assert_eq!(group.name, "D6h");
    // C2' (the x axis) passes through atoms: any of the three equivalent ones.
    let through_atoms = benzene.iter().any(|(_, r)| {
        let length = dot(*r, *r).sqrt();
        (dot(*r, group.frame[0]).abs() / length - 1.0).abs() < 1.0e-6
    });
    assert!(through_atoms, "x = {:?} passes through no atom", group.frame[0]);
    assert_eq!(labelling_for(&[(7, [0.0, 0.0, 1.04]), (7, [0.0, 0.0, -1.04])]).name, "D∞h");
    let r = 1.19;
    let methane = [(6, [0.0, 0.0, 0.0]), (1, [r, r, r]), (1, [r, -r, -r]), (1, [-r, r, -r]), (1, [-r, -r, r])];
    let td = labelling_for(&methane);
    assert_eq!((td.full_group.as_str(), td.name.as_str()), ("Td", "D2"));
}

fn c2v() -> LabelRules {
    labelling_for(&[(8, [0.0, 0.22, 0.0]), (1, [1.43, -0.89, 0.0]), (1, [-1.43, -0.89, 0.0])]).rules
}

#[test]
fn abelian_tables() {
    let rules = c2v();
    assert_eq!(rules.label(&[1.0, -1.0, 1.0, -1.0], 1).as_deref(), Some("B1"));
    assert_eq!(rules.label(&[1.0, -1.0, -1.0, 1.0], 1).as_deref(), Some("B2"));
    assert_eq!(rules.label(&[1.0, 0.98, -1.01, -0.97], 1).as_deref(), Some("A2"));
    assert_eq!(rules.label(&[1.0, 0.3, 0.1, -0.2], 1), None);
    assert_eq!(rules.totally_symmetric(), "A1");
}

#[test]
fn linear_rules() {
    let rules = LabelRules::Linear { inversion: true };
    let c = |lambda: f64| 2.0 * (2.0 * PI * lambda / 10.0).cos();
    assert_eq!(rules.label(&[1.0, 1.0, 1.0, -1.0], 1).as_deref(), Some("Sigma_u+"));
    assert_eq!(rules.label(&[1.0, 1.0, -1.0, 1.0], 1).as_deref(), Some("Sigma_g-"));
    assert_eq!(rules.label(&[2.0, c(1.0), 0.0, -2.0], 2).as_deref(), Some("Pi_u"));
    assert_eq!(rules.label(&[2.0, c(2.0), 0.0, 2.0], 2).as_deref(), Some("Delta_g"));
    assert_eq!(rules.totally_symmetric(), "Sigma_g+");
    let polar = LabelRules::Linear { inversion: false };
    assert_eq!(polar.label(&[2.0, c(1.0), 0.0], 2).as_deref(), Some("Pi"));
    assert_eq!(polar.label(&[1.0, 1.0, -1.0], 1).as_deref(), Some("Sigma-"));
}

/// One member u of a two-dimensional irrep under a rotation by 2 pi k/n has
/// the diagonal element <u|C u> = cos(2 pi k/n): cos 36 deg = 0.81 for a Pi
/// member under the linear probe C10, cos 30 deg = 0.87 for an E1 member
/// under C12. Neither is a one-dimensional character (+1 or -1).
#[test]
fn one_member_of_a_degenerate_pair_is_not_one_dimensional() {
    let linear = LabelRules::Linear { inversion: true };
    let pi_member = (2.0 * PI / 10.0).cos();
    assert_eq!(linear.label(&[1.0, pi_member, 1.0, -1.0], 1), None);
    assert_eq!(linear.label(&[1.0, pi_member, -1.0, -1.0], 1), None);
    let c12 = LabelRules::Axial { order: 12, subscript: true, parity: Parity::None };
    assert_eq!(c12.label(&[1.0, (2.0 * PI / 12.0).cos(), 1.0], 1), None);
}

#[test]
fn axial_rules() {
    let c3v = LabelRules::Axial { order: 3, subscript: true, parity: Parity::None };
    assert_eq!(c3v.label(&[2.0, -1.0, 0.0], 2).as_deref(), Some("E"));
    assert_eq!(c3v.label(&[1.0, 1.0, -1.0], 1).as_deref(), Some("A2"));
    assert_eq!(c3v.label(&[1.0, -1.0, 1.0], 1), None, "C3 has no B irreps");
    let d6h = LabelRules::Axial { order: 6, subscript: true, parity: Parity::Inversion };
    assert_eq!(d6h.label(&[2.0, -1.0, 0.0, -2.0], 2).as_deref(), Some("E2u"));
    assert_eq!(d6h.label(&[2.0, 1.0, 0.0, 2.0], 2).as_deref(), Some("E1g"));
    assert_eq!(d6h.label(&[1.0, -1.0, 1.0, -1.0], 1).as_deref(), Some("B1u"));
    assert_eq!(d6h.totally_symmetric(), "A1g");
    let d3h = LabelRules::Axial { order: 3, subscript: true, parity: Parity::Horizontal };
    assert_eq!(d3h.label(&[2.0, -1.0, 0.0, -2.0], 2).as_deref(), Some("E''"));
    assert_eq!(d3h.label(&[1.0, 1.0, -1.0, -1.0], 1).as_deref(), Some("A2''"));
    // D2d: principal S4.
    let d2d = LabelRules::Axial { order: 4, subscript: true, parity: Parity::None };
    assert_eq!(d2d.label(&[2.0, 0.0, 0.0], 2).as_deref(), Some("E"));
    assert_eq!(d2d.label(&[1.0, -1.0, -1.0], 1).as_deref(), Some("B2"));
}
