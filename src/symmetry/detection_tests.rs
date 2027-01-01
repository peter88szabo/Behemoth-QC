//! Point groups of model frameworks (bohr), in arbitrary orientations.

use std::f64::consts::PI;

use super::detection::{detect_point_group, Framework};
use super::geometry::{matrix_vector, Matrix3, Vector3};

const TOLERANCE: f64 = 2.0e-3;

/// A fixed, generic rotation: detection must not depend on the input frame.
fn tilt() -> Matrix3 {
    let (a, b, c): (f64, f64, f64) = (0.3, 1.1, -0.7);
    let rx = [[1.0, 0.0, 0.0], [0.0, a.cos(), -a.sin()], [0.0, a.sin(), a.cos()]];
    let ry = [[b.cos(), 0.0, b.sin()], [0.0, 1.0, 0.0], [-b.sin(), 0.0, b.cos()]];
    let rz = [[c.cos(), -c.sin(), 0.0], [c.sin(), c.cos(), 0.0], [0.0, 0.0, 1.0]];
    super::geometry::matrix_product(&rz, &super::geometry::matrix_product(&ry, &rx))
}

fn group(atoms: &[(usize, Vector3)]) -> String {
    group_with(atoms, TOLERANCE)
}

fn group_with(atoms: &[(usize, Vector3)], tolerance: f64) -> String {
    let rotation = tilt();
    let shift = [0.4, -1.3, 2.2];
    let kinds: Vec<usize> = atoms.iter().map(|a| a.0).collect();
    let positions: Vec<Vector3> = atoms
        .iter()
        .map(|a| {
            let r = matrix_vector(&rotation, a.1);
            [r[0] + shift[0], r[1] + shift[1], r[2] + shift[2]]
        })
        .collect();
    let weights: Vec<f64> = kinds.iter().map(|&k| k as f64 + 1.0).collect();
    let framework = Framework::new(&kinds, &positions, &weights);
    detect_point_group(&framework, tolerance).kind.schoenflies()
}

/// `n` atoms of `kind` on a ring of `radius` in the plane `z = height`,
/// starting at angle `phase`.
fn ring(kind: usize, n: usize, radius: f64, height: f64, phase: f64) -> Vec<(usize, Vector3)> {
    (0..n)
        .map(|k| {
            let t = phase + 2.0 * PI * k as f64 / n as f64;
            (kind, [radius * t.cos(), radius * t.sin(), height])
        })
        .collect()
}

fn water() -> Vec<(usize, Vector3)> {
    vec![(8, [0.0, 0.0, 0.1173 * 1.8897]), (1, [0.0, 0.7572 * 1.8897, -0.4692 * 1.8897]), (1, [0.0, -0.7572 * 1.8897, -0.4692 * 1.8897])]
}

#[test]
fn asymmetric_tops_and_low_symmetry() {
    assert_eq!(group(&water()), "C2v");
    // Formaldehyde: planar C2v.
    assert_eq!(group(&[(8, [0.0, 0.0, 1.14]), (6, [0.0, 0.0, -1.14]), (1, [0.0, 1.77, -2.24]), (1, [0.0, -1.77, -2.24])]), "C2v");
    // Ethylene: D2h.
    let ethylene = [(6, [0.0, 0.0, 1.26]), (6, [0.0, 0.0, -1.26]), (1, [0.0, 1.75, 2.33]), (1, [0.0, -1.75, 2.33]), (1, [0.0, 1.75, -2.33]), (1, [0.0, -1.75, -2.33])];
    assert_eq!(group(&ethylene), "D2h");
    // trans-1,2-dichloroethylene: C2h.
    let trans = [(6, [0.65, 0.0, 0.0]), (6, [-0.65, 0.0, 0.0]), (17, [1.5, 2.6, 0.0]), (17, [-1.5, -2.6, 0.0]), (1, [1.7, -1.6, 0.0]), (1, [-1.7, 1.6, 0.0])];
    assert_eq!(group(&trans), "C2h");
    // A skewed H2O2: C2 only.
    let peroxide = [(8, [1.37, 0.0, 0.0]), (8, [-1.37, 0.0, 0.0]), (1, [1.7, 1.6, 0.4]), (1, [-1.7, -1.6, 0.4])];
    assert_eq!(group(&peroxide), "C2");
    // A planar molecule with three different atoms: Cs.
    assert_eq!(group(&[(8, [0.0, 0.0, 0.0]), (17, [3.2, 0.0, 0.0]), (1, [-0.6, 1.7, 0.0])]), "Cs");
    // Four different atoms, non-planar: C1.
    assert_eq!(group(&[(6, [0.0, 0.0, 0.0]), (1, [1.2, 0.3, 0.1]), (9, [-0.4, 1.9, 0.2]), (17, [0.1, -0.5, 2.6])]), "C1");
}

#[test]
fn symmetric_tops() {
    // Ammonia: C3v.
    let mut ammonia = vec![(7, [0.0, 0.0, 0.21])];
    ammonia.extend(ring(1, 3, 1.77, -0.49, 0.0));
    assert_eq!(group(&ammonia), "C3v");
    // BF3: D3h.
    let mut bf3 = vec![(5, [0.0, 0.0, 0.0])];
    bf3.extend(ring(9, 3, 2.48, 0.0, 0.3));
    assert_eq!(group(&bf3), "D3h");
    // Benzene: D6h.
    let mut benzene = ring(6, 6, 2.64, 0.0, 0.0);
    benzene.extend(ring(1, 6, 4.69, 0.0, 0.0));
    assert_eq!(group(&benzene), "D6h");
    // Staggered ethane: D3d.
    let mut ethane = vec![(6, [0.0, 0.0, 1.45]), (6, [0.0, 0.0, -1.45])];
    ethane.extend(ring(1, 3, 1.94, 2.13, 0.0));
    ethane.extend(ring(1, 3, 1.94, -2.13, PI / 3.0));
    assert_eq!(group(&ethane), "D3d");
    // Eclipsed ethane: D3h.
    let mut eclipsed = vec![(6, [0.0, 0.0, 1.45]), (6, [0.0, 0.0, -1.45])];
    eclipsed.extend(ring(1, 3, 1.94, 2.13, 0.0));
    eclipsed.extend(ring(1, 3, 1.94, -2.13, 0.0));
    assert_eq!(group(&eclipsed), "D3h");
    // Allene: D2d.
    let allene = [(6, [0.0, 0.0, 0.0]), (6, [0.0, 0.0, 2.46]), (6, [0.0, 0.0, -2.46]), (1, [1.76, 0.0, 3.5]), (1, [-1.76, 0.0, 3.5]), (1, [0.0, 1.76, -3.5]), (1, [0.0, -1.76, -3.5])];
    assert_eq!(group(&allene), "D2d");
    // A propeller-like C3 framework.
    let mut propeller = ring(6, 3, 2.0, 0.0, 0.0);
    propeller.extend(ring(1, 3, 3.0, 0.8, 0.4));
    assert_eq!(group(&propeller), "C3");
}

#[test]
fn spherical_tops() {
    let r = 1.19;
    let methane = [(6, [0.0, 0.0, 0.0]), (1, [r, r, r]), (1, [r, -r, -r]), (1, [-r, r, -r]), (1, [-r, -r, r])];
    assert_eq!(group(&methane), "Td");
    let d = 2.95;
    let sf6 = [(16, [0.0, 0.0, 0.0]), (9, [d, 0.0, 0.0]), (9, [-d, 0.0, 0.0]), (9, [0.0, d, 0.0]), (9, [0.0, -d, 0.0]), (9, [0.0, 0.0, d]), (9, [0.0, 0.0, -d])];
    assert_eq!(group(&sf6), "Oh");
}

#[test]
fn linear_molecules() {
    assert_eq!(group(&[(7, [0.0, 0.0, 1.04]), (7, [0.0, 0.0, -1.04])]), "D∞h");
    assert_eq!(group(&[(6, [0.0, 0.0, 1.22]), (8, [0.0, 0.0, -0.91])]), "C∞v");
    assert_eq!(group(&[(1, [0.0, 0.0, 3.15]), (6, [0.0, 0.0, 1.14]), (6, [0.0, 0.0, -1.14]), (1, [0.0, 0.0, -3.15])]), "D∞h");
}

#[test]
fn tolerance_decides_between_c2v_and_cs() {
    let mut distorted = water();
    distorted[1].1[2] += 0.01;
    assert_eq!(group_with(&distorted, 1.0e-3), "Cs");
    assert_eq!(group_with(&distorted, 3.0e-2), "C2v");
}
