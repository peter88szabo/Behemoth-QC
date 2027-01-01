//! Tests for the lattice helpers.
//!
//! Every test here uses a **triclinic** cell. An orthorhombic lattice matrix is
//! symmetric, so it equals its own transpose and cannot distinguish a routine
//! that contracts over rows from one that contracts over columns. That is
//! exactly how a transposed image sum survived: it is correct for every cubic
//! cell, and wrong for every other one.

use super::lattice::{
    determinant, lattice_images, reciprocal_lattice, supercell_range, Lattice,
};

/// A cell with no symmetry to hide behind.
const TRICLINIC: Lattice = [[11.0, 0.0, 0.0], [2.5, 12.0, 0.0], [1.5, -1.8, 13.0]];

fn dot(left: [f64; 3], right: [f64; 3]) -> f64 {
    (0..3).map(|axis| left[axis] * right[axis]).sum()
}

/// `a_i . b_j = 2 pi delta_ij`, which is what defines the reciprocal lattice.
#[test]
fn the_reciprocal_lattice_is_dual_to_the_direct_one() {
    let reciprocal = reciprocal_lattice(&TRICLINIC).unwrap();
    let two_pi = 2.0 * std::f64::consts::PI;
    for i in 0..3 {
        for j in 0..3 {
            let expected = if i == j { two_pi } else { 0.0 };
            let value = dot(TRICLINIC[i], reciprocal[j]);
            assert!(
                (value - expected).abs() < 1.0e-10,
                "a_{i} . b_{j} = {value}, expected {expected}"
            );
        }
    }
}

/// Images must be integer combinations of the lattice *rows*.
#[test]
fn images_are_integer_combinations_of_the_lattice_vectors() {
    let images = lattice_images(&TRICLINIC, [1, 1, 1]);
    assert_eq!(images.len(), 27);

    // Every generated image must appear in the independently built list.
    let mut expected = Vec::new();
    for a in -1..=1 {
        for b in -1..=1 {
            for c in -1..=1 {
                let n = [a as f64, b as f64, c as f64];
                expected.push([
                    n[0] * TRICLINIC[0][0] + n[1] * TRICLINIC[1][0] + n[2] * TRICLINIC[2][0],
                    n[0] * TRICLINIC[0][1] + n[1] * TRICLINIC[1][1] + n[2] * TRICLINIC[2][1],
                    n[0] * TRICLINIC[0][2] + n[1] * TRICLINIC[1][2] + n[2] * TRICLINIC[2][2],
                ]);
            }
        }
    }
    for image in &images {
        let found = expected
            .iter()
            .any(|candidate| (0..3).all(|axis| (candidate[axis] - image[axis]).abs() < 1.0e-12));
        assert!(found, "image {image:?} is not a lattice vector");
    }
}

/// The image set must be closed under negation, or Bloch sums lose Hermiticity.
#[test]
fn the_image_set_is_symmetric() {
    let images = lattice_images(&TRICLINIC, [2, 1, 3]);
    for image in &images {
        let negated = [-image[0], -image[1], -image[2]];
        let found = images
            .iter()
            .any(|candidate| (0..3).all(|axis| (candidate[axis] - negated[axis]).abs() < 1.0e-12));
        assert!(found, "the negation of {image:?} is missing");
    }
}

/// Rotating the cell must rotate the images, not reshuffle them.
///
/// This is the invariance the transposed version broke: with `L n` instead of
/// `L^T n` the image set is not a rigid rotation of the original, so a lattice
/// sum over it is not rotation invariant and the energy of a triclinic crystal
/// depends on how it happens to be oriented in the input file.
#[test]
fn rotating_the_cell_rotates_the_images() {
    let angle = 0.37_f64;
    let (cosine, sine) = (angle.cos(), angle.sin());
    let rotate = |v: [f64; 3]| {
        [
            cosine * v[0] - sine * v[1],
            sine * v[0] + cosine * v[1],
            v[2],
        ]
    };
    let mut rotated_cell = [[0.0; 3]; 3];
    for vector in 0..3 {
        rotated_cell[vector] = rotate(TRICLINIC[vector]);
    }

    let plain = lattice_images(&TRICLINIC, [2, 2, 2]);
    let turned = lattice_images(&rotated_cell, [2, 2, 2]);
    assert_eq!(plain.len(), turned.len());
    for (before, after) in plain.iter().zip(&turned) {
        let expected = rotate(*before);
        for axis in 0..3 {
            assert!(
                (expected[axis] - after[axis]).abs() < 1.0e-12,
                "image {before:?} rotated to {after:?}, expected {expected:?}"
            );
        }
    }
}

/// The range must cover the requested radius along every direction.
///
/// Checked by brute force: widening the range by one must not bring in any new
/// lattice vector shorter than the radius.
#[test]
fn the_range_covers_the_requested_radius() {
    let radius = 25.0;
    let range = supercell_range(&TRICLINIC, radius).unwrap();
    let wider = [range[0] + 2, range[1] + 2, range[2] + 2];
    for image in lattice_images(&TRICLINIC, wider) {
        let length = dot(image, image).sqrt();
        if length > radius {
            continue;
        }
        let inside = lattice_images(&TRICLINIC, range)
            .iter()
            .any(|candidate| (0..3).all(|axis| (candidate[axis] - image[axis]).abs() < 1.0e-9));
        assert!(
            inside,
            "lattice vector {image:?} at {length:.3} bohr is inside {radius} but outside the range {range:?}"
        );
    }
}

/// The range is a property of the cell's shape, not of its orientation.
#[test]
fn the_range_is_rotation_invariant() {
    let angle = 0.37_f64;
    let (cosine, sine) = (angle.cos(), angle.sin());
    let mut rotated_cell = [[0.0; 3]; 3];
    for vector in 0..3 {
        let v = TRICLINIC[vector];
        rotated_cell[vector] = [
            cosine * v[0] - sine * v[1],
            sine * v[0] + cosine * v[1],
            v[2],
        ];
    }
    assert_eq!(
        supercell_range(&TRICLINIC, 25.0).unwrap(),
        supercell_range(&rotated_cell, 25.0).unwrap()
    );
}

#[test]
fn the_determinant_is_the_cell_volume() {
    // Lower triangular, so the volume is the product of the diagonal.
    assert!((determinant(&TRICLINIC) - 11.0 * 12.0 * 13.0).abs() < 1.0e-10);
}
