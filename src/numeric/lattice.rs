//! General triclinic lattices: images, reciprocal vectors, supercell ranges.
//!
//! Neutral home for the lattice arithmetic that periodic electronic-structure
//! and periodic dispersion both need.
//! [`crate::forcefield::periodic::cell::PeriodicCell`] is deliberately cubic --
//! it serves the classical solvent box -- so it is not a substitute for this.
//!
//! The supercell range follows libmbd's `supercell_circum` (`mbd_geom.F90`),
//! which is the construction that is correct for **non-orthogonal** cells: it
//! divides the requested radius by the *interplanar spacing*, not by the
//! lattice-vector length. For a strongly sheared cell the vector length badly
//! overestimates how far one cell reaches perpendicular to the opposing plane,
//! and truncating on it silently drops images that are inside the cutoff.

use anyhow::{bail, Result};

/// Lattice vectors as columns: `lattice[i][j]` is component `i` of vector `j`.
pub type Lattice = [[f64; 3]; 3];

/// How many cells in each lattice direction are needed to cover a sphere.
///
/// Uses the **interplanar spacings** rather than the lattice-vector lengths,
/// which is what makes it correct for non-orthogonal cells: for a strongly
/// sheared cell the vector length badly overestimates how far a cell reaches
/// perpendicular to the opposing plane. This is libmbd's `supercell_circum`
/// (`mbd_geom.F90`).
pub fn supercell_range(lattice: &Lattice, radius: f64) -> Result<[i32; 3]> {
    let volume = determinant(lattice);
    if volume.abs() < 1.0e-12 {
        bail!("the lattice is singular: determinant {volume:e}");
    }
    let reciprocal = reciprocal_lattice(lattice)?;
    let mut range = [0i32; 3];
    for direction in 0..3 {
        // Interplanar spacing along this direction: the projection of the
        // lattice vector onto the unit reciprocal vector dual to it, which is
        // `a_i . b_i / |b_i| = 2 pi / |b_i|`.
        //
        // Both `lattice` and `reciprocal` keep the vectors in their *rows*, so
        // the norm and the dot product run over the second index. Running them
        // over the first would take columns instead, which agrees for an
        // orthorhombic cell and disagrees for every other.
        let reciprocal_norm = (0..3)
            .map(|axis| reciprocal[direction][axis].powi(2))
            .sum::<f64>()
            .sqrt();
        if reciprocal_norm < 1.0e-30 {
            bail!("degenerate reciprocal lattice vector in direction {direction}");
        }
        let spacing: f64 = (0..3)
            .map(|axis| lattice[direction][axis] * reciprocal[direction][axis] / reciprocal_norm)
            .sum();
        range[direction] = (radius / spacing.abs() + 0.5).ceil() as i32;
    }
    Ok(range)
}

/// `2 pi * inverse(transpose(lattice))`, the reciprocal lattice.
pub fn reciprocal_lattice(lattice: &Lattice) -> Result<Lattice> {
    let volume = determinant(lattice);
    if volume.abs() < 1.0e-12 {
        bail!("the lattice is singular: determinant {volume:e}");
    }
    // Columns of the reciprocal lattice are the cross products of the other two
    // direct vectors, scaled by 2 pi / V — the standard construction, and
    // equivalent to 2 pi inverse(transpose(L)).
    let scale = 2.0 * std::f64::consts::PI / volume;
    let column = |index: usize| {
        [
            lattice[0][index],
            lattice[1][index],
            lattice[2][index],
        ]
    };
    let mut reciprocal = [[0.0; 3]; 3];
    for index in 0..3 {
        let left = column((index + 1) % 3);
        let right = column((index + 2) % 3);
        let cross = [
            left[1] * right[2] - left[2] * right[1],
            left[2] * right[0] - left[0] * right[2],
            left[0] * right[1] - left[1] * right[0],
        ];
        for axis in 0..3 {
            reciprocal[axis][index] = scale * cross[axis];
        }
    }
    Ok(reciprocal)
}

/// Determinant of the lattice, i.e. the cell volume with sign.
pub fn determinant(lattice: &Lattice) -> f64 {
    lattice[0][0] * (lattice[1][1] * lattice[2][2] - lattice[1][2] * lattice[2][1])
        - lattice[0][1] * (lattice[1][0] * lattice[2][2] - lattice[1][2] * lattice[2][0])
        + lattice[0][2] * (lattice[1][0] * lattice[2][1] - lattice[1][1] * lattice[2][0])
}

/// Every lattice translation inside `range`, including the origin.
pub fn lattice_images(lattice: &Lattice, range: [i32; 3]) -> Vec<[f64; 3]> {
    let mut images = Vec::new();
    for a in -range[0]..=range[0] {
        for b in -range[1]..=range[1] {
            for c in -range[2]..=range[2] {
                let cell = [a as f64, b as f64, c as f64];
                // R = sum_i n_i a_i, and `lattice[i]` *is* a_i -- the rows are
                // the lattice vectors, matching [`reciprocal_lattice`].
                //
                // Contracting the other index instead builds `L n` rather than
                // `L^T n`, which is the same thing for a cubic or orthorhombic
                // cell and silently wrong for any other. Nothing in an
                // orthogonal-cell test can see the difference.
                images.push([
                    lattice[0][0] * cell[0] + lattice[1][0] * cell[1] + lattice[2][0] * cell[2],
                    lattice[0][1] * cell[0] + lattice[1][1] * cell[1] + lattice[2][1] * cell[2],
                    lattice[0][2] * cell[0] + lattice[1][2] * cell[1] + lattice[2][2] * cell[2],
                ]);
            }
        }
    }
    images
}

