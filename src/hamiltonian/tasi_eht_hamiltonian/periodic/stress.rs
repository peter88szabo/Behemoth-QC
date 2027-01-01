//! Stress: the derivative of the energy with respect to the cell.
//!
//! # Why a virial and not a second gradient
//!
//! Every term in periodic TASI -- the overlap, the Wolfsberg-Helmholtz
//! coupling, the repulsion -- depends on nuclear positions **only** through
//! pair displacement vectors `d_ij`. Under a uniform strain `eps`, every
//! position and every lattice vector maps as `r -> (1 + eps) r`, so every
//! displacement maps the same way and
//!
//! ```text
//! dE/d eps_ab = sum_pairs (dE/d d_a) d_b
//! ```
//!
//! That sum runs over exactly the pairs the nuclear gradient already visits,
//! with exactly the derivative it already computes. So the virial is
//! accumulated inside [`super::gradient`] rather than derived separately:
//! a stress that enumerated pairs differently from the force would be a second
//! implementation of the same physics, and the two would drift.
//!
//! This is only valid because SEOEM has no term that depends on absolute
//! position -- no external field, no Ewald sum with a shape-dependent surface
//! term. A Coulomb lattice sum would need its own reciprocal-space stress.
//!
//! # Conventions
//!
//! * `virial` is `dE/d eps`, in hartree. This is what a cell optimizer wants.
//! * `stress` is `virial / V`, in hartree per bohr cubed: the Cauchy stress.
//!   Positive diagonal means the cell wants to **expand** to lower the energy,
//!   because `dE/d eps > 0` under an expanding strain.
//! * `pressure` is `-tr(stress) / 3`, so a cell under compression reports a
//!   positive pressure, matching the usual sign in the literature.

use crate::numeric::lattice::{determinant, Lattice};

/// Apply a uniform strain to a lattice: `a -> (1 + eps) a`.
///
/// The rows of `lattice` are the direct vectors, so each row is mapped
/// independently.
pub fn strain_lattice(lattice: &Lattice, strain: &[[f64; 3]; 3]) -> Lattice {
    let mut out = [[0.0; 3]; 3];
    for vector in 0..3 {
        for axis in 0..3 {
            out[vector][axis] = lattice[vector][axis];
            for component in 0..3 {
                out[vector][axis] += strain[axis][component] * lattice[vector][component];
            }
        }
    }
    out
}

/// Apply the same strain to a position: `r -> (1 + eps) r`.
pub fn strain_position(position: [f64; 3], strain: &[[f64; 3]; 3]) -> [f64; 3] {
    let mut out = position;
    for axis in 0..3 {
        for component in 0..3 {
            out[axis] += strain[axis][component] * position[component];
        }
    }
    out
}

/// Cauchy stress from the virial, hartree per bohr cubed.
pub fn stress_from_virial(virial: &[[f64; 3]; 3], lattice: &Lattice) -> [[f64; 3]; 3] {
    let volume = determinant(lattice).abs();
    let mut stress = [[0.0; 3]; 3];
    for row in 0..3 {
        for column in 0..3 {
            stress[row][column] = virial[row][column] / volume;
        }
    }
    stress
}

/// Hydrostatic pressure, hartree per bohr cubed.
///
/// Negated relative to the stress trace so that a compressed cell, which wants
/// to expand, reports a positive pressure.
pub fn pressure_from_virial(virial: &[[f64; 3]; 3], lattice: &Lattice) -> f64 {
    let stress = stress_from_virial(virial, lattice);
    -(stress[0][0] + stress[1][1] + stress[2][2]) / 3.0
}

/// `dE/da_i`: the derivative with respect to each lattice vector, at **fixed
/// Cartesian atomic positions**.
///
/// # Why the nuclear gradient appears here
///
/// A strain moves the atoms as well as the cell, so the virial contains both:
///
/// ```text
/// dE/d eps_ab = sum_i (dE/da_i,a) a_i,b + sum_j (dE/dr_j,a) r_j,b
/// ```
///
/// The second term is the nuclear gradient contracted with the positions. To
/// recover the cell derivative alone it has to be removed first; leaving it in
/// gives a "lattice gradient" that silently includes the force on every atom,
/// which is wrong by order one, not by a small amount.
///
/// An optimizer that holds atoms at fixed *fractional* coordinates wants the
/// virial itself, not this. This function is for the other convention, where
/// the cell and the Cartesian positions are independent variables.
pub fn lattice_gradient(
    virial: &[[f64; 3]; 3],
    lattice: &Lattice,
    nuclear_gradient: &[f64],
    positions: &[[f64; 3]],
) -> Option<Lattice> {
    let inverse = invert(lattice)?;
    // Strip the part of the strain derivative that is the atoms moving.
    let mut cell_only = *virial;
    for (atom, position) in positions.iter().enumerate() {
        for axis in 0..3 {
            let force = nuclear_gradient[3 * atom + axis];
            for component in 0..3 {
                cell_only[axis][component] -= force * position[component];
            }
        }
    }
    let mut out = [[0.0; 3]; 3];
    for vector in 0..3 {
        for axis in 0..3 {
            for component in 0..3 {
                out[vector][axis] += cell_only[axis][component] * inverse[component][vector];
            }
        }
    }
    Some(out)
}

/// `dE/da_i` at fixed **fractional** coordinates.
///
/// This is the cell derivative a variable-cell optimizer wants, and it is not
/// the same quantity as [`lattice_gradient`]. There the atoms are pinned in
/// Cartesian space and the nuclear force has to be subtracted out; here they
/// ride with the cell, so the virial already *is* the whole derivative and
/// only needs the cell matrix inverted out of it:
///
/// ```text
/// V_ab = sum_i G_i,a h_i,b   =>   G_i,a = sum_b V_ab (h^-1)_b,i
/// ```
///
/// Relaxing a crystal in fractional coordinates is the right default: a cell
/// step then carries the molecules with it instead of shearing the cell
/// through them, which is the difference between converging in tens of cycles
/// and not converging.
pub fn cell_gradient_fixed_fractional(
    virial: &[[f64; 3]; 3],
    lattice: &Lattice,
) -> Option<Lattice> {
    let inverse = invert(lattice)?;
    let mut out = [[0.0; 3]; 3];
    for vector in 0..3 {
        for axis in 0..3 {
            for component in 0..3 {
                out[vector][axis] += virial[axis][component] * inverse[component][vector];
            }
        }
    }
    Some(out)
}

/// Cartesian positions from fractional coordinates: `r = sum_j f_j a_j`.
pub fn cartesian_from_fractional(fractional: &[f64; 3], lattice: &Lattice) -> [f64; 3] {
    let mut out = [0.0; 3];
    for axis in 0..3 {
        for vector in 0..3 {
            out[axis] += fractional[vector] * lattice[vector][axis];
        }
    }
    out
}

/// Fractional coordinates from Cartesian positions.
pub fn fractional_from_cartesian(position: [f64; 3], lattice: &Lattice) -> Option<[f64; 3]> {
    let inverse = invert(lattice)?;
    let mut out = [0.0; 3];
    for vector in 0..3 {
        for axis in 0..3 {
            out[vector] += position[axis] * inverse[axis][vector];
        }
    }
    Some(out)
}

/// Inverse of a 3x3 matrix, or `None` when it is singular.
pub(super) fn invert(matrix: &Lattice) -> Option<Lattice> {
    let det = determinant(matrix);
    if det.abs() < 1.0e-12 {
        return None;
    }
    let mut out = [[0.0; 3]; 3];
    for row in 0..3 {
        for column in 0..3 {
            // Cofactor of (column, row), giving the adjugate directly.
            let (r1, r2) = ((column + 1) % 3, (column + 2) % 3);
            let (c1, c2) = ((row + 1) % 3, (row + 2) % 3);
            out[row][column] = (matrix[r1][c1] * matrix[r2][c2] - matrix[r1][c2] * matrix[r2][c1])
                / det;
        }
    }
    Some(out)
}
