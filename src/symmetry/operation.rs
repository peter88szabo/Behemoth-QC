//! Point-group operations as orthogonal matrices about the molecular centre.
//!
//! Every operation fixes the centre `c`; on a point `r` it acts as
//! `R r = c + M (r - c)`. Atoms are given relative to the centre, so there
//! `R r = M r`. On a function the operation acts as `(R f)(r) = f(R^-1 r)`,
//! with `R^-1 r = c + M^T (r - c)` for orthogonal `M`.

use std::f64::consts::PI;

use super::geometry::{dot, matrix_product, matrix_vector, norm, sub, Matrix3, Vector3};

/// What an operation is, with the order and power of (im)proper rotations
/// (`C_n^k` rotates by `2 pi k / n`; `S_n^k = sigma_h C_n^k`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OperationKind {
    Identity,
    Rotation { order: u32, power: u32 },
    ImproperRotation { order: u32, power: u32 },
    Reflection,
    Inversion,
}

/// One operation: its kind, its axis (rotation axis or plane normal, unit;
/// zero for `E` and `i`), its matrix and a printable name such as `C2(z)`.
#[derive(Clone, Debug)]
pub struct SymmetryOperation {
    pub kind: OperationKind,
    pub axis: Vector3,
    pub matrix: Matrix3,
    pub name: String,
}

/// One nucleus for symmetry purposes: atoms of equal `kind` (same element,
/// same basis, both real or both ghost) may be exchanged by an operation.
#[derive(Clone, Copy, Debug)]
pub struct SymmetryAtom {
    pub kind: usize,
    /// Position relative to the molecular centre (bohr).
    pub position: Vector3,
}

/// `cos t I + sin t [k]x + (1 - cos t) k k^T` (Rodrigues).
fn rotation_matrix(axis: Vector3, angle: f64) -> Matrix3 {
    let (c, s) = (angle.cos(), angle.sin());
    let [x, y, z] = axis;
    [
        [c + x * x * (1.0 - c), x * y * (1.0 - c) - z * s, x * z * (1.0 - c) + y * s],
        [y * x * (1.0 - c) + z * s, c + y * y * (1.0 - c), y * z * (1.0 - c) - x * s],
        [z * x * (1.0 - c) - y * s, z * y * (1.0 - c) + x * s, c + z * z * (1.0 - c)],
    ]
}

/// `I - 2 n n^T`.
fn reflection_matrix(normal: Vector3) -> Matrix3 {
    let mut m = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            m[i][j] = f64::from(u8::from(i == j)) - 2.0 * normal[i] * normal[j];
        }
    }
    m
}

impl SymmetryOperation {
    pub fn identity() -> Self {
        Self { kind: OperationKind::Identity, axis: [0.0; 3], matrix: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], name: "E".into() }
    }

    pub fn inversion() -> Self {
        Self { kind: OperationKind::Inversion, axis: [0.0; 3], matrix: [[-1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]], name: "i".into() }
    }

    /// `C_order^power` about the unit `axis`.
    pub fn rotation(axis: Vector3, order: u32, power: u32) -> Self {
        let angle = 2.0 * PI * f64::from(power) / f64::from(order);
        let name = if power == 1 { format!("C{order}") } else { format!("C{order}^{power}") };
        Self { kind: OperationKind::Rotation { order, power }, axis, matrix: rotation_matrix(axis, angle), name }
    }

    /// `S_order^power = sigma_h C_order^power` about the unit `axis`.
    pub fn improper_rotation(axis: Vector3, order: u32, power: u32) -> Self {
        let angle = 2.0 * PI * f64::from(power) / f64::from(order);
        let matrix = matrix_product(&reflection_matrix(axis), &rotation_matrix(axis, angle));
        let name = if power == 1 { format!("S{order}") } else { format!("S{order}^{power}") };
        Self { kind: OperationKind::ImproperRotation { order, power }, axis, matrix, name }
    }

    /// Reflection in the plane with unit `normal`.
    pub fn reflection(normal: Vector3) -> Self {
        Self { kind: OperationKind::Reflection, axis: normal, matrix: reflection_matrix(normal), name: "sigma".into() }
    }

    /// The same operation under another printable name.
    pub fn named(mut self, name: &str) -> Self {
        self.name = name.to_string();
        self
    }

    /// `M v` for a vector relative to the centre.
    pub fn apply(&self, v: Vector3) -> Vector3 {
        matrix_vector(&self.matrix, v)
    }
}

/// The atom each atom is carried onto by `operation`, and the largest
/// distance between an image and the atom it is matched to; `None` unless
/// every image lands within `tolerance` (bohr) of a distinct atom of its kind.
pub fn atom_permutation(operation: &SymmetryOperation, atoms: &[SymmetryAtom], tolerance: f64) -> Option<(Vec<usize>, f64)> {
    let mut image_of = Vec::with_capacity(atoms.len());
    let mut taken = vec![false; atoms.len()];
    let mut deviation = 0.0f64;
    for atom in atoms {
        let image = operation.apply(atom.position);
        let (best, distance) = atoms
            .iter()
            .enumerate()
            .filter(|(j, other)| other.kind == atom.kind && !taken[*j])
            .map(|(j, other)| (j, norm(sub(image, other.position))))
            .min_by(|a, b| a.1.total_cmp(&b.1))?;
        if distance > tolerance {
            return None;
        }
        taken[best] = true;
        image_of.push(best);
        deviation = deviation.max(distance);
    }
    Some((image_of, deviation))
}

/// `true` if the unit vectors `a` and `b` are parallel or antiparallel
/// within `1 - |a.b| < 1e-4` (about 0.8 degree: directions built from
/// positions that are symmetric only within the tolerance scatter by about
/// tolerance / distance, while distinct elements of a point group with axes
/// up to order 12 are at least 15 degrees apart).
pub fn parallel(a: Vector3, b: Vector3) -> bool {
    1.0 - dot(a, b).abs() < 1.0e-4
}
