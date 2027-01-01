//! The point group of a nuclear framework.
//!
//! An operation is a symmetry of the framework if it carries every atom
//! within `tolerance` (bohr) onto a distinct atom of the same kind
//! (`super::operation::atom_permutation`). The elements are searched along
//! candidate directions chosen from the inertia tensor (weights equal for
//! equivalent atoms), which every symmetry operation leaves invariant:
//!
//! * asymmetric top (three distinct moments): every axis and plane normal is
//!   a principal axis, so the three principal axes are the only candidates;
//! * symmetric top (two equal moments): the unique principal axis, plus
//!   directions perpendicular to it (projections of atoms, of midpoints and
//!   differences of equivalent pairs, and those turned by 90 degrees about
//!   the unique axis) for the C2' axes and the vertical planes;
//! * spherical top: directions to atoms, to midpoints of equivalent pairs,
//!   their differences and cross products.
//!
//! Moments count as equal within 1% of the largest; a false "symmetric top"
//! only adds candidates. Linear frameworks are recognized first.
//!
//! The group follows from the elements found: two or more axes of order
//! >= 3 give the cubic or icosahedral groups; otherwise the principal axis
//! (highest order; among three C2 axes the one carrying an S4, if any), the
//! C2 axes perpendicular to it, sigma_h, vertical planes and S_2n decide
//! between Dnh, Dnd, Dn, Cnh, Cnv, S2n and Cn; without axes, Cs, Ci or C1.

use super::geometry::{add, cross, dot, norm, normalized, scale, sub, symmetric_eigen, Matrix3, Vector3};
use super::operation::{atom_permutation, parallel, SymmetryAtom, SymmetryOperation};

/// Highest rotation order searched for.
const MAX_ORDER: u32 = 12;
/// Relative difference below which two moments of inertia count as equal.
const MOMENT_DEGENERACY: f64 = 1.0e-2;
/// `|cos|` below which a direction counts as perpendicular to the principal axis.
const PERPENDICULAR: f64 = 1.0e-2;

/// The atoms relative to the weighted centre.
#[derive(Clone, Debug)]
pub struct Framework {
    pub atoms: Vec<SymmetryAtom>,
    pub weights: Vec<f64>,
    /// Weighted centre in the input frame (bohr).
    pub center: Vector3,
}

impl Framework {
    /// `kinds[k]` identifies atoms that may be exchanged; `weights[k]` must
    /// be equal for equal kinds (e.g. the nuclear charge).
    pub fn new(kinds: &[usize], positions: &[Vector3], weights: &[f64]) -> Self {
        assert!(kinds.len() == positions.len() && kinds.len() == weights.len() && !kinds.is_empty());
        let total: f64 = weights.iter().sum();
        let center = positions.iter().zip(weights).fold([0.0; 3], |c, (r, w)| add(c, scale(*r, w / total)));
        let atoms = kinds.iter().zip(positions).map(|(&kind, r)| SymmetryAtom { kind, position: sub(*r, center) }).collect();
        Self { atoms, weights: weights.to_vec(), center }
    }

    /// `sum_k w_k (r_k^2 1 - r_k r_k^T)`.
    fn inertia(&self) -> Matrix3 {
        let mut tensor = [[0.0; 3]; 3];
        for (atom, w) in self.atoms.iter().zip(&self.weights) {
            let r = atom.position;
            let r2 = dot(r, r);
            for i in 0..3 {
                for j in 0..3 {
                    tensor[i][j] += w * (f64::from(u8::from(i == j)) * r2 - r[i] * r[j]);
                }
            }
        }
        tensor
    }
}

/// A Schoenflies point group; `n` is the order of the principal axis and
/// `S2n(m)` carries the order `m` of the improper axis.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GroupKind {
    Atom,
    Linear { inversion: bool },
    C1,
    Cs,
    Ci,
    Cn(u32),
    Cnv(u32),
    Cnh(u32),
    S2n(u32),
    Dn(u32),
    Dnh(u32),
    Dnd(u32),
    T,
    Td,
    Th,
    O,
    Oh,
    I,
    Ih,
}

impl GroupKind {
    /// The Schoenflies symbol, e.g. `C2v`, `D6h`, `D∞h`.
    pub fn schoenflies(&self) -> String {
        match *self {
            Self::Atom => "K(h) (atom)".into(),
            Self::Linear { inversion: true } => "D∞h".into(),
            Self::Linear { inversion: false } => "C∞v".into(),
            Self::C1 => "C1".into(),
            Self::Cs => "Cs".into(),
            Self::Ci => "Ci".into(),
            Self::Cn(n) => format!("C{n}"),
            Self::Cnv(n) => format!("C{n}v"),
            Self::Cnh(n) => format!("C{n}h"),
            Self::S2n(m) => format!("S{m}"),
            Self::Dn(n) => format!("D{n}"),
            Self::Dnh(n) => format!("D{n}h"),
            Self::Dnd(n) => format!("D{n}d"),
            Self::T => "T".into(),
            Self::Td => "Td".into(),
            Self::Th => "Th".into(),
            Self::O => "O".into(),
            Self::Oh => "Oh".into(),
            Self::I => "I".into(),
            Self::Ih => "Ih".into(),
        }
    }
}

/// The symmetry elements found.
#[derive(Clone, Debug, Default)]
pub struct SymmetryElements {
    /// Proper axes (unit) with the highest order found on each (>= 2).
    pub axes: Vec<(Vector3, u32)>,
    /// Improper axes with the highest even order >= 4 found on each.
    pub improper_axes: Vec<(Vector3, u32)>,
    /// Unit normals of the mirror planes.
    pub planes: Vec<Vector3>,
    pub inversion: bool,
}

/// The detected group, its elements and principal axis (axial and linear
/// groups), and the largest displacement of an atom from the atom it is
/// mapped to over all accepted operations.
#[derive(Clone, Debug)]
pub struct PointGroup {
    pub kind: GroupKind,
    pub elements: SymmetryElements,
    pub principal_axis: Option<Vector3>,
    pub max_deviation: f64,
    pub tolerance: f64,
}

/// Appends the unit vector along `v` unless it is (anti)parallel to one present.
fn push_direction(list: &mut Vec<Vector3>, v: Vector3) {
    if let Some(u) = normalized(v, 1.0e-6) {
        if !list.iter().any(|w| parallel(*w, u)) {
            list.push(u);
        }
    }
}

/// Candidate directions for axes and plane normals (see the module notes).
fn candidate_directions(framework: &Framework, moments: Vector3, principal: [Vector3; 3]) -> Vec<Vector3> {
    let atoms = &framework.atoms;
    let mut list = Vec::new();
    for axis in principal {
        push_direction(&mut list, axis);
    }
    let close = |a: f64, b: f64| (a - b).abs() < MOMENT_DEGENERACY * moments[2].max(1.0e-12);
    let (low, high) = (close(moments[0], moments[1]), close(moments[1], moments[2]));
    let pairs = || {
        (0..atoms.len()).flat_map(move |i| ((i + 1)..atoms.len()).map(move |j| (i, j))).filter(|&(i, j)| atoms[i].kind == atoms[j].kind)
    };
    if low && high {
        for atom in atoms {
            push_direction(&mut list, atom.position);
        }
        for (i, j) in pairs() {
            let (a, b) = (atoms[i].position, atoms[j].position);
            push_direction(&mut list, add(a, b));
            push_direction(&mut list, sub(a, b));
            push_direction(&mut list, cross(a, b));
        }
    } else if low || high {
        let unique = if low { principal[2] } else { principal[0] };
        let flat = |v: Vector3| sub(v, scale(unique, dot(v, unique)));
        let mut perpendicular = Vec::new();
        for atom in atoms {
            push_direction(&mut perpendicular, flat(atom.position));
        }
        for (i, j) in pairs() {
            let (a, b) = (atoms[i].position, atoms[j].position);
            push_direction(&mut perpendicular, flat(add(a, b)));
            push_direction(&mut perpendicular, flat(sub(a, b)));
        }
        for p in perpendicular.clone() {
            push_direction(&mut perpendicular, cross(unique, p));
        }
        for p in perpendicular {
            push_direction(&mut list, p);
        }
    }
    list
}

/// The point group of `framework` with atoms matched within `tolerance` (bohr).
pub fn detect_point_group(framework: &Framework, tolerance: f64) -> PointGroup {
    let atoms = &framework.atoms;
    let mut deviation = 0.0f64;
    let mut accept = |operation: &SymmetryOperation| match atom_permutation(operation, atoms, tolerance) {
        Some((_, d)) => {
            deviation = deviation.max(d);
            true
        }
        None => false,
    };
    let done = |kind, elements, principal_axis, deviation| PointGroup { kind, elements, principal_axis, max_deviation: deviation, tolerance };

    // An atom, or a framework on a line.
    let farthest = atoms.iter().map(|a| a.position).max_by(|a, b| norm(*a).total_cmp(&norm(*b))).expect("atoms");
    let Some(line) = normalized(farthest, tolerance) else {
        return done(GroupKind::Atom, SymmetryElements::default(), None, 0.0);
    };
    if atoms.iter().all(|a| norm(cross(a.position, line)) < tolerance) {
        let inversion = accept(&SymmetryOperation::inversion());
        let elements = SymmetryElements { inversion, ..Default::default() };
        return done(GroupKind::Linear { inversion }, elements, Some(line), deviation);
    }

    let (moments, principal) = symmetric_eigen(&framework.inertia());
    let mut elements = SymmetryElements::default();
    for direction in candidate_directions(framework, moments, principal) {
        if let Some(order) = (2..=MAX_ORDER).rev().find(|&n| accept(&SymmetryOperation::rotation(direction, n, 1))) {
            elements.axes.push((direction, order));
        }
        if accept(&SymmetryOperation::reflection(direction)) {
            elements.planes.push(direction);
        }
        if let Some(order) = (4..=MAX_ORDER).rev().step_by(2).find(|&n| n % 2 == 0 && accept(&SymmetryOperation::improper_rotation(direction, n, 1))) {
            elements.improper_axes.push((direction, order));
        }
    }
    elements.inversion = accept(&SymmetryOperation::inversion());
    let (kind, principal_axis) = classify(&elements);
    done(kind, elements, principal_axis, deviation)
}

/// The group formed by `elements`, and its principal axis.
fn classify(elements: &SymmetryElements) -> (GroupKind, Option<Vector3>) {
    let SymmetryElements { axes, improper_axes, planes, inversion } = elements;
    let high: Vec<(Vector3, u32)> = axes.iter().copied().filter(|&(_, n)| n >= 3).collect();
    if high.len() >= 2 {
        let kind = if high.iter().any(|&(_, n)| n == 5) {
            if *inversion { GroupKind::Ih } else { GroupKind::I }
        } else if high.iter().any(|&(_, n)| n == 4) {
            if *inversion { GroupKind::Oh } else { GroupKind::O }
        } else if *inversion {
            GroupKind::Th
        } else if !planes.is_empty() {
            GroupKind::Td
        } else {
            GroupKind::T
        };
        return (kind, None);
    }
    if axes.is_empty() {
        let kind = if !planes.is_empty() {
            GroupKind::Cs
        } else if *inversion {
            GroupKind::Ci
        } else {
            GroupKind::C1
        };
        return (kind, None);
    }
    let (z, n) = match high.first() {
        Some(&axis) => axis,
        None => axes
            .iter()
            .copied()
            .find(|&(a, _)| improper_axes.iter().any(|&(b, m)| m == 4 && parallel(a, b)))
            .unwrap_or(axes[0]),
    };
    let perpendicular_c2 = axes.iter().filter(|&&(a, m)| m % 2 == 0 && dot(a, z).abs() < PERPENDICULAR).count();
    let sigma_h = planes.iter().any(|&p| parallel(p, z));
    let sigma_v = planes.iter().any(|&p| dot(p, z).abs() < PERPENDICULAR);
    let s2n = improper_axes.iter().any(|&(a, m)| m == 2 * n && parallel(a, z));
    let kind = if perpendicular_c2 > 0 {
        if sigma_h {
            GroupKind::Dnh(n)
        } else if sigma_v {
            GroupKind::Dnd(n)
        } else {
            GroupKind::Dn(n)
        }
    } else if sigma_h {
        GroupKind::Cnh(n)
    } else if sigma_v {
        GroupKind::Cnv(n)
    } else if s2n {
        GroupKind::S2n(2 * n)
    } else {
        GroupKind::Cn(n)
    };
    (kind, Some(z))
}
