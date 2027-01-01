//! The Mulliken frame, the operations labels are read from, and the rules
//! that turn characters into irrep names.
//!
//! Labels are given in the full point group for the abelian groups (C1, Cs,
//! Ci, C2, C2v, C2h, D2, D2h, by their character tables), the linear groups
//! (C∞v, D∞h) and the axial groups (Cn, Cnv, Cnh, S2n, Dn, Dnh, Dnd with a
//! principal axis of order >= 3, and D2d), by Mulliken's rules. The cubic and
//! icosahedral groups are labelled in their largest D2 or D2h subgroup.
//!
//! Frames (Mulliken, J. Chem. Phys. 23, 1997 (1955)):
//! * C2v: z = C2; x = normal of the mirror plane holding more atoms (the
//!   molecular plane of a planar molecule is yz, so B1 is out of plane);
//! * D2, D2h: x = the C2 axis whose perpendicular plane holds most atoms
//!   (the molecular plane's normal), z = of the other two the axis through
//!   more atoms (ethylene: the C=C axis);
//! * axial groups: z = principal axis; x along the C2' axis through most
//!   atoms (D groups), or in the vertical plane holding most atoms (Cnv), so
//!   that subscripts 1/2 refer to C2' through atoms or sigma_v through atoms
//!   (benzene: C2' through the carbons);
//! * Cs: z = plane normal; C2, C2h: z = C2.
//!
//! Rules (axial groups), from the characters of the probe operations
//! `[E, P, (C2' or sigma_v), (i or sigma_h)]`, `P` the principal rotation
//! `C_n` (or `S_2n` in D2d, D4d, S4, S8):
//! * one-dimensional: A for chi(P) = +1, B for -1; subscript 1/2 for
//!   chi(C2' or sigma_v) = +1/-1; g/u from chi(i), '/'' from chi(sigma_h);
//! * two-dimensional: chi(P) = 2 cos(2 pi k / N) gives E_k (just E when the
//!   group has one E); chi(C2' or sigma_v) must vanish.
//!
//! Linear groups, from `[E, C10, sigma_v(xz), (i)]`: a single state is Sigma
//! (chi(C10) = 1) with +/- from sigma_v; a degenerate pair has
//! chi(C10) = 2 cos(2 pi Lambda / 10): Pi, Delta, Phi, Gamma. The rotation by
//! 36 degrees about the molecular axis stays inside the basis set (atoms on
//! the axis, complete shells), so Lambda comes out exactly.
//!
//! The one-dimensional test of the principal rotation is strict
//! (`ROTATION_TOLERANCE`): one member u of a degenerate pair has the diagonal
//! element <u|C u> = cos(2 pi k / N), which is 0.81 for a Pi member under C10
//! and 0.87 for an E1 member under C12. With the general tolerance 0.25 such a
//! member would pass as Sigma or A, and its pair would never be tried.

use std::f64::consts::PI;

use super::detection::{Framework, GroupKind, PointGroup};
use super::geometry::{cross, dot, norm, normalized, perpendicular, sub, scale, Vector3};
use super::operation::{parallel, SymmetryAtom, SymmetryOperation};

/// How far a character may be from its ideal value.
const CHARACTER_TOLERANCE: f64 = 0.25;

/// How far the principal-rotation character of a single state may be from
/// +1 or -1: below half the smallest gap 1 - cos(2 pi / N) to a member of a
/// degenerate pair (N = 10 for linear molecules: (1 - cos 36 deg) / 2 = 0.095;
/// N = 12: 0.067). Quadrature errors of the characters are about 1e-4.
const ROTATION_TOLERANCE: f64 = 0.05;

/// The parity operation of an axial group.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Parity {
    None,
    /// g/u from the inversion.
    Inversion,
    /// '/'' from the horizontal plane.
    Horizontal,
}

/// Characters to irrep names.
#[derive(Clone, Debug)]
pub enum LabelRules {
    /// Abelian group: irreps with their characters, operation by operation.
    Table(Vec<(&'static str, Vec<f64>)>),
    /// C∞v or D∞h; operations `[E, C10(z), sigma(xz), (i)]`.
    Linear { inversion: bool },
    /// Axial group; operations `[E, P, (C2' or sigma_v), (i or sigma_h)]`,
    /// `order` the order N of `P`.
    Axial { order: u32, subscript: bool, parity: Parity },
}

/// The group the labels refer to.
#[derive(Clone, Debug)]
pub struct LabellingGroup {
    /// The labels' group (the full group, or the subgroup of a cubic one).
    pub name: String,
    /// The molecule's full point group.
    pub full_group: String,
    pub center: Vector3,
    /// Unit x, y, z axes of the Mulliken frame in the input frame.
    pub frame: [Vector3; 3],
    /// How the frame was chosen, for the output.
    pub frame_note: String,
    /// The probe operations, identity first, in the order the rules expect.
    pub operations: Vec<SymmetryOperation>,
    pub rules: LabelRules,
}

fn near(value: f64, target: f64) -> bool {
    (value - target).abs() < CHARACTER_TOLERANCE
}

/// `Some(true)` for a principal-rotation character of +1, `Some(false)` for
/// -1, within `ROTATION_TOLERANCE`; `None` otherwise (one member of a
/// degenerate set).
fn rotation_sign(value: f64) -> Option<bool> {
    if (value - 1.0).abs() < ROTATION_TOLERANCE {
        Some(true)
    } else if (value + 1.0).abs() < ROTATION_TOLERANCE {
        Some(false)
    } else {
        None
    }
}

fn sign_of(value: f64, magnitude: f64) -> Option<bool> {
    if near(value, magnitude) {
        Some(true)
    } else if near(value, -magnitude) {
        Some(false)
    } else {
        None
    }
}

impl LabelRules {
    /// The irrep of a set of `dimension` states whose characters (traces over
    /// the set) under the probe operations are `characters`; `None` if they
    /// match no irrep of that dimension.
    pub fn label(&self, characters: &[f64], dimension: usize) -> Option<String> {
        match self {
            Self::Table(irreps) => {
                if dimension != 1 {
                    return None;
                }
                irreps
                    .iter()
                    .find(|(_, row)| row.iter().zip(characters).all(|(a, b)| near(*b, *a)))
                    .map(|(name, _)| name.to_string())
            }
            Self::Linear { inversion } => {
                let d = dimension as f64;
                let parity = if *inversion {
                    if sign_of(characters[3], d)? { "_g" } else { "_u" }
                } else {
                    ""
                };
                match dimension {
                    1 => {
                        if rotation_sign(characters[1]) != Some(true) {
                            return None;
                        }
                        let reflection = if sign_of(characters[2], 1.0)? { "+" } else { "-" };
                        Some(format!("Sigma{parity}{reflection}"))
                    }
                    2 => {
                        if !near(characters[2], 0.0) {
                            return None;
                        }
                        let lambda = (1..=4).find(|&l| near(characters[1], 2.0 * (2.0 * PI * l as f64 / 10.0).cos()))?;
                        Some(format!("{}{parity}", ["Pi", "Delta", "Phi", "Gamma"][lambda - 1]))
                    }
                    _ => None,
                }
            }
            Self::Axial { order, subscript, parity } => {
                let n = *order;
                let d = dimension as f64;
                let reference = if *subscript { Some(characters[2]) } else { None };
                let parity_character = characters.last().copied().unwrap_or(1.0);
                let suffix = match parity {
                    Parity::None => "",
                    Parity::Inversion => if sign_of(parity_character, d)? { "g" } else { "u" },
                    Parity::Horizontal => if sign_of(parity_character, d)? { "'" } else { "''" },
                };
                match dimension {
                    1 => {
                        let base = match rotation_sign(characters[1])? {
                            true => "A",
                            false if n % 2 == 0 => "B",
                            false => return None,
                        };
                        let index = match reference {
                            Some(chi) => if sign_of(chi, 1.0)? { "1" } else { "2" },
                            None => "",
                        };
                        Some(format!("{base}{index}{suffix}"))
                    }
                    2 => {
                        if reference.is_some_and(|chi| !near(chi, 0.0)) {
                            return None;
                        }
                        let count = (n - 1) / 2;
                        let k = (1..=count).find(|&k| near(characters[1], 2.0 * (2.0 * PI * f64::from(k) / f64::from(n)).cos()))?;
                        let base = if count == 1 { "E".to_string() } else { format!("E{k}") };
                        Some(format!("{base}{suffix}"))
                    }
                    _ => None,
                }
            }
        }
    }

    /// The totally symmetric irrep.
    pub fn totally_symmetric(&self) -> String {
        let operations = match self {
            Self::Table(irreps) => irreps[0].1.len(),
            Self::Linear { inversion } => 3 + usize::from(*inversion),
            Self::Axial { subscript, parity, .. } => 2 + usize::from(*subscript) + usize::from(*parity != Parity::None),
        };
        self.label(&vec![1.0; operations], 1).expect("the unit characters label the totally symmetric irrep")
    }
}

/// Atoms on the line along the unit `axis` through the centre.
fn atoms_on_axis(atoms: &[SymmetryAtom], axis: Vector3, tolerance: f64) -> usize {
    atoms.iter().filter(|a| norm(cross(a.position, axis)) < tolerance).count()
}

/// Atoms in the plane through the centre with unit `normal`.
fn atoms_in_plane(atoms: &[SymmetryAtom], normal: Vector3, tolerance: f64) -> usize {
    atoms.iter().filter(|a| dot(a.position, normal).abs() < tolerance).count()
}

/// A unit vector perpendicular to `z`: towards the first atom off the axis, else any.
fn reference_perpendicular(atoms: &[SymmetryAtom], z: Vector3, tolerance: f64) -> Vector3 {
    atoms
        .iter()
        .find_map(|a| normalized(sub(a.position, scale(z, dot(a.position, z))), tolerance))
        .unwrap_or_else(|| perpendicular(z))
}

/// The operation `kind` about the frame axis.
fn c2(axis: Vector3, name: &str) -> SymmetryOperation {
    SymmetryOperation::rotation(axis, 2, 1).named(name)
}

fn mirror(normal: Vector3, name: &str) -> SymmetryOperation {
    SymmetryOperation::reflection(normal).named(name)
}

/// The abelian table with frame `[x, y, z]`.
fn abelian(kind: &str, frame: [Vector3; 3]) -> (Vec<SymmetryOperation>, LabelRules) {
    let [x, y, z] = frame;
    let e = SymmetryOperation::identity();
    let i = SymmetryOperation::inversion();
    let table = |rows: &[(&'static str, &[f64])]| LabelRules::Table(rows.iter().map(|(n, r)| (*n, r.to_vec())).collect());
    match kind {
        "C1" => (vec![e], table(&[("A", &[1.0])])),
        "Cs" => (vec![e, mirror(z, "sigma_h")], table(&[("A'", &[1.0, 1.0]), ("A''", &[1.0, -1.0])])),
        "Ci" => (vec![e, i], table(&[("Ag", &[1.0, 1.0]), ("Au", &[1.0, -1.0])])),
        "C2" => (vec![e, c2(z, "C2(z)")], table(&[("A", &[1.0, 1.0]), ("B", &[1.0, -1.0])])),
        "C2v" => (
            vec![e, c2(z, "C2(z)"), mirror(y, "sigma(xz)"), mirror(x, "sigma(yz)")],
            table(&[("A1", &[1.0, 1.0, 1.0, 1.0]), ("A2", &[1.0, 1.0, -1.0, -1.0]), ("B1", &[1.0, -1.0, 1.0, -1.0]), ("B2", &[1.0, -1.0, -1.0, 1.0])]),
        ),
        "C2h" => (
            vec![e, c2(z, "C2(z)"), i, mirror(z, "sigma_h")],
            table(&[("Ag", &[1.0, 1.0, 1.0, 1.0]), ("Bg", &[1.0, -1.0, 1.0, -1.0]), ("Au", &[1.0, 1.0, -1.0, -1.0]), ("Bu", &[1.0, -1.0, -1.0, 1.0])]),
        ),
        "D2" => (
            vec![e, c2(z, "C2(z)"), c2(y, "C2(y)"), c2(x, "C2(x)")],
            table(&[("A", &[1.0, 1.0, 1.0, 1.0]), ("B1", &[1.0, 1.0, -1.0, -1.0]), ("B2", &[1.0, -1.0, 1.0, -1.0]), ("B3", &[1.0, -1.0, -1.0, 1.0])]),
        ),
        "D2h" => (
            vec![e, c2(z, "C2(z)"), c2(y, "C2(y)"), c2(x, "C2(x)"), i, mirror(z, "sigma(xy)"), mirror(y, "sigma(xz)"), mirror(x, "sigma(yz)")],
            table(&[
                ("Ag", &[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]),
                ("B1g", &[1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0, -1.0]),
                ("B2g", &[1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0]),
                ("B3g", &[1.0, -1.0, -1.0, 1.0, 1.0, -1.0, -1.0, 1.0]),
                ("Au", &[1.0, 1.0, 1.0, 1.0, -1.0, -1.0, -1.0, -1.0]),
                ("B1u", &[1.0, 1.0, -1.0, -1.0, -1.0, -1.0, 1.0, 1.0]),
                ("B2u", &[1.0, -1.0, 1.0, -1.0, -1.0, 1.0, -1.0, 1.0]),
                ("B3u", &[1.0, -1.0, -1.0, 1.0, -1.0, 1.0, 1.0, -1.0]),
            ]),
        ),
        _ => unreachable!("not an abelian group: {kind}"),
    }
}

/// A right-handed frame from unit `x` and `z` (x is made perpendicular to z).
fn frame_from(x: Vector3, z: Vector3) -> [Vector3; 3] {
    let x = normalized(sub(x, scale(z, dot(x, z))), 1.0e-8).unwrap_or_else(|| perpendicular(z));
    [x, cross(z, x), z]
}

/// The D2 or D2h frame from three perpendicular C2 axes (module notes).
fn d2_frame(atoms: &[SymmetryAtom], axes: &[Vector3], tolerance: f64) -> [Vector3; 3] {
    let in_plane = |a: Vector3| atoms_in_plane(atoms, a, tolerance);
    let on_axis = |a: Vector3| atoms_on_axis(atoms, a, tolerance);
    let x = *axes.iter().max_by_key(|&&a| in_plane(a)).expect("three axes");
    let rest: Vec<Vector3> = axes.iter().copied().filter(|&a| !parallel(a, x)).collect();
    let z = *rest.iter().max_by_key(|&&a| (on_axis(a), in_plane(a))).expect("two axes");
    frame_from(x, z)
}

/// Three mutually perpendicular even-order axes (D2 subgroup of the cubic and
/// icosahedral groups).
fn perpendicular_triple(group: &PointGroup) -> Vec<Vector3> {
    let even: Vec<Vector3> = group.elements.axes.iter().filter(|(_, n)| n % 2 == 0).map(|(a, _)| *a).collect();
    for (i, &a) in even.iter().enumerate() {
        for (j, &b) in even.iter().enumerate().skip(i + 1) {
            if dot(a, b).abs() > 1.0e-2 {
                continue;
            }
            if let Some(&c) = even.iter().skip(j + 1).find(|&&c| dot(a, c).abs() < 1.0e-2 && dot(b, c).abs() < 1.0e-2) {
                return vec![a, b, c];
            }
        }
    }
    vec![[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
}

/// The labelling group of `group` for `framework` (module notes).
pub fn labelling_group(framework: &Framework, group: &PointGroup) -> LabellingGroup {
    let atoms = &framework.atoms;
    let tolerance = group.tolerance;
    let elements = &group.elements;
    let full_group = group.kind.schoenflies();
    let identity = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let principal = group.principal_axis.unwrap_or([0.0, 0.0, 1.0]);
    let finish = |name: &str, frame: [Vector3; 3], note: &str, (operations, rules): (Vec<SymmetryOperation>, LabelRules)| LabellingGroup {
        name: name.to_string(),
        full_group: full_group.clone(),
        center: framework.center,
        frame,
        frame_note: note.to_string(),
        operations,
        rules,
    };
    let c2_axes = || elements.axes.iter().filter(|(_, n)| n % 2 == 0).map(|(a, _)| *a).collect::<Vec<_>>();
    match group.kind {
        GroupKind::Atom => finish("D2h", identity, "input axes (an atom is labelled in D2h)", abelian("D2h", identity)),
        GroupKind::C1 => finish("C1", identity, "input axes", abelian("C1", identity)),
        GroupKind::Ci => finish("Ci", identity, "input axes", abelian("Ci", identity)),
        GroupKind::Cs => {
            let z = elements.planes[0];
            let frame = frame_from(reference_perpendicular(atoms, z, tolerance), z);
            finish("Cs", frame, "z = normal of the mirror plane", abelian("Cs", frame))
        }
        GroupKind::Cn(2) | GroupKind::Cnh(2) => {
            let frame = frame_from(reference_perpendicular(atoms, principal, tolerance), principal);
            let name = if group.kind == GroupKind::Cn(2) { "C2" } else { "C2h" };
            finish(name, frame, "z = C2 axis", abelian(name, frame))
        }
        GroupKind::Cnv(2) => {
            let x = *elements.planes.iter().max_by_key(|&&p| atoms_in_plane(atoms, p, tolerance)).expect("two planes");
            let frame = frame_from(x, principal);
            finish("C2v", frame, "z = C2 axis, x = normal of the mirror plane holding more atoms (yz = molecular plane of a planar molecule)", abelian("C2v", frame))
        }
        GroupKind::Dn(2) | GroupKind::Dnh(2) => {
            let frame = d2_frame(atoms, &c2_axes(), tolerance);
            let name = if group.kind == GroupKind::Dn(2) { "D2" } else { "D2h" };
            finish(name, frame, "x = C2 axis normal to the plane holding most atoms, z = C2 axis through most of the others", abelian(name, frame))
        }
        GroupKind::T | GroupKind::Td | GroupKind::O | GroupKind::I | GroupKind::Th | GroupKind::Oh | GroupKind::Ih => {
            let axes = perpendicular_triple(group);
            let frame = frame_from(axes[0], axes[2]);
            let name = if elements.inversion { "D2h" } else { "D2" };
            let note = format!("three perpendicular C2 axes; {full_group} is labelled in its subgroup {name}");
            finish(name, frame, &note, abelian(name, frame))
        }
        GroupKind::Linear { inversion } => {
            let frame = frame_from(perpendicular(principal), principal);
            let mut operations = vec![
                SymmetryOperation::identity(),
                SymmetryOperation::rotation(principal, 10, 1).named("C(36 deg)"),
                mirror(frame[1], "sigma_v(xz)"),
            ];
            if inversion {
                operations.push(SymmetryOperation::inversion());
            }
            finish(&full_group, frame, "z = molecular axis", (operations, LabelRules::Linear { inversion }))
        }
        GroupKind::Cn(n) | GroupKind::Cnv(n) | GroupKind::Cnh(n) | GroupKind::S2n(n) | GroupKind::Dn(n) | GroupKind::Dnh(n) | GroupKind::Dnd(n) => {
            let z = principal;
            let dihedral = matches!(group.kind, GroupKind::Dn(_) | GroupKind::Dnh(_) | GroupKind::Dnd(_));
            let vertical = matches!(group.kind, GroupKind::Cnv(_));
            // The rotation order n of the principal axis (S2n(m) carries m = 2n).
            let n = if let GroupKind::S2n(m) = group.kind { m / 2 } else { n };
            let (x, note) = if dihedral {
                let perpendicular_axes: Vec<Vector3> = c2_axes().into_iter().filter(|&a| dot(a, z).abs() < 1.0e-2).collect();
                let x = *perpendicular_axes.iter().max_by_key(|&&a| atoms_on_axis(atoms, a, tolerance)).expect("C2' axes");
                (x, "z = principal axis, x = C2' axis through most atoms")
            } else if vertical {
                let normal = *elements.planes.iter().filter(|&&p| dot(p, z).abs() < 1.0e-2).max_by_key(|&&p| atoms_in_plane(atoms, p, tolerance)).expect("vertical planes");
                (cross(normal, z), "z = principal axis, xz = vertical mirror plane holding most atoms")
            } else {
                (reference_perpendicular(atoms, z, tolerance), "z = principal axis")
            };
            let frame = frame_from(x, z);
            let inversion = elements.inversion;
            let horizontal = matches!(group.kind, GroupKind::Cnh(_) | GroupKind::Dnh(_)) && !inversion;
            // Without inversion and sigma_h, S2n and Dnd label from S_2n.
            let improper = matches!(group.kind, GroupKind::S2n(_) | GroupKind::Dnd(_)) && !inversion;
            let (principal_operation, order) = if improper {
                (SymmetryOperation::improper_rotation(z, 2 * n, 1), 2 * n)
            } else {
                (SymmetryOperation::rotation(z, n, 1), n)
            };
            let mut operations = vec![SymmetryOperation::identity(), principal_operation];
            if dihedral {
                operations.push(c2(frame[0], "C2'(x)"));
            } else if vertical {
                operations.push(mirror(frame[1], "sigma_v(xz)"));
            }
            let parity = if inversion {
                operations.push(SymmetryOperation::inversion());
                Parity::Inversion
            } else if horizontal {
                operations.push(mirror(z, "sigma_h"));
                Parity::Horizontal
            } else {
                Parity::None
            };
            let rules = LabelRules::Axial { order, subscript: dihedral || vertical, parity };
            finish(&full_group, frame, note, (operations, rules))
        }
    }
}
