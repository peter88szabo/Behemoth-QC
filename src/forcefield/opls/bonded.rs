//! OPLS-AA bonded parameters, looked up by atom class.
//!
//! Functional forms are the paper's Eqs. (2)-(4) (Jorgensen, Maxwell and
//! Tirado-Rives, *J. Am. Chem. Soc.* **118**, 11225 (1996)):
//!
//! ```text
//! E_bond    = sum K_r (r - r_eq)^2                       (no 1/2)
//! E_angle   = sum K_theta (theta - theta_eq)^2           (no 1/2)
//! E_torsion = V1/2 [1 + cos(phi)] + V2/2 [1 - cos(2 phi)] + V3/2 [1 + cos(3 phi)]
//! ```
//!
//! # Where each number comes from
//!
//! *Torsions* are the paper's own Tables 7 and 8, in kcal/mol, transcribed
//! directly.
//!
//! *Bonds and angles are not in the paper.* Its Supporting Information states
//! they "are available by ftp after contacting W. L. Jorgensen", and Table 6
//! lists only five alkane entries. They are therefore taken from the GROMACS
//! `oplsaam` distribution, which carries the full set, and converted from its
//! `(1/2) k (x - x0)^2` convention in kJ/mol/nm^2 and kJ/mol/rad^2 into the
//! paper's convention in kcal/mol/A^2 and kcal/mol/rad^2. That conversion is
//! verified against the five entries Table 6 does publish: `CT-CT` gives
//! 268.0 kcal/mol/A^2 at 1.529 A and `CT-CT-CT` gives 58.35 kcal/mol/rad^2 at
//! 112.7 degrees, matching the paper's CHARMM/22 column exactly.
//!
//! The torsion transcription is checked the same way, against the
//! Ryckaert-Bellemans coefficients of the same distribution: the alcohol
//! `C-C-O-H` entry (V1,V2,V3 = -0.356, -0.174, 0.492) maps to
//! (-0.44350, 3.83255, 0.72801, -4.11705) kJ/mol, which is what that file
//! contains. See `super::opls_tests`.

use super::parameters::AtomClass::{self, *};

/// `E = k (r - r0)^2`, kcal/mol/A^2 and Angstrom.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BondParameters {
    pub k_kcal_per_angstrom2: f64,
    pub r0_angstrom: f64,
}

/// `E = k (theta - theta0)^2`, kcal/mol/rad^2 and degrees.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AngleParameters {
    pub k_kcal_per_rad2: f64,
    pub theta0_degrees: f64,
}

/// The paper's three-term Fourier series, kcal/mol.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct TorsionParameters {
    pub v1_kcal: f64,
    pub v2_kcal: f64,
    pub v3_kcal: f64,
}

/// Out-of-plane term keeping an sp2 centre planar, as
/// `E = (v2/2) [1 - cos(2 phi)]`; `phi` is the improper dihedral of the
/// central atom's three substituents.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ImproperParameters {
    pub v2_kcal: f64,
}

/// sp2 carbon out-of-plane, from the GROMACS periodic improper
/// `k = 43.932 kJ/mol` at multiplicity 2, i.e. `V2/2 = 10.5 kcal/mol`.
pub const SP2_CARBON_IMPROPER: ImproperParameters = ImproperParameters { v2_kcal: 21.0 };
/// Aromatic carbon out-of-plane, from `k = 10.460 kJ/mol`.
pub const AROMATIC_IMPROPER: ImproperParameters = ImproperParameters { v2_kcal: 5.0 };

#[rustfmt::skip]
const BONDS: &[(AtomClass, AtomClass, f64, f64)] = &[
    (Ct, Ct, 268.0, 1.529),
    (Ct, Hc, 340.0, 1.090),
    (Ct, Oh, 320.0, 1.410),
    (Oh, Ho, 553.0, 0.945),
    (Ct, Os, 320.0, 1.410),
    (Co, Os, 320.0, 1.380),
    (Co, Ct, 268.0, 1.529),
    (Co, Hc, 340.0, 1.090),
    (Ca, Ca, 469.0, 1.400),
    (Ca, Ha, 367.0, 1.080),
    (Ca, Ct, 317.0, 1.510),
    (Ca, Oh, 450.0, 1.364),
    (C2, Ct, 317.0, 1.522),
    (C2, O2, 570.0, 1.229),
    (C2, Hc, 340.0, 1.090),
    (Cc, Ct, 317.0, 1.522),
    (Cc, O2, 570.0, 1.229),
    (Cc, Oh, 450.0, 1.364),
    (Ct, S,  222.0, 1.810),
    (S,  Hs, 274.0, 1.336),
    (S,  S,  166.0, 2.038),
];

#[rustfmt::skip]
const ANGLES: &[(AtomClass, AtomClass, AtomClass, f64, f64)] = &[
    (Ct, Ct, Ct, 58.35, 112.7),
    (Ct, Ct, Hc, 37.50, 110.7),
    (Hc, Ct, Hc, 33.00, 107.8),
    (Ct, Ct, Oh, 50.00, 109.5),
    (Hc, Ct, Oh, 35.00, 109.5),
    (Ct, Oh, Ho, 55.00, 108.5),
    (Ct, Ct, Os, 50.00, 109.5),
    (Hc, Ct, Os, 35.00, 109.5),
    (Ct, Os, Ct, 60.00, 109.5),
    (Ct, Os, Co, 60.00, 109.5),
    (Os, Co, Os, 92.60, 111.55),
    (Hc, Co, Os, 35.00, 109.5),
    (Hc, Co, Hc, 33.00, 109.5),
    (Ca, Ca, Ca, 63.00, 120.0),
    (Ca, Ca, Ha, 35.00, 120.0),
    (Ca, Ca, Ct, 70.00, 120.0),
    (Ca, Ca, Oh, 70.00, 120.0),
    (Ca, Oh, Ho, 35.00, 113.0),
    (Ca, Ct, Ct, 63.00, 114.0),
    (Ca, Ct, Hc, 35.00, 109.5),
    (Ct, C2, O2, 80.00, 120.4),
    (Ct, C2, Ct, 70.00, 116.0),
    (Ct, C2, Hc, 35.00, 115.0),
    (O2, C2, Hc, 35.00, 123.0),
    (Ct, Ct, C2, 63.00, 111.1),
    (Hc, Ct, C2, 35.00, 109.5),
    (Ct, Cc, O2, 80.00, 120.4),
    (Ct, Cc, Oh, 70.00, 108.0),
    (O2, Cc, Oh, 80.00, 121.0),
    (Cc, Oh, Ho, 35.00, 113.0),
    (Ct, Ct, Cc, 63.00, 111.1),
    (Hc, Ct, Cc, 35.00, 109.5),
    (Ct, Ct, S,  50.00, 114.7),
    (Ct, S,  Ct, 62.00,  98.9),
    (Ct, S,  Hs, 44.00,  96.0),
    (Hc, Ct, S,  35.00, 109.5),
    (Ct, S,  S,  68.00, 103.7),
];

/// Paper Tables 7 and 8, kcal/mol. The quadruple is the class sequence along
/// the dihedral; the reverse ordering is equivalent and is matched too.
#[rustfmt::skip]
const TORSIONS: &[(AtomClass, AtomClass, AtomClass, AtomClass, f64, f64, f64)] = &[
    // alkanes
    (Hc, Ct, Ct, Hc,  0.000,  0.000,  0.318),
    (Hc, Ct, Ct, Ct,  0.000,  0.000,  0.366),
    (Ct, Ct, Ct, Ct,  1.740, -0.157,  0.279),
    // alcohols
    (Hc, Ct, Oh, Ho,  0.000,  0.000,  0.450),
    (Ct, Ct, Oh, Ho, -0.356, -0.174,  0.492),
    (Hc, Ct, Ct, Oh,  0.000,  0.000,  0.468),
    (Ct, Ct, Ct, Oh,  1.711, -0.500,  0.663),
    // phenol and alkylbenzenes
    (Ho, Oh, Ca, Ca,  0.000,  1.682,  0.000),
    (Hc, Ct, Ca, Ca,  0.000,  0.000,  0.000),
    (Ct, Ct, Ca, Ca,  0.000,  0.000,  0.000),
    (Hc, Ct, Ct, Ca,  0.000,  0.000,  0.462),
    // Ethers and acetals take the alcohol parameters except for the
    // dihedrals about the C-O bonds themselves, which the paper tabulates
    // separately; the two entries repeated from the alcohol block below are
    // that rule made explicit rather than inferred at lookup time.
    (Hc, Ct, Ct, Os,  0.000,  0.000,  0.468),
    (Ct, Ct, Ct, Os,  1.711, -0.500,  0.663),
    (Hc, Ct, Os, Ct,  0.000,  0.000,  0.760),
    (Ct, Ct, Os, Ct,  0.650, -0.250,  0.670),
    (Hc, Ct, Os, Co,  0.000,  0.000,  0.760),
    (Ct, Os, Co, Os, -0.574, -0.997,  0.000),
    (Hc, Co, Os, Ct,  0.000,  0.000,  0.760),
    (Hc, Ct, Os, Co,  0.000,  0.000,  0.760),
    (Os, Co, Ct, Hc,  0.000,  0.000,  0.468),
    // carboxylic acids
    (O2, Cc, Oh, Ho,  0.000,  4.830,  0.000),
    (Ct, Cc, Oh, Ho,  0.000,  4.830,  0.000),
    (Hc, Ct, Cc, O2,  0.000,  0.000,  0.000),
    (Hc, Ct, Cc, Oh,  0.000,  0.000,  0.000),
    // aldehydes and ketones
    (Hc, Ct, C2, O2,  0.000,  0.000,  0.000),
    (Hc, Ct, C2, Hc,  0.000,  0.000,  0.360),
    (Hc, Ct, C2, Ct,  0.000,  0.000,  0.275),
    (Ct, Ct, C2, O2, -0.277,  1.228, -0.694),
    (Ct, Ct, C2, Hc,  0.000,  0.000,  0.000),
    (Ct, Ct, C2, Ct,  1.454, -0.144, -0.775),
    (Hc, Ct, Ct, C2,  0.000,  0.000, -0.076),
    (Ct, Ct, Ct, C2, -1.697, -0.456,  0.585),
    // thiols and sulfides
    (Hc, Ct, S,  Hs,  0.000,  0.000,  0.451),
    (Ct, Ct, S,  Hs, -0.759, -0.282,  0.603),
    (Hc, Ct, Ct, S,   0.000,  0.000,  0.452),
    // The paper gives two different `C-C-C-S` entries, 1.876/0/0 in the thiol
    // series and 2.619/-0.620/0.258 in the sulfide series, and says so
    // explicitly: unlike `H-C-C-S`, this one did not transfer between them.
    // A class quadruple cannot tell the two apart, so the thiol value is used
    // and only thiols in the shipped library reach it -- no sulfide there has
    // a carbon three bonds from its sulfur. A sulfide that did would need the
    // distinction made in the template rather than by class.
    (Ct, Ct, Ct, S,   1.876,  0.000,  0.000),
    (Hc, Ct, S,  Ct,  0.000,  0.000,  0.647),
    (Ct, Ct, S,  Ct,  0.925, -0.576,  0.677),
];

/// `V2 = 7.250 kcal/mol` for any dihedral about an aromatic bond, the
/// wildcard `X-CA-CA-X` entry.
const AROMATIC_RING_TORSION: TorsionParameters = TorsionParameters { v1_kcal: 0.0, v2_kcal: 7.250, v3_kcal: 0.0 };

pub fn bond(a: AtomClass, b: AtomClass) -> Option<BondParameters> {
    BONDS
        .iter()
        .find(|&&(x, y, _, _)| (x == a && y == b) || (x == b && y == a))
        .map(|&(_, _, k, r0)| BondParameters { k_kcal_per_angstrom2: k, r0_angstrom: r0 })
}

pub fn angle(a: AtomClass, b: AtomClass, c: AtomClass) -> Option<AngleParameters> {
    ANGLES
        .iter()
        .find(|&&(x, y, z, _, _)| y == b && ((x == a && z == c) || (x == c && z == a)))
        .map(|&(_, _, _, k, t0)| AngleParameters { k_kcal_per_rad2: k, theta0_degrees: t0 })
}

/// Torsion for a class sequence. A dihedral about an aromatic bond takes the
/// wildcard ring term; everything else must be tabulated, and a missing entry
/// is reported by the caller rather than silently treated as zero.
pub fn torsion(a: AtomClass, b: AtomClass, c: AtomClass, d: AtomClass) -> Option<TorsionParameters> {
    if b == Ca && c == Ca {
        return Some(AROMATIC_RING_TORSION);
    }
    TORSIONS
        .iter()
        .find(|&&(w, x, y, z, _, _, _)| {
            (w == a && x == b && y == c && z == d) || (w == d && x == c && y == b && z == a)
        })
        .map(|&(_, _, _, _, v1, v2, v3)| TorsionParameters { v1_kcal: v1, v2_kcal: v2, v3_kcal: v3 })
}
