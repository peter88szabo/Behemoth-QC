//! TraPPE-UA bonded parameters, looked up by site class.
//!
//! Functional forms, from part 5 Eqs. (2)-(3) and part 6 Eqs. (4)-(5):
//!
//! ```text
//! bond      fixed length r0, constrained rather than harmonic
//! u_bend    = (k_theta / 2) (theta - theta0)^2
//! u_tors    = c0 + c1 [1 + cos(phi)] + c2 [1 - cos(2 phi)] + c3 [1 + cos(3 phi)]
//! ```
//!
//! Force constants are tabulated as `k/k_B` in Kelvin, and the torsion has a
//! constant term `c0` that OPLS's form does not. Note also the one-half in the
//! bend, which OPLS does not have: the two conventions differ and a parameter
//! moved between them without conversion would be wrong by a factor of two.
//!
//! # Verification
//!
//! Transcribed from the papers, then checked against the independent GROMACS
//! `trappeua` distribution by converting to its Ryckaert-Bellemans form with
//! the identities `C0 = c0+c1+2c2+c3`, `C1 = -c1+3c3`, `C2 = -2c2`,
//! `C3 = -4c3`. For instance `CHx-CH2-O-H` at `(0, 209.82, -29.17, 187.93) K`
//! gives `(2.82204, 2.94302, 0.48502, -6.25008) kJ/mol` against that file's
//! `(2.82201, 2.94307, 0.48507, -6.25015)`. See `super::trappe_tests`.

use super::parameters::SiteClass::{self, *};

/// Fixed bond length, Angstrom. TraPPE bonds do not stretch.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BondLength {
    pub r0_angstrom: f64,
}

/// `u = (k/2) (theta - theta0)^2`, with `k/k_B` in Kelvin and `theta0` in
/// degrees.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AngleParameters {
    pub k_kelvin: f64,
    pub theta0_degrees: f64,
}

/// Cosine series coefficients `c0..c3`, each as `c/k_B` in Kelvin.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct TorsionParameters {
    pub c0_kelvin: f64,
    pub c1_kelvin: f64,
    pub c2_kelvin: f64,
    pub c3_kelvin: f64,
}

impl TorsionParameters {
    pub fn is_zero(&self) -> bool {
        self.c0_kelvin == 0.0 && self.c1_kelvin == 0.0 && self.c2_kelvin == 0.0 && self.c3_kelvin == 0.0
    }
}

/// Part 5 Table 1 and part 6 Table 1.
#[rustfmt::skip]
const BONDS: &[(SiteClass, SiteClass, f64)] = &[
    // Every carbon-carbon single bond, sp3 or to a carbonyl carbon.
    (Ch3, Ch3, 1.54), (Ch3, Ch2, 1.54), (Ch3, Ch, 1.54), (Ch3, C, 1.54),
    (Ch2, Ch2, 1.54), (Ch2, Ch, 1.54), (Ch2, C, 1.54),
    (Ch,  Ch,  1.54), (Ch,  C,  1.54), (C,   C,  1.54),
    // Carbon to hydroxyl oxygen, and the hydroxyl itself.
    (Ch3, Oh, 1.43), (Ch2, Oh, 1.43), (Ch, Oh, 1.43), (C, Oh, 1.43),
    (Oh,  H,  0.945),
    // Carbon to ether oxygen.
    (Ch3, Os, 1.41), (Ch2, Os, 1.41), (Ch, Os, 1.41), (C, Os, 1.41),
    // Carbonyls: the C=O of a ketone, the CH=O of an aldehyde, and the
    // single bond from an alkyl group to either.
    (C2, O2, 1.229), (Ch2sp2, O2, 1.217),
    (Ch3, C2, 1.52), (Ch2, C2, 1.52), (Ch, C2, 1.52), (C, C2, 1.52),
    (Ch3, Ch2sp2, 1.52), (Ch2, Ch2sp2, 1.52), (Ch, Ch2sp2, 1.52), (C, Ch2sp2, 1.52),
];

/// Part 5 Table 1 and part 6 Table 1. The centre class is the middle entry.
#[rustfmt::skip]
const ANGLES: &[(SiteClass, SiteClass, SiteClass, f64, f64)] = &[
    // CHx-(CH2)-CHy and the same about CH and C centres.
    (Ch3, Ch2, Ch3, 114.0, 62500.0), (Ch3, Ch2, Ch2, 114.0, 62500.0),
    (Ch3, Ch2, Ch,  114.0, 62500.0), (Ch3, Ch2, C,   114.0, 62500.0),
    (Ch2, Ch2, Ch2, 114.0, 62500.0), (Ch2, Ch2, Ch,  114.0, 62500.0),
    (Ch2, Ch2, C,   114.0, 62500.0), (Ch,  Ch2, Ch,  114.0, 62500.0),
    (Ch,  Ch2, C,   114.0, 62500.0), (C,   Ch2, C,   114.0, 62500.0),
    (Ch3, Ch,  Ch3, 112.0, 62500.0), (Ch3, Ch,  Ch2, 112.0, 62500.0),
    (Ch3, Ch,  Ch,  112.0, 62500.0), (Ch3, Ch,  C,   112.0, 62500.0),
    (Ch2, Ch,  Ch2, 112.0, 62500.0), (Ch2, Ch,  Ch,  112.0, 62500.0),
    (Ch2, Ch,  C,   112.0, 62500.0), (Ch,  Ch,  Ch,  112.0, 62500.0),
    (Ch,  Ch,  C,   112.0, 62500.0), (C,   Ch,  C,   112.0, 62500.0),
    (Ch3, C,   Ch3, 109.47, 62500.0), (Ch3, C,  Ch2, 109.47, 62500.0),
    (Ch3, C,   Ch,  109.47, 62500.0), (Ch3, C,  C,   109.47, 62500.0),
    (Ch2, C,   Ch2, 109.47, 62500.0), (Ch2, C,  Ch,  109.47, 62500.0),
    (Ch2, C,   C,   109.47, 62500.0), (Ch,  C,  Ch,  109.47, 62500.0),
    (Ch,  C,   C,   109.47, 62500.0), (C,   C,  C,   109.47, 62500.0),
    // CHx-(CHy)-OH: part 5 gives 109.47 for the alcohol series.
    (Ch3, Ch2, Oh, 109.47, 50400.0), (Ch2, Ch2, Oh, 109.47, 50400.0),
    (Ch,  Ch2, Oh, 109.47, 50400.0), (C,   Ch2, Oh, 109.47, 50400.0),
    (Ch3, Ch,  Oh, 109.47, 50400.0), (Ch2, Ch,  Oh, 109.47, 50400.0),
    (Ch,  Ch,  Oh, 109.47, 50400.0), (C,   Ch,  Oh, 109.47, 50400.0),
    (Ch3, C,   Oh, 109.47, 50400.0), (Ch2, C,   Oh, 109.47, 50400.0),
    (Ch,  C,   Oh, 109.47, 50400.0), (C,   C,   Oh, 109.47, 50400.0),
    // CHx-(O)-H.
    (Ch3, Oh, H, 108.5, 55400.0), (Ch2, Oh, H, 108.5, 55400.0),
    (Ch,  Oh, H, 108.5, 55400.0), (C,   Oh, H, 108.5, 55400.0),
    // CHx-(CHy)-O(ether): part 6 gives 112 for the ether series, which is why
    // the two oxygens are separate classes rather than one.
    (Ch3, Ch2, Os, 112.0, 50400.0), (Ch2, Ch2, Os, 112.0, 50400.0),
    (Ch,  Ch2, Os, 112.0, 50400.0), (C,   Ch2, Os, 112.0, 50400.0),
    (Ch3, Ch,  Os, 112.0, 50400.0), (Ch3, C,   Os, 112.0, 50400.0),
    // CHx-(O)-CHy.
    (Ch3, Os, Ch3, 112.0, 60400.0), (Ch3, Os, Ch2, 112.0, 60400.0),
    (Ch3, Os, Ch,  112.0, 60400.0), (Ch3, Os, C,   112.0, 60400.0),
    (Ch2, Os, Ch2, 112.0, 60400.0), (Ch2, Os, Ch,  112.0, 60400.0),
    (Ch2, Os, C,   112.0, 60400.0), (Ch,  Os, Ch,  112.0, 60400.0),
    // An sp2 carbonyl carbon seen from an sp3 centre behaves as any other
    // CHx neighbour, so the sp3 bend angles apply with it as an outer atom.
    (Ch3, Ch2, C2, 114.0, 62500.0), (Ch2, Ch2, C2, 114.0, 62500.0),
    (Ch3, Ch2, Ch2sp2, 114.0, 62500.0), (Ch2, Ch2, Ch2sp2, 114.0, 62500.0),
    (Ch3, Ch, C2, 112.0, 62500.0), (Ch3, Ch, Ch2sp2, 112.0, 62500.0),
    (Ch3, C, C2, 109.47, 62500.0), (Ch3, C, Ch2sp2, 109.47, 62500.0),
    // CHx-(C=O)-CHy and CHx-(C)=O for ketones and aldehydes.
    (Ch3, C2, Ch3, 117.2, 62500.0), (Ch3, C2, Ch2, 117.2, 62500.0),
    (Ch2, C2, Ch2, 117.2, 62500.0),
    (Ch3, C2, O2,  121.4, 62500.0), (Ch2, C2, O2,  121.4, 62500.0),
    (Ch,  C2, O2,  121.4, 62500.0), (C,   C2, O2,  121.4, 62500.0),
    (Ch3, Ch2sp2, O2, 121.4, 62500.0), (Ch2, Ch2sp2, O2, 121.4, 62500.0),
    (Ch,  Ch2sp2, O2, 121.4, 62500.0), (C,   Ch2sp2, O2, 121.4, 62500.0),
];

/// Part 5 Table 1 and part 6 Table 1, as `c0..c3` in Kelvin.
#[rustfmt::skip]
const TORSIONS: &[(SiteClass, SiteClass, SiteClass, SiteClass, f64, f64, f64, f64)] = &[
    // CHx-(CH2)-(CH2)-CHy, the alkane backbone torsion.
    (Ch3, Ch2, Ch2, Ch3, 0.0, 355.03, -68.19, 791.32),
    (Ch3, Ch2, Ch2, Ch2, 0.0, 355.03, -68.19, 791.32),
    (Ch3, Ch2, Ch2, Ch,  0.0, 355.03, -68.19, 791.32),
    (Ch3, Ch2, Ch2, C,   0.0, 355.03, -68.19, 791.32),
    (Ch2, Ch2, Ch2, Ch2, 0.0, 355.03, -68.19, 791.32),
    (Ch2, Ch2, Ch2, Ch,  0.0, 355.03, -68.19, 791.32),
    (Ch2, Ch2, Ch2, C,   0.0, 355.03, -68.19, 791.32),
    (Ch,  Ch2, Ch2, Ch,  0.0, 355.03, -68.19, 791.32),
    (Ch,  Ch2, Ch2, C,   0.0, 355.03, -68.19, 791.32),
    (C,   Ch2, Ch2, C,   0.0, 355.03, -68.19, 791.32),
    // CHx-(CH2)-(CH2)-OH.
    (Ch3, Ch2, Ch2, Oh, 0.0, 176.62, -53.34, 769.93),
    (Ch2, Ch2, Ch2, Oh, 0.0, 176.62, -53.34, 769.93),
    (Ch,  Ch2, Ch2, Oh, 0.0, 176.62, -53.34, 769.93),
    (C,   Ch2, Ch2, Oh, 0.0, 176.62, -53.34, 769.93),
    // CHx-(CHy)-(O)-H, one entry per alpha-carbon substitution.
    (Ch3, Ch2, Oh, H, 0.0, 209.82, -29.17, 187.93),
    (Ch2, Ch2, Oh, H, 0.0, 209.82, -29.17, 187.93),
    (Ch,  Ch2, Oh, H, 0.0, 209.82, -29.17, 187.93),
    (C,   Ch2, Oh, H, 0.0, 209.82, -29.17, 187.93),
    (Ch3, Ch,  Oh, H, 215.96, 197.33, 31.46, -173.92),
    (Ch2, Ch,  Oh, H, 215.96, 197.33, 31.46, -173.92),
    (Ch,  Ch,  Oh, H, 215.96, 197.33, 31.46, -173.92),
    (C,   Ch,  Oh, H, 215.96, 197.33, 31.46, -173.92),
    (Ch3, C,   Oh, H, 0.0, 0.0, 0.0, 163.56),
    (Ch2, C,   Oh, H, 0.0, 0.0, 0.0, 163.56),
    (Ch,  C,   Oh, H, 0.0, 0.0, 0.0, 163.56),
    (C,   C,   Oh, H, 0.0, 0.0, 0.0, 163.56),
    // CHx-(CH2)-(O)-CHy, the ether torsion.
    (Ch3, Ch2, Os, Ch3, 0.0, 725.35, -163.75, 558.20),
    (Ch3, Ch2, Os, Ch2, 0.0, 725.35, -163.75, 558.20),
    (Ch2, Ch2, Os, Ch3, 0.0, 725.35, -163.75, 558.20),
    (Ch2, Ch2, Os, Ch2, 0.0, 725.35, -163.75, 558.20),
    (Ch3, Ch,  Os, Ch3, 0.0, 725.35, -163.75, 558.20),
    // O-(CH2)-(CH2)-O of a glycol.
    (Oh, Ch2, Ch2, Oh, 503.24, 0.0, -251.62, 1006.47),
    (Os, Ch2, Ch2, Os, 503.24, 0.0, -251.62, 1006.47),
    // CHx-(CH2)-(C)=O next to a carbonyl.
    (Ch3, Ch2, C2, O2, 2035.58, -736.90, 57.84, -293.23),
    (Ch2, Ch2, C2, O2, 2035.58, -736.90, 57.84, -293.23),
    (Ch3, Ch2, Ch2sp2, O2, 2035.58, -736.90, 57.84, -293.23),
    (Ch2, Ch2, Ch2sp2, O2, 2035.58, -736.90, 57.84, -293.23),
];

pub fn bond(a: SiteClass, b: SiteClass) -> Option<BondLength> {
    BONDS
        .iter()
        .find(|&&(x, y, _)| (x == a && y == b) || (x == b && y == a))
        .map(|&(_, _, r0)| BondLength { r0_angstrom: r0 })
}

pub fn angle(a: SiteClass, b: SiteClass, c: SiteClass) -> Option<AngleParameters> {
    ANGLES
        .iter()
        .find(|&&(x, y, z, _, _)| y == b && ((x == a && z == c) || (x == c && z == a)))
        .map(|&(_, _, _, t0, k)| AngleParameters { k_kelvin: k, theta0_degrees: t0 })
}

/// A torsion for this class sequence, or `None` when the model has none. In
/// TraPPE a torsion about a bond to a terminal group genuinely does not exist
/// rather than being zero, so the caller treats absence as "no term" rather
/// than as a missing parameter.
pub fn torsion(a: SiteClass, b: SiteClass, c: SiteClass, d: SiteClass) -> Option<TorsionParameters> {
    TORSIONS
        .iter()
        .find(|&&(w, x, y, z, _, _, _, _)| {
            (w == a && x == b && y == c && z == d) || (w == d && x == c && y == b && z == a)
        })
        .map(|&(_, _, _, _, c0, c1, c2, c3)| TorsionParameters {
            c0_kelvin: c0,
            c1_kelvin: c1,
            c2_kelvin: c2,
            c3_kelvin: c3,
        })
}
