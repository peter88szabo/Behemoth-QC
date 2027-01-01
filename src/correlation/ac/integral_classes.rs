//! The integral classes I-VIII of the ph/pp duality (JPCL 2024, 15, 12001, Fig. 1).
//!
//! Every AC0 contribution multiplies one two-electron integral. Written in
//! chemists' notation `(pr|qs)` (= physicists' `<pq|rs>`), an integral is
//! characterised by its two charge distributions `{p, r}` and `{q, s}`, each an
//! unordered pair of orbital classes (inactive `o`, active `a`, virtual `v`),
//! and the pair of distributions is itself unordered. The classes that occur
//! outside the all-active block:
//!
//! ```text
//! class   <pq|rs>    distributions     ph sectors          pp sectors
//! I       <aa|oo>    {a,o} {a,o}       (ao)(ao)            (aa)(oo)
//! II      <vv|aa>    {v,a} {v,a}       (va)(va)            (vv)(aa)
//! IIIa    <va|oa>    {v,o} {a,a}       (vo)(aa)            (va)(oa)
//! IV      <va|aa>    {v,a} {a,a}       (va)(aa)            (va)(aa)
//! V       <aa|ao>    {a,a} {a,o}       (aa)(ao)            (aa)(ao)
//! IIIb    <va|ao>    {v,a} {a,o}       (va)(ao)            (va)(ao)    EKT
//! VI      <va|oo>    {v,o} {a,o}       (vo)(ao)            (va)(oo)    EKT
//! VII     <vv|oo>    {v,o} {v,o}       (vo)(vo)            (vv)(oo)    EKT
//! VIII    <vv|ao>    {v,a} {v,o}       (va)(vo)            (vv)(ao)    EKT
//! ```
//!
//! The four "EKT" classes are numerically identical in ph and pp AC0; the other
//! five differ. ffAC0 takes everything from phAC0 except class IIIa, which it
//! takes from ppAC0.

use std::fmt;

use super::pair_space::Sector;
use super::reference::AcReference;

/// Inactive, active or virtual.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum OrbitalClass {
    Inactive,
    Active,
    Virtual,
}

impl OrbitalClass {
    /// Class of MO `p` in `reference`.
    pub fn of(reference: &AcReference, p: usize) -> Self {
        if reference.active.contains(&p) {
            Self::Active
        } else if reference.inactive.contains(&p) {
            Self::Inactive
        } else {
            Self::Virtual
        }
    }
}

/// The integral classes of the ph/pp duality.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum IntegralClass {
    I,
    II,
    IIIa,
    IIIb,
    IV,
    V,
    VI,
    VII,
    VIII,
}

impl IntegralClass {
    pub const ALL: [IntegralClass; 9] = [
        Self::I,
        Self::II,
        Self::IIIa,
        Self::IIIb,
        Self::IV,
        Self::V,
        Self::VI,
        Self::VII,
        Self::VIII,
    ];

    /// Numerically identical in ph and pp AC0 ("EKT" terms).
    pub fn is_ekt(self) -> bool {
        matches!(self, Self::IIIb | Self::VI | Self::VII | Self::VIII)
    }

    /// Class of the chemists' integral `(pr|qs)` from the classes of its four
    /// orbitals; `None` for the all-active block and for distributions that
    /// cannot occur in AC0 (e.g. `{o,o}`, `{v,v}`).
    pub fn of_integral(p: OrbitalClass, r: OrbitalClass, q: OrbitalClass, s: OrbitalClass) -> Option<Self> {
        use OrbitalClass::{Active as A, Inactive as O, Virtual as V};
        let sorted = |x: OrbitalClass, y: OrbitalClass| if x <= y { (x, y) } else { (y, x) };
        let (d1, d2) = (sorted(p, r), sorted(q, s));
        let (d1, d2) = if d1 <= d2 { (d1, d2) } else { (d2, d1) };
        // OrbitalClass orders Inactive < Active < Virtual.
        match (d1, d2) {
            ((O, A), (O, A)) => Some(Self::I),
            ((A, V), (A, V)) => Some(Self::II),
            ((O, V), (A, A)) => Some(Self::IIIa),
            ((O, A), (A, V)) => Some(Self::IIIb),
            ((A, A), (A, V)) => Some(Self::IV),
            ((O, A), (A, A)) => Some(Self::V),
            ((O, A), (O, V)) => Some(Self::VI),
            ((O, V), (O, V)) => Some(Self::VII),
            ((O, V), (A, V)) => Some(Self::VIII),
            _ => None,
        }
    }

    /// Class of a ph AC0 sector pair (the pair Coulomb matrix element between
    /// a pair of `a` and a pair of `b` is an integral of that class).
    pub fn of_ph_sectors(a: Sector, b: Sector) -> Option<Self> {
        use Sector::{Aa, Av, Oa, Ov};
        let key = |s: Sector| match s {
            Aa => 0,
            Oa => 1,
            Av => 2,
            Ov => 3,
        };
        let (x, y) = if key(a) <= key(b) { (a, b) } else { (b, a) };
        match (x, y) {
            (Aa, Aa) => None,
            (Aa, Oa) => Some(Self::V),
            (Aa, Av) => Some(Self::IV),
            (Aa, Ov) => Some(Self::IIIa),
            (Oa, Oa) => Some(Self::I),
            (Oa, Av) => Some(Self::IIIb),
            (Oa, Ov) => Some(Self::VI),
            (Av, Av) => Some(Self::II),
            (Av, Ov) => Some(Self::VIII),
            (Ov, Ov) => Some(Self::VII),
            _ => None,
        }
    }
}

impl fmt::Display for IntegralClass {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let name = match self {
            Self::I => "I",
            Self::II => "II",
            Self::IIIa => "IIIa",
            Self::IIIb => "IIIb",
            Self::IV => "IV",
            Self::V => "V",
            Self::VI => "VI",
            Self::VII => "VII",
            Self::VIII => "VIII",
        };
        f.write_str(name)
    }
}
