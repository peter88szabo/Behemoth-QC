//! Marking a molecule's point charges as a polarizable continuum.
//!
//! The reaction field is carried in the same
//! [`crate::molecule::MethodStruct::coulomb_embedding`] slot as any other
//! external point charges, because downstream it *is* just point charges. For
//! a ground-state energy or gradient that identity is the whole point.
//!
//! For a **response** calculation it is not, and the difference is physical
//! rather than bookkeeping. Static external charges -- a QM/MM environment, an
//! embedded-spectrum field -- do not move when the solute is excited, so a
//! response calculation needs no extra term and the ordinary kernel is
//! correct. A polarizable continuum does move: the transition density
//! polarizes it and the induced charges act back. Omitting that term does not
//! fail, it silently returns a "frozen solvent" answer that looks entirely
//! plausible.
//!
//! That is not a hypothetical. Of the four codes surveyed before this was
//! written, FHI-aims lets the combination run with no check at all, and Psi4
//! returns a ground-state gradient when an excited-state one is requested.
//!
//! So the continuum announces itself. [`PolarizableContinuum`] rides on the
//! molecule alongside the charges, and [`install`] sets both together so that
//! one cannot be updated without the other.

use crate::embedding::PointChargeEnvironment;
use crate::molecule::Molecule;

/// Records that the charges in `coulomb_embedding` are a continuum's reaction
/// field, and which continuum.
///
/// Carries the dielectric constant because a response calculation will
/// eventually need it -- the electronic part of the polarization follows a
/// vertical excitation while the orientational part does not, so the response
/// term uses the optical constant rather than this one. Until that exists,
/// the field is here so the refusal can say what it is refusing.
#[derive(Clone, Debug, PartialEq)]
pub struct PolarizableContinuum {
    /// `"C-PCM"` or `"COSMO"`.
    pub model: &'static str,
    /// The static dielectric constant the surface charges were scaled with.
    pub epsilon: f64,
}

/// Installs a reaction field on the molecule, or clears it.
///
/// Sets the charges and the marker together. The two are meaningless apart:
/// charges without the marker are indistinguishable from a QM/MM environment
/// and would pass a response calculation silently, while a marker without
/// charges would refuse one for no reason.
pub fn install(
    molecule: &mut Molecule,
    environment: Option<&PointChargeEnvironment>,
    continuum: PolarizableContinuum,
) {
    molecule.method.coulomb_embedding = environment.cloned();
    molecule.method.polarizable_continuum = environment.map(|_| continuum);
}
