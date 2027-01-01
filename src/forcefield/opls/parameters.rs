//! OPLS-AA atom types: charge and Lennard-Jones parameters per type.
//!
//! Transcribed from the Supporting Information of W. L. Jorgensen, D. S.
//! Maxwell and J. Tirado-Rives, *J. Am. Chem. Soc.* **118**, 11225 (1996):
//! Table 1 (hydrocarbons and alcohols), Table 2 (sulfur compounds and amines)
//! and Table 5 (ethers, acetals, aldehydes, ketones, carboxylic acids). The
//! functional form is the paper's Eq. (1):
//!
//! ```text
//! E_ab = sum_i sum_j [ q_i q_j e^2 / r_ij + 4 eps_ij ( (s_ij/r_ij)^12 - (s_ij/r_ij)^6 ) ] f_ij
//! s_ij = sqrt(s_i s_j),  eps_ij = sqrt(eps_i eps_j),  f_ij = 0.5 for 1-4, else 1
//! ```
//!
//! Note the geometric rule for sigma: OPLS does *not* use Lorentz-Berthelot.
//!
//! The numeric type identifiers are OPLS's own (the "opls_NNN" seen in derived
//! files) and are kept so a template can be checked against any published
//! table. `class` is the bonded-parameter class the type belongs to; bonded
//! parameters are looked up by class, never by type, exactly as OPLS defines
//! them.
//!
//! # Provenance and a known divergence
//!
//! Widely circulated derived files (GROMACS `oplsaa`/`oplsaam`, CHARMM-format
//! ports) carry *post-1996 revisions* for some groups. The thiol/sulfide
//! charges are the clearest case: this table follows the paper with
//! `S(RSH) = -0.435, H(S) = +0.255`, whereas those files carry
//! `-0.335 / +0.155` with a larger sulfur sigma and epsilon. The net group
//! charge is the same, so it is a redistribution, not a typo. Everything here
//! is the published 1996 paper; a template that wants a later revision must
//! say so explicitly rather than silently mixing the two.

use anyhow::{bail, Result};

const KCAL_PER_MOL_TO_HARTREE: f64 = 1.0 / 627.509_474_063_1;
const ANGSTROM_TO_BOHR: f64 = 1.0 / 0.529_177_210_903;

/// The bonded-parameter class of an atom type. OPLS assigns bond, angle and
/// torsion parameters by class, so many types share one class.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AtomClass {
    /// sp3 carbon.
    Ct,
    /// Acetal carbon (`R-O-CH2-O-R`), which has its own bonded parameters.
    Co,
    /// Aromatic carbon.
    Ca,
    /// sp2 carbonyl carbon of an aldehyde or ketone.
    C2,
    /// sp2 carbon of a carboxylic acid.
    Cc,
    /// Alkane/alkyl hydrogen.
    Hc,
    /// Aromatic hydrogen.
    Ha,
    /// Hydroxyl hydrogen.
    Ho,
    /// Hydroxyl oxygen.
    Oh,
    /// Ether or acetal oxygen.
    Os,
    /// Carbonyl oxygen.
    O2,
    /// Thiol/sulfide sulfur.
    S,
    /// Thiol hydrogen.
    Hs,
}

/// One OPLS-AA atom type.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AtomType {
    /// OPLS's own type number, e.g. 154 for the hydroxyl oxygen.
    pub number: u16,
    pub element: &'static str,
    pub class: AtomClass,
    /// Partial charge, electron-charge units.
    pub charge: f64,
    /// Lennard-Jones sigma, Angstrom, as published.
    pub sigma_angstrom: f64,
    /// Lennard-Jones well depth, kcal/mol, as published.
    pub epsilon_kcal: f64,
    /// What the type means, in the paper's own wording.
    pub description: &'static str,
}

impl AtomType {
    /// `(sigma, epsilon)` in bohr and Hartree.
    pub fn lennard_jones(&self) -> (f64, f64) {
        (
            self.sigma_angstrom * ANGSTROM_TO_BOHR,
            self.epsilon_kcal * KCAL_PER_MOL_TO_HARTREE,
        )
    }
}

use AtomClass::*;

/// Every type this implementation knows, by OPLS number.
#[rustfmt::skip]
pub const ATOM_TYPES: &[AtomType] = &[
    // --- Table 1: hydrocarbons -------------------------------------------
    AtomType { number: 135, element: "C", class: Ct, charge: -0.180, sigma_angstrom: 3.500, epsilon_kcal: 0.066, description: "C, RCH3" },
    AtomType { number: 136, element: "C", class: Ct, charge: -0.120, sigma_angstrom: 3.500, epsilon_kcal: 0.066, description: "C, R2CH2" },
    AtomType { number: 137, element: "C", class: Ct, charge: -0.060, sigma_angstrom: 3.500, epsilon_kcal: 0.066, description: "C, R3CH" },
    AtomType { number: 138, element: "C", class: Ct, charge: -0.240, sigma_angstrom: 3.500, epsilon_kcal: 0.066, description: "C, CH4" },
    AtomType { number: 139, element: "C", class: Ct, charge:  0.000, sigma_angstrom: 3.500, epsilon_kcal: 0.066, description: "C, R4C" },
    AtomType { number: 140, element: "H", class: Hc, charge:  0.060, sigma_angstrom: 2.500, epsilon_kcal: 0.030, description: "H, RH alkanes" },
    AtomType { number: 145, element: "C", class: Ca, charge: -0.115, sigma_angstrom: 3.550, epsilon_kcal: 0.070, description: "C, benzene" },
    AtomType { number: 146, element: "H", class: Ha, charge:  0.115, sigma_angstrom: 2.420, epsilon_kcal: 0.030, description: "H, benzene" },
    AtomType { number: 148, element: "C", class: Ct, charge: -0.065, sigma_angstrom: 3.500, epsilon_kcal: 0.066, description: "C, CH3 of toluene" },
    AtomType { number: 149, element: "C", class: Ct, charge: -0.005, sigma_angstrom: 3.500, epsilon_kcal: 0.066, description: "C, CH2 of ethylbenzene" },
    // --- Table 1: alcohols and phenol -------------------------------------
    AtomType { number: 154, element: "O", class: Oh, charge: -0.683, sigma_angstrom: 3.120, epsilon_kcal: 0.170, description: "O, ROH" },
    AtomType { number: 155, element: "H", class: Ho, charge:  0.418, sigma_angstrom: 0.000, epsilon_kcal: 0.000, description: "H(O), ROH" },
    AtomType { number: 156, element: "H", class: Hc, charge:  0.040, sigma_angstrom: 2.500, epsilon_kcal: 0.030, description: "H(C), CH3OH" },
    AtomType { number: 157, element: "C", class: Ct, charge:  0.145, sigma_angstrom: 3.500, epsilon_kcal: 0.066, description: "C, CH3OH and RCH2OH" },
    AtomType { number: 158, element: "C", class: Ct, charge:  0.205, sigma_angstrom: 3.500, epsilon_kcal: 0.066, description: "C, R2CHOH" },
    AtomType { number: 159, element: "C", class: Ct, charge:  0.265, sigma_angstrom: 3.500, epsilon_kcal: 0.066, description: "C, R3COH" },
    AtomType { number: 166, element: "C", class: Ca, charge:  0.150, sigma_angstrom: 3.550, epsilon_kcal: 0.070, description: "C, COH phenol" },
    AtomType { number: 167, element: "O", class: Oh, charge: -0.585, sigma_angstrom: 3.070, epsilon_kcal: 0.170, description: "O, phenol" },
    AtomType { number: 168, element: "H", class: Ho, charge:  0.435, sigma_angstrom: 0.000, epsilon_kcal: 0.000, description: "H, phenol" },
    // --- Table 5: ethers and acetals --------------------------------------
    AtomType { number: 180, element: "O", class: Os, charge: -0.400, sigma_angstrom: 2.900, epsilon_kcal: 0.140, description: "O, ROR" },
    AtomType { number: 181, element: "C", class: Ct, charge:  0.110, sigma_angstrom: 3.500, epsilon_kcal: 0.066, description: "C, CH3OR" },
    AtomType { number: 182, element: "C", class: Ct, charge:  0.140, sigma_angstrom: 3.500, epsilon_kcal: 0.066, description: "C, RCH2OR" },
    AtomType { number: 183, element: "C", class: Ct, charge:  0.170, sigma_angstrom: 3.500, epsilon_kcal: 0.066, description: "C, R2CHOR" },
    AtomType { number: 184, element: "C", class: Ct, charge:  0.200, sigma_angstrom: 3.500, epsilon_kcal: 0.066, description: "C, R3COR" },
    AtomType { number: 185, element: "H", class: Hc, charge:  0.030, sigma_angstrom: 2.500, epsilon_kcal: 0.030, description: "H, CHnOR" },
    AtomType { number: 186, element: "O", class: Os, charge: -0.400, sigma_angstrom: 2.900, epsilon_kcal: 0.140, description: "O, acetal" },
    AtomType { number: 189, element: "C", class: Co, charge:  0.200, sigma_angstrom: 3.500, epsilon_kcal: 0.066, description: "C, ROCH2OR" },
    AtomType { number: 190, element: "H", class: Hc, charge:  0.100, sigma_angstrom: 2.500, epsilon_kcal: 0.030, description: "H, ROCH2OR" },
    // --- Table 5: aldehydes, ketones, carboxylic acids ---------------------
    AtomType { number: 267, element: "C", class: Cc, charge:  0.520, sigma_angstrom: 3.750, epsilon_kcal: 0.105, description: "C, RCOOH" },
    AtomType { number: 268, element: "O", class: Oh, charge: -0.530, sigma_angstrom: 3.000, epsilon_kcal: 0.170, description: "O(H), RCOOH" },
    AtomType { number: 269, element: "O", class: O2, charge: -0.440, sigma_angstrom: 2.960, epsilon_kcal: 0.210, description: "O(C), RCOOH" },
    AtomType { number: 270, element: "H", class: Ho, charge:  0.450, sigma_angstrom: 0.000, epsilon_kcal: 0.000, description: "H, RCOOH" },
    AtomType { number: 277, element: "C", class: C2, charge:  0.450, sigma_angstrom: 3.750, epsilon_kcal: 0.105, description: "C, RCHO" },
    AtomType { number: 278, element: "O", class: O2, charge: -0.450, sigma_angstrom: 2.960, epsilon_kcal: 0.210, description: "O, RCHO" },
    AtomType { number: 279, element: "H", class: Hc, charge:  0.000, sigma_angstrom: 2.420, epsilon_kcal: 0.015, description: "H, RCHO" },
    AtomType { number: 280, element: "C", class: C2, charge:  0.470, sigma_angstrom: 3.750, epsilon_kcal: 0.105, description: "C, R2CO" },
    AtomType { number: 281, element: "O", class: O2, charge: -0.470, sigma_angstrom: 2.960, epsilon_kcal: 0.210, description: "O, R2CO" },
    AtomType { number: 282, element: "H", class: Hc, charge:  0.060, sigma_angstrom: 2.420, epsilon_kcal: 0.015, description: "H, CHnCOR" },
    // --- Table 2: thiols and sulfides (paper values; see module note) -------
    AtomType { number: 200, element: "S", class: S,  charge: -0.435, sigma_angstrom: 3.550, epsilon_kcal: 0.250, description: "S, RSH" },
    AtomType { number: 202, element: "S", class: S,  charge: -0.435, sigma_angstrom: 3.550, epsilon_kcal: 0.250, description: "S, RSR" },
    AtomType { number: 204, element: "H", class: Hs, charge:  0.255, sigma_angstrom: 0.000, epsilon_kcal: 0.000, description: "H(S), RSH" },
    AtomType { number: 206, element: "C", class: Ct, charge:  0.060, sigma_angstrom: 3.500, epsilon_kcal: 0.066, description: "C, RCH2SH" },
    AtomType { number: 209, element: "C", class: Ct, charge:  0.037_5, sigma_angstrom: 3.500, epsilon_kcal: 0.066, description: "C, CH3SR" },
    AtomType { number: 210, element: "C", class: Ct, charge:  0.097_5, sigma_angstrom: 3.500, epsilon_kcal: 0.066, description: "C, RCH2SR" },
];

/// Looks up a type by its OPLS number.
pub fn atom_type(number: u16) -> Result<&'static AtomType> {
    match ATOM_TYPES.iter().find(|t| t.number == number) {
        Some(t) => Ok(t),
        None => bail!("OPLS-AA atom type {number} is not in this implementation's table"),
    }
}
