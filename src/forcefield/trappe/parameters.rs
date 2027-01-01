//! TraPPE-UA pseudo-atom types: mass, charge and Lennard-Jones parameters.
//!
//! Transferable Potentials for Phase Equilibria, united atom. Transcribed from
//! the papers themselves:
//!
//! * M. G. Martin and J. I. Siepmann, *J. Phys. Chem. B* **102**, 2569 (1998)
//!   -- part 1, n-alkanes (methane).
//! * B. Chen, J. J. Potoff and J. I. Siepmann, *J. Phys. Chem. B* **105**, 3093
//!   (2001) -- part 5, alcohols; Table 1.
//! * J. M. Stubbs, J. J. Potoff and J. I. Siepmann, *J. Phys. Chem. B* **108**,
//!   17596 (2004) -- part 6, ethers, glycols, ketones and aldehydes; Tables 1
//!   and 2.
//!
//! # What makes this model different from an all-atom one
//!
//! A `CH3`, `CH2` or `CH` is *one* interaction site standing for the carbon and
//! its hydrogens, carrying their combined mass. There is no hydrogen to place,
//! so a molecule has far fewer sites, but two consequences follow that the rest
//! of the code has to respect:
//!
//! 1. A site is not an element. Its mass is the group's, so masses must come
//!    from here and never from an element table.
//! 2. Bond lengths are *fixed*, not harmonic. The published model constrains
//!    them; see [`super::template`] for how that is represented.
//!
//! Two further conventions differ from OPLS-AA and must not be mixed up with
//! it: Lennard-Jones sigma is combined by the **Lorentz-Berthelot** arithmetic
//! mean, not geometrically, and there are **no scaled 1-4 interactions at all**
//! -- pairs up to three bonds apart are excluded outright and everything four
//! or more bonds apart interacts at full strength.
//!
//! Energies are tabulated as `epsilon/k_B` in Kelvin, as the papers give them.

use anyhow::{bail, Result};

/// Boltzmann constant in Hartree per Kelvin, for the `epsilon/k_B` convention.
const KELVIN_TO_HARTREE: f64 = 3.166_811_563_4e-6;
const ANGSTROM_TO_BOHR: f64 = 1.0 / 0.529_177_210_903;

/// The bonded-parameter class of a site. TraPPE assigns bonded parameters by
/// the group, and separately by what the group is attached to, so the class
/// records both where that matters.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SiteClass {
    /// Methane, which is a whole molecule on its own.
    Ch4,
    /// sp3 carbon group with three, two, one or no hydrogens.
    Ch3,
    Ch2,
    Ch,
    C,
    /// Hydroxyl oxygen.
    Oh,
    /// Hydroxyl hydrogen, the one explicit hydrogen in the model.
    H,
    /// Ether oxygen.
    Os,
    /// Carbonyl carbon of a ketone.
    C2,
    /// Carbonyl methine of an aldehyde, `-CH=O` as one site.
    Ch2sp2,
    /// Carbonyl oxygen.
    O2,
}

/// What a carbon group is bonded to, which sets its charge and, for the
/// methine and quaternary carbons, its Lennard-Jones diameter.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Attachment {
    /// Bonded only to other carbon groups.
    Carbon,
    /// Adjacent to a hydroxyl oxygen.
    Alcohol,
    /// Adjacent to an ether oxygen.
    Ether,
    /// Adjacent to an aldehyde carbon.
    Aldehyde,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SiteType {
    /// The name used in templates, e.g. `"CH2_OH"`.
    pub name: &'static str,
    pub class: SiteClass,
    pub attachment: Attachment,
    /// Mass of the whole group, atomic mass units.
    pub mass_amu: f64,
    /// Partial charge, electron-charge units.
    pub charge: f64,
    /// Lennard-Jones diameter, Angstrom.
    pub sigma_angstrom: f64,
    /// Well depth as `epsilon/k_B`, Kelvin.
    pub epsilon_kelvin: f64,
    /// The element written for this site in an XYZ file. A united atom has no
    /// element; the group's heavy atom is written so the trajectory is
    /// readable by ordinary tools, which is the usual convention.
    pub element: &'static str,
    pub description: &'static str,
}

impl SiteType {
    /// `(sigma, epsilon)` in bohr and Hartree.
    pub fn lennard_jones(&self) -> (f64, f64) {
        (self.sigma_angstrom * ANGSTROM_TO_BOHR, self.epsilon_kelvin * KELVIN_TO_HARTREE)
    }
}

use Attachment::*;
use SiteClass::*;

/// Every site this implementation knows.
#[rustfmt::skip]
pub const SITE_TYPES: &[SiteType] = &[
    // --- part 1, methane ---------------------------------------------------
    SiteType { name: "CH4",     class: Ch4,    attachment: Carbon,   mass_amu: 16.043,  charge:  0.000, sigma_angstrom: 3.73, epsilon_kelvin: 148.0, element: "C", description: "methane" },
    // --- alkane groups (part 5 Table 1, part 6 Table 2 \"all other\") -------
    SiteType { name: "CH3",     class: Ch3,    attachment: Carbon,   mass_amu: 15.035,  charge:  0.000, sigma_angstrom: 3.75, epsilon_kelvin:  98.0, element: "C", description: "CH3 bonded to carbon" },
    SiteType { name: "CH2",     class: Ch2,    attachment: Carbon,   mass_amu: 14.027,  charge:  0.000, sigma_angstrom: 3.95, epsilon_kelvin:  46.0, element: "C", description: "CH2 bonded to carbon" },
    SiteType { name: "CH",      class: Ch,     attachment: Carbon,   mass_amu: 13.019,  charge:  0.000, sigma_angstrom: 4.68, epsilon_kelvin:  10.0, element: "C", description: "CH bonded to carbon" },
    SiteType { name: "C",       class: C,      attachment: Carbon,   mass_amu: 12.011,  charge:  0.000, sigma_angstrom: 6.40, epsilon_kelvin:   0.5, element: "C", description: "quaternary C bonded to carbon" },
    // --- alpha carbons of alcohols (part 5 Table 1) ------------------------
    SiteType { name: "CH3_OH",  class: Ch3,    attachment: Alcohol,  mass_amu: 15.035,  charge:  0.265, sigma_angstrom: 3.75, epsilon_kelvin:  98.0, element: "C", description: "CH3 bonded to a hydroxyl oxygen" },
    SiteType { name: "CH2_OH",  class: Ch2,    attachment: Alcohol,  mass_amu: 14.027,  charge:  0.265, sigma_angstrom: 3.95, epsilon_kelvin:  46.0, element: "C", description: "CH2 bonded to a hydroxyl oxygen" },
    SiteType { name: "CH_OH",   class: Ch,     attachment: Alcohol,  mass_amu: 13.019,  charge:  0.265, sigma_angstrom: 4.33, epsilon_kelvin:  10.0, element: "C", description: "CH bonded to a hydroxyl oxygen" },
    SiteType { name: "C_OH",    class: C,      attachment: Alcohol,  mass_amu: 12.011,  charge:  0.265, sigma_angstrom: 5.80, epsilon_kelvin:   0.5, element: "C", description: "quaternary C bonded to a hydroxyl oxygen" },
    SiteType { name: "O_OH",    class: Oh,     attachment: Alcohol,  mass_amu: 15.9994, charge: -0.700, sigma_angstrom: 3.02, epsilon_kelvin:  93.0, element: "O", description: "hydroxyl oxygen" },
    SiteType { name: "H_OH",    class: H,      attachment: Alcohol,  mass_amu:  1.008,  charge:  0.435, sigma_angstrom: 0.00, epsilon_kelvin:   0.0, element: "H", description: "hydroxyl hydrogen" },
    // --- ethers (part 6 Table 2) -------------------------------------------
    SiteType { name: "CH3_OE",  class: Ch3,    attachment: Ether,    mass_amu: 15.035,  charge:  0.250, sigma_angstrom: 3.75, epsilon_kelvin:  98.0, element: "C", description: "CH3 bonded to an ether oxygen" },
    SiteType { name: "CH2_OE",  class: Ch2,    attachment: Ether,    mass_amu: 14.027,  charge:  0.250, sigma_angstrom: 3.95, epsilon_kelvin:  46.0, element: "C", description: "CH2 bonded to an ether oxygen" },
    SiteType { name: "CH_OE",   class: Ch,     attachment: Ether,    mass_amu: 13.019,  charge:  0.250, sigma_angstrom: 4.33, epsilon_kelvin:  10.0, element: "C", description: "CH bonded to an ether oxygen" },
    SiteType { name: "C_OE",    class: C,      attachment: Ether,    mass_amu: 12.011,  charge:  0.250, sigma_angstrom: 5.80, epsilon_kelvin:   0.5, element: "C", description: "quaternary C bonded to an ether oxygen" },
    SiteType { name: "O_ETHER", class: Os,     attachment: Ether,    mass_amu: 15.9994, charge: -0.500, sigma_angstrom: 2.80, epsilon_kelvin:  55.0, element: "O", description: "ether oxygen" },
    // --- ketones and aldehydes (part 6 Table 2) ----------------------------
    SiteType { name: "C_KET",   class: C2,     attachment: Carbon,   mass_amu: 12.011,  charge:  0.424, sigma_angstrom: 3.82, epsilon_kelvin:  40.0, element: "C", description: "ketone carbonyl carbon" },
    SiteType { name: "O_KET",   class: O2,     attachment: Carbon,   mass_amu: 15.9994, charge: -0.424, sigma_angstrom: 3.05, epsilon_kelvin:  79.0, element: "O", description: "ketone carbonyl oxygen" },
    SiteType { name: "CH_ALD",  class: Ch2sp2, attachment: Aldehyde, mass_amu: 13.019,  charge:  0.525, sigma_angstrom: 3.52, epsilon_kelvin:  54.0, element: "C", description: "aldehyde carbonyl methine, -CH=O" },
    SiteType { name: "O_ALD",   class: O2,     attachment: Aldehyde, mass_amu: 15.9994, charge: -0.482, sigma_angstrom: 3.05, epsilon_kelvin:  79.0, element: "O", description: "aldehyde carbonyl oxygen" },
    SiteType { name: "CH3_ALD", class: Ch3,    attachment: Aldehyde, mass_amu: 15.035,  charge: -0.043, sigma_angstrom: 3.75, epsilon_kelvin:  98.0, element: "C", description: "CH3 bonded to an aldehyde carbon" },
    SiteType { name: "CH2_ALD", class: Ch2,    attachment: Aldehyde, mass_amu: 14.027,  charge: -0.043, sigma_angstrom: 3.95, epsilon_kelvin:  46.0, element: "C", description: "CH2 bonded to an aldehyde carbon" },
];

pub fn site_type(name: &str) -> Result<&'static SiteType> {
    match SITE_TYPES.iter().find(|t| t.name == name) {
        Some(t) => Ok(t),
        None => {
            let known: Vec<&str> = SITE_TYPES.iter().map(|t| t.name).collect();
            bail!("TraPPE-UA site type `{name}` is not in this implementation's table; known: {}", known.join(", "))
        }
    }
}
