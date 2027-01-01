//! Short-range solute--water parameters for the QM region.
//!
//! SPC/Fw defines only water--water interactions; the solute needs its own
//! Lennard-Jones sites. The default source is DREIDING Table II (Mayo, Olafson,
//! Goddard, *J. Phys. Chem.* 94, 8897 (1990)), per element, transcribed from
//! Beavyr's `forcefield/dreiding/params.rs`. DREIDING tabulates the well
//! position `R0` and depth `D0`, so `sigma = R0 / 2^(1/6)`, `epsilon = D0`, and
//! its own combination rule is geometric in both. Cross pairs are formed
//! against the SPC/Fw oxygen only: water hydrogens carry no Lennard-Jones
//! site in that model, and adding one would change it.
//!
//! An element absent from the table is an error, never a guessed radius.

use anyhow::{bail, Result};

use super::lennard_jones::{LennardJonesPair, MixingRule};

const KCAL_PER_MOL_TO_HARTREE: f64 = 1.0 / 627.509_474_063_1;
const ANGSTROM_TO_BOHR: f64 = 1.0 / 0.529_177_210_903;

/// DREIDING van der Waals `R0` (Angstrom) and `D0` (kcal/mol) by element.
#[rustfmt::skip]
const DREIDING_VDW: &[(&str, f64, f64)] = &[
    ("H",  3.195,  0.0152),
    ("B",  4.02,   0.095),
    ("C",  3.8983, 0.0951),
    ("N",  3.6621, 0.0774),
    ("O",  3.4046, 0.0957),
    ("F",  3.4720, 0.0725),
    ("Al", 4.39,   0.31),
    ("Si", 4.27,   0.31),
    ("P",  4.1500, 0.3200),
    ("S",  4.0300, 0.3440),
    ("Cl", 3.9503, 0.2833),
    ("Ga", 4.39,   0.40),
    ("Ge", 4.27,   0.40),
    ("As", 4.15,   0.41),
    ("Se", 4.03,   0.43),
    ("Br", 3.95,   0.37),
    ("In", 4.59,   0.55),
    ("Sn", 4.47,   0.55),
    ("Sb", 4.35,   0.55),
    ("Te", 4.23,   0.57),
    ("I",  4.15,   0.51),
];

/// `(sigma, epsilon)` of one solute element in bohr and Hartree.
pub fn dreiding_site(element: &str) -> Result<(f64, f64)> {
    let Some(&(_, r0, d0)) = DREIDING_VDW
        .iter()
        .find(|(symbol, _, _)| symbol.eq_ignore_ascii_case(element))
    else {
        bail!("no DREIDING van der Waals parameters for element `{element}`; supply explicit solute parameters");
    };
    let sigma = r0 / 2f64.powf(1.0 / 6.0) * ANGSTROM_TO_BOHR;
    Ok((sigma, d0 * KCAL_PER_MOL_TO_HARTREE))
}

/// Cross pair between a solute element and a water oxygen of `(sigma, eps)`,
/// combined with DREIDING's geometric rule.
pub fn dreiding_pair_with_water_oxygen(element: &str, water_oxygen: (f64, f64)) -> Result<LennardJonesPair> {
    let site = dreiding_site(element)?;
    let (sigma, epsilon) = MixingRule::Geometric.combine(site, water_oxygen);
    Ok(LennardJonesPair { sigma, epsilon })
}
