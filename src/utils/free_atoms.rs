//! Free-atom reference data for Tkatchenko-Scheffler dispersion.
//!
//! Static dipole polarizability `alpha_0`, dispersion coefficient `C6` and van
//! der Waals radius `R_vdw` for the neutral free atom, in atomic units. These
//! are the reference values the TS scheme scales by the Hirshfeld volume ratio.
//!
//! # Why these are compiled in
//!
//! They are constants of the method: fixed, published, and never fitted or
//! adjusted per calculation. Reading them from `parameters/free_atoms.json` at
//! run time meant every binary depended on the *source tree* being present at
//! the absolute `CARGO_MANIFEST_DIR` path recorded at compile time, so a
//! relocated or deployed executable failed at its first dispersion-corrected
//! calculation — and it re-read and re-parsed the file on every evaluation.
//!
//! The table below was generated from that JSON file rather than transcribed.
//! The file is kept as the provenance record, and
//! `baked_table_matches_the_json_file` compares the two element by element, so
//! editing one without the other fails a test instead of silently changing
//! results.

use anyhow::{bail, Result};
use std::collections::HashMap;

/// Free-atom reference values, atomic units.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FreeAtomParams {
    /// Static dipole polarizability, bohr^3.
    pub alpha0: f64,
    /// Dispersion coefficient, hartree bohr^6.
    pub c6: f64,
    /// van der Waals radius, bohr.
    pub r_vdw: f64,
}

/// `(symbol, alpha_0, C6, R_vdw)` for every tabulated element.
pub const FREE_ATOM_TABLE: &[(&str, f64, f64, f64)] = &[
    ("H", 4.5, 6.5, 3.1),
    ("He", 1.38, 1.46, 2.65),
    ("Li", 164.2, 1387.0, 4.16),
    ("Be", 38.0, 214.0, 4.17),
    ("B", 21.0, 99.5, 3.89),
    ("C", 12.0, 46.6, 3.59),
    ("N", 7.4, 24.2, 3.34),
    ("O", 5.4, 15.6, 3.19),
    ("F", 3.8, 9.52, 3.04),
    ("Ne", 2.67, 6.38, 2.91),
    ("Na", 162.7, 1556.0, 3.73),
    ("Mg", 71.0, 627.0, 4.27),
    ("Al", 60.0, 528.0, 4.33),
    ("Si", 37.0, 305.0, 4.2),
    ("P", 25.0, 185.0, 4.01),
    ("S", 19.6, 134.0, 3.86),
    ("Cl", 15.0, 94.6, 3.71),
    ("Ar", 11.1, 64.3, 3.55),
    ("K", 292.9, 3897.0, 3.71),
    ("Ca", 160.0, 2221.0, 4.65),
    ("Sc", 120.0, 1383.0, 4.59),
    ("Ti", 98.0, 1044.0, 4.51),
    ("V", 84.0, 832.0, 4.44),
    ("Cr", 78.0, 602.0, 3.99),
    ("Mn", 63.0, 552.0, 3.97),
    ("Fe", 56.0, 482.0, 4.23),
    ("Co", 50.0, 408.0, 4.18),
    ("Ni", 48.0, 373.0, 3.82),
    ("Cu", 42.0, 253.0, 3.76),
    ("Zn", 40.0, 284.0, 4.02),
    ("Ga", 60.0, 498.0, 4.19),
    ("Ge", 41.0, 354.0, 4.2),
    ("As", 29.0, 246.0, 4.11),
    ("Se", 25.0, 210.0, 4.04),
    ("Br", 20.0, 162.0, 3.93),
    ("Kr", 16.8, 129.6, 3.82),
    ("Rb", 319.2, 4691.0, 3.72),
    ("Sr", 199.0, 3170.0, 4.54),
    ("Y", 126.737, 1968.58, 4.8151),
    ("Zr", 119.97, 1677.91, 4.53),
    ("Nb", 101.603, 1263.61, 4.2365),
    ("Mo", 88.4225785, 1028.73, 4.099),
    ("Tc", 80.083, 1390.87, 4.076),
    ("Ru", 65.895, 609.754, 3.9953),
    ("Rh", 56.1, 469.0, 3.95),
    ("Pd", 23.68, 157.5, 3.66),
    ("Ag", 50.6, 339.0, 3.82),
    ("Cd", 39.7, 452.0, 3.99),
    ("In", 70.22, 707.046, 4.23198),
    ("Sn", 55.95, 587.417, 4.303),
    ("Sb", 43.67197, 459.322, 4.276),
    ("Te", 37.65, 396.0, 4.22),
    ("I", 35.0, 385.0, 4.17),
    ("Xe", 27.3, 285.9, 4.08),
    ("Cs", 427.12, 6582.08, 3.78),
    ("Ba", 275.0, 5727.0, 4.77),
    ("Hf", 99.52, 1274.8, 4.21),
    ("Ta", 82.53, 1019.92, 4.15),
    ("W", 71.041, 847.93, 4.08),
    ("Re", 63.04, 710.2, 4.02),
    ("Os", 55.055, 596.67, 3.84),
    ("Ir", 42.51, 359.1, 4.0),
    ("Pt", 39.68, 347.1, 3.92),
    ("Au", 36.5, 298.0, 3.86),
    ("Hg", 33.9, 392.0, 3.98),
    ("Tl", 69.92, 717.44, 3.91),
    ("Pb", 61.8, 697.0, 4.31),
    ("Bi", 49.02, 571.0, 4.32),
    ("Po", 45.013, 530.92, 4.097),
    ("At", 38.93, 457.53, 4.07),
    ("Rn", 33.54, 390.63, 4.23),
];

/// Free-atom parameters for one element symbol, case-insensitive.
pub fn free_atom_params(element: &str) -> Option<FreeAtomParams> {
    let wanted = normalise_symbol(element);
    FREE_ATOM_TABLE
        .iter()
        .find(|(symbol, _, _, _)| *symbol == wanted)
        .map(|&(_, alpha0, c6, r_vdw)| FreeAtomParams { alpha0, c6, r_vdw })
}

/// Normalises an element symbol to `Xx` capitalisation.
fn normalise_symbol(element: &str) -> String {
    let trimmed = element.trim();
    let mut characters = trimmed.chars();
    match characters.next() {
        Some(first) => {
            let rest: String = characters.flat_map(|c| c.to_lowercase()).collect();
            format!("{}{rest}", first.to_ascii_uppercase())
        }
        None => String::new(),
    }
}

/// The whole table as a map, for callers that look up many elements.
///
/// Signature unchanged so existing callers need no edit; it no longer touches
/// the disk.
pub fn load_free_atoms() -> Result<HashMap<String, FreeAtomParams>> {
    let map: HashMap<String, FreeAtomParams> = FREE_ATOM_TABLE
        .iter()
        .map(|&(symbol, alpha0, c6, r_vdw)| {
            (symbol.to_string(), FreeAtomParams { alpha0, c6, r_vdw })
        })
        .collect();
    if map.is_empty() {
        bail!("free atom data is empty");
    }
    Ok(map)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The compiled table must agree with the JSON file it was generated from.
    ///
    /// This is what makes compiling the data in safe: the file remains the
    /// provenance record, and an edit to either side that is not mirrored fails
    /// here rather than silently changing every dispersion energy.
    #[test]
    fn baked_table_matches_the_json_file() {
        let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("parameters")
            .join("free_atoms.json");
        let data = std::fs::read_to_string(&path).expect("free_atoms.json is readable");
        let parsed: serde_json::Value = serde_json::from_str(&data).expect("valid JSON");
        let object = parsed.as_object().expect("a JSON object");

        assert_eq!(
            object.len(),
            FREE_ATOM_TABLE.len(),
            "element count differs between the JSON file and the compiled table"
        );
        for (symbol, alpha0, c6, r_vdw) in FREE_ATOM_TABLE {
            let entry = object
                .get(*symbol)
                .unwrap_or_else(|| panic!("`{symbol}` missing from free_atoms.json"));
            for (key, baked) in [("alpha_0", alpha0), ("C6", c6), ("R_vdw", r_vdw)] {
                let from_file = entry[key].as_f64().expect("numeric entry");
                assert!(
                    (from_file - *baked).abs() < 1.0e-12,
                    "`{symbol}` {key}: compiled {baked}, file {from_file}"
                );
            }
        }
    }

    #[test]
    fn lookup_is_case_insensitive_and_covers_the_common_elements() {
        for symbol in ["H", "C", "N", "O", "S", "Cl"] {
            assert!(free_atom_params(symbol).is_some(), "`{symbol}` should resolve");
        }
        assert_eq!(free_atom_params("CL"), free_atom_params("Cl"));
        assert_eq!(free_atom_params("cl"), free_atom_params("Cl"));
        assert!(free_atom_params("Xx").is_none());
    }
}
