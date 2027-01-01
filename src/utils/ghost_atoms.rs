//! Ghost atoms: the basis functions of an element on a centre without a
//! nucleus and without electrons, for counterpoise corrections.
//!
//! A ghost is written `Gh(O)` (or `@O`) in a geometry. It keeps its element,
//! so it carries that element's orbital basis, its RI fitting
//! functions and its DFT grid, but it has nuclear charge zero: no nuclear
//! attraction or repulsion, no electrons, no frozen core. Everything that
//! reads `AtomType::nproton` therefore treats it correctly as it is; the DFT
//! grid reads [`AtomType::grid_charge`] instead, so that a monomer in the
//! complex basis integrates on exactly the grid of the complex.

use crate::molecule::{AtomType, Molecule};
use crate::utils::atomic_numbers::AtomicNumbers;

/// The element of a ghost label (`Gh(O)`, `gh(o)`, `@O`), with its case
/// normalised (`O`, `Cl`), or `None` for an ordinary atom label.
pub fn ghost_element(label: &str) -> Option<String> {
    let inner = if let Some(rest) = label.strip_prefix('@') {
        rest
    } else {
        let lower = label.to_ascii_lowercase();
        if !(lower.starts_with("gh(") && lower.ends_with(')')) {
            return None;
        }
        &label[3..label.len() - 1]
    };
    if inner.is_empty() || !inner.chars().all(|c| c.is_ascii_alphabetic()) {
        return None;
    }
    let mut chars = inner.chars();
    let first = chars.next()?.to_ascii_uppercase();
    Some(format!("{first}{}", chars.as_str().to_ascii_lowercase()))
}

/// The canonical label of a ghost of `element`, `Gh(O)`.
pub fn ghost_label(element: &str) -> String {
    format!("Gh({element})")
}

/// Whether an xyz text (count line, comment line, then `label x y z`)
/// contains a ghost atom.
pub fn xyz_has_ghosts(xyz: &str) -> bool {
    xyz.lines()
        .skip(2)
        .filter_map(|line| line.split_whitespace().next())
        .any(|label| ghost_element(label).is_some())
}

impl AtomType {
    /// The charge that sizes this atom's DFT grid: the nuclear charge, or for
    /// a ghost the charge of its element, so that the ghost keeps the radial
    /// grid, Becke size adjustment and pruning of a real atom of that element.
    pub fn grid_charge(&self) -> u8 {
        if self.ghost {
            AtomicNumbers::new().get_nproton(&self.element)
        } else {
            self.nproton
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ghost_labels_are_recognised_and_normalised() {
        assert_eq!(ghost_element("Gh(O)").as_deref(), Some("O"));
        assert_eq!(ghost_element("gh(cl)").as_deref(), Some("Cl"));
        assert_eq!(ghost_element("GH(H)").as_deref(), Some("H"));
        assert_eq!(ghost_element("@C").as_deref(), Some("C"));
        assert_eq!(ghost_element("@n").as_deref(), Some("N"));
        assert_eq!(ghost_label("Cl"), "Gh(Cl)");
    }

    #[test]
    fn ordinary_and_malformed_labels_are_not_ghosts() {
        for label in ["O", "Gh", "Gh()", "Gh(O", "@", "@1", "Gh(O1)", "X-O"] {
            assert_eq!(ghost_element(label), None, "{label}");
        }
    }

    #[test]
    fn xyz_ghost_detection_skips_the_header() {
        assert!(xyz_has_ghosts("2
Gh(O) in the comment does not count
O 0 0 0
Gh(H) 0 0 1
"));
        assert!(!xyz_has_ghosts("2
Gh(O) only in the comment
O 0 0 0
H 0 0 1
"));
    }
}

/// Prints the ghost atoms of `molecule`, if it has any.
pub fn print_ghost_summary(molecule: &Molecule) {
    let ghosts: Vec<String> = molecule
        .atom
        .iter()
        .enumerate()
        .filter(|(_, atom)| atom.ghost)
        .map(|(index, atom)| format!("{}{}", atom.element, index + 1))
        .collect();
    if !ghosts.is_empty() {
        println!(
            "Ghost atoms: {} (basis, fitting functions and grid only; no nucleus, no electrons): {}",
            ghosts.len(),
            ghosts.join(" ")
        );
    }
}
