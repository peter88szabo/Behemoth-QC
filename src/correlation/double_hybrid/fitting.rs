//! Independent choice of the post-SCF doubles integrals.
//!
//! The SCF/TD JK fit, core policy and range separation are immaterial
//! here. The perturbation is always the full Coulomb interaction.
//! Select per atom so a mixed orbital basis never inherits atom 1's fit.
use crate::molecule::Molecule;
use crate::utils::read_basis::auxiliary_covers;
use anyhow::{ensure, Result};
use std::path::Path;

/// Resolve the correlation basis used for the perturbative correlation energy.
/// A library default requests `Some("auto")`. `None` and an explicit
/// `none` select conventional integrals in interfaces with an override.
/// A user-specified name is always honored (invalid names are errors
/// in the RI loader). Use the same `<orbital>-rifit` naming as RI-MP2.
/// Without a complete match keep the whole conventional perturbation:
/// silently using a JK basis or fitting only selected atoms would
/// change the model and make the result depend on atom ordering.
/// Provide one orbital name for a homogeneous job or one per centre.
/// For geometry-free capability queries an empty element list tests
/// existence only. At a real geometry all centres must be covered.
pub fn resolve_pair_auxiliary<'a, 'b>(
    request: Option<&str>,
    orbital_bases: impl IntoIterator<Item = &'a str>,
    elements: impl IntoIterator<Item = &'b str>,
) -> Result<Option<String>> {
    let Some(value) = request.map(str::trim) else {
        return Ok(None);
    };
    ensure!(!value.is_empty(), "empty double-hybrid correlation basis");
    match value.to_ascii_lowercase().as_str() {
        "none" | "exact" | "conventional" | "off" => return Ok(None),
        "auto" => {}
        _ => return Ok(Some(value.to_owned())),
    }
    let mut names = Vec::new();
    for orbital in orbital_bases {
        // Molecule stores a full filename, CLI inputs a basis identifier.
        let Some(stem) = Path::new(orbital).file_name().and_then(|s| s.to_str()) else {
            return Ok(None);
        };
        names.push(format!("{}-rifit", stem.to_ascii_lowercase()));
    }
    let Some(first) = names.first() else {
        return Ok(None);
    };
    if names.iter().all(|n| n == first) {
        Ok(auxiliary_covers(first, elements).then(|| first.clone()))
    } else {
        let elements: Vec<_> = elements.into_iter().collect();
        ensure!(
            elements.is_empty() || elements.len() == names.len(),
            "a mixed correlation fit requires one orbital basis per atom"
        );
        for (i, basis) in names.iter().enumerate() {
            if !auxiliary_covers(basis, elements.get(i).copied()) {
                return Ok(None);
            }
        }
        Ok(Some(format!("atomwise:{}", names.join("|"))))
    }
}

/// Resolve once per reference, before deciding whether to allocate
/// a four-centre tensor. Displaced points inherit the same atom order.
pub(super) fn for_molecule(mol: &Molecule, request: Option<&str>) -> Result<Option<String>> {
    resolve_pair_auxiliary(
        request,
        mol.atom.iter().map(|atom| atom.basis.name.as_str()),
        mol.atom.iter().map(|atom| atom.element.as_str()),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn double_hybrid_ri_selection() -> Result<()> {
        let resolve =
            |opt| resolve_pair_auxiliary(opt, ["def2-SVP", "/basis/DEF2-SVP"], ["C", "H"]);
        assert_eq!(resolve(Some("auto"))?.as_deref(), Some("def2-svp-rifit"));
        assert_eq!(resolve(None)?, None);
        assert_eq!(resolve(Some("none"))?, None);
        assert_eq!(resolve(Some("EXACT"))?, None);
        assert_eq!(
            resolve(Some("other-basis"))?.as_deref(),
            Some("other-basis")
        );
        assert!(resolve(Some(" ")).is_err());
        let mixed =
            resolve_pair_auxiliary(Some("AUTO"), ["/path/cc-pVDZ", "cc-pVTZ"], ["O", "H"])?;
        assert_eq!(
            mixed.as_deref(),
            Some("atomwise:cc-pvdz-rifit|cc-pvtz-rifit")
        );
        assert_eq!(
            resolve_pair_auxiliary(Some("auto"), ["def2-SVP", "sto-3g"], ["O", "H"])?,
            None
        );
        // Kr is in the orbital cc-pVDZ library but is absent from
        // cc-pvdz-rifit. Atom order must never determine a partial fit.
        for elements in [["C", "Kr"], ["Kr", "C"]] {
            assert_eq!(
                resolve_pair_auxiliary(Some("auto"), ["cc-pvdz"], elements)?,
                None
            );
        }
        assert_eq!(
            resolve_pair_auxiliary(Some("auto"), ["cc-pvdz", "def2-svp"], ["Kr", "C"])?,
            None
        );
        assert!(
            resolve_pair_auxiliary(Some("auto"), ["def2-svp", "cc-pvdz"], ["Kr", "C"])?.is_some()
        );
        assert_eq!(
            resolve_pair_auxiliary(Some("auto"), ["cc-pvdz"], ["Gh(C)", "@H"])?.as_deref(),
            Some("cc-pvdz-rifit")
        );
        Ok(())
    }
}
