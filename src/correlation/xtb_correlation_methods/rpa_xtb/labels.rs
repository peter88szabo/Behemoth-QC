use anyhow::Result;

use crate::properties::canonical_orbital_labels::{
    canonical_orbital_interpretations, CanonicalOrbitalLabelInput,
};

use super::types::RpaXtbInput;

/// Build chemically readable labels for canonical orbitals used by RPA.
///
/// The shared implementation also serves sTDA. It localizes occupied and
/// virtual blocks only for analysis and projects their character back onto the
/// canonical orbitals, leaving the RPA eigenproblem unchanged.
pub(crate) fn canonical_orbital_labels(
    input: &RpaXtbInput<'_>,
    occupations: &[f64],
) -> Result<Vec<String>> {
    Ok(
        canonical_orbital_interpretations(CanonicalOrbitalLabelInput {
            overlap: input.overlap,
            coefficients: input.coefficients,
            occupations,
            mo_energies: input.mo_energies,
            ao_to_atom: input.ao_to_atom,
            atom_labels: input.atom_labels,
            atom_coords_bohr: input.atom_coords_bohr,
            ao_kinds: input.ao_kinds,
        })?
        .into_iter()
        .map(|interpretation| interpretation.label)
        .collect(),
    )
}
