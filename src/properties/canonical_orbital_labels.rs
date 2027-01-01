//! Chemically readable interpretations for canonical molecular orbitals.
//!
//! Canonical orbitals are not changed. Occupied and virtual blocks are
//! Pipek-Mezey localized independently for analysis, classified by the shared
//! localized-orbital analyser, and projected back onto the canonical orbitals.

use anyhow::{bail, Result};
use ndarray::Array2;

use super::localization::{pipek_mezey_localize, PipekMezeyOptions};
use super::localized_orbital_analysis::{
    analyze_localized_orbitals, AoAngularKind, LocalizedOrbitalAnalysisInput,
    LocalizedOrbitalAnalysisOptions,
};

pub struct CanonicalOrbitalLabelInput<'a> {
    pub overlap: &'a Array2<f64>,
    pub coefficients: &'a Array2<f64>,
    pub occupations: &'a [f64],
    pub mo_energies: &'a [f64],
    pub ao_to_atom: &'a [usize],
    pub atom_labels: &'a [String],
    pub atom_coords_bohr: Option<&'a [[f64; 3]]>,
    pub ao_kinds: Option<&'a [AoAngularKind]>,
}

#[derive(Debug, Clone)]
pub struct CanonicalOrbitalInterpretation {
    /// Chemical character of the dominant localized orbital.
    pub label: String,
    /// Squared canonical-to-localized rotation coefficient. `None` means the
    /// direct canonical population-analysis fallback was used.
    pub projection_weight: Option<f64>,
}

/// Build the chemically localized diagnostic interpretation used by RPA-xTB.
///
/// Localization only interprets canonical orbitals; it does not rotate the
/// orbitals used by an excitation or energy calculation.
pub fn canonical_orbital_interpretations(
    input: CanonicalOrbitalLabelInput<'_>,
) -> Result<Vec<CanonicalOrbitalInterpretation>> {
    let direct_populations = mulliken_orbital_populations(
        input.overlap,
        input.coefficients,
        input.ao_to_atom,
        input.atom_labels.len(),
    )?;
    let direct_analysis = analyze_localized_orbitals(
        LocalizedOrbitalAnalysisInput {
            coefficients: input.coefficients,
            orbital_populations: &direct_populations,
            occupations: input.occupations,
            atom_labels: input.atom_labels,
            atom_coords_bohr: input.atom_coords_bohr,
            ao_to_atom: input.ao_to_atom,
            ao_kinds: input.ao_kinds,
            localization_rotation: None,
            canonical_energies: Some(input.mo_energies),
        },
        LocalizedOrbitalAnalysisOptions::default(),
    )?;

    let mut interpretations = direct_analysis
        .orbitals
        .iter()
        .enumerate()
        .map(|(orbital, info)| CanonicalOrbitalInterpretation {
            label: if input.occupations[orbital] < 0.5 {
                virtual_label(&info.kind_label)
            } else {
                info.kind_label.clone()
            },
            projection_weight: None,
        })
        .collect::<Vec<_>>();

    let occupied = input
        .occupations
        .iter()
        .enumerate()
        .filter_map(|(orbital, &occupation)| (occupation > 1.5).then_some(orbital))
        .collect::<Vec<_>>();
    let virtuals = input
        .occupations
        .iter()
        .enumerate()
        .filter_map(|(orbital, &occupation)| (occupation < 0.5).then_some(orbital))
        .collect::<Vec<_>>();

    // Match the RPA-xTB behavior: if a block cannot be localized robustly,
    // retain the direct canonical population-analysis interpretation.
    if let Ok(projected) = localized_block_interpretations(&input, &occupied, false) {
        for (orbital, interpretation) in occupied.iter().zip(projected) {
            interpretations[*orbital] = interpretation;
        }
    }
    if let Ok(projected) = localized_block_interpretations(&input, &virtuals, true) {
        for (orbital, interpretation) in virtuals.iter().zip(projected) {
            interpretations[*orbital] = interpretation;
        }
    }

    Ok(interpretations)
}

fn localized_block_interpretations(
    input: &CanonicalOrbitalLabelInput<'_>,
    orbital_indices: &[usize],
    virtual_block: bool,
) -> Result<Vec<CanonicalOrbitalInterpretation>> {
    if orbital_indices.is_empty() {
        return Ok(Vec::new());
    }

    let coefficients = coefficient_block(input.coefficients, orbital_indices);
    let mut options = PipekMezeyOptions::default();
    options.max_sweeps = 200;
    let localized = pipek_mezey_localize(
        input.overlap,
        &coefficients,
        input.ao_to_atom,
        input.atom_labels.len(),
        options,
    )?;

    let block_occupations = orbital_indices
        .iter()
        .map(|&orbital| input.occupations[orbital])
        .collect::<Vec<_>>();
    let block_energies = orbital_indices
        .iter()
        .map(|&orbital| input.mo_energies[orbital])
        .collect::<Vec<_>>();
    let analysis = analyze_localized_orbitals(
        LocalizedOrbitalAnalysisInput {
            coefficients: &localized.coefficients,
            orbital_populations: &localized.orbital_populations,
            occupations: &block_occupations,
            atom_labels: input.atom_labels,
            atom_coords_bohr: input.atom_coords_bohr,
            ao_to_atom: input.ao_to_atom,
            ao_kinds: input.ao_kinds,
            localization_rotation: Some(&localized.rotation),
            canonical_energies: Some(&block_energies),
        },
        LocalizedOrbitalAnalysisOptions::default(),
    )?;
    let localized_labels = analysis
        .orbitals
        .iter()
        .map(|info| info.kind_label.clone())
        .collect::<Vec<_>>();

    let mut projected = Vec::with_capacity(orbital_indices.len());
    for canonical_position in 0..orbital_indices.len() {
        let (localized_position, projection_weight) =
            dominant_localized_orbital(&localized.rotation, canonical_position);
        let label = localized_labels
            .get(localized_position)
            .cloned()
            .unwrap_or_else(|| "unknown".to_string());
        projected.push(CanonicalOrbitalInterpretation {
            label: if virtual_block {
                virtual_label(&label)
            } else {
                label
            },
            projection_weight: Some(projection_weight),
        });
    }
    Ok(projected)
}

fn coefficient_block(coefficients: &Array2<f64>, orbital_indices: &[usize]) -> Array2<f64> {
    let nbf = coefficients.nrows();
    let mut block = Array2::<f64>::zeros((nbf, orbital_indices.len()));
    for (column, &orbital) in orbital_indices.iter().enumerate() {
        for mu in 0..nbf {
            block[(mu, column)] = coefficients[(mu, orbital)];
        }
    }
    block
}

fn dominant_localized_orbital(rotation: &Array2<f64>, canonical_position: usize) -> (usize, f64) {
    let mut best = 0usize;
    let mut best_weight = -1.0;
    for localized_position in 0..rotation.ncols() {
        let weight = rotation[(canonical_position, localized_position)].powi(2);
        if weight > best_weight {
            best_weight = weight;
            best = localized_position;
        }
    }
    (best, best_weight.max(0.0))
}

fn virtual_label(label: &str) -> String {
    if let Some(base) = label.strip_suffix(" sigma") {
        format!("{base} sigma*")
    } else if let Some(base) = label.strip_suffix(" pi") {
        format!("{base} pi*")
    } else if let Some(base) = label.strip_suffix(" bond") {
        format!("{base} antibond")
    } else if label == "delocalized" {
        "delocalized virtual".to_string()
    } else if label == "multicenter" {
        "multicenter virtual".to_string()
    } else if let Some(base) = label.strip_suffix(" lonepair") {
        format!("{base} atomic*")
    } else if let Some(base) = label.strip_suffix(" atomic") {
        format!("{base} atomic*")
    } else {
        format!("{label} virtual")
    }
}

fn mulliken_orbital_populations(
    overlap: &Array2<f64>,
    coefficients: &Array2<f64>,
    ao_to_atom: &[usize],
    natoms: usize,
) -> Result<Vec<Vec<f64>>> {
    let (nbf, norb) = coefficients.dim();
    if overlap.dim() != (nbf, nbf) {
        bail!("overlap dimension mismatch in canonical-orbital label analysis");
    }
    if ao_to_atom.len() < nbf {
        bail!("ao_to_atom mapping too short in canonical-orbital label analysis");
    }

    let sc = overlap.dot(coefficients);
    let mut populations = vec![vec![0.0; natoms]; norb];
    for mu in 0..nbf {
        let atom = ao_to_atom[mu];
        if atom >= natoms {
            bail!("ao_to_atom index exceeds atom count in canonical-orbital label analysis");
        }
        for orbital in 0..norb {
            populations[orbital][atom] += coefficients[(mu, orbital)] * sc[(mu, orbital)];
        }
    }
    Ok(populations)
}
