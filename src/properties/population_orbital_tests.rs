//! Check numerical values and the labels a population report actually prints.

use super::{
    population_analysis, PopulationAnalysisInput, PopulationAnalysisResult, PopulationSource,
};
use crate::reference::{
    density_from_spin_orbitals, MolecularMetadata, OrbitalReference, ReferenceMethod,
    SpinOrbitalBlock, SpinTreatment,
};
use anyhow::Result;
use ndarray::{array, Array2};
use std::borrow::Cow;

/// Make one spin block of a two-AO model with its exact density.
fn block<'a>(
    c: &'a Array2<f64>,
    f: &[f64],
    energies: Option<&'a [f64]>,
) -> Result<SpinOrbitalBlock<'a>> {
    Ok(SpinOrbitalBlock {
        coefficients: c,
        occupations: Cow::Owned(f.to_vec()),
        orbital_energies: energies,
        density: Cow::Owned(density_from_spin_orbitals(c, f)?),
        fock: None,
    })
}

/// The unrestricted beta orbitals are permuted relative to alpha, so
/// combining occupations by column would assign electrons to the wrong AO.
/// For ROHF keep one common pair of columns and omit unavailable energies.
fn analyze(
    treatment: SpinTreatment,
    alpha: [f64; 2],
    beta: [f64; 2],
) -> Result<PopulationAnalysisResult> {
    let s = Array2::eye(2);
    let b = array![[0., 1.], [1., 0.]];
    let u = treatment == SpinTreatment::Unrestricted;
    let rohf = treatment == SpinTreatment::RestrictedOpenShell;
    let reference = OrbitalReference {
        method: if u {
            ReferenceMethod::Uhf
        } else if rohf {
            ReferenceMethod::Rohf
        } else {
            ReferenceMethod::Rhf
        },
        spin_treatment: treatment,
        converged: true,
        total_energy: -1.,
        electronic_energy: None,
        nuclear_repulsion_energy: None,
        basis_representation: None,
        overlap: &s,
        core_hamiltonian: None,
        alpha: block(&s, &alpha, if rohf { None } else { Some(&[-1., 1.]) })?,
        beta: block(
            if u { &b } else { &s },
            &beta,
            if u {
                Some(&[-0.1, 0.2])
            } else if rohf {
                None
            } else {
                Some(&[-1., 1.])
            },
        )?,
        metadata: MolecularMetadata {
            atom_labels: vec!["H".into(), "H".into()],
            atom_z: vec![1., 1.],
            atom_core_z: None,
            atom_coords_bohr: vec![[0.; 3], [0., 0., 1.4]],
            ao_to_atom: vec![0, 1],
        },
    };
    let input = PopulationAnalysisInput::from_orbital_reference(&reference)?
        .with_dipole_matrices(std::array::from_fn(|_| Array2::zeros((2, 2))));
    if u {
        assert!(reference.canonical_orbital_energies().is_none());
        let mut bare = input.density_input().clone();
        bare.mo_energies = Some(vec![-1., 1.]);
        let result = population_analysis(&bare)?;
        assert!(result.orbitals.is_none() && result.canonical_mo_occ.is_empty());
    }
    population_analysis(&input)
}

/// The inspection example has orthogonal occupied spin orbitals. Each
/// natural orbital carries one electron. Neither is doubly occupied.
#[test]
fn broken_symmetry_keeps_independent_energies_and_occupations() -> Result<()> {
    let result = analyze(SpinTreatment::Unrestricted, [1., 0.], [1., 0.])?;
    assert_eq!(result.natural_occupations, vec![1., 1.]);
    assert!(result.canonical_mo_occ.is_empty() && result.canonical_mo_energies.is_empty());
    assert_eq!(result.canonical_homo_index, None);
    let o = result.orbitals.unwrap();
    assert_eq!(o.alpha.energies, Some(vec![-1., 1.]));
    assert_eq!(o.beta.energies, Some(vec![-0.1, 0.2]));
    assert_eq!(o.alpha.occupations, vec![1., 0.]);
    assert_eq!(o.beta.occupations, vec![1., 0.]);
    let printed = o.to_string();
    assert!(printed.contains("Alpha orbitals") && printed.contains("Beta orbitals"));
    assert!(printed.contains("-0.10000000") && printed.contains("-1.00000000"));
    Ok(())
}

/// Fractional and high-spin configurations cannot be recovered by
/// rounding two density traces. Preserve both spin vectors exactly.
#[test]
fn open_shell_and_fractional_spectra_keep_the_original_columns() -> Result<()> {
    let o = analyze(SpinTreatment::Unrestricted, [1., 1.], [0., 0.])?
        .orbitals
        .unwrap();
    assert_eq!(o.beta.occupations, vec![0., 0.]);
    let o = analyze(SpinTreatment::Unrestricted, [0.25, 0.75], [0.8, 0.2])?
        .orbitals
        .unwrap();
    assert_eq!(o.alpha.occupations, vec![0.25, 0.75]);
    assert_eq!(o.beta.occupations, vec![0.8, 0.2]);
    let ro = analyze(SpinTreatment::RestrictedOpenShell, [1., 1.], [1., 0.])?;
    assert_eq!(ro.canonical_mo_occ, vec![2., 1.]);
    assert!(ro.canonical_mo_energies.is_empty());
    let table = ro.orbitals.unwrap().to_string();
    assert!(table.contains("Common spatial") && table.contains("n/a"));
    let closed = analyze(SpinTreatment::RestrictedClosedShell, [1., 0.], [1., 0.])?;
    assert_eq!(closed.canonical_mo_occ, vec![2., 0.]);
    assert_eq!(closed.canonical_homo_index, Some(1));
    let fractional = analyze(
        SpinTreatment::RestrictedClosedShell,
        [0.75, 0.25],
        [0.75, 0.25],
    )?;
    assert_eq!(fractional.canonical_mo_occ, vec![1.5, 0.5]);
    assert!(fractional.canonical_homo_index.is_none());
    Ok(())
}
