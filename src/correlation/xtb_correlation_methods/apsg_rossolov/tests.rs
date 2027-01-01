use anyhow::Result;
use ndarray::Array2;

use super::correction::rassolov_ssg_correction;
use super::types::{RassolovSsgInput, RassolovSsgLocalization, RassolovSsgOptions};
use crate::properties::localization::PipekMezeyOptions;

fn eye(n: usize) -> Array2<f64> {
    let mut out = Array2::<f64>::zeros((n, n));
    for i in 0..n {
        out[(i, i)] = 1.0;
    }
    out
}

#[test]
fn rassolov_ssg_runs_with_transition_charge_pair_transfer() -> Result<()> {
    let inv_sqrt2 = 1.0 / 2.0_f64.sqrt();
    let overlap = eye(4);
    let h0 = Array2::<f64>::zeros((4, 4));
    let fock = Array2::<f64>::zeros((4, 4));
    let mut coefficients = Array2::<f64>::zeros((4, 4));
    coefficients[(0, 0)] = inv_sqrt2;
    coefficients[(1, 0)] = inv_sqrt2;
    coefficients[(2, 1)] = inv_sqrt2;
    coefficients[(3, 1)] = inv_sqrt2;
    coefficients[(0, 2)] = inv_sqrt2;
    coefficients[(1, 2)] = -inv_sqrt2;
    coefficients[(2, 3)] = inv_sqrt2;
    coefficients[(3, 3)] = -inv_sqrt2;

    let occupations = vec![2.0, 2.0, 0.0, 0.0];
    let mo_energies = vec![-0.7, -0.65, 0.2, 0.25];
    let ao_to_atom = vec![0, 1, 2, 3];
    let atom_labels = vec![
        "H".to_string(),
        "H".to_string(),
        "H".to_string(),
        "H".to_string(),
    ];
    let mut gamma_atom = Array2::<f64>::zeros((4, 4));
    for a in 0..4 {
        for b in 0..4 {
            gamma_atom[(a, b)] = if a == b { 0.5 } else { 0.1 };
        }
    }

    let res = rassolov_ssg_correction(
        RassolovSsgInput {
            overlap: &overlap,
            h0: &h0,
            fock: &fock,
            coefficients: &coefficients,
            occupations: &occupations,
            mo_energies: &mo_energies,
            ao_to_atom: &ao_to_atom,
            atom_labels: &atom_labels,
            gamma_atom: &gamma_atom,
            atom_coords_bohr: None,
            reference_energy: -1.0,
        },
        RassolovSsgOptions {
            localization: RassolovSsgLocalization::PipekMezey(PipekMezeyOptions {
                max_sweeps: 1,
                ..PipekMezeyOptions::default()
            }),
            max_migration_sweeps: 1,
            max_subspace_size: 3,
            ..RassolovSsgOptions::default()
        },
    )?;

    assert_eq!(res.n_paired_orbitals, 2);
    assert_eq!(res.n_virtual_orbitals, 2);
    assert_eq!(res.geminals.len(), 2);
    assert!(res.correlation_energy <= 0.0);
    assert!(res
        .geminals
        .iter()
        .any(|g| g.largest_transition_charge_norm > 1.0e-8));
    Ok(())
}

#[test]
fn unsupported_self_consistent_mode_fails_explicitly() {
    let overlap = eye(2);
    let h0 = Array2::<f64>::zeros((2, 2));
    let fock = Array2::<f64>::zeros((2, 2));
    let coefficients = eye(2);
    let occupations = vec![2.0, 0.0];
    let mo_energies = vec![-0.5, 0.1];
    let ao_to_atom = vec![0, 1];
    let atom_labels = vec!["H".to_string(), "H".to_string()];
    let gamma_atom = eye(2);

    let err = rassolov_ssg_correction(
        RassolovSsgInput {
            overlap: &overlap,
            h0: &h0,
            fock: &fock,
            coefficients: &coefficients,
            occupations: &occupations,
            mo_energies: &mo_energies,
            ao_to_atom: &ao_to_atom,
            atom_labels: &atom_labels,
            gamma_atom: &gamma_atom,
            atom_coords_bohr: None,
            reference_energy: -1.0,
        },
        RassolovSsgOptions {
            enable_self_consistency: true,
            ..RassolovSsgOptions::default()
        },
    )
    .unwrap_err();

    assert!(err
        .to_string()
        .contains("self-consistent SSG density feedback"));
}
