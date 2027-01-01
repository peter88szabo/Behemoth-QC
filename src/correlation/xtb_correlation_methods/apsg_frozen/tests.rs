use anyhow::Result;
use ndarray::Array2;

use crate::properties::boys_approx::BoysApproxOptions;

use super::correction::frozen_apsg_correction;
use super::geminal_solver::solve_geminal_2x2;
use super::types::{FrozenApsgInput, FrozenApsgLocalization, FrozenApsgOptions};
use super::xtb::frozen_apsg_correction_from_xtb;

fn eye(n: usize) -> Array2<f64> {
    let mut out = Array2::<f64>::zeros((n, n));
    for i in 0..n {
        out[(i, i)] = 1.0;
    }
    out
}

#[test]
fn geminal_solver_is_variational_and_negative() {
    let solved = solve_geminal_2x2(-1.0, 1.0, -0.1, 15.0);
    assert!(solved.geminal_energy < solved.reference_geminal_energy);
    assert!(solved.correlation_energy < 0.0);
    assert!(solved.natural_occupation_virtual > 0.0);
}

#[test]
fn frozen_apsg_assigns_virtuals_and_returns_negative_correction() -> Result<()> {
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
    let mo_energies = vec![-0.5, -0.45, 0.2, 0.25];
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
            gamma_atom[(a, b)] = if a == b { 0.3 } else { 0.1 };
        }
    }

    let res = frozen_apsg_correction(
        FrozenApsgInput {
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
        FrozenApsgOptions {
            localization: FrozenApsgLocalization::PipekMezey(
                crate::properties::localization::PipekMezeyOptions {
                    max_sweeps: 0,
                    ..crate::properties::localization::PipekMezeyOptions::default()
                },
            ),
            ..FrozenApsgOptions::default()
        },
    )?;

    assert_eq!(res.geminals.len(), 2);
    assert_eq!(res.localization.method_name, "Pipek-Mezey");
    assert!(res.correlation_energy < 0.0);
    assert!(res.corrected_energy < res.reference_energy);

    let coords = vec![
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [3.0, 0.0, 0.0],
        [4.0, 0.0, 0.0],
    ];
    let boys_res = frozen_apsg_correction(
        FrozenApsgInput {
            overlap: &overlap,
            h0: &h0,
            fock: &fock,
            coefficients: &coefficients,
            occupations: &occupations,
            mo_energies: &mo_energies,
            ao_to_atom: &ao_to_atom,
            atom_labels: &atom_labels,
            gamma_atom: &gamma_atom,
            atom_coords_bohr: Some(&coords),
            reference_energy: -1.0,
        },
        FrozenApsgOptions {
            localization: FrozenApsgLocalization::BoysApprox(BoysApproxOptions {
                max_sweeps: 0,
                ..BoysApproxOptions::default()
            }),
            ..FrozenApsgOptions::default()
        },
    )?;
    assert_eq!(boys_res.geminals.len(), 2);
    assert_eq!(boys_res.localization.method_name, "BoysApprox");
    assert!(boys_res.correlation_energy < 0.0);
    Ok(())
}

#[test]
fn frozen_apsg_excludes_rohf_singly_occupied_orbitals() -> Result<()> {
    let inv_sqrt2 = 1.0 / 2.0_f64.sqrt();
    let overlap = eye(3);
    let h0 = Array2::<f64>::zeros((3, 3));
    let fock = Array2::<f64>::zeros((3, 3));
    let mut coefficients = Array2::<f64>::zeros((3, 3));
    coefficients[(0, 0)] = inv_sqrt2;
    coefficients[(1, 0)] = inv_sqrt2;
    coefficients[(2, 1)] = 1.0;
    coefficients[(0, 2)] = inv_sqrt2;
    coefficients[(1, 2)] = -inv_sqrt2;
    let occupations = vec![2.0, 1.0, 0.0];
    let mo_energies = vec![-0.6, -0.2, 0.3];
    let ao_to_atom = vec![0, 1, 2];
    let atom_labels = vec!["H".to_string(), "H".to_string(), "H".to_string()];
    let mut gamma_atom = Array2::<f64>::zeros((3, 3));
    for a in 0..3 {
        for b in 0..3 {
            gamma_atom[(a, b)] = if a == b { 0.3 } else { 0.1 };
        }
    }

    let res = frozen_apsg_correction(
        FrozenApsgInput {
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
        FrozenApsgOptions {
            localization: FrozenApsgLocalization::PipekMezey(
                crate::properties::localization::PipekMezeyOptions {
                    max_sweeps: 0,
                    ..crate::properties::localization::PipekMezeyOptions::default()
                },
            ),
            ..FrozenApsgOptions::default()
        },
    )?;

    assert_eq!(res.geminals.len(), 1);
    assert_eq!(res.n_paired_orbitals, 1);
    assert_eq!(res.n_singly_occupied_orbitals, 1);
    assert_eq!(res.n_virtual_orbitals, 1);
    assert_eq!(res.geminals[0].occupied_orbital, 0);
    assert_eq!(res.geminals[0].virtual_orbital, 2);
    assert!(res.correlation_energy < 0.0);
    Ok(())
}

#[test]
fn frozen_apsg_xtb_wrapper_runs_on_closed_shell_water() -> Result<()> {
    use crate::hamiltonian::xtb_hamiltonian::{gfn1_energy_closed_shell, XtbParams};
    use crate::molecule::Molecule;

    let params = XtbParams::from_default_gfn1_json_file()?;
    let xyz = "3

O 0.000000 0.000000 0.000000
H 0.758602 0.000000 0.504284
H -0.758602 0.000000 0.504284
";
    let mol = Molecule::new(xyz).elec_temp(0.0);
    let energy = gfn1_energy_closed_shell(&mol, &params, 0)?;
    let res = frozen_apsg_correction_from_xtb(&energy, FrozenApsgOptions::default())?;

    assert_eq!(res.geminals.len(), 4);
    assert!(res.correlation_energy < 0.0);
    assert!(res.corrected_energy < res.reference_energy);
    Ok(())
}
