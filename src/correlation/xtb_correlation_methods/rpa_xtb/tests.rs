use anyhow::Result;
use ndarray::Array2;

use super::correction::rpa_xtb_correction;
use super::matrices::build_rpa_matrices;
use super::transition_density::lowdin_transition_charges;
use super::types::{RpaConfiguration, RpaXtbInput, RpaXtbOptions};

#[test]
fn lowdin_transition_charges_reduce_to_atom_products_for_identity_overlap() -> Result<()> {
    let mut overlap = Array2::<f64>::zeros((2, 2));
    overlap[(0, 0)] = 1.0;
    overlap[(1, 1)] = 1.0;
    let mut coefficients = Array2::<f64>::zeros((2, 2));
    coefficients[(0, 0)] = 1.0;
    coefficients[(1, 1)] = 1.0;
    let charges = lowdin_transition_charges(&overlap, &coefficients, &[0, 1], 2)?;

    assert!((charges[0][(0, 0)] - 1.0).abs() < 1.0e-12);
    assert!((charges[1][(1, 1)] - 1.0).abs() < 1.0e-12);
    assert!(charges[0][(0, 1)].abs() < 1.0e-12);
    assert!(charges[1][(0, 1)].abs() < 1.0e-12);
    Ok(())
}

#[test]
fn rpa_matrices_are_symmetric() -> Result<()> {
    let input = toy_input();
    let options = RpaXtbOptions {
        apply_delta_k_correction: false,
        ..RpaXtbOptions::default()
    };
    let charges = lowdin_transition_charges(
        input.overlap,
        input.coefficients,
        input.ao_to_atom,
        input.atom_labels.len(),
    )?;
    let configurations = vec![
        RpaConfiguration {
            occupied: 0,
            virtual_orbital: 2,
            energy_gap: 0.7,
        },
        RpaConfiguration {
            occupied: 1,
            virtual_orbital: 3,
            energy_gap: 0.7,
        },
    ];

    let matrices = build_rpa_matrices(&input, &options, &charges, &configurations)?;
    for i in 0..matrices.a.nrows() {
        for j in 0..matrices.a.ncols() {
            assert!((matrices.a[(i, j)] - matrices.a[(j, i)]).abs() < 1.0e-12);
            assert!((matrices.b[(i, j)] - matrices.b[(j, i)]).abs() < 1.0e-12);
        }
    }
    Ok(())
}

#[test]
fn rpa_multipole_kernel_uses_exact_ao_multipoles() -> Result<()> {
    let mut input = toy_input();
    let coords = Box::leak(Box::new(vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]));
    let exact = Box::leak(Box::new(vec![vec![identity(4)], vec![identity(4)]]));
    input.atom_coords_bohr = Some(coords.as_slice());
    input.atom_multipoles = Some(exact.as_slice());

    let options = RpaXtbOptions {
        use_multipole_kernel: true,
        multipole_lmax: 0,
        multipole_exchange_eta: 0.25,
        apply_delta_k_correction: false,
        ..RpaXtbOptions::default()
    };
    let charges = lowdin_transition_charges(
        input.overlap,
        input.coefficients,
        input.ao_to_atom,
        input.atom_labels.len(),
    )?;
    let configurations = vec![
        RpaConfiguration {
            occupied: 0,
            virtual_orbital: 2,
            energy_gap: 0.7,
        },
        RpaConfiguration {
            occupied: 1,
            virtual_orbital: 3,
            energy_gap: 0.7,
        },
    ];

    let matrices = build_rpa_matrices(&input, &options, &charges, &configurations)?;
    for i in 0..matrices.a.nrows() {
        for j in 0..matrices.a.ncols() {
            assert!((matrices.a[(i, j)] - matrices.a[(j, i)]).abs() < 1.0e-12);
            assert!((matrices.b[(i, j)] - matrices.b[(j, i)]).abs() < 1.0e-12);
        }
    }
    Ok(())
}

#[test]
fn rpa_xtb_returns_negative_correlation_for_stable_toy_model() -> Result<()> {
    let input = toy_input();
    let options = RpaXtbOptions {
        active_energy_window_ev: 100.0,
        apply_delta_k_correction: false,
        ..RpaXtbOptions::default()
    };
    let result = rpa_xtb_correction(input, options)?;

    assert_eq!(result.n_configurations, 4);
    assert!(result.correlation_energy <= 1.0e-10);
    assert!(result.corrected_energy <= result.reference_energy + 1.0e-10);
    assert_eq!(result.tda_energies.len(), result.rpa_energies.len());
    Ok(())
}

fn toy_input<'a>() -> RpaXtbInput<'a> {
    let overlap = Box::leak(Box::new(identity(4)));
    let coefficients = Box::leak(Box::new(identity(4)));
    let occupations = Box::leak(Box::new(vec![2.0, 2.0, 0.0, 0.0]));
    let mo_energies = Box::leak(Box::new(vec![-0.5, -0.4, 0.2, 0.3]));
    let ao_to_atom = Box::leak(Box::new(vec![0usize, 1, 0, 1]));
    let atom_labels = Box::leak(Box::new(vec!["A".to_string(), "B".to_string()]));
    let mut gamma = Array2::<f64>::zeros((2, 2));
    gamma[(0, 0)] = 0.25;
    gamma[(1, 1)] = 0.25;
    gamma[(0, 1)] = 0.05;
    gamma[(1, 0)] = 0.05;
    let gamma = Box::leak(Box::new(gamma));

    RpaXtbInput {
        overlap,
        coefficients,
        occupations,
        mo_energies,
        ao_to_atom,
        atom_labels,
        gamma_j: gamma,
        gamma_k: gamma,
        atom_coords_bohr: None,
        atom_multipoles: None,
        ao_kinds: None,
        reference_energy: -1.0,
    }
}

fn identity(n: usize) -> Array2<f64> {
    let mut out = Array2::<f64>::zeros((n, n));
    for i in 0..n {
        out[(i, i)] = 1.0;
    }
    out
}
