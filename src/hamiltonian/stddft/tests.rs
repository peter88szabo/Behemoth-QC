use anyhow::Result;
use ndarray::{array, Array2};

use super::charges::LowdinChargeWorkspace;
use super::configurations::select_configurations;
use super::{
    global_hybrid_kernel_exponents, stddft_spectrum, StddftHardnessSource, StddftInput,
    StddftKernelParameterization, StddftOptions, StddftResponseMode, StddftSolver,
    StddftSpinChannel,
};

#[test]
fn defaults_match_2016_stda_xtb_global_parameters() {
    let options = StddftOptions::default();
    assert_eq!(options.spectral_range_ev, 10.0);
    assert_eq!(options.perturbative_threshold, 1.0e-4);
    assert_eq!(options.exact_exchange, 0.5);
    assert_eq!(options.y_j, 4.0);
    assert_eq!(options.y_k, 2.0);
    assert_eq!(options.local_correction_max_ev, 0.5);
    assert_eq!(options.local_correction_sigma_ev, 0.1);
    assert_eq!(options.spin_channel, StddftSpinChannel::Singlet);
    assert_eq!(options.number_of_roots, Some(5));
    assert_eq!(options.response_mode, StddftResponseMode::Stda);
    assert_eq!(
        options.kernel_parameterization,
        StddftKernelParameterization::StdaXtb
    );
    assert_eq!(
        options.hardness_source,
        StddftHardnessSource::GlobalGhoshIslam
    );
}

#[test]
fn global_hybrid_exponents_map_cp2k_coefficients_by_kernel_role() {
    let (y_j, y_k) = global_hybrid_kernel_exponents(0.5);
    // ORCA 6.1.1 prints these BHLYP values as beta(J)=1.1150 and
    // alpha(K)=1.6600. CP2K's alpha/beta arrays give the same numbers when
    // followed through the actual Gamma^K/Gamma^J contraction code.
    assert!((y_j - 1.115).abs() < 1.0e-14);
    assert!((y_k - 1.660).abs() < 1.0e-14);
    let options = StddftOptions::for_global_hybrid(0.5, StddftResponseMode::Stddft);
    assert_eq!(options.response_mode, StddftResponseMode::Stddft);
    assert_eq!(
        options.kernel_parameterization,
        StddftKernelParameterization::GlobalHybridDft
    );
    assert!((options.y_j - y_j).abs() < 1.0e-14);
    assert!((options.y_k - y_k).abs() < 1.0e-14);
    assert!(!options.apply_local_correction);
}

#[test]
fn stddft_with_zero_b_matches_stda_exactly() -> Result<()> {
    let overlap = identity(2);
    let coefficients = identity(2);
    let occupations = vec![2.0, 0.0];
    let energies = vec![-0.4, 0.1];
    let ao_to_atom = vec![0, 0];
    let labels = vec!["H".to_string()];
    let coordinates = vec![[0.0, 0.0, 0.0]];
    let hardnesses = vec![0.5];
    let run = |response_mode| {
        stddft_spectrum(
            StddftInput {
                overlap: &overlap,
                coefficients: &coefficients,
                occupations: &occupations,
                mo_energies: &energies,
                ao_to_atom: &ao_to_atom,
                atom_labels: &labels,
                atom_coords_bohr: &coordinates,
                ao_kinds: None,
                atomic_hardnesses: Some(&hardnesses),
                dipole_matrices: None,
                orbital_source: "unit test",
            },
            StddftOptions {
                response_mode,
                spectral_range_ev: 20.0,
                hardness_source: StddftHardnessSource::Input,
                apply_local_correction: false,
                ..StddftOptions::default()
            },
        )
    };
    let stda = run(StddftResponseMode::Stda)?;
    let stddft = run(StddftResponseMode::Stddft)?;
    assert!((stda.excitation_energies[0] - stddft.excitation_energies[0]).abs() < 1.0e-12);
    assert!((stda.eigenvectors[(0, 0)].abs() - stddft.eigenvectors[(0, 0)].abs()).abs() < 1.0e-12);
    Ok(())
}

#[test]
fn one_configuration_stddft_obeys_sqrt_a2_minus_b2() -> Result<()> {
    let overlap = identity(2);
    let inv_sqrt_two = 1.0 / 2.0_f64.sqrt();
    let coefficients = array![[inv_sqrt_two, inv_sqrt_two], [inv_sqrt_two, -inv_sqrt_two]];
    let occupations = vec![2.0, 0.0];
    let energies = vec![-0.4, 0.1];
    let ao_to_atom = vec![0, 1];
    let labels = vec!["H".to_string(), "H".to_string()];
    let coordinates = vec![[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]];
    let hardnesses = vec![0.5, 0.5];
    let run = |response_mode| {
        stddft_spectrum(
            StddftInput {
                overlap: &overlap,
                coefficients: &coefficients,
                occupations: &occupations,
                mo_energies: &energies,
                ao_to_atom: &ao_to_atom,
                atom_labels: &labels,
                atom_coords_bohr: &coordinates,
                ao_kinds: None,
                atomic_hardnesses: Some(&hardnesses),
                dipole_matrices: None,
                orbital_source: "unit test",
            },
            StddftOptions {
                response_mode,
                spectral_range_ev: 30.0,
                exact_exchange: 0.5,
                y_j: 4.0,
                y_k: 2.0,
                hardness_source: StddftHardnessSource::Input,
                apply_local_correction: false,
                ..StddftOptions::default()
            },
        )
    };
    let stda = run(StddftResponseMode::Stda)?;
    let stddft = run(StddftResponseMode::Stddft)?;
    let a = stda.excitation_energies[0];
    let gamma_k_off_diagonal = (2.0_f64.powi(2) + 0.5_f64.powi(-2)).powf(-0.5);
    let transition_self = 0.25 - 0.5 * gamma_k_off_diagonal;
    let b = (2.0 - 0.5) * transition_self;
    let expected = (a * a - b * b).sqrt();
    assert!((stddft.excitation_energies[0] - expected).abs() < 1.0e-11);
    assert!(stddft.diagnostics.minimum_a_minus_b_eigenvalue.is_some());
    assert!(stddft.diagnostics.minimum_casida_eigenvalue.is_some());
    Ok(())
}

#[test]
fn pure_density_functional_zero_exact_exchange_is_accepted() -> Result<()> {
    let overlap = identity(2);
    let coefficients = identity(2);
    let occupations = vec![2.0, 0.0];
    let energies = vec![-0.4, 0.1];
    let ao_to_atom = vec![0, 0];
    let labels = vec!["H".to_string()];
    let coordinates = vec![[0.0, 0.0, 0.0]];
    let hardnesses = vec![0.5];
    let result = stddft_spectrum(
        StddftInput {
            overlap: &overlap,
            coefficients: &coefficients,
            occupations: &occupations,
            mo_energies: &energies,
            ao_to_atom: &ao_to_atom,
            atom_labels: &labels,
            atom_coords_bohr: &coordinates,
            ao_kinds: None,
            atomic_hardnesses: Some(&hardnesses),
            dipole_matrices: None,
            orbital_source: "unit test",
        },
        StddftOptions {
            spectral_range_ev: 20.0,
            exact_exchange: 0.0,
            hardness_source: StddftHardnessSource::Input,
            apply_local_correction: false,
            ..StddftOptions::default()
        },
    )?;

    assert_eq!(result.n_configurations, 1);
    assert!((result.excitation_energies[0] - 0.5).abs() < 1.0e-10);
    Ok(())
}

#[test]
fn one_configuration_uses_sqrt_two_singlet_transition_dipole() -> Result<()> {
    let overlap = identity(2);
    let coefficients = identity(2);
    let occupations = vec![2.0, 0.0];
    let energies = vec![-0.4, 0.1];
    let ao_to_atom = vec![0, 0];
    let labels = vec!["H".to_string()];
    let coordinates = vec![[0.0, 0.0, 0.0]];
    let hardnesses = vec![0.5];
    let mut dipole_x = Array2::<f64>::zeros((2, 2));
    dipole_x[(0, 1)] = 1.0;
    dipole_x[(1, 0)] = 1.0;
    let dipole_y = Array2::<f64>::zeros((2, 2));
    let dipole_z = Array2::<f64>::zeros((2, 2));
    let options = StddftOptions {
        spectral_range_ev: 20.0,
        hardness_source: StddftHardnessSource::Input,
        apply_local_correction: false,
        // This test checks the labelled report; labels are opt-in.
        chemical_labels: true,
        ..StddftOptions::default()
    };
    let result = stddft_spectrum(
        StddftInput {
            overlap: &overlap,
            coefficients: &coefficients,
            occupations: &occupations,
            mo_energies: &energies,
            ao_to_atom: &ao_to_atom,
            atom_labels: &labels,
            atom_coords_bohr: &coordinates,
            ao_kinds: None,
            atomic_hardnesses: Some(&hardnesses),
            dipole_matrices: Some([&dipole_x, &dipole_y, &dipole_z]),
            orbital_source: "unit test",
        },
        options,
    )?;

    assert_eq!(result.n_configurations, 1);
    assert_eq!(result.excitation_energies.len(), 1);
    let energy = result.excitation_energies[0];
    let oscillator_strength = result.oscillator_strengths.as_ref().unwrap()[0];
    assert!((energy - 0.25).abs() < 1.0e-10);
    assert!((oscillator_strength - (4.0 / 3.0) * energy).abs() < 1.0e-10);
    assert_eq!(result.orbital_label(0), "HOMO");
    assert_eq!(result.orbital_label(1), "LUMO");
    let contributions = result.dominant_contributions(0, 3, 0.01);
    assert_eq!(contributions.len(), 1);
    assert_eq!(contributions[0].occupied, 0);
    assert_eq!(contributions[0].virtual_orbital, 1);
    assert!((contributions[0].normalized_weight - 1.0).abs() < 1.0e-12);
    let report = result.format_report();
    assert!(report.contains("Dominant sTDA root decompositions"));
    assert!(report.contains("Assignment guide\n----------------"));
    assert!(report.contains("Canonical orbital : MO number and HOMO/LUMO-relative name"));
    assert!(report.contains("it is not a localized-orbital"));
    assert!(report.contains("inspect the orbitals before making a definitive"));
    assert!(report.contains(
        "Root summaries and leading configurations\n----------------------------------------------------------------------------\nRoot 1"
    ));
    assert!(report.contains("   1 HOMO       ["));
    assert!(report.contains("==>    2 LUMO       ["));
    assert!(report.contains('['));
    assert!(report.contains("100.00%"));
    assert!(!report.contains("weight"));
    Ok(())
}

#[test]
fn triplet_transition_is_spin_forbidden() -> Result<()> {
    let overlap = identity(2);
    let coefficients = identity(2);
    let occupations = vec![2.0, 0.0];
    let energies = vec![-0.4, 0.1];
    let ao_to_atom = vec![0, 0];
    let labels = vec!["H".to_string()];
    let coordinates = vec![[0.0, 0.0, 0.0]];
    let hardnesses = vec![0.5];
    let options = StddftOptions {
        spectral_range_ev: 20.0,
        hardness_source: StddftHardnessSource::Input,
        spin_channel: StddftSpinChannel::Triplet,
        apply_local_correction: false,
        ..StddftOptions::default()
    };
    let result = stddft_spectrum(
        StddftInput {
            overlap: &overlap,
            coefficients: &coefficients,
            occupations: &occupations,
            mo_energies: &energies,
            ao_to_atom: &ao_to_atom,
            atom_labels: &labels,
            atom_coords_bohr: &coordinates,
            ao_kinds: None,
            atomic_hardnesses: Some(&hardnesses),
            dipole_matrices: None,
            orbital_source: "unit test",
        },
        options,
    )?;
    assert!(result
        .oscillator_strengths
        .as_ref()
        .unwrap()
        .iter()
        .all(|strength| *strength == 0.0));
    Ok(())
}

#[test]
fn perturbative_selector_includes_or_downfolds_secondary_csf() -> Result<()> {
    let overlap = identity(3);
    let coefficients = identity(3);
    let occupations = vec![2.0, 0.0, 0.0];
    let energies = vec![-1.0, -0.6, 0.0];
    let ao_to_atom = vec![0, 0, 0];
    let labels = vec!["H".to_string()];
    let coordinates = vec![[0.0, 0.0, 0.0]];
    let hardnesses = vec![0.5];
    let input = StddftInput {
        overlap: &overlap,
        coefficients: &coefficients,
        occupations: &occupations,
        mo_energies: &energies,
        ao_to_atom: &ao_to_atom,
        atom_labels: &labels,
        atom_coords_bohr: &coordinates,
        ao_kinds: None,
        atomic_hardnesses: Some(&hardnesses),
        dipole_matrices: None,
        orbital_source: "unit test",
    };
    // One primary and one secondary CSF with K coupling 0.02 Eh.
    let charges = LowdinChargeWorkspace {
        occupied: vec![0],
        virtuals: vec![1, 2],
        q_ia: array![[0.1], [0.1]],
        q_ij: array![[0.0]],
        q_ab: array![[0.0], [0.0], [0.0]],
        max_transition_charge_sum_abs: 0.1,
        max_orbital_norm_deviation: 1.0,
    };
    let contracted = charges.contract(&array![[0.0]], &array![[1.0]])?;
    let base_options = StddftOptions {
        spectral_range_ev: 15.0,
        hardness_source: StddftHardnessSource::Input,
        apply_local_correction: false,
        ..StddftOptions::default()
    };

    let included = select_configurations(&input, &base_options, &charges, &contracted)?;
    assert_eq!(included.n_primary, 1);
    assert_eq!(included.n_perturbative, 1);

    let downfolded = select_configurations(
        &input,
        &StddftOptions {
            perturbative_threshold: 1.0e-3,
            ..base_options
        },
        &charges,
        &contracted,
    )?;
    assert_eq!(downfolded.n_primary, 1);
    assert_eq!(downfolded.n_perturbative, 0);
    assert!(downfolded.average_pt2_lowering > 0.0);
    assert!(downfolded.entries[0].configuration.diagonal_energy < 0.42);
    Ok(())
}

#[test]
fn davidson_lowest_roots_match_dense_solver() -> Result<()> {
    let overlap = identity(4);
    // Orthogonal, atom-mixed orbitals give nonzero off-diagonal direct and
    // exchange couplings; this tests the factorized sigma build rather than
    // only its diagonal bookkeeping.
    let coefficients = array![
        [0.5, 0.6532814824381883, 0.5, 0.2705980500730985],
        [0.5, 0.2705980500730985, -0.5, -0.6532814824381883],
        [0.5, -0.2705980500730985, -0.5, 0.6532814824381883],
        [0.5, -0.6532814824381883, 0.5, -0.2705980500730985]
    ];
    let occupations = vec![2.0, 2.0, 0.0, 0.0];
    let energies = vec![-0.6, -0.4, 0.2, 0.5];
    let ao_to_atom = vec![0, 0, 1, 1];
    let labels = vec!["H".to_string(), "H".to_string()];
    let coordinates = vec![[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]];
    let hardnesses = vec![0.5, 0.5];
    let run = |solver, number_of_roots| {
        stddft_spectrum(
            StddftInput {
                overlap: &overlap,
                coefficients: &coefficients,
                occupations: &occupations,
                mo_energies: &energies,
                ao_to_atom: &ao_to_atom,
                atom_labels: &labels,
                atom_coords_bohr: &coordinates,
                ao_kinds: None,
                atomic_hardnesses: Some(&hardnesses),
                dipole_matrices: None,
                orbital_source: "unit test",
            },
            StddftOptions {
                spectral_range_ev: 35.0,
                hardness_source: StddftHardnessSource::Input,
                apply_local_correction: false,
                solver,
                number_of_roots,
                ..StddftOptions::default()
            },
        )
    };
    let dense = run(StddftSolver::Dense, None)?;
    let dense_two = run(StddftSolver::Dense, Some(2))?;
    let davidson = run(StddftSolver::Davidson, Some(2))?;
    assert_eq!(dense_two.excitation_energies.len(), 2);
    assert_eq!(davidson.excitation_energies.len(), 2);
    for root in 0..2 {
        assert!(
            (dense.excitation_energies[root] - dense_two.excitation_energies[root]).abs() < 1.0e-12
        );
        assert!(
            (dense.excitation_energies[root] - davidson.excitation_energies[root]).abs() < 1.0e-8
        );
    }
    assert!(davidson.diagnostics.davidson_iterations.is_some());
    Ok(())
}

#[test]
fn fractional_occupation_is_rejected_by_closed_shell_solver() {
    let overlap = identity(2);
    let coefficients = identity(2);
    let occupations = vec![1.0, 1.0];
    let energies = vec![-0.4, 0.1];
    let ao_to_atom = vec![0, 0];
    let labels = vec!["H".to_string()];
    let coordinates = vec![[0.0, 0.0, 0.0]];
    let hardnesses = vec![0.5];
    let error = stddft_spectrum(
        StddftInput {
            overlap: &overlap,
            coefficients: &coefficients,
            occupations: &occupations,
            mo_energies: &energies,
            ao_to_atom: &ao_to_atom,
            atom_labels: &labels,
            atom_coords_bohr: &coordinates,
            ao_kinds: None,
            atomic_hardnesses: Some(&hardnesses),
            dipole_matrices: None,
            orbital_source: "unit test",
        },
        StddftOptions {
            hardness_source: StddftHardnessSource::Input,
            ..StddftOptions::default()
        },
    )
    .unwrap_err();
    assert!(error.to_string().contains("fractionally occupied"));
}

fn identity(dimension: usize) -> Array2<f64> {
    let mut matrix = Array2::<f64>::zeros((dimension, dimension));
    for i in 0..dimension {
        matrix[(i, i)] = 1.0;
    }
    matrix
}
