use anyhow::{bail, ensure, Result};
use ndarray::Array2;

use crate::numeric::davidson::{davidson_lowest, DavidsonOperator, DavidsonOptions};
use crate::numeric::linalg::{Backend, LinAlg};
use crate::properties::canonical_orbital_labels::{
    canonical_orbital_interpretations, CanonicalOrbitalLabelInput,
};

use super::charges::{build_active_lowdin_charges, ContractedCharges, LowdinChargeWorkspace};
use super::configurations::{
    select_active_orbitals, select_configurations, SelectedConfigurations,
};
use super::kernels::build_kernels;
use super::matrix::{build_stda_matrix, build_stddft_b_matrix, StddftMatrixOperator};
use super::spectrum::transition_properties;
use super::types::{
    StddftDiagnostics, StddftInput, StddftOptions, StddftResponseMode, StddftResult, StddftSolver,
    EV_TO_HARTREE,
};

struct SolvedMatrix {
    eigenvalues: Vec<f64>,
    eigenvectors: Array2<f64>,
    minimum_eigenvalue: f64,
    minimum_a_minus_b_eigenvalue: Option<f64>,
    minimum_casida_eigenvalue: Option<f64>,
    davidson_iterations: Option<usize>,
}

/// Compute a closed-shell Grimme-style sTDA excitation spectrum.
///
/// The orbital provider is intentionally generic. Kernel defaults and the
/// perturbative selection follow the 2016 sTDA-xTB paper and the reference
/// implementation, but numerical agreement with the original sTDA-xTB program
/// also requires its separately parametrized VTB/XTB orbital Hamiltonians.
pub fn stddft_spectrum(input: StddftInput<'_>, options: StddftOptions) -> Result<StddftResult> {
    let overall = std::time::Instant::now();
    let mut timings = super::types::StddftTimings::default();
    let stage = std::time::Instant::now();
    let active = select_active_orbitals(&input, &options)?;
    let charges = build_active_lowdin_charges(
        input.overlap,
        input.coefficients,
        input.ao_to_atom,
        input.atom_labels.len(),
        active.occupied,
        active.virtuals,
    )?;
    timings.charges = stage.elapsed().as_secs_f64();
    let stage = std::time::Instant::now();
    let kernels = build_kernels(&input, &options)?;
    let contracted = charges.contract(&kernels.gamma_j, &kernels.gamma_k)?;
    timings.kernels = stage.elapsed().as_secs_f64();
    let stage = std::time::Instant::now();
    let selected = select_configurations(&input, &options, &charges, &contracted)?;
    timings.selection = stage.elapsed().as_secs_f64();
    let dimension = selected.entries.len();
    let stage = std::time::Instant::now();
    let solved = solve_response(&options, &charges, &contracted, &selected)?;
    timings.solve = stage.elapsed().as_secs_f64();

    if solved.minimum_eigenvalue < -options.stability_tolerance {
        bail!(
            "{} A' matrix is unstable: lowest eigenvalue = {} Hartree",
            options.response_mode.as_str(),
            solved.minimum_eigenvalue
        );
    }
    let emax = options.spectral_range_ev * EV_TO_HARTREE;
    let retained = solved
        .eigenvalues
        .iter()
        .enumerate()
        .filter_map(|(root, &energy)| {
            let nonnegative = energy.max(0.0);
            (nonnegative <= emax + 1.0e-12).then_some((root, nonnegative))
        })
        .take(options.number_of_roots.unwrap_or(usize::MAX))
        .collect::<Vec<_>>();
    ensure!(
        !retained.is_empty(),
        "{} diagonalization produced no roots inside the requested spectral range",
        options.response_mode.as_str()
    );
    let excitation_energies = retained.iter().map(|item| item.1).collect::<Vec<_>>();
    let mut eigenvectors = Array2::<f64>::zeros((dimension, retained.len()));
    for (new_root, &(old_root, _)) in retained.iter().enumerate() {
        eigenvectors
            .column_mut(new_root)
            .assign(&solved.eigenvectors.column(old_root));
    }
    let stage = std::time::Instant::now();
    let properties = transition_properties(
        &input,
        options.spin_channel,
        &charges,
        &selected,
        &excitation_energies,
        &eigenvectors,
    )?;
    timings.properties = stage.elapsed().as_secs_f64();

    let configurations = selected
        .entries
        .iter()
        .map(|entry| entry.configuration.clone())
        .collect::<Vec<_>>();
    let orbital_labels = frontier_orbital_labels(&input);
    let stage = std::time::Instant::now();
    let orbital_interpretations = if !options.chemical_labels {
        Vec::new()
    } else {
        canonical_orbital_interpretations(CanonicalOrbitalLabelInput {
        overlap: input.overlap,
        coefficients: input.coefficients,
        occupations: input.occupations,
        mo_energies: input.mo_energies,
        ao_to_atom: input.ao_to_atom,
        atom_labels: input.atom_labels,
        atom_coords_bohr: Some(input.atom_coords_bohr),
        ao_kinds: input.ao_kinds,
        })?
    };
    timings.orbital_labels = stage.elapsed().as_secs_f64();
    let label_count = if options.chemical_labels { orbital_interpretations.len() } else { input.mo_energies.len() };
    let mut orbital_interpretation_weights = orbital_interpretations
        .iter()
        .map(|interpretation| interpretation.projection_weight)
        .collect::<Vec<_>>();
    let mut orbital_interpretations = orbital_interpretations
        .into_iter()
        .map(|interpretation| interpretation.label)
        .collect::<Vec<_>>();
    // Labels off: one empty label per MO, printed without brackets.
    orbital_interpretations.resize(label_count, String::new());
    orbital_interpretation_weights.resize(label_count, None);
    Ok(StddftResult {
        orbital_source: input.orbital_source.to_string(),
        response_mode: options.response_mode,
        kernel_parameterization: options.kernel_parameterization,
        spin_channel: options.spin_channel,
        hardness_source: options.hardness_source,
        spectral_range_ev: options.spectral_range_ev,
        exact_exchange: options.exact_exchange,
        y_j: options.y_j,
        y_k: options.y_k,
        n_active_occupied: charges.nocc(),
        n_active_virtual: charges.nvirt(),
        n_primary_configurations: selected.n_primary,
        n_perturbative_configurations: selected.n_perturbative,
        n_configurations: selected.entries.len(),
        orbital_labels,
        orbital_interpretations,
        orbital_interpretation_weights,
        configurations,
        excitation_energies,
        eigenvectors,
        transition_dipoles: properties.dipoles,
        oscillator_strengths: properties.oscillator_strengths,
        diagnostics: StddftDiagnostics {
            max_transition_charge_sum_abs: charges.max_transition_charge_sum_abs,
            max_orbital_norm_deviation: charges.max_orbital_norm_deviation,
            gamma_j_symmetry_error: kernels.gamma_j_symmetry_error,
            gamma_k_symmetry_error: kernels.gamma_k_symmetry_error,
            average_pt2_lowering: selected.average_pt2_lowering,
            maximum_pt2_lowering: selected.maximum_pt2_lowering,
            minimum_eigenvalue: solved.minimum_eigenvalue,
            minimum_a_minus_b_eigenvalue: solved.minimum_a_minus_b_eigenvalue,
            minimum_casida_eigenvalue: solved.minimum_casida_eigenvalue,
            davidson_iterations: solved.davidson_iterations,
        },
        timings: super::types::StddftTimings { total: overall.elapsed().as_secs_f64(), ..timings },
    })
}

fn frontier_orbital_labels(input: &super::types::StddftInput<'_>) -> Vec<String> {
    let mut labels = (0..input.mo_energies.len())
        .map(|orbital| format!("orb{}", orbital + 1))
        .collect::<Vec<_>>();
    let mut occupied = input
        .occupations
        .iter()
        .enumerate()
        .filter_map(|(orbital, &occupation)| (occupation > 1.5).then_some(orbital))
        .collect::<Vec<_>>();
    let mut virtuals = input
        .occupations
        .iter()
        .enumerate()
        .filter_map(|(orbital, &occupation)| (occupation < 0.5).then_some(orbital))
        .collect::<Vec<_>>();
    occupied.sort_by(|&left, &right| input.mo_energies[left].total_cmp(&input.mo_energies[right]));
    virtuals.sort_by(|&left, &right| input.mo_energies[left].total_cmp(&input.mo_energies[right]));

    let nocc = occupied.len();
    for (position, orbital) in occupied.into_iter().enumerate() {
        let offset = nocc - position - 1;
        labels[orbital] = if offset == 0 {
            "HOMO".to_string()
        } else {
            format!("HOMO-{offset}")
        };
    }
    for (offset, orbital) in virtuals.into_iter().enumerate() {
        labels[orbital] = if offset == 0 {
            "LUMO".to_string()
        } else {
            format!("LUMO+{offset}")
        };
    }
    labels
}

fn solve_response(
    options: &StddftOptions,
    charges: &LowdinChargeWorkspace,
    contracted: &ContractedCharges,
    selected: &SelectedConfigurations,
) -> Result<SolvedMatrix> {
    ensure!(
        !selected.entries.is_empty(),
        "{} matrix must be nonempty",
        options.response_mode.as_str()
    );
    if options.response_mode == StddftResponseMode::Stddft {
        ensure!(
            options.solver == StddftSolver::Dense,
            "sTD-DFT currently requires the dense symmetric Casida solver; use sTDA for the matrix-free Davidson solver"
        );
        return solve_dense_stddft(options, charges, contracted, selected);
    }
    match options.solver {
        StddftSolver::Dense => {
            let matrix = build_stda_matrix(options, charges, contracted, selected);
            let linalg = LinAlg::new(Backend::Auto)?;
            let (eigenvalues, eigenvectors) = linalg.eigh_divide_conquer(&matrix)?;
            let minimum_eigenvalue = eigenvalues[0];
            Ok(SolvedMatrix {
                eigenvalues: eigenvalues.to_vec(),
                eigenvectors,
                minimum_eigenvalue,
                minimum_a_minus_b_eigenvalue: None,
                minimum_casida_eigenvalue: None,
                davidson_iterations: None,
            })
        }
        StddftSolver::Davidson => {
            let operator = StddftMatrixOperator::new(options, charges, contracted, selected)?;
            let roots = options
                .number_of_roots
                .unwrap_or_else(|| operator.dimension().min(20))
                .min(operator.dimension());
            ensure!(roots > 0, "sTDA Davidson requires at least one root");
            let davidson_options = DavidsonOptions {
                max_iter: options.davidson_max_iterations,
                tolerance: options.davidson_tolerance,
                ..DavidsonOptions::default()
            };
            let result = davidson_lowest(&operator, roots, davidson_options)?;
            ensure!(
                result.converged,
                "sTDA Davidson did not converge in {} iterations; maximum residual = {}",
                result.iterations,
                result
                    .residual_norms
                    .iter()
                    .copied()
                    .fold(0.0_f64, f64::max)
            );
            Ok(SolvedMatrix {
                minimum_eigenvalue: result.eigenvalues[0],
                minimum_a_minus_b_eigenvalue: None,
                minimum_casida_eigenvalue: None,
                eigenvalues: result.eigenvalues.to_vec(),
                eigenvectors: result.eigenvectors,
                davidson_iterations: Some(result.iterations),
            })
        }
    }
}

/// Solve the coupled simplified TD-DFT response through the stable symmetric
/// Casida transformation sqrt(A-B) (A+B) sqrt(A-B).
///
/// The returned vectors are X+Y, normalized so that they can be contracted
/// directly with exact MO dipole integrals. When B'=0 this construction is
/// algebraically equivalent to the sTDA eigenproblem; the public sTDA route
/// nevertheless uses the simpler direct diagonalization to avoid extra work.
fn solve_dense_stddft(
    options: &StddftOptions,
    charges: &LowdinChargeWorkspace,
    contracted: &ContractedCharges,
    selected: &SelectedConfigurations,
) -> Result<SolvedMatrix> {
    let a = build_stda_matrix(options, charges, contracted, selected);
    let b = build_stddft_b_matrix(options, charges, contracted, selected);
    let linalg = LinAlg::new(Backend::Auto)?;

    let (a_eigenvalues, _) = linalg.eigh_divide_conquer(&a)?;
    let minimum_a = a_eigenvalues[0];
    if minimum_a < -options.stability_tolerance {
        bail!("sTD-DFT A' matrix is unstable: lowest eigenvalue = {minimum_a} Hartree");
    }

    let a_minus_b = &a - &b;
    let a_plus_b = &a + &b;
    let (amb_eigenvalues, amb_eigenvectors) = linalg.eigh_divide_conquer(&a_minus_b)?;
    let minimum_amb = amb_eigenvalues[0];
    if minimum_amb < -options.stability_tolerance {
        bail!("sTD-DFT response is unstable: lowest A'-B' eigenvalue = {minimum_amb} Hartree");
    }

    let dimension = a.nrows();
    let mut square_root_diagonal = Array2::<f64>::zeros((dimension, dimension));
    for index in 0..dimension {
        square_root_diagonal[(index, index)] = amb_eigenvalues[index].max(0.0).sqrt();
    }
    let square_root_amb = amb_eigenvectors
        .dot(&square_root_diagonal)
        .dot(&amb_eigenvectors.t());
    let mut casida = square_root_amb.dot(&a_plus_b.dot(&square_root_amb));
    // Remove only roundoff-level asymmetry before the Hermitian eigensolver.
    for row in 0..dimension {
        for column in 0..row {
            let value = 0.5 * (casida[(row, column)] + casida[(column, row)]);
            casida[(row, column)] = value;
            casida[(column, row)] = value;
        }
    }
    let (casida_eigenvalues, casida_eigenvectors) = linalg.eigh_divide_conquer(&casida)?;
    let minimum_casida = casida_eigenvalues[0];
    let squared_tolerance = options.stability_tolerance * options.stability_tolerance;
    if minimum_casida < -squared_tolerance {
        bail!("sTD-DFT Casida matrix is unstable: lowest squared frequency = {minimum_casida} Hartree^2");
    }

    let eigenvalues = casida_eigenvalues
        .iter()
        .map(|&value| value.max(0.0).sqrt())
        .collect::<Vec<_>>();
    let mut transition_vectors = square_root_amb.dot(&casida_eigenvectors);
    for root in 0..transition_vectors.ncols() {
        let omega = eigenvalues[root];
        if omega > options.stability_tolerance {
            let scale = 1.0 / omega.sqrt();
            transition_vectors
                .column_mut(root)
                .mapv_inplace(|value| value * scale);
        }
    }

    Ok(SolvedMatrix {
        eigenvalues,
        eigenvectors: transition_vectors,
        minimum_eigenvalue: minimum_a,
        minimum_a_minus_b_eigenvalue: Some(minimum_amb),
        minimum_casida_eigenvalue: Some(minimum_casida),
        davidson_iterations: None,
    })
}
