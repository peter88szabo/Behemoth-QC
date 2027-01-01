use anyhow::{bail, ensure, Result};
use ndarray::Array2;

use crate::numeric::davidson_lowmem::davidson_lowmem;
use crate::numeric::davidson::{davidson_lowest, DavidsonOptions};

/// Davidson start vectors per requested root for response problems.
///
/// Matches the four-per-root start Psi4's TDSCF uses. The generic solver
/// default is two per root, which is appropriate when an operator application
/// is cheap relative to a trial vector; for response it is the reverse.
const RESPONSE_INITIAL_SUBSPACE_PER_ROOT: usize = 4;

/// Subspace ceiling per requested root before the solver collapses.
///
/// A collapse discards accumulated subspace information and is paid for in
/// further operator applications, each of which is a complete grid pass. The
/// vectors themselves are small, so the ceiling is set well above the point
/// where a well-behaved ten-root solve converges rather than at the generic
/// eight-per-root.
const RESPONSE_MAX_SUBSPACE_PER_ROOT: usize = 20;

use crate::numeric::linalg::{Backend, LinAlg};

use super::operator::ExactTdaDavidsonOperator;
use super::types::{
    ExactResponseDiagnostics, ExactResponseMatrices, ExactResponseMode, ExactResponseOptions,
    ExactResponseResult, ExactResponseSolver, ExactSpinChannel,
};

/// Solves prebuilt exact response blocks and optionally contracts MO dipoles.
///
/// `mo_dipoles`, when present, contains three `(nocc,nvirt)` matrices ordered
/// exactly like `matrices.configurations`.
pub fn solve_exact_response(
    matrices: ExactResponseMatrices,
    options: &ExactResponseOptions,
    mo_dipoles: Option<&[Array2<f64>; 3]>,
) -> Result<ExactResponseResult> {
    let configuration_dipoles = if let Some(dipoles) = mo_dipoles {
        ensure!(
            matrices
                .configurations
                .iter()
                .all(|configuration| configuration.spin.is_none()),
            "spin-adapted MO dipole matrices cannot be used for unrestricted configurations"
        );
        let nocc = matrices
            .configurations
            .iter()
            .map(|configuration| configuration.occupied)
            .max()
            .unwrap_or(0)
            + 1;
        let first_virtual = nocc;
        let nvirt = matrices
            .configurations
            .iter()
            .map(|configuration| configuration.virtual_orbital - first_virtual)
            .max()
            .unwrap_or(0)
            + 1;
        ensure!(
            dipoles.iter().all(|matrix| matrix.dim() == (nocc, nvirt)),
            "exact response MO dipoles do not match the configuration space"
        );
        let spin_factor = if options.spin_channel == ExactSpinChannel::Triplet {
            0.0
        } else {
            2.0_f64.sqrt()
        };
        let mut flattened = Array2::<f64>::zeros((matrices.configurations.len(), 3));
        for (configuration_index, configuration) in matrices.configurations.iter().enumerate() {
            let local_virtual = configuration.virtual_orbital - first_virtual;
            for axis in 0..3 {
                flattened[(configuration_index, axis)] =
                    spin_factor * dipoles[axis][(configuration.occupied, local_virtual)];
            }
        }
        Some(flattened)
    } else {
        None
    };
    solve_exact_response_with_configuration_dipoles(
        matrices,
        options,
        configuration_dipoles.as_ref(),
    )
}

/// Solves exact response using one already spin-resolved dipole row per
/// configuration. Restricted adapters normally use [`solve_exact_response`],
/// which supplies their closed-shell square-root-of-two factor. Unrestricted
/// adapters use this entry point with unit alpha/beta spin-orbital dipoles.
pub fn solve_exact_response_with_configuration_dipoles(
    matrices: ExactResponseMatrices,
    options: &ExactResponseOptions,
    configuration_dipoles: Option<&Array2<f64>>,
) -> Result<ExactResponseResult> {
    let dimension = matrices.configurations.len();
    let response_name = matrices
        .reference_method
        .response_name(options.response_mode);
    ensure!(dimension > 0, "exact response matrix must be nonempty");
    ensure!(
        matrices.a.dim() == (dimension, dimension) && matrices.b.dim() == (dimension, dimension),
        "exact response matrix dimensions do not match the configuration space"
    );
    ensure!(
        matrices
            .a
            .iter()
            .chain(matrices.b.iter())
            .all(|value| value.is_finite()),
        "exact response matrix contains a non-finite value"
    );
    ensure!(
        options.stability_tolerance.is_finite() && options.stability_tolerance > 0.0,
        "exact response stability_tolerance must be positive and finite"
    );
    if let Some(dipoles) = configuration_dipoles {
        ensure!(
            dipoles.dim() == (dimension, 3),
            "exact response configuration dipoles do not match the configuration space"
        );
        ensure!(
            dipoles.iter().all(|value| value.is_finite()),
            "exact response configuration dipoles contain a non-finite value"
        );
    }

    let asymmetry_a = maximum_asymmetry(&matrices.a);
    let asymmetry_b = maximum_asymmetry(&matrices.b);
    let maximum_matrix_asymmetry = asymmetry_a.max(asymmetry_b);
    let symmetry_tolerance = 100.0 * f64::EPSILON * dimension.max(1) as f64;
    if maximum_matrix_asymmetry > symmetry_tolerance {
        bail!(
            "exact response ERI contraction produced asymmetric A/B blocks (maximum error {maximum_matrix_asymmetry:.3e})"
        );
    }

    let retained_roots = options.number_of_roots.unwrap_or(dimension).min(dimension);
    ensure!(retained_roots > 0, "exact response requested zero roots");
    let linalg = LinAlg::new(Backend::Auto)?;
    let (
        all_energies,
        all_vectors,
        minimum_a,
        minimum_amb,
        minimum_casida,
        davidson_iterations,
        maximum_davidson_residual,
    ) = match (options.response_mode, options.solver) {
        (ExactResponseMode::Tda, ExactResponseSolver::Dense | ExactResponseSolver::Auto) => {
            let (eigenvalues, eigenvectors) = linalg.eigh_divide_conquer(&matrices.a)?;
            (
                eigenvalues.to_vec(),
                eigenvectors,
                eigenvalues[0],
                None,
                None,
                None,
                None,
            )
        }
        (ExactResponseMode::Tda, ExactResponseSolver::Davidson)
        | (ExactResponseMode::Tda, ExactResponseSolver::DavidsonLowMemory) => {
            ensure!(
                options.davidson_tolerance.is_finite() && options.davidson_tolerance > 0.0,
                "exact response davidson_tolerance must be positive and finite"
            );
            ensure!(
                options.davidson_max_iterations > 0,
                "exact response davidson_max_iterations must be positive"
            );
            let result = davidson_lowest(
                &matrices.a,
                retained_roots,
                DavidsonOptions {
                    max_iter: options.davidson_max_iterations,
                    tolerance: options.davidson_tolerance,
                    initial_subspace: RESPONSE_INITIAL_SUBSPACE_PER_ROOT * retained_roots,
                    max_subspace: RESPONSE_MAX_SUBSPACE_PER_ROOT * retained_roots,
                    // Opt-in subspace trace, following the existing
                    // BEHEMOTH_PROFILE_* convention; default output unchanged.
                    verbose: std::env::var_os("BEHEMOTH_PROFILE_RESPONSE").is_some(),
                    ..DavidsonOptions::default()
                },
            )?;
            let maximum_residual = result
                .residual_norms
                .iter()
                .copied()
                .fold(0.0_f64, f64::max);
            ensure!(
                result.converged,
                "{} {} Davidson solver did not converge in {} iterations; maximum residual={maximum_residual:.3e}",
                options.spin_channel.as_str(),
                response_name,
                result.iterations
            );
            (
                result.eigenvalues.to_vec(),
                result.eigenvectors,
                result.eigenvalues[0],
                None,
                None,
                Some(result.iterations),
                Some(maximum_residual),
            )
        }
        (ExactResponseMode::Coupled, ExactResponseSolver::Dense | ExactResponseSolver::Auto) => {
            let (a_eigenvalues, _) = linalg.eigh_divide_conquer(&matrices.a)?;
            let (energies, vectors, minimum_amb, minimum_casida) = solve_coupled(
                &linalg,
                &matrices.a,
                &matrices.b,
                options.stability_tolerance,
                response_name,
            )?;
            (
                energies,
                vectors,
                a_eigenvalues[0],
                minimum_amb,
                minimum_casida,
                None,
                None,
            )
        }
        (ExactResponseMode::Coupled, ExactResponseSolver::Davidson)
        | (ExactResponseMode::Coupled, ExactResponseSolver::DavidsonLowMemory) => {
            bail!(
                "the exact Davidson solver currently supports TDA only; coupled TDDFT retains the dense symmetric Casida reference solver"
            )
        }
    };
    if minimum_a < -options.stability_tolerance {
        bail!(
            "{} {} A matrix is unstable: lowest eigenvalue = {minimum_a} Hartree",
            options.spin_channel.as_str(),
            response_name
        );
    }

    let excitation_energies = all_energies[..retained_roots].to_vec();
    let mut transition_vectors = Array2::<f64>::zeros((dimension, retained_roots));
    for root in 0..retained_roots {
        transition_vectors
            .column_mut(root)
            .assign(&all_vectors.column(root));
    }
    let (transition_dipoles, oscillator_strengths) = transition_properties(
        &excitation_energies,
        &transition_vectors,
        configuration_dipoles,
    )?;

    Ok(ExactResponseResult {
        reference_method: matrices.reference_method,
        response_mode: options.response_mode,
        spin_channel: options.spin_channel,
        configurations: matrices.configurations,
        excitation_energies,
        transition_vectors,
        transition_dipoles,
        oscillator_strengths,
        diagnostics: ExactResponseDiagnostics {
            minimum_a_eigenvalue: minimum_a,
            minimum_a_minus_b_eigenvalue: minimum_amb,
            minimum_casida_eigenvalue: minimum_casida,
            maximum_matrix_asymmetry,
            davidson_iterations,
            maximum_davidson_residual,
            operator_timings: None,
        },
    })
}

/// Solves a TDA problem without first assembling its occupied-virtual matrix.
///
/// This is intentionally a separate entry point from [`solve_exact_response`]:
/// dense A/B construction remains the reference and coupled TDDFT remains on
/// its established symmetric Casida solver. The operator supplies only
/// sigma-vector actions and an inexpensive preconditioner diagonal.
pub(crate) fn solve_matrix_free_tda<O: ExactTdaDavidsonOperator>(
    operator: &O,
    options: &ExactResponseOptions,
    configuration_dipoles: Option<&Array2<f64>>,
) -> Result<ExactResponseResult> {
    ensure!(
        options.response_mode == ExactResponseMode::Tda,
        "matrix-free exact response currently supports TDA only"
    );
    ensure!(
        options.solver.is_matrix_free(),
        "matrix-free exact TDA requires a Davidson solver"
    );
    ensure!(
        options.davidson_tolerance.is_finite() && options.davidson_tolerance > 0.0,
        "exact response davidson_tolerance must be positive and finite"
    );
    ensure!(
        options.davidson_max_iterations > 0,
        "exact response davidson_max_iterations must be positive"
    );
    let dimension = operator.dimension();
    ensure!(
        dimension > 0,
        "matrix-free exact TDA space must be nonempty"
    );
    ensure!(
        operator.configurations().len() == dimension,
        "matrix-free exact TDA configurations do not match its operator"
    );
    if let Some(dipoles) = configuration_dipoles {
        ensure!(
            dipoles.dim() == (dimension, 3),
            "matrix-free exact TDA dipoles do not match its configurations"
        );
    }
    let retained_roots = options.number_of_roots.unwrap_or(dimension).min(dimension);
    ensure!(retained_roots > 0, "exact response requested zero roots");
    let davidson_options = 
        // Response problems are cheap in vectors and expensive in operator
        // applications: one application is a full grid pass for the XC kernel
        // plus J and K builds, while a trial vector is only `n_occ * n_vir`
        // doubles. The generic defaults are tuned the other way round --
        // `2 * roots` start vectors and a `8 * roots` ceiling -- so a
        // ten-root request collapses its subspace after six expansions and
        // pays for the discarded information with extra applications.
        // Starting wider and collapsing later trades negligible memory for
        // exactly the work that dominates here.
        DavidsonOptions {
            max_iter: options.davidson_max_iterations,
            tolerance: options.davidson_tolerance,
            initial_subspace: RESPONSE_INITIAL_SUBSPACE_PER_ROOT * retained_roots,
            max_subspace: RESPONSE_MAX_SUBSPACE_PER_ROOT * retained_roots,
            verbose: std::env::var_os("BEHEMOTH_PROFILE_RESPONSE").is_some(),
            ..DavidsonOptions::default()
        };
    // The space-saving variant ignores the subspace sizes above by
    // construction: its whole point is that there is no expansion space to
    // size.
    let result = match options.solver {
        ExactResponseSolver::DavidsonLowMemory => {
            davidson_lowmem(operator, retained_roots, davidson_options)?
        }
        _ => davidson_lowest(operator, retained_roots, davidson_options)?,
    };
    let maximum_residual = result
        .residual_norms
        .iter()
        .copied()
        .fold(0.0_f64, f64::max);
    ensure!(
        result.converged,
        "{} {} matrix-free Davidson solver did not converge in {} iterations; maximum residual={maximum_residual:.3e}",
        options.spin_channel.as_str(),
        operator.reference_method().response_name(ExactResponseMode::Tda),
        result.iterations
    );
    let minimum_a = result.eigenvalues[0];
    if minimum_a < -options.stability_tolerance {
        bail!(
            "{} {} A operator is unstable: lowest eigenvalue = {minimum_a} Hartree",
            options.spin_channel.as_str(),
            operator
                .reference_method()
                .response_name(ExactResponseMode::Tda)
        );
    }
    let excitation_energies = result.eigenvalues.to_vec();
    let transition_vectors = result.eigenvectors;
    let (transition_dipoles, oscillator_strengths) = transition_properties(
        &excitation_energies,
        &transition_vectors,
        configuration_dipoles,
    )?;
    Ok(ExactResponseResult {
        reference_method: operator.reference_method(),
        response_mode: ExactResponseMode::Tda,
        spin_channel: options.spin_channel,
        configurations: operator.configurations().to_vec(),
        excitation_energies,
        transition_vectors,
        transition_dipoles,
        oscillator_strengths,
        diagnostics: ExactResponseDiagnostics {
            minimum_a_eigenvalue: minimum_a,
            minimum_a_minus_b_eigenvalue: None,
            minimum_casida_eigenvalue: None,
            // There is no stored matrix to scan. Symmetry is instead covered
            // by dense-vs-operator action and eigenvalue regression tests.
            maximum_matrix_asymmetry: 0.0,
            davidson_iterations: Some(result.iterations),
            maximum_davidson_residual: Some(maximum_residual),
            operator_timings: Some(operator.timings()),
        },
    })
}

/// Full (non-Tamm-Dancoff) response on a matrix-free operator, by Stratmann's
/// paired Davidson ([`super::stratmann`]): only `(A+B)` and `(A-B)` products
/// with a few trial vectors per iteration, never the `nS x nS` matrices.
///
/// Spectra used to build those matrices for full TDDFT -- the matrix-free
/// route existed for TDA and for the excited-state gradients only -- so a
/// 15-root spectrum paid for the whole space: dHPALD/cc-pVDZ PBE0, 3751
/// configurations, 1111 s before and 62 s after making the dense kernel fast.
pub(crate) fn solve_matrix_free_coupled(
    operator: &dyn super::coupled_operator::CoupledOperator,
    options: &ExactResponseOptions,
    configuration_dipoles: Option<&Array2<f64>>,
) -> Result<ExactResponseResult> {
    ensure!(
        options.response_mode == ExactResponseMode::Coupled,
        "the matrix-free coupled solver is for full (non-TDA) response"
    );
    ensure!(
        options.davidson_tolerance.is_finite() && options.davidson_tolerance > 0.0,
        "exact response davidson_tolerance must be positive and finite"
    );
    let dimension = operator.dimension();
    ensure!(dimension > 0, "matrix-free coupled response space must be nonempty");
    ensure!(
        operator.configurations().len() == dimension,
        "matrix-free coupled configurations do not match its operator"
    );
    if let Some(dipoles) = configuration_dipoles {
        ensure!(
            dipoles.dim() == (dimension, 3),
            "matrix-free coupled dipoles do not match its configurations"
        );
    }
    let retained_roots = options.number_of_roots.unwrap_or(dimension).min(dimension);
    ensure!(retained_roots > 0, "exact response requested zero roots");
    let solution = super::stratmann::solve_stratmann(
        operator,
        retained_roots,
        &super::stratmann::StratmannOptions {
            tolerance: options.davidson_tolerance,
            maximum_iterations: options.davidson_max_iterations,
            ..super::stratmann::StratmannOptions::default()
        },
    )?;
    let response_name = operator.reference_method().response_name(ExactResponseMode::Coupled);
    if solution.minimum_a_minus_b < -options.stability_tolerance {
        bail!(
            "{} {response_name} A - B is not positive definite (lowest eigenvalue {} Hartree)",
            options.spin_channel.as_str(),
            solution.minimum_a_minus_b
        );
    }
    let excitation_energies = solution.excitation_energies.to_vec();
    // X+Y, normalised <X+Y|X-Y> = 1 as in the dense Casida solver, so the
    // transition dipoles and oscillator strengths are the same contraction.
    let transition_vectors = solution.x_plus_y.clone();
    let (transition_dipoles, oscillator_strengths) =
        transition_properties(&excitation_energies, &transition_vectors, configuration_dipoles)?;
    Ok(ExactResponseResult {
        reference_method: operator.reference_method(),
        response_mode: ExactResponseMode::Coupled,
        spin_channel: options.spin_channel,
        configurations: operator.configurations().to_vec(),
        excitation_energies,
        transition_vectors,
        transition_dipoles,
        oscillator_strengths,
        diagnostics: ExactResponseDiagnostics {
            // The lowest eigenvalue of A alone is not computed without the
            // matrix; A - B (below) is the stability that matters here.
            minimum_a_eigenvalue: f64::NAN,
            minimum_a_minus_b_eigenvalue: Some(solution.minimum_a_minus_b),
            minimum_casida_eigenvalue: None,
            maximum_matrix_asymmetry: 0.0,
            davidson_iterations: Some(solution.iterations),
            maximum_davidson_residual: Some(solution.maximum_residual),
            operator_timings: None,
        },
    })
}

pub(super) fn restricted_configuration_dipoles(
    configurations: &[super::types::ExactConfiguration],
    options: &ExactResponseOptions,
    mo_dipoles: &[Array2<f64>; 3],
) -> Result<Array2<f64>> {
    ensure!(
        configurations
            .iter()
            .all(|configuration| configuration.spin.is_none()),
        "restricted MO dipoles require spin-adapted configurations"
    );
    let nocc = configurations.iter().map(|c| c.occupied).max().unwrap_or(0) + 1;
    let first_virtual = nocc;
    let nvirt = configurations
        .iter()
        .map(|c| c.virtual_orbital - first_virtual)
        .max()
        .unwrap_or(0)
        + 1;
    ensure!(
        mo_dipoles
            .iter()
            .all(|matrix| matrix.dim() == (nocc, nvirt)),
        "restricted MO dipoles do not match configurations"
    );
    let spin_factor = if options.spin_channel == ExactSpinChannel::Triplet {
        0.0
    } else {
        2.0_f64.sqrt()
    };
    let mut flattened = Array2::zeros((configurations.len(), 3));
    for (row, configuration) in configurations.iter().enumerate() {
        let a = configuration.virtual_orbital - first_virtual;
        for axis in 0..3 {
            flattened[(row, axis)] = spin_factor * mo_dipoles[axis][(configuration.occupied, a)];
        }
    }
    Ok(flattened)
}

type CoupledSolution = (Vec<f64>, Array2<f64>, Option<f64>, Option<f64>);

/// Symmetric Casida reduction: sqrt(A-B) (A+B) sqrt(A-B) Z = omega^2 Z.
pub(crate) fn solve_coupled(
    linalg: &LinAlg,
    a: &Array2<f64>,
    b: &Array2<f64>,
    stability_tolerance: f64,
    response_name: &str,
) -> Result<CoupledSolution> {
    let a_minus_b = a - b;
    let a_plus_b = a + b;
    let (amb_eigenvalues, amb_eigenvectors) = linalg.eigh_divide_conquer(&a_minus_b)?;
    let minimum_amb = amb_eigenvalues[0];
    if minimum_amb < -stability_tolerance {
        bail!(
            "{response_name} response is unstable: lowest A-B eigenvalue = {minimum_amb} Hartree"
        );
    }

    // (A - B)^1/2 = V diag(sqrt(w)) V^T: scale V's columns rather than
    // multiplying by a dense diagonal matrix, and do the three products with
    // the threaded GEMM (ndarray's `dot` runs on one core: dHPALD/cc-pVDZ,
    // 3751 configurations, was single-threaded throughout, 2026-10-03).
    let mut scaled = amb_eigenvectors.clone();
    for (index, mut column) in scaled.columns_mut().into_iter().enumerate() {
        column *= amb_eigenvalues[index].max(0.0).sqrt();
    }
    let root_amb = threaded_product_right_transposed(&scaled, &amb_eigenvectors);
    let mut casida = threaded_product(&root_amb, &threaded_product(&a_plus_b, &root_amb));
    symmetrize(&mut casida);
    let (squared_frequencies, casida_vectors) = linalg.eigh_divide_conquer(&casida)?;
    let minimum_casida = squared_frequencies[0];
    if minimum_casida < -(stability_tolerance * stability_tolerance) {
        bail!(
            "{response_name} Casida matrix is unstable: lowest squared frequency = {minimum_casida} Hartree^2"
        );
    }
    let energies = squared_frequencies
        .iter()
        .map(|value| value.max(0.0).sqrt())
        .collect::<Vec<_>>();
    let mut x_plus_y = threaded_product(&root_amb, &casida_vectors);
    for (root, &omega) in energies.iter().enumerate() {
        if omega > stability_tolerance {
            x_plus_y
                .column_mut(root)
                .mapv_inplace(|value| value / omega.sqrt());
        }
    }
    Ok((energies, x_plus_y, Some(minimum_amb), Some(minimum_casida)))
}

/// `a b` with the threaded GEMM of `numeric::tensor_contractions`.
fn threaded_product(a: &Array2<f64>, b: &Array2<f64>) -> Array2<f64> {
    let (m, k) = a.dim();
    let n = b.ncols();
    assert_eq!(k, b.nrows(), "matrix product dimensions");
    let left = a.as_standard_layout();
    let right = b.as_standard_layout();
    let mut out = Array2::<f64>::zeros((m, n));
    crate::numeric::tensor_contractions::row_major_matrix_product(
        m,
        k,
        n,
        left.as_slice().expect("standard layout"),
        right.as_slice().expect("standard layout"),
        out.as_slice_mut().expect("fresh array"),
    );
    out
}

/// `a b^T` with the threaded GEMM.
fn threaded_product_right_transposed(a: &Array2<f64>, b: &Array2<f64>) -> Array2<f64> {
    let (m, k) = a.dim();
    let n = b.nrows();
    assert_eq!(k, b.ncols(), "matrix product dimensions");
    let left = a.as_standard_layout();
    let right = b.as_standard_layout();
    let mut out = Array2::<f64>::zeros((m, n));
    crate::numeric::tensor_contractions::row_major_matrix_product_right_transposed(
        m,
        k,
        n,
        left.as_slice().expect("standard layout"),
        right.as_slice().expect("standard layout"),
        out.as_slice_mut().expect("fresh array"),
    );
    out
}

fn transition_properties(
    energies: &[f64],
    vectors: &Array2<f64>,
    configuration_dipoles: Option<&Array2<f64>>,
) -> Result<(Option<Vec<[f64; 3]>>, Option<Vec<f64>>)> {
    let Some(configuration_dipoles) = configuration_dipoles else {
        return Ok((None, None));
    };
    let mut dipoles = vec![[0.0; 3]; energies.len()];
    let mut oscillator_strengths = vec![0.0; energies.len()];
    for root in 0..energies.len() {
        for configuration_index in 0..vectors.nrows() {
            let amplitude = vectors[(configuration_index, root)];
            for axis in 0..3 {
                dipoles[root][axis] +=
                    amplitude * configuration_dipoles[(configuration_index, axis)];
            }
        }
        let norm_squared = dipoles[root].iter().map(|value| value * value).sum::<f64>();
        oscillator_strengths[root] = (2.0 / 3.0) * energies[root] * norm_squared;
    }
    Ok((Some(dipoles), Some(oscillator_strengths)))
}

fn maximum_asymmetry(matrix: &Array2<f64>) -> f64 {
    let mut maximum = 0.0_f64;
    for row in 0..matrix.nrows() {
        for column in 0..row {
            maximum = maximum.max((matrix[(row, column)] - matrix[(column, row)]).abs());
        }
    }
    maximum
}

fn symmetrize(matrix: &mut Array2<f64>) {
    for row in 0..matrix.nrows() {
        for column in 0..row {
            let value = 0.5 * (matrix[(row, column)] + matrix[(column, row)]);
            matrix[(row, column)] = value;
            matrix[(column, row)] = value;
        }
    }
}
