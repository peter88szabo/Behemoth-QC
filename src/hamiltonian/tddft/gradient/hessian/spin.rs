//! Spin-conserving TDDFT and TDA derivatives on a UKS determinant.
//! The alpha and beta occupied and virtual spaces have different sizes.
//! They share the Coulomb potential and XC descriptor, never exchange.

use super::super::unrestricted_kohn_sham_driver::excited_state_gradient_inner;
use super::*;

/// Test the actual polarized XC derivative capability. A charge-only
/// fourth derivative does not give the mixed alpha/beta tensors.
pub fn supports_unrestricted_excited_state_hessian(
    molecule: &Molecule,
    scf: &RksOptions,
    options: &ExactResponseOptions,
    spec: &str,
) -> bool {
    options.spin_channel == ExactSpinChannel::Unrestricted
        && check_excited_state_hessian(molecule, scf, options, spec).is_ok()
}

/// Differentiate the selected spin-conserving UKS excitation and
/// reference energy. Use the same spin orbitals and relaxed density
/// matrices as the analytical gradient, including in the field response.
pub fn unrestricted_kohn_sham_excited_state_hessian(
    molecule: &mut Molecule,
    scf: &RksOptions,
    options: &ExactResponseOptions,
    spec: &str,
    root: usize,
    with_ir: bool,
) -> Result<UnrestrictedExcitedStateHessianResult> {
    state_hessian(
        molecule,
        scf,
        options,
        spec,
        Target {
            first: root,
            count: 1,
        },
        with_ir,
        None,
    )?
    .pop()
    .context("missing state Hessian")
}

/// Equilibrium C-PCM curvature of the free energy G_0 + Omega, including
/// the induced charges, moving tesserae and area-dependent widths. Use a
/// fresh, unembedded molecule and the cavity at this very geometry.
pub fn unrestricted_kohn_sham_excited_state_hessian_in_continuum(
    molecule: &mut Molecule,
    scf: &RksOptions,
    options: &ExactResponseOptions,
    spec: &str,
    root: usize,
    with_ir: bool,
    solvent: &ContinuumSolvation,
) -> Result<UnrestrictedExcitedStateHessianResult> {
    state_hessian(
        molecule,
        scf,
        options,
        spec,
        Target {
            first: root,
            count: 1,
        },
        with_ir,
        Some(solvent),
    )?
    .pop()
    .context("missing state Hessian")
}

/// Share the gas-phase and equilibrium response algebra. Reject a
/// solvent flag without a cavity, or a cavity without the response flag.
pub(super) fn state_hessian(
    molecule: &mut Molecule,
    scf: &RksOptions,
    options: &ExactResponseOptions,
    spec: &str,
    root: Target,
    with_ir: bool,
    solvent: Option<&ContinuumSolvation>,
) -> Result<Vec<UnrestrictedExcitedStateHessianResult>> {
    ensure!(
        options.solvent_response == solvent.map(|_| SolventResponse::Equilibrium),
        "provide a matching equilibrium C-PCM model for the state Hessian"
    );
    let start = Instant::now();
    ensure!(
        options.spin_channel == ExactSpinChannel::Unrestricted,
        "a UKS Hessian needs spin-conserving unrestricted response"
    );
    check_excited_state_hessian(molecule, scf, options, spec)?;
    let (settings, opts, budget) = response_settings(scf, options)?;
    opts.validate_gradient_solver()?;
    let coupled = opts.response_mode == ExactResponseMode::Coupled;
    let (ks, mut solved) = excited_state_gradient_inner(
        molecule,
        &settings,
        &opts,
        spec,
        auxiliary(&opts),
        root,
        solvent,
    )?;
    let gradient_seconds = start.elapsed().as_secs_f64();
    let n = ks.overlap.nrows();
    let m =
        ks.alpha_electrons * (n - ks.alpha_electrons) + ks.beta_electrons * (n - ks.beta_electrons);
    let space = ResponseSpace {
        nao: n,
        rotations: m,
        spins: 2,
        grid_points: ks.grid_points,
        packed_ao: ks.packed_ao_electron_repulsion_integrals.is_some(),
        separated: ks.range_separation.is_some(),
    };
    let eri = PreparedIntegrals::prepare_for_range(
        molecule,
        ks.basis_representation,
        ks.packed_ao_electron_repulsion_integrals.as_ref(),
        &opts,
        ks.range_separation,
    )?;
    let scf_op = super::super::derivative_integrals::separate_reference(
        molecule,
        &settings,
        ks.packed_ao_electron_repulsion_integrals.as_ref(),
        &opts.integral_source,
        &eri,
        auxiliary(&opts),
    )?;
    let solvent_bytes = solvent
        .map(|s| Equilibrium::bytes(molecule, s))
        .transpose()?
        .unwrap_or(0);
    let other = fitted_bytes(solvent_bytes, &eri, scf_op.as_ref())?;
    let (reserve, matrix_free) =
        space.plan(3 * molecule.atom.len(), coupled, root, &opts, other)?;
    ensure!(
        budget.remaining_after(reserve) > 0,
        "insufficient memory for the state Hessian and reaction field"
    );
    let field = solvent
        .map(|s| Equilibrium::new(molecule, ks.basis_representation, s))
        .transpose()?;
    let (r, grid) = Pt2Grid::spin_state(molecule, &settings, &ks, spec, reserve, matrix_free)?;
    let ax = if ks.range_separation.is_some() {
        1.
    } else {
        ks.exact_exchange_fraction
    };
    // Retain every degenerate partner in the normalization constraint.
    // The pair probes are quadratic forms in precisely these MO frames.
    let probes = std::mem::take(&mut solved.probes);
    let mut states = Vec::with_capacity(probes.len() + 1);
    states.push(solved);
    states.extend(probes);
    let subspace = if root.count > 1 {
        let amplitudes = states
            .iter()
            .take(root.count)
            .map(|s| (s.plus.0.as_slice(), s.minus.0.as_slice()));
        Some(degenerate::Basis::new(amplitudes, root.count, coupled)?)
    } else {
        None
    };
    let op = Operators {
        subspace: subspace.as_ref(),
        matrix_free,
        maxiter: opts.davidson_max_iterations,
        solvent: field.as_ref(),
        grid: &grid,
        eri: &eri,
        scf: scf_op.as_ref(),
        triplet: false,
        ax,
    };
    let setup_seconds = start.elapsed().as_secs_f64() - gradient_seconds;
    let mut results = Vec::with_capacity(states.len());
    for (i, solved) in states.into_iter().enumerate() {
        let probe = Instant::now();
        ensure!(
            solved.plus.0.len() == 2 && solved.minus.0.len() == 2 && solved.relaxed.len() == 2,
            "missing spin amplitude or density"
        );
        let state = assembly::State::<UnrestrictedExcitedStateGradientResult, 2>::new(
            solved.gradient,
            [&solved.relaxed[0], &solved.relaxed[1]],
            [&solved.plus.0[0], &solved.plus.0[1]],
            [&solved.minus.0[0], &solved.minus.0[1]],
        );
        let mut result = assembly::assemble(
            molecule,
            &ks.overlap,
            state,
            &r,
            &op,
            assembly::integral_options(
                ks.basis_representation,
                ks.exact_exchange_fraction,
                ks.range_separation,
            ),
            coupled,
            budget,
            with_ir,
        )?;
        if i == 0 {
            result.timings.gradient_seconds = gradient_seconds;
            result.timings.setup_seconds += setup_seconds;
            result.timings.total_seconds = start.elapsed().as_secs_f64();
        } else {
            result.timings.total_seconds = probe.elapsed().as_secs_f64();
        }
        results.push(result);
    }
    Ok(results)
}
