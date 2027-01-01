//! Same-space defect correction on two XC quadratures, for the opt-in grid
//! experiment only. See Böhmer, Hemker and Stetter, Computing Suppl. 5,
//! 1–32 (1984), and Brandt, Math. Comput. 31, 333–390 (1977).
//! The AO space and Coulomb/exchange operators are common to both levels.
//! Only the integration of semilocal XC changes. Each inner SCF sees an
//! energy-consistent, fixed potential difference. The outer loop checks the
//! original Fock matrix at the returned density, never the inner residual.
use super::*;

/// A short trace of spin-summed densities permits a direct error measurement
/// against the independently certified parent density at the end of the run.
/// Keeping all iterates is for validation only. The update needs one density.
pub(super) struct History {
    densities: Vec<Mat>,
    accepted: bool,
    last: Option<(RestrictedScfResult<KohnShamBuild>, XcIntegrationResult)>,
    records: Vec<RksIteration>,
}

/// RMS change of the spin-summed AO density. This has the same normalization
/// as the restricted SCF density stopping test, including both triangles.
fn density_rms(a: &Mat, b: &Mat) -> f64 {
    let squares = a.iter().zip(b).map(|(x, y)| (x - y).powi(2)).sum::<f64>();
    (squares / a.len() as f64).sqrt()
}

/// Relative to a common AO basis, the Frobenius norm of the density difference
/// in orthonormal coordinates obeys ||S^(1/2) dD S^(1/2)||² = Tr[(dD S)^2].
/// The two factors are transposed in the elementwise contraction. Squaring
/// the entries of dD S directly would give a basis-dependent quantity.
fn metric_distance(a: &Mat, b: &Mat, overlap: &Mat) -> Result<f64> {
    let ds = (a - b).dot(overlap);
    let norm2 = ds.iter().zip(ds.t()).map(|(x, y)| x * y).sum::<f64>();
    ensure!(
        norm2.is_finite() && norm2 >= -1.0e-14,
        "invalid density distance"
    );
    Ok(norm2.max(0.0).sqrt())
}

/// Recalibrate on the current determinant until the parent tests pass or
/// twelve outer solves have been used. Keep the compact points and weights
/// fixed, including for the Tchakaloff rule built from the pilot. At D_k,
/// F_inner(D) = F_small(D) + V_parent(D_k) - V_small(D_k). At a fixed point
/// this agrees with F_parent. A fixed point is not guaranteed. A failed
/// outer test is reported explicitly, even if the final parent restart works.
pub(super) fn iterate(
    sys: &System<'_>,
    compact: &Quad,
    parent: &Quad,
    mut density: Mat,
    mut orbitals: Mat,
    mut correction: ReferenceDifference,
    timings: &mut RksTimings,
) -> Result<History> {
    let mut history = History {
        densities: Vec::new(),
        accepted: false,
        last: None,
        records: Vec::new(),
    };
    let mut previous: Option<f64> = None;
    for cycle in 1..=12 {
        let start = Instant::now();
        history.densities.push(density.clone());
        let s = sys.solve(
            compact,
            density,
            Some(&orbitals),
            None,
            Some(&correction),
            timings,
        )?;
        let fine = parent.integrate(&s, sys.occ)?;
        let energy = s.total_energy + (fine.xc_energy - s.final_build.method_data.xc_energy);
        let dv = &fine.xc_matrix - &s.final_build.method_data.xc_matrix;
        let (ov, rms) = diagnostics::stationarity(sys, &s, Some(&dv))?;
        let drms = density_rms(&s.density, history.densities.last().unwrap());
        let de = previous.map(|prior| (energy - prior).abs());
        ensure!(
            energy.is_finite() && drms.is_finite(),
            "invalid defect step"
        );
        history.accepted = rms < sys.opts.orbital_gradient_tolerance
            && drms < sys.opts.density_tolerance
            && de.is_some_and(|x| x < sys.opts.energy_tolerance);
        history.records.push(RksIteration {
            iteration: cycle,
            total_energy: energy,
            electronic_energy: energy - sys.enuc,
            xc_energy: fine.xc_energy,
            energy_change: de.unwrap_or(f64::INFINITY),
            density_rms: drms,
            commutator_rms: rms,
            integrated_electron_count: fine.integrated_electron_count,
        });
        let de_text = de.map_or_else(|| "na".to_string(), |x| format!("{x:.10e}"));
        eprintln!(
            "defect_cycle index={cycle} iterations={} parent_energy={energy:.14} parent_de={de_text} density_step={drms:.10e} ov={ov:.10e} rms={rms:.10e} accepted={} seconds={:.8}",
            s.iterations.len(), usize::from(history.accepted), start.elapsed().as_secs_f64()
        );
        if history.accepted || cycle == 12 {
            history.densities.push(s.density.clone());
            history.last = Some((s, fine));
            break;
        }
        // This integration intentionally uses the bare compact functional,
        // so the preceding affine correction cannot enter the new one twice.
        let small = compact.integrate(&s, sys.occ)?;
        correction = ReferenceDifference::new(&s.density, &fine, &small);
        density = s.density;
        orbitals = s.molecular_orbitals;
        previous = Some(energy);
    }
    Ok(history)
}

/// Consume a fully converged outer solution. Reuse its last J/K and its
/// independent parent XC build. No DIIS or density update takes place here.
/// Check the unshifted parent Aufbau subspace and canonicalize within the
/// occupied and virtual blocks, just as in run_restricted_scf. In particular,
/// do not use eigenvalues of the inner problem for the Pulay term.
pub(super) fn stationary(
    sys: System<'_>,
    parent: Quad,
    grid_options: MolecularGridOptions,
    history: History,
    timings: RksTimings,
) -> Result<(RksResult, RksOptions, PreparedRksGradient)> {
    ensure!(
        history.accepted,
        "parent SCF criteria failed, refusing a direct analytical force"
    );
    let (s, fine) = history.last.context("no parent solution")?;
    let b = s.final_build.method_data;
    let fock = &s.final_build.effective_matrix + &(&fine.xc_matrix - &b.xc_matrix);
    let (orbital_energies, molecular_orbitals) = crate::solver::restricted_scf::physical_orbitals(
        &LinAlg::new(Backend::Auto)?,
        &fock,
        &s.molecular_orbitals,
        sys.occ,
        sys.opts.density_tolerance,
    )?
    .context("parent Aufbau space differs, refusing a direct analytical force")?;
    let (grid, identity, fraction) = match parent {
        Quad::Pbe(q) => (q.into_grid(), FunctionalIdentity::gga(&Pbe), 0.),
        Quad::Pbe0(q) => (
            q.into_grid(),
            FunctionalIdentity::gga(&LibxcHybridGga::new("hyb_gga_xc_pbeh")?),
            0.25,
        ),
        Quad::Scan(q) => (q.into_grid(), FunctionalIdentity::mgga(&scan()?), 0.),
    };
    let opts = RksOptions {
        grid: grid_options,
        grid_response: true,
        ..sys.opts
    };
    let gradient_reference =
        GradientReference::new(sys.m, &opts, &grid, identity, fraction, None, None);
    let coulomb = b.coulomb.context("missing RI Coulomb term")?;
    let total_energy = history
        .records
        .last()
        .context("missing parent energy")?
        .total_energy;
    let result = RksResult {
        range_separation: None,
        gradient_reference,
        embedding: None,
        basis_representation: opts.basis_representation,
        converged: true,
        total_energy,
        electronic_energy: total_energy - sys.enuc,
        nuclear_repulsion_energy: sys.enuc,
        coulomb_energy: coulomb.energy,
        exact_exchange_fraction: fraction,
        exact_exchange_energy: b.two_electron_energy - coulomb.energy,
        xc_energy: fine.xc_energy,
        nonlocal_correlation_energy: b.nonlocal_correlation_energy,
        molecular_corrections: MolecularCorrectionResult::default(),
        occupied_orbitals: sys.occ,
        orbital_energies,
        molecular_orbitals,
        density: s.density,
        core_hamiltonian: sys.hcore,
        overlap: sys.overlap,
        coulomb_matrix: coulomb.matrix,
        xc_matrix: fine.xc_matrix,
        kohn_sham_matrix: fock,
        packed_ao_electron_repulsion_integrals: None,
        fitted_exchange_reference: None,
        iterations: history.records.len(),
        grid_points: grid.len(),
        integrated_electron_count: fine.integrated_electron_count,
        history: history.records,
        timings,
    };
    let prepared = PreparedRksGradient {
        provider: Some(sys.jk),
        grid,
    };
    Ok((result, opts, prepared))
}

/// Use the ordinary analytical derivative with its geometry, topology,
/// functional, fitted-reference and canonical residual checks. Normally
/// retain the provider and parent grid, like the cold production run.
/// Rebuilding them is a separate control for the cost and numerical result.
pub(super) fn direct_force(
    m: &mut Molecule,
    method: Method,
    result: RksResult,
    options: &RksOptions,
    prepared: PreparedRksGradient,
) -> Result<()> {
    use crate::correlation::dft::rks::gradient::{
        verified_grid_gga_gradient, verified_grid_mgga_gradient,
    };
    use crate::correlation::dft::rks::{
        restricted_kohn_sham_gga_gradient_from_result,
        restricted_kohn_sham_mgga_gradient_from_result,
    };
    let start = Instant::now();
    let rebuild = std::env::var("BEHEMOTH_GRID_REBUILD").as_deref() == Ok("1");
    let gradient = if rebuild {
        drop(prepared);
        match method {
            Method::Pbe => restricted_kohn_sham_gga_gradient_from_result(m, result, options, Pbe)?,
            Method::Pbe0 => restricted_kohn_sham_gga_gradient_from_result(
                m,
                result,
                options,
                LibxcHybridGga::new("hyb_gga_xc_pbeh")?,
            )?,
            Method::Scan => {
                restricted_kohn_sham_mgga_gradient_from_result(m, result, options, scan()?)?
            }
        }
    } else {
        match method {
            Method::Pbe => verified_grid_gga_gradient(m, result, options, Pbe, prepared)?,
            Method::Pbe0 => verified_grid_gga_gradient(
                m,
                result,
                options,
                LibxcHybridGga::new("hyb_gga_xc_pbeh")?,
                prepared,
            )?,
            Method::Scan => verified_grid_mgga_gradient(m, result, options, scan()?, prepared)?,
        }
    };
    eprintln!(
        "defect_finish accepted=1 iterations=0 route=direct rebuild={} gradient_seconds={:.8}",
        usize::from(rebuild),
        start.elapsed().as_secs_f64()
    );
    diagnostics::print_gradient(&gradient);
    Ok(())
}

/// Seed the production calculation, then compute its analytical derivative
/// after parent convergence. The stationary energy is independent of the
/// path taken to the root. This is not a derivative of a truncated solver.
/// Print a separate timer including the fresh integral and grid setup.
pub(super) fn finish(
    m: &mut Molecule,
    method: Method,
    grid: MolecularGridOptions,
    history: History,
) -> Result<()> {
    let start = Instant::now();
    let guess = history.densities.last().context("missing defect density")?;
    let result = diagnostics::analytical(m, method, grid, Some(guess.clone()))?;
    eprintln!(
        "defect_finish accepted={} iterations={} gradient_seconds={:.8}",
        usize::from(history.accepted),
        result.iterations,
        start.elapsed().as_secs_f64()
    );
    for (cycle, d) in history.densities.iter().enumerate() {
        let distance = metric_distance(d, &result.density, &result.overlap)?;
        eprintln!("defect_distance index={cycle} norm={distance:.10e}");
    }
    Ok(())
}

#[test]
fn charge_energy_compression_density_metric() {
    // A non-orthogonal, positive-definite metric and sign-indefinite dD.
    // dD S = [[0.5, 1], [2, 0.5]], so Tr[(dD S)^2] = 4.5.
    let s = ndarray::array![[2., 0.5], [0.5, 1.]];
    let a = ndarray::array![[1., 1.], [1., 1.]];
    let b = ndarray::array![[1., 0.], [0., 1.]];
    assert!((metric_distance(&a, &b, &s).unwrap() - 4.5_f64.sqrt()).abs() < 1e-14);
    assert_eq!(metric_distance(&a, &a, &s).unwrap(), 0.0);
}
