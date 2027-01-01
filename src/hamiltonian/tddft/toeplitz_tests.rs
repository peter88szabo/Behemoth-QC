//! Optional diagnostic for PBE0/def2-SVP. All matrix-free residuals use the
//! original molecular operator. A Toeplitz approximation is allowed only as a
//! preconditioner in this test. No production calculation selects it.

use super::super::coupled_operator::{CoupledOperator, RestrictedAoCoupledOperator};
use super::super::integral_source::{PreparedIntegrals, ResponseIntegralSource};
use super::super::rhf::occupied_virtual_dipoles;
use super::super::stratmann::{
    solve_stratmann, solve_stratmann_with_filter, CoupledSolution, StratmannOptions,
};
use super::super::{ExactReferenceMethod, ExactResponseMode, ExactSpinChannel};
use super::{fitted, grid_options, response_options, AUXILIARY, WATER};
use crate::correlation::dft::functionals::LibxcHybridGga;
use crate::correlation::dft::{DftTwoElectronMode, MolecularGrid, PreparedGgaXcIntegrator};
use crate::correlation::rijk::RiJkOptions;
use crate::integrals::ri_auxiliary_basis::RiAuxiliaryBasis;
use crate::integrals::ri_j::packed_density;
use crate::integrals::ri_three_center::build_ri_coulomb_integrals;
use crate::molecule::Molecule;
use crate::numeric::linalg::{Backend, LinAlg};
use crate::numeric::toeplitz::solve_real_in_place;
use anyhow::{ensure, Result};
use ndarray::{Array1, Array2, Axis};
use std::time::Instant;

const WIDTH: usize = 8;
const SPEC: &str = "hyb_gga_xc_pbeh";

/// For each positive principal block H of D^(-1/2) M D^(-1/2) average
/// its k-th upper diagonal, dividing by block width at every lag. The
/// resulting Toeplitz symbol is the mean of v* H v / width, v_j=exp(ijθ),
/// hence positive. Extend missing lags by zero. Padding is ONLY for the
/// preconditioner. No equation in the molecular operator is padded.
fn projection(n: usize, blocks: &[Array2<f64>]) -> Vec<f64> {
    let mut row = vec![0.; (n - 1).next_power_of_two() + 1];
    for h in blocks {
        for ((i, j), &v) in h.indexed_iter() {
            if j >= i {
                row[j - i] += v / (blocks.len() * h.nrows()) as f64;
            }
        }
    }
    row
}

/// Apply D^(-1/2) P^T T^(-1) P D^(-1/2), P the zero extension into a
/// supported solver dimension. With no T this is ordinary diagonal scaling.
fn precondition(b: &Array1<f64>, scale: &Array1<f64>, row: Option<&[f64]>) -> Result<Array1<f64>> {
    if let Some(t) = row {
        let mut x = vec![0.; t.len()];
        for i in 0..b.len() {
            x[i] = b[i] * scale[i];
        }
        solve_real_in_place(t, &mut x)?;
        Ok(Array1::from_shape_fn(b.len(), |i| x[i] * scale[i]))
    } else {
        Ok(b * scale * scale)
    }
}

/// Evaluate the true residual for an attempted one-shot inverse on S or
/// the auxiliary metric V. No trial result enters an energy or gradient.
fn metric_probe(name: &str, a: &Array2<f64>, b: &Array1<f64>) -> Result<()> {
    let start = Instant::now();
    let w = a.diag().mapv(|v| 1. / v.sqrt());
    let h = Array2::from_shape_fn(a.dim(), |(i, j)| a[(i, j)] * w[i] * w[j]);
    let (lo, hi) = (0..a.nrows() - 1)
        .map(|i| h[(i, i + 1)])
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), value| {
            (lo.min(value), hi.max(value))
        });
    let t = projection(a.nrows(), &[h]);
    let setup = start.elapsed().as_secs_f64();
    let x = precondition(b, &w, Some(&t))?;
    let r = a.dot(&x) - b;
    let residual = (r.dot(&r) / b.dot(b)).sqrt();
    eprintln!(
        "metric {name} n={} scaled_lag1_min={lo:e} max={hi:e} trial_residual={residual:e} setup_s={setup:.6}",
        a.nrows()
    );
    ensure!(hi - lo > 1e-3, "unexpectedly uniform fixture");
    // Cholesky is a timing control for these full-rank fixtures. Never
    // replace Behemoth's normal rank and derivative safeguards on RI data.
    let la = LinAlg::new(Backend::Auto)?;
    let start = Instant::now();
    let lower = la.cholesky_lower(a)?;
    let factor = start.elapsed().as_secs_f64();
    let start = Instant::now();
    let y = la.solve_cholesky_vector(&lower, b)?;
    let cached = start.elapsed().as_secs_f64();
    let delta = a.dot(&y) - b;
    let check = (delta.dot(&delta) / b.dot(b)).sqrt();
    eprintln!("metric {name} factor_s={factor:.6} cached_s={cached:.6} residual={check:e}");
    ensure!(check < 1e-8, "metric control failed");
    for row in [None, Some(t.as_slice())] {
        let (_, converged) = solve_pcg(name, b, &w, row, 256, |x| Ok(a.dot(x)))?;
        if !converged {
            eprintln!(
                "metric {name} toeplitz={} missed the 256-step target",
                row.is_some()
            );
        }
    }
    Ok(())
}

/// Compare PBE0 singlet A+B and A-B at the two ends of the occupied-major
/// order. Sixteen columns suffice to disprove constant diagonals. Retain
/// the two gap-scaled A+B submatrices to construct the trial preconditioner.
fn response_probe(op: &dyn CoupledOperator) -> Result<Vec<f64>> {
    let n = op.dimension();
    let probe = |offset: usize| {
        let mut unit = Array2::zeros((n, WIDTH));
        for i in 0..WIDTH {
            unit[(offset + i, i)] = 1.;
        }
        op.apply_block(&unit)
    };
    let first = probe(0)?;
    let last = probe(n - WIDTH)?;
    for (name, a, b) in [
        ("A+B", &first.plus, &last.plus),
        ("A-B", &first.minus, &last.minus),
    ] {
        let diagonal = (a[(0, 0)] - b[(n - 1, WIDTH - 1)]).abs();
        let mut defect = 0.0_f64;
        for i in 0..WIDTH {
            for j in i + 1..WIDTH {
                let p = n - WIDTH + i;
                let q = n - WIDTH + j;
                let left = a[(i, j)] / (a[(i, i)] * a[(j, j)]).sqrt();
                let right = b[(p, j)] / (b[(p, i)] * b[(q, j)]).sqrt();
                defect = defect.max((left - right).abs());
            }
        }
        eprintln!("response {name} n={n} diagonal_delta_Eh={diagonal:e} scaled_defect={defect:e}");
        ensure!(
            diagonal > 1e-3 && defect > 1e-7,
            "inspect the response symmetry"
        );
    }
    let block = |m: &Array2<f64>, off: usize| {
        Array2::from_shape_fn((WIDTH, WIDTH), |(i, j)| {
            m[(off + i, j)] / (op.gaps()[off + i] * op.gaps()[off + j]).sqrt()
        })
    };
    Ok(projection(
        n,
        &[block(&first.plus, 0), block(&last.plus, n - WIDTH)],
    ))
}

/// Paired PCG experiment with identical zero start, right side and relative
/// stopping rule. Always recompute the true residual, including when a
/// metric probe reaches its iteration cap. Capped iterates are diagnostic
/// only and never enter an energy, derivative or excited-state calculation.
fn solve_pcg(
    name: &str,
    b: &Array1<f64>,
    scale: &Array1<f64>,
    row: Option<&[f64]>,
    limit: usize,
    apply: impl Fn(&Array1<f64>) -> Result<Array1<f64>>,
) -> Result<(Array1<f64>, bool)> {
    let clock = Instant::now();
    let mut x = Array1::zeros(b.len());
    let mut r = b.to_owned();
    let mut p = precondition(&r, scale, row)?;
    let mut rho = r.dot(&p);
    let b2 = b.dot(b);
    for iter in 1..=limit {
        let ap = apply(&p)?;
        let curvature = p.dot(&ap);
        ensure!(rho > 0. && curvature > 0., "nonpositive PCG curvature");
        let alpha = rho / curvature;
        x.scaled_add(alpha, &p);
        r.scaled_add(-alpha, &ap);
        if r.dot(&r) <= 1e-16 * b2 || iter == limit {
            let time = clock.elapsed().as_secs_f64();
            let check = apply(&x)? - b;
            let residual = (check.dot(&check) / b2).sqrt();
            eprintln!(
                "pcg {name} toeplitz={} iterations={iter} time_s={time:.6} true_residual={residual:e}",
                row.is_some()
            );
            return Ok((x, residual <= 1.0e-8));
        }
        let z = precondition(&r, scale, row)?;
        let next = r.dot(&z);
        p *= next / rho;
        p += &z;
        rho = next;
    }
    anyhow::bail!("empty iteration budget")
}

/// Solve the static singlet (A+B) equation with an x-dipole source.
/// A separate matrix-free product verifies the converged response.
fn pcg(op: &dyn CoupledOperator, b: &Array1<f64>, row: Option<&[f64]>) -> Result<Array1<f64>> {
    let scale = op.gaps().mapv(|d| d.sqrt().recip());
    let (x, converged) = solve_pcg("A+B", b, &scale, row, 90, |x| {
        let trial = x.view().insert_axis(Axis(1)).to_owned();
        Ok(op.apply_block(&trial)?.plus.column(0).to_owned())
    })?;
    ensure!(converged, "static response did not converge");
    Ok(x)
}

/// Time the lowest coupled singlet using the actual matrix-free eigensolver.
/// Apply P^T T^-1 P to a batch of gap-corrected Davidson trial vectors
/// (both X+Y and X-Y). The baseline retains the usual gap correction.
/// No approximate product is used in the eigenproblem or convergence test.
fn singlet(op: &dyn CoupledOperator, row: Option<&[f64]>) -> Result<CoupledSolution> {
    let options = StratmannOptions::default();
    let start = Instant::now();
    let solution = if let Some(t) = row {
        solve_stratmann_with_filter(op, 1, &options, None, |cols| {
            let mut work = vec![0.; t.len() * cols.len()];
            for (x, v) in work.chunks_exact_mut(t.len()).zip(cols.iter()) {
                for (target, value) in x.iter_mut().zip(v) {
                    *target = *value;
                }
            }
            solve_real_in_place(t, &mut work)?;
            for (x, v) in work.chunks_exact(t.len()).zip(cols) {
                for (target, value) in v.iter_mut().zip(x) {
                    *target = *value;
                }
            }
            Ok(())
        })?
    } else {
        solve_stratmann(op, 1, &options)?
    };
    let seconds = start.elapsed().as_secs_f64();
    eprintln!(
        "singlet toeplitz={} iterations={} time_s={seconds:.6} omega_Eh={:.12} residual={:e}",
        row.is_some(),
        solution.iterations,
        solution.excitation_energies[0],
        solution.maximum_residual
    );
    ensure!(
        solution.maximum_residual <= options.tolerance,
        "unconverged singlet"
    );
    Ok(solution)
}

/// Guard against root changes, including nearly degenerate roots with
/// similar energies. The absolute cosine is invariant under a phase flip.
fn check_singlet(reference: &CoupledSolution, trial: &CoupledSolution) -> Result<()> {
    let delta = (reference.excitation_energies[0] - trial.excitation_energies[0]).abs();
    let mut min_overlap = 1.0_f64;
    for (a, b) in [
        (&reference.x_plus_y, &trial.x_plus_y),
        (&reference.x_minus_y, &trial.x_minus_y),
    ] {
        let u = a.column(0);
        let v = b.column(0);
        let cosine = u.dot(&v).abs() / (u.dot(&u) * v.dot(&v)).sqrt();
        ensure!(cosine.is_finite(), "invalid response vector");
        min_overlap = min_overlap.min(cosine);
    }
    eprintln!("singlet_delta_Eh={delta:e} min_overlap={min_overlap:.12}");
    ensure!(
        delta < 1e-7 && min_overlap > 0.99999,
        "different lowest singlets"
    );
    Ok(())
}

/// Read the Linux peak resident set at the end of energy plus gradient,
/// before constructing response probes. Timings are process wall seconds.
fn peak_kib() -> usize {
    std::fs::read_to_string("/proc/self/status")
        .unwrap_or_default()
        .lines()
        .find_map(|line| {
            line.strip_prefix("VmHWM:")?
                .split_whitespace()
                .next()?
                .parse()
                .ok()
        })
        .unwrap_or_default()
}

/// Compare both integral routes at one fixed geometry. For the timing
/// jobs the ordinary analytical gradient supplies the orbitals, overlap
/// and density. A real occupied-virtual x dipole drives the static solve.
fn probe(xyz: &str, fit: bool, timed: bool) -> Result<()> {
    let mut mol = Molecule::new(xyz).charge(0).multi(1).basis("def2-svp");
    let mode = if fit {
        DftTwoElectronMode::Rijk(RiJkOptions {
            auxiliary_basis_name: AUXILIARY.into(),
        })
    } else {
        DftTwoElectronMode::Exact
    };
    let mut opts = grid_options(mode);
    opts.max_memory_mb = 16000;
    let rep = opts.basis_representation;
    let rks = if timed {
        let start = Instant::now();
        let g = mol.density_functional_closed_shell_libxc_gradient(&opts, SPEC)?;
        let wall = start.elapsed().as_secs_f64();
        eprintln!("gradient fit={fit} n={} scf_iterations={} energy_Eh={:.12} max_gradient={:.10e} scf_s={:.5} gradient_s={:.5} wall_s={wall:.5} peak_KiB={}",
            g.rks.overlap.nrows(), g.rks.iterations, g.rks.total_energy, g.maximum_component(), g.rks.timings.total_seconds, g.gradient_seconds, peak_kib());
        let s = &g.rks.timings;
        eprintln!("profile eri_s={:.6} jk_s={:.6} xc_fused_s={:.6} diagonalize_s={:.6} diis_s={:.6} grad_jk_s={:.6} grad_xc_s={:.6}",
            s.ao_eri_build_seconds, s.exact_exchange_build_seconds, s.fused_xc_seconds, s.fock_diagonalization_seconds,
            s.scf_acceleration_seconds, g.two_electron_gradient_seconds, g.xc_gradient_seconds);
        if let Some(t) = &g.rijk_gradient_timings {
            eprintln!("gradient_fit n={} rank={} projection_s={:.6} metric_s={:.6} three_center_deriv_s={:.6}",
            t.auxiliary_functions,t.metric_rank,t.projection_seconds,t.metric_solve_seconds,t.three_center_derivative_seconds);
        }
        g.rks
    } else {
        mol.density_functional_closed_shell_libxc(&opts, SPEC)?
    };
    ensure!(rks.converged, "unconverged PBE0");
    let homo = rks.molecular_orbitals.column(rks.occupied_orbitals - 1);
    metric_probe("S", &rks.overlap, &rks.kohn_sham_matrix.dot(&homo))?;
    if fit {
        let aux = RiAuxiliaryBasis::load_coulomb_exchange(&mol, AUXILIARY, rep)?;
        let ints = build_ri_coulomb_integrals(&mol, &aux, rep)?;
        let q = ints
            .three_center
            .pair_matrix()
            .t()
            .dot(&Array1::from(packed_density(&rks.density)));
        metric_probe("V", &ints.metric, &q)?;
    }
    let source = if fit {
        fitted()
    } else {
        ResponseIntegralSource::Exact
    };
    let mut response = response_options(ExactResponseMode::Coupled, source);
    response.max_memory_mb = opts.max_memory_mb;
    let dip = occupied_virtual_dipoles(
        &mut mol,
        rep,
        &rks.molecular_orbitals,
        rks.occupied_orbitals,
    )?;
    let b = Array1::from_iter(dip[0].iter().copied());
    let ints = PreparedIntegrals::prepare(
        &mol,
        rep,
        rks.packed_ao_electron_repulsion_integrals.as_ref(),
        &response,
    )?;
    let grid = MolecularGrid::build(&mol, &opts.grid)?;
    let integrator = PreparedGgaXcIntegrator::new_for_response(
        &mol,
        rep,
        grid,
        LibxcHybridGga::new_for_scf(SPEC)?,
        response.max_memory_mb,
        rks.overlap.nrows(),
    )?;
    let xc = integrator.prepare_restricted_kernel_action(&rks.density)?;
    let op = RestrictedAoCoupledOperator::new(
        ExactReferenceMethod::HybridGga,
        &rks.orbital_energies,
        rks.occupied_orbitals,
        &rks.molecular_orbitals,
        &ints,
        ExactSpinChannel::Singlet,
        rks.exact_exchange_fraction,
        |directions: &[Array2<f64>]| xc.apply_block(directions),
    )?;
    let start = Instant::now();
    let t = response_probe(&op)?;
    eprintln!(
        "probe_s={:.6} toeplitz_order={}",
        start.elapsed().as_secs_f64(),
        t.len()
    );
    let reference = pcg(&op, &b, None)?;
    let trial = pcg(&op, &b, Some(&t))?;
    let diff = &trial - &reference;
    let delta = (diff.dot(&diff) / reference.dot(&reference)).sqrt();
    eprintln!("pcg_solution_relative_difference={delta:e}");
    ensure!(delta < 1e-6, "inconsistent PCG solutions");
    let plain = singlet(&op, None)?;
    let filtered = singlet(&op, Some(&t))?;
    check_singlet(&plain, &filtered)
}

/// Small fixture for the scaled-matrix witnesses and true-residual checks.
#[test]
fn molecular_rijk_and_matrix_free_response() -> Result<()> {
    probe(WATER, true, false)
}

/// One case per process so peak RSS is specific to its molecule and fit.
/// The original fixed conformers are committed in the December timing data.
#[test]
#[ignore = "opt-in molecular timings, see the performance report"]
fn amino_acid_probe() -> Result<()> {
    let name = std::env::var("BEHEMOTH_GRID_XYZ")?;
    let xyz = std::fs::read_to_string(&name)?;
    let fit = match std::env::var("BEHEMOTH_TEST_JK")?.as_str() {
        "RIJK" => true,
        "NoRIJK" => false,
        _ => anyhow::bail!("choose RIJK or NoRIJK"),
    };
    eprintln!("molecule={name}, RIJK={fit}");
    probe(&xyz, fit, true)
}
