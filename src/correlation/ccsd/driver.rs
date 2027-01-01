//! Closed-shell CCSD entry points.

use std::time::Instant;

use anyhow::{bail, ensure, Context, Result};

use crate::hamiltonian::hartree_fock::RhfResult;

use super::amplitudes::solve_amplitudes;
use super::integrals::CcsdIntegrals;
use super::integrals_exact::{exact_integrals, ActiveWindow};
use super::integrals_factors::factor_integrals;
use crate::integrals::cholesky_eri::CholeskyFactors;
use super::ladder::PackedLadder;
use super::ladder_factor_direct::FactorLadder;
use super::options::{CcsdLadder, CcsdOptions, CcsdTriples};
use super::output::print_ccsd_result;
use super::result::CcsdResult;
use super::timings::CcsdTimings;
use super::{triples_occupied_fused, triples_virtual};

fn active_window(reference: &RhfResult, options: &CcsdOptions) -> Result<ActiveWindow> {
    let orbitals = reference.molecular_orbitals.ncols();
    let occupied = reference.occupied_orbitals;
    ensure!(reference.converged, "CCSD requires a converged Hartree-Fock reference");
    ensure!(reference.total_energy.is_finite(), "non-finite CCSD reference energy");
    ensure!(
        options.frozen_occupied_orbitals < occupied,
        "CCSD was asked to freeze {} of {occupied} occupied orbitals, which leaves nothing to correlate",
        options.frozen_occupied_orbitals
    );
    ensure!(
        options.frozen_virtual_orbitals < orbitals - occupied,
        "CCSD was asked to freeze {} of {} virtual orbitals, which leaves nothing to excite into",
        options.frozen_virtual_orbitals,
        orbitals - occupied
    );
    Ok(ActiveWindow {
        occupied: options.frozen_occupied_orbitals..occupied,
        virtuals: occupied..(orbitals - options.frozen_virtual_orbitals),
    })
}

/// Doubles held during the iterations: the stored integrals, about a dozen
/// `o^2 v^2` work arrays, the `o^3 v` t1-dressing product and the DIIS history.
fn required_memory_mb(window: &ActiveWindow, options: &CcsdOptions, ladder_doubles: usize) -> usize {
    let (o, v) = (window.nocc(), window.nvir());
    let nov = o * v;
    let diis = 2 * options.diis_depth * (nov + nov * (nov + 1) / 2);
    let doubles = CcsdIntegrals::stored_doubles_without_ladder(o, v)
        + ladder_doubles
        + 14 * nov * nov
        + 2 * o * o * nov
        + diis;
    doubles * 8 / 1_000_000 + 1
}

/// Doubles of the stored ladder of the exact path: the `V+-` pair matrices
/// plus the packed `(vv|vv)` of the transform they are built from.
fn exact_ladder_doubles(v: usize) -> usize {
    let pairs = v * (v + 1) / 2;
    PackedLadder::stored_doubles(v, None) + pairs * pairs
}

fn check_memory(window: &ActiveWindow, options: &CcsdOptions, ladder_doubles: usize) -> Result<()> {
    let needed = required_memory_mb(window, options, ladder_doubles);
    if needed > options.max_memory_mb {
        bail!(
            "in-core CCSD needs about {needed} MB for o = {}, v = {} (stored MO integrals, amplitudes, \
             DIIS history) but `memory` allows {} MB; raise `memory`, or use \
             CD-CCSD or RI-CCSD (`method = HF CD-CCSD(T)`), whose ladder can be rebuilt from the factors",
            window.nocc(),
            window.nvir(),
            options.max_memory_mb
        );
    }
    Ok(())
}

/// Closed-shell CCSD on the exact packed AO integrals of an RHF reference.
pub fn closed_shell_ccsd(reference: &RhfResult, options: &CcsdOptions) -> Result<CcsdResult> {
    options.validate()?;
    let total = Instant::now();
    let window = active_window(reference, options)?;
    if options.ladder == CcsdLadder::Direct {
        bail!("a factor-direct ladder needs Cholesky or RI integrals: use CD-CCSD or RI-CCSD (`method = HF RI-CCSD(T)`)");
    }
    check_memory(&window, options, exact_ladder_doubles(window.nvir()))?;
    let eris = reference.packed_ao_electron_repulsion_integrals.as_ref().context(
        "exact CCSD needs the packed AO integrals; this reference kept none (an RI-JK SCF), \
         use the Cholesky or RI CCSD integrals instead",
    )?;
    let clock = Instant::now();
    let ints = exact_integrals(&reference.molecular_orbitals, &reference.fock, eris, &window)?;
    let mut timings = CcsdTimings { integral_transform: clock.elapsed().as_secs_f64(), ..Default::default() };
    run(reference, ints, &window, "exact integrals".to_string(), options, &mut timings, total)
}

/// Closed-shell CCSD on three-index factors: Cholesky vectors of the AO
/// integrals or whitened RI factors (`ri_correlation_factors`).
pub fn closed_shell_ccsd_factors(
    reference: &RhfResult,
    factors: &CholeskyFactors,
    options: &CcsdOptions,
) -> Result<CcsdResult> {
    options.validate()?;
    let total = Instant::now();
    let window = active_window(reference, options)?;
    let v = window.nvir();
    let block_rows = FactorLadder::block_rows_for(v, options.max_memory_mb);
    let direct_doubles = FactorLadder::stored_doubles(v, factors.rank(), block_rows);
    let stored_rows = PackedLadder::factor_block_rows(v, options.max_memory_mb);
    let stored_doubles = PackedLadder::factor_build_doubles(v, stored_rows);
    let stored_fits = required_memory_mb(&window, options, stored_doubles) <= options.max_memory_mb;
    let direct = match options.ladder {
        CcsdLadder::Stored => false,
        CcsdLadder::Direct => true,
        CcsdLadder::Auto => !stored_fits,
    };
    if direct && options.verbosity > 0 {
        let stored_mb = stored_doubles * 8 / 1_000_000;
        println!(
            "  Ladder rebuilt from the factors every iteration ({}): the stored pair matrices \
             would need {stored_mb} MB. This costs about rank * v^4 extra flops per iteration; \
             `@ccsd ladder = stored` with a larger `memory` is faster.",
            if options.ladder == CcsdLadder::Direct { "@ccsd ladder = direct" } else { "automatic" }
        );
    }
    check_memory(&window, options, if direct { direct_doubles } else { stored_doubles })?;
    let clock = Instant::now();
    let ints = factor_integrals(
        &reference.molecular_orbitals,
        &reference.fock,
        factors,
        &window,
        direct,
        if direct { block_rows } else { stored_rows },
    )?;
    let mut timings = CcsdTimings { integral_transform: clock.elapsed().as_secs_f64(), ..Default::default() };
    let label = match &factors.auxiliary_basis {
        Some(name) => format!("RI integrals, {name}, {} fitting functions", factors.rank()),
        None => format!("Cholesky integrals, threshold {:.0e}, rank {}", factors.threshold, factors.rank()),
    };
    run(reference, ints, &window, label, options, &mut timings, total)
}

/// `E(T)` and its per-worker seconds, from the loop `options.triples` asks
/// for. Called after [`CcsdIntegrals::release_for_triples`], so only the blocks
/// (T) reads are held. `Auto` takes the occupied-triple loop when it fits
/// `max_memory_mb`, else the virtual-triple loop; if neither fits it stops
/// before allocating, with the two requirements, rather than running into the
/// operating system's OOM killer.
fn perturbative_triples(
    ints: &CcsdIntegrals,
    t1: &ndarray::Array2<f64>,
    t2: &ndarray::Array4<f64>,
    options: &CcsdOptions,
) -> Result<(f64, [f64; 3])> {
    let (o, v) = (ints.nocc, ints.nvir);
    let workers = rayon::current_num_threads();
    let to_mb = |doubles: usize| doubles * 8 / 1_000_000 + 1;
    // Held: the blocks (T) reads, t1 and t2.
    let held = CcsdIntegrals::held_for_triples(o, v) + o * v + o * o * v * v;
    let occupied_mb = to_mb(triples_occupied_fused::required_doubles(o, v, workers));
    let virtual_mb = to_mb(triples_virtual::required_doubles(o, v, workers));
    let held_mb = to_mb(held);
    let budget = options.max_memory_mb;
    let occupied_fits = held_mb + occupied_mb <= budget;
    let virtual_fits = held_mb + virtual_mb <= budget;
    let too_large = || {
        anyhow::anyhow!(
            "(T) does not fit `memory` = {budget} MB: {held_mb} MB of integrals and amplitudes are held, and \
             the occupied-triple loop needs {occupied_mb} MB more ({workers} workers), the virtual-triple loop \
             {virtual_mb} MB more; raise `memory` (or lower nproc, which shrinks the occupied loop)"
        )
    };
    let occupied = match options.triples {
        CcsdTriples::Occupied => {
            ensure!(
                occupied_fits,
                "the occupied-triple (T) loop needs {occupied_mb} MB on top of {held_mb} MB held, more than \
                 `memory` ({budget} MB) allows; raise `memory` or set `@ccsd triples = virtual`"
            );
            true
        }
        CcsdTriples::Virtual => {
            ensure!(virtual_fits, "{}", too_large());
            false
        }
        CcsdTriples::Auto if occupied_fits => true,
        CcsdTriples::Auto if virtual_fits => false,
        CcsdTriples::Auto => return Err(too_large()),
    };
    if options.verbosity > 0 {
        if occupied {
            println!("  (T) over occupied triples i >= j >= k, fused GEMMs ({occupied_mb} MB + {held_mb} MB held)");
        } else if options.triples == CcsdTriples::Auto {
            println!(
                "  (T) over virtual triples a >= b >= c ({virtual_mb} MB + {held_mb} MB held): the faster \
                 occupied-triple loop needs {occupied_mb} MB, more than `memory` leaves"
            );
        } else {
            println!("  (T) over virtual triples a >= b >= c (@ccsd triples = virtual, {virtual_mb} MB + {held_mb} MB held)");
        }
    }
    Ok(if occupied {
        triples_occupied_fused::triples_correction(ints, t1, t2)
    } else {
        triples_virtual::triples_correction(ints, t1, t2)
    })
}

/// Solve in the selected active window. For converged CCSD(T), validate
/// both spin copies of the restricted Fock diagonal before either triples
/// loop can divide by D. Check the sums in Eh before publishing the result.
/// The returned total continues to describe CCSD alone.
fn run(
    reference: &RhfResult,
    mut ints: CcsdIntegrals,
    window: &ActiveWindow,
    integrals: String,
    options: &CcsdOptions,
    timings: &mut CcsdTimings,
    total: Instant,
) -> Result<CcsdResult> {
    let solution = solve_amplitudes(&ints, options, timings)?;
    let total_energy = reference.total_energy + solution.energy;
    ensure!(
        total_energy.is_finite() && (reference.total_energy + solution.mp2_energy).is_finite(),
        "non-finite CCSD or MP2 total energy"
    );
    let (triples_correction, triples_diagnostics) = if options.perturbative_triples && solution.converged {
        let clock = Instant::now();
        let diagnostics = crate::correlation::TriplesDiagnostics::check(
            [ints.e_occ.as_slice(); 2],
            [ints.e_vir.as_slice(); 2],
        )?;
        ints.release_for_triples();
        let (correction, worker_seconds) = perturbative_triples(&ints, &solution.t1, &solution.t2, options)?;
        crate::correlation::triples::check_triples_energy(solution.energy, total_energy, correction)?;
        timings.triples = clock.elapsed().as_secs_f64();
        timings.triples_worker_seconds = worker_seconds;
        (Some(correction), Some(diagnostics))
    } else {
        (None, None)
    };
    timings.total = total.elapsed().as_secs_f64();
    let t1_norm_squared: f64 = solution.t1.iter().map(|t| t * t).sum();
    let result = CcsdResult {
        reference_energy: reference.total_energy,
        mp2_correlation_energy: solution.mp2_energy,
        correlation_energy: solution.energy,
        total_energy,
        triples_correction,
        triples_diagnostics,
        converged: solution.converged,
        amplitude_residual_norm: solution.amplitude_residual_norm,
        iterations: solution.iterations,
        t1_diagnostic: (t1_norm_squared / (2.0 * window.nocc() as f64)).sqrt(),
        t1: solution.t1,
        t2: solution.t2,
        frozen_occupied_orbitals: window.occupied.start,
        frozen_virtual_orbitals: reference.molecular_orbitals.ncols() - window.virtuals.end,
        active_occupied_orbitals: window.nocc(),
        active_virtual_orbitals: window.nvir(),
        integrals,
        timings: *timings,
    };
    if options.verbosity > 0 {
        print_ccsd_result(&result);
    }
    Ok(result)
}
