//! The UCCSD iterations: dressed residual, Jacobi step, DIIS.

use std::time::Instant;

use anyhow::{ensure, Result};

use super::amplitudes::Amplitudes;
use super::diis::Diis;
use super::options::UccsdOptions;
use super::reference::OpenShellReference;
use super::residual::{residual, Constants, ResidualTimes};
use super::residual_stored::residual_stored;
use super::result::{UccsdResult, UccsdTimings};
use super::triples::{unrestricted_triples, TriplesSettings, OUTPUT_CHUNK_DOUBLES};
use crate::integrals::cholesky_eri::CholeskyFactors;

/// Amplitude-sized arrays the iterations hold besides the DIIS history: the
/// amplitudes, the residual and its t2-sized intermediates, and the step,
/// error and extrapolated vectors. Measured on CH3OO/aug-cc-pVTZ (RI, factor
/// ladder, 82 MB per amplitude set): the peak beyond the held arrays and the
/// DIIS history was 341 MB above six copies, so ten.
pub(super) const ITERATION_WORK_COPIES: usize = 10;
/// The shortest DIIS history the memory planning will cut down to.
pub(super) const MIN_DIIS_DEPTH: usize = 3;

/// Doubles of one set of amplitudes (`t1` and the three `t2` spin blocks).
pub(super) fn amplitude_doubles(o: [usize; 2], v: [usize; 2]) -> usize {
    (0..2).map(|s| o[s] * v[s] + o[s] * o[s] * v[s] * v[s]).sum::<usize>() + o[0] * o[1] * v[0] * v[1]
}

/// Unrestricted CCSD on Cholesky or RI factors for a UHF or ROHF determinant.
///
/// The reference energy and all returned energies are in Eh. A converged
/// CCSD does not guarantee a finite (T) expansion. For a requested
/// correction the active Fock blocks are semicanonicalised separately
/// and a pole, a non-finite spin contribution or an overflowing sum
/// returns an error. The CCSD total always excludes the correction.
///
/// Each row tests Ω(T)/D at the orbitals and amplitudes giving that row's
/// energy. The correction and its energy change must be small, and a fresh
/// residual on the returned vector must also satisfy the same amplitude
/// threshold. Only accepted updates count against the iteration limit.
pub fn unrestricted_ccsd(reference: &OpenShellReference, factors: &CholeskyFactors, options: &UccsdOptions) -> Result<UccsdResult> {
    options.validate()?;
    ensure!(reference.converged, "UCCSD requires a converged {} reference", reference.label);
    ensure!(reference.total_energy.is_finite(), "non-finite UCCSD reference energy");
    if options.triples {
        // Keep invalid matrix elements out of the eigensolver itself.
        ensure!(
            reference.fock_ao.iter().chain(&reference.coefficients).flatten().all(|x| x.is_finite()),
            "UCCSD(T) needs finite reference Fock matrices and coefficients"
        );
    }
    let total = Instant::now();
    let frozen = options.frozen_occupied_orbitals;
    ensure!(
        frozen < reference.electrons[0].min(reference.electrons[1]).max(1),
        "UCCSD was asked to freeze {frozen} orbitals per spin, which leaves nothing to correlate"
    );
    let mut timings = UccsdTimings::default();
    // (T) needs semicanonical orbitals; the CCSD energy does not change.
    let clock = Instant::now();
    let semicanonical;
    let reference = if options.triples {
        semicanonical = reference.semicanonical(frozen)?;
        &semicanonical
    } else {
        reference
    };
    timings.semicanonical = clock.elapsed().as_secs_f64();
    let clock = Instant::now();
    let mut constants = Constants::new(reference, factors, frozen, options.max_memory_mb)?;
    timings.setup = clock.elapsed().as_secs_f64();
    let (o, v) = (constants.o(), constants.v());
    let coulomb = constants.compound_coulomb();
    let fock = &constants.fock_active;
    let integrals = match &factors.auxiliary_basis {
        Some(name) => format!("RI integrals, {name}, {} fitting functions", factors.rank()),
        None => format!("Cholesky integrals, threshold {:.0e}, rank {}", factors.threshold, factors.rank()),
    };
    if options.verbosity > 0 {
        println!();
        println!("  Unrestricted CCSD ({} reference, T1-dressed, {integrals})", reference.label);
        println!("    correlated orbitals     alpha {} occupied, {} virtual; beta {} occupied, {} virtual", o[0], v[0], o[1], v[1]);
        println!("    frozen core             {frozen} per spin");
        println!(
            "    residual                {}",
            match (constants.stored_ladder.is_some(), constants.rank_free) {
                (true, true) => "rank-free, on stored integral blocks (factor rank above 6x the orbitals)",
                (true, false) => "factor-based, stored ladder (factor rank at most 6x the orbitals)",
                _ => "factor-based, ladder rebuilt from the factors (integral blocks do not fit memory)",
            }
        );
        if options.triples {
            println!("    orbitals                semicanonical (for (T))");
        }
        println!();
        println!("  iter         E_corr / Eh            dE    max|Ω/D|     time/s");
    }

    let clock = Instant::now();
    // Use the effective active Fock diagonals after any semicanonical
    // rotations. The same values divide the MP2 guess and all Jacobi steps.
    let levels = [0, 1].map(|s| fock[s].diag().to_vec());
    crate::correlation::ccsd::check_amplitude_denominators(
        [&levels[0][..o[0]], &levels[1][..o[1]]],
        [&levels[0][o[0]..], &levels[1][o[1]..]],
    )?;
    let mut t = Amplitudes::mp2(&coulomb, fock);
    let mp2_energy = t.energy(&coulomb, fock);
    ensure!(mp2_energy.is_finite(), "non-finite UCCSD MP2 starting energy");
    timings.mp2 = clock.elapsed().as_secs_f64();
    let d1 = |s: usize, i: usize, a: usize| fock[s][[i, i]] - fock[s][[o[s] + a, o[s] + a]];
    let d2 = |s: usize, i: usize, r: usize, j: usize, a: usize, u: usize, b: usize| {
        fock[s][[i, i]] + fock[r][[j, j]] - fock[s][[o[s] + a, o[s] + a]] - fock[u][[o[u] + b, o[u] + b]]
    };

    // Memory of the iterations: everything held, the work arrays and a DIIS
    // history of 2 x depth amplitude vectors. Until 2026-11 there was no
    // check here (CH3OO/aug-cc-pVQZ peaked at 11.5 GB with memory = 9000; at
    // aug-cc-pVTZ with memory = 1500, at 2.5 GB). The history is shortened to
    // fit, down to `MIN_DIIS_DEPTH`; below that the run stops before iterating.
    let amplitudes = amplitude_doubles(o, v);
    let held = constants.held_doubles() + factors.vectors.len() + ITERATION_WORK_COPIES * amplitudes;
    // 15 % of `memory` stays unplanned: allocator overhead of the threaded
    // residual and short-lived temporaries (CH3OO/aug-cc-pVTZ ran 6 % above
    // the planned arrays with 10 %, inside an iteration).
    let budget = options.max_memory_mb * 1_000_000 / 8 * 85 / 100;
    let to_mb = |doubles: usize| doubles * 8 / 1_000_000 + 1;
    let fitting_depth = budget.saturating_sub(held) / (2 * amplitudes).max(1);
    let depth = options.diis_depth.min(fitting_depth);
    ensure!(
        depth >= MIN_DIIS_DEPTH.min(options.diis_depth),
        "UCCSD needs about {} MB ({} MB of factors, integral blocks and work arrays, {} MB per DIIS vector pair, \
         at least {MIN_DIIS_DEPTH} pairs, plus 15 % headroom) but `memory` allows {} MB; raise `memory`",
        to_mb(held + 2 * MIN_DIIS_DEPTH * amplitudes) * 100 / 85,
        to_mb(held),
        to_mb(2 * amplitudes),
        options.max_memory_mb
    );
    if options.verbosity > 0 && depth < options.diis_depth {
        println!(
            "  note: DIIS history shortened from {} to {depth} vectors to fit `memory` = {} MB ({} MB held, {} MB per vector pair)",
            options.diis_depth,
            options.max_memory_mb,
            to_mb(held),
            to_mb(2 * amplitudes)
        );
        println!();
    }
    let mut diis = Diis::new(depth);
    let mut energy = mp2_energy;
    let mut candidate = false;
    let mut iterations = 0;
    let mut delta = 0.0;
    let mut times = ResidualTimes::default();
    let mut started = Instant::now();
    let (converged, amplitude_residual_norm) = loop {
        let omega = match (&constants.stored_blocks, &constants.stored_ladder) {
            (Some(blocks), Some(ladder)) if constants.rank_free => residual_stored(&constants, blocks, ladder, &t, &mut times),
            _ => residual(&constants, &t, &mut times),
        };
        let clock = Instant::now();
        // Jacobi step t + Omega / D.
        let mut step = omega;
        for s in 0..2 {
            step.t1[s].indexed_iter_mut().for_each(|((i, a), x)| *x /= d1(s, i, a));
        }
        // Only i > j, a > b is packed. Repeated same-spin indices
        // have zero amplitude by antisymmetry, even at a formal pole.
        for (s, block) in [(0, &mut step.t2aa), (1, &mut step.t2bb)] {
            block.indexed_iter_mut().for_each(|((i, j, a, b), x)| {
                if i > j && a > b {
                    *x /= d2(s, i, s, j, a, s, b);
                }
            });
        }
        step.t2ab.indexed_iter_mut().for_each(|((i, j, a, b), x)| *x /= d2(0, i, 1, j, a, 1, b));
        let error = step.to_vector();
        // f64::max can discard a NaN and leave a spuriously small norm.
        ensure!(
            error.iter().all(|x| x.is_finite()),
            "non-finite UCCSD residual at iteration {iterations}"
        );
        let largest = error.iter().fold(0.0f64, |m, x| m.max(x.abs()));
        timings.diis_and_energy += clock.elapsed().as_secs_f64();
        if options.verbosity > 0 {
            let de = if iterations == 0 { "(MP2)".to_owned() } else { format!("{delta:.3e}") };
            println!(
                "  {iterations:>4}   {energy:>18.12}   {de:>10}   {largest:>9.3e}   {:>8.3}",
                started.elapsed().as_secs_f64()
            );
        }
        let verified = candidate && largest < options.amplitude_threshold;
        if verified || iterations == options.max_iterations {
            break (verified, largest);
        }

        // If a DIIS trial failed verification this is already the new
        // residual. No extra storage or repeat solve is needed to continue.
        iterations += 1;
        started = Instant::now();
        let mut next = t.to_vector();
        next.iter_mut().zip(&error).for_each(|(x, d)| *x += d);
        ensure!(next.iter().all(|x| x.is_finite()), "non-finite UCCSD trial in iteration {iterations}");
        let mixed = diis.extrapolate(next, error);
        ensure!(mixed.iter().all(|x| x.is_finite()), "non-finite UCCSD amplitudes in iteration {iterations}");
        t = t.from_vector(&mixed);
        let new_energy = t.energy(&coulomb, fock);
        timings.diis_and_energy += started.elapsed().as_secs_f64();
        delta = new_energy - energy;
        ensure!(
            new_energy.is_finite() && delta.is_finite(),
            "non-finite UCCSD energy or change in iteration {iterations}"
        );
        energy = new_energy;
        candidate = delta.abs() < options.energy_threshold && largest < options.amplitude_threshold;
    };
    timings.dressing = times.dressing;
    timings.singles_and_fock = times.singles_and_fock;
    timings.hole_hole = times.hole_hole;
    timings.ladder = times.ladder;
    timings.rings = times.rings;
    timings.iterations = iterations;

    let total_energy = reference.total_energy + energy;
    ensure!(total_energy.is_finite(), "non-finite UCCSD total energy");
    let triples = if options.triples && converged {
        // The ladder and the DIIS history are not needed any more; their
        // memory goes to (T).
        constants.stored_ladder = None;
        drop(diis);
        if options.verbosity > 0 {
            println!();
            println!("  Perturbative triples (T), semicanonical orbitals");
            println!("    spin case            occupied triples        E / Eh            wall");
        }
        let settings = TriplesSettings { workers: rayon::current_num_threads(), batch: 0, chunk: OUTPUT_CHUNK_DOUBLES, verbosity: options.verbosity };
        let correction = unrestricted_triples(&constants, &t, settings)?;
        crate::correlation::triples::check_triples_energy(energy, total_energy, correction.energy)?;
        if options.verbosity > 0 {
            correction.diagnostics.report();
            println!(
                "    {:<20} {:>16}   {:>16.12}   {:>8.1} s",
                "E(T)",
                correction.triples.iter().sum::<usize>(),
                correction.energy,
                correction.setup + correction.same_spin + correction.mixed_spin
            );
            println!(
                "    occupied batches        {} alpha, {} beta, of up to {} orbitals ({} MB beyond the CCSD's arrays)",
                correction.batches[0], correction.batches[1], correction.batch_orbitals, correction.memory_mb
            );
        }
        Some(correction)
    } else {
        None
    };
    timings.total = total.elapsed().as_secs_f64();
    Ok(UccsdResult {
        reference_label: reference.label,
        reference_energy: reference.total_energy,
        mp2_correlation_energy: mp2_energy,
        correlation_energy: energy,
        total_energy,
        converged,
        amplitude_residual_norm,
        iterations,
        active_occupied: o,
        active_virtual: v,
        frozen_occupied: frozen,
        integrals,
        timings,
        triples,
    })
}
