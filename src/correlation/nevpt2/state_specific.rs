//! SC-NEVPT2 for the lowest roots of a state average, each in its own
//! canonical orbitals.
//!
//! A state average often carries more roots than are wanted at second order
//! -- extra roots keep the orbital optimisation from flipping -- so
//! `options.roots` names how many of the lowest are corrected (default 1).
//! Each root gets the inactive and virtual orbitals of its own Fock matrix
//! ([`super::root_orbitals`]); `OrbitalEnergyReference::StateAveraged` uses
//! the average density for all of them instead. Everything integral-dependent
//! comes from the three-index factors, so a four-index array is never needed.

use std::time::Instant;

use anyhow::{ensure, Result};
use ndarray::Array2;

use super::driver::{decompose, evaluate_root, root_tensors, OrbitalSpaces};
use super::options::{NevptOptions, OrbitalEnergyReference};
use super::result::{NevptResult, NevptTimings};
use super::root_orbitals::RootCanonicaliser;
use crate::correlation::casscf::CasscfResult;
use crate::hamiltonian::hartree_fock::RhfResult;
use crate::integrals::cholesky_eri::CholeskyFactors;
use crate::molecule_integrals::PackedAoEri;

const HARTREE_TO_EV: f64 = 27.211_386_245_988;

/// [`sc_nevpt2_roots`] with the factors decomposed here, to `options.factors`.
pub fn sc_nevpt2_roots_from_eris(
    reference: &RhfResult,
    casscf: &CasscfResult,
    ao_eris: &PackedAoEri,
    options: &NevptOptions,
) -> Result<Vec<NevptResult>> {
    let start = Instant::now();
    let cholesky = decompose(ao_eris, options)?;
    let seconds = start.elapsed().as_secs_f64();
    let mut results = sc_nevpt2_roots(reference, casscf, &cholesky, options)?;
    if let Some(first) = results.first_mut() {
        first.timings.factor_seconds += seconds;
        first.timings.wall_seconds += seconds;
    }
    Ok(results)
}

/// SC-NEVPT2 for the `options.roots` lowest roots of `casscf`.
pub fn sc_nevpt2_roots(
    reference: &RhfResult,
    casscf: &CasscfResult,
    cholesky: &CholeskyFactors,
    options: &NevptOptions,
) -> Result<Vec<NevptResult>> {
    options.validate_pc()?;
    ensure!(casscf.ci_blocks.is_empty(), "SC-NEVPT2 on multi-spin state averages is not implemented");
    let n_states = casscf.state_energies.len();
    ensure!(
        options.roots >= 1 && options.roots <= n_states,
        "@nevpt2 roots = {} but the CASSCF has {n_states} state(s)",
        options.roots
    );
    ensure!(casscf.ci_vectors.ncols() >= options.roots, "the CASSCF kept {} CI vector(s)", casscf.ci_vectors.ncols());
    let spaces = OrbitalSpaces::of(casscf, options.frozen_core)?;

    let shared = Instant::now();
    let canonicaliser = RootCanonicaliser::new(
        reference,
        cholesky,
        &casscf.molecular_orbitals,
        &spaces.inactive,
        &spaces.active,
        &spaces.virtuals,
        options.casscf_frozen_core,
        options.fix_degenerate_orbitals,
    )?;
    let averaged = match options.orbital_energies {
        OrbitalEnergyReference::StateAveraged => Some(canonicaliser.canonicalise(&casscf.rdms.one_particle)?),
        OrbitalEnergyReference::StateSpecific => None,
    };
    let shared_seconds = shared.elapsed().as_secs_f64();

    if options.verbosity > 0 {
        println!();
        println!(
            "{} on the lowest {} of {n_states} root(s), {} orbital energies",
            options.variant.label(),
            options.roots,
            match options.orbital_energies {
                OrbitalEnergyReference::StateSpecific => "state-specific (each root's own Fock matrix)",
                OrbitalEnergyReference::StateAveraged => "state-averaged",
            }
        );
        if options.roots < n_states {
            println!(
                "  NOTE: @nevpt2 roots = {}: the other {} root(s) of the state average are not corrected; @nevpt2 roots = N corrects the N lowest.",
                options.roots,
                n_states - options.roots
            );
        }
    }

    let n_act = spaces.active.len();
    let mut results = Vec::with_capacity(options.roots);
    for root in 0..options.roots {
        let wall = Instant::now();
        let mut timings = NevptTimings::default();
        let tensors = root_tensors(casscf, root, &spaces, options, &mut timings)?;
        let start = Instant::now();
        let canonical = match &averaged {
            Some(orbitals) => orbitals.clone(),
            None => canonicaliser.canonicalise(&Array2::from_shape_vec((n_act, n_act), tensors.gamma.clone())?)?,
        };
        timings.canonicalisation_seconds = start.elapsed().as_secs_f64();
        if options.verbosity > 0 && canonical.degenerate_rotated > 0 && averaged.is_none() {
            println!("  root {root}: {} degenerate inactive/virtual orbitals put in the fixed convention", canonical.degenerate_rotated);
        }
        let (result, _) = evaluate_root(
            casscf,
            &spaces,
            root,
            &[],
            &canonical.orbitals,
            canonical.energies,
            canonical.inactive_fock,
            cholesky,
            tensors,
            options,
            timings,
            wall,
        )?;
        results.push(result);
    }
    if let Some(first) = results.first_mut() {
        first.timings.canonicalisation_seconds += shared_seconds;
        first.timings.wall_seconds += shared_seconds;
    }
    if options.verbosity > 0 {
        print_summary(&results, options.variant.label());
    }
    Ok(results)
}

fn print_summary(results: &[NevptResult], label: &str) {
    let Some(lowest) = results.first() else { return };
    println!();
    println!("{label} summary");
    println!("  root      E(CASSCF)/Eh          E(2)/Eh          E(total)/Eh   dE(CASSCF)/eV  dE(NEVPT2)/eV    wall/s");
    for r in results {
        println!(
            "  {:4}  {:16.10}  {:15.10}  {:19.10}  {:13.4}  {:13.4}  {:8.2}",
            r.root,
            r.reference_energy,
            r.correlation_energy,
            r.total_energy,
            (r.reference_energy - lowest.reference_energy) * HARTREE_TO_EV,
            (r.total_energy - lowest.total_energy) * HARTREE_TO_EV,
            r.timings.wall_seconds
        );
    }
    let wall: f64 = results.iter().map(|r| r.timings.wall_seconds).sum();
    println!("  {} root(s), {:.2} s in all", results.len(), wall);
}
