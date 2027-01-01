//! RI-JK pre-convergence for integral-direct Hartree-Fock.
//!
//! An integral-direct SCF recomputes the screened four-centre integrals in
//! every iteration, which makes each iteration expensive. When a run is going
//! to be direct, the drivers first converge the same Hartree-Fock problem with
//! RI-JK (density-fitted Coulomb and exchange, `def2-universal-jkfit`), which is
//! cheap, and start the exact direct SCF from that density. The fitting error
//! in the density is small, so the exact SCF needs only a few iterations and
//! converges to the exact four-centre solution: the RI-JK run only supplies the
//! starting point. Psi4 does the same for its direct SCF (`DF_SCF_GUESS`).

use std::time::Instant;

use crate::solver::fock_build_report::{FockBuild, RijkInDirect};
use crate::correlation::rijk::RiJkOptions;
use crate::molecule::Molecule;
use crate::numeric::memory::{packed_eri_bytes, MemoryBudget};

use super::super::options::{
    HartreeFockTwoElectronMode, RhfEriAlgorithm, RhfOptions, RhfScfAccelerator,
};

/// True when an exact Hartree-Fock run with these options builds its Fock
/// matrices directly: requested explicitly, or forced because the packed
/// integrals exceed the memory budget. Mirrors the drivers' own decision.
pub(super) fn exact_run_will_be_direct(options: &RhfOptions, number_of_aos: usize) -> bool {
    if !matches!(options.two_electron_mode, HartreeFockTwoElectronMode::Exact)
        || !matches!(
            options.eri_algorithm,
            RhfEriAlgorithm::ObaraSaika | RhfEriAlgorithm::HybridObaraSaika
        )
        || options.retain_ao_eri_tensor
    {
        return false;
    }
    if options.use_integral_direct_fock {
        return true;
    }
    let Some(bytes) = packed_eri_bytes(number_of_aos) else {
        return true;
    };
    MemoryBudget::from_megabytes(options.max_memory_mb)
        .map(|budget| bytes > budget.max_bytes())
        .unwrap_or(false)
}

/// Options for the RI-JK run that seeds a direct exact SCF, or `None` when the
/// start does not apply: the run is not direct, a restart density was given,
/// dynamics supplies an extrapolated guess, or the density update is one RI-JK
/// cannot follow (damping, Broyden mixing, Kalman DIIS).
pub(super) fn rijk_start_options(
    molecule: &Molecule,
    options: &RhfOptions,
    number_of_aos: usize,
    has_restart: bool,
) -> Option<RhfOptions> {
    if !options.rijk_start_for_direct
        || has_restart
        || molecule.method.scf_guess_history.is_some()
        || !exact_run_will_be_direct(options, number_of_aos)
        || options.density_damping != 0.0
        || (options.use_diis && options.scf_accelerator == RhfScfAccelerator::Broyden)
        || options.kalman_diis.is_some()
    {
        return None;
    }
    let mut start = options.clone();
    start.two_electron_mode = HartreeFockTwoElectronMode::Rijk(RiJkOptions::default());
    start.use_integral_direct_fock = false;
    start.verbosity = 0;
    Some(start)
}

/// Name of the fitting basis used by [`rijk_start_options`].
pub(super) fn rijk_start_basis(options: &RhfOptions) -> &str {
    match &options.two_electron_mode {
        HartreeFockTwoElectronMode::Rijk(fit) => &fit.auxiliary_basis_name,
        HartreeFockTwoElectronMode::Exact => "none",
    }
}

/// One-line report of the RI-JK start, or of why it was skipped.
pub(super) fn print_rijk_start(
    options: &RhfOptions,
    start_options: &RhfOptions,
    started: Instant,
    outcome: Result<(usize, f64), &anyhow::Error>,
) {
    if options.verbosity == 0 {
        return;
    }
    let basis = rijk_start_basis(start_options);
    let seconds = started.elapsed().as_secs_f64();
    match outcome {
        Ok((iterations, energy)) => println!(
            "RI-JK start ({basis}):    {iterations} iterations, E(RI-JK) = {energy:.10} Eh, \
             {seconds:.1} s; the exact direct SCF starts from this density"
        ),
        Err(error) => println!(
            "RI-JK start ({basis}):    skipped after {seconds:.1} s ({error:#}); \
             the exact direct SCF starts from the ordinary guess"
        ),
    }
}

/// Names the Fock build of a Hartree-Fock run. `rijk` is the role RI-JK took in
/// a direct run; it is ignored otherwise.
pub(super) fn fock_build(options: &RhfOptions, direct: bool, rijk: RijkInDirect) -> FockBuild<'_> {
    match &options.two_electron_mode {
        HartreeFockTwoElectronMode::Rijk(fit) => FockBuild::Fitted(&fit.auxiliary_basis_name),
        HartreeFockTwoElectronMode::Exact if direct => FockBuild::Direct {
            automatic: !options.use_integral_direct_fock,
            rijk,
        },
        HartreeFockTwoElectronMode::Exact => FockBuild::Stored,
    }
}
