//! Entry points: AC0 and ACn on a CASSCF (or RHF) reference, from factors.
//!
//! # Pipeline
//!
//! 1. `AcReference`: the canonicalised CASSCF record as it is, `F^I`/`F^A` and
//!    the generalised Fock from `casscf::orbital_gradient`, the active cumulant.
//! 2. `PairSpace`: response pairs after the metric screening (reported).
//! 3. `MoFactors`: the Cholesky/RI factors in the CASSCF orbitals (all MO pairs).
//! 4. `ZeroCoupling`: the block-diagonal Dyall alpha = 0 problem.
//! 5. `kernel_sectors::full_kernels`: `K_+-[H]`, `g`, `D` from the factors;
//!    `K^(1) = K[H] - K^(0)` block by block in place, then once into the
//!    alpha = 0 mode basis (`mode_basis::ModeKernels`), shared by AC0 and ACn.
//! 6. AC0 (`ac0`) and/or ACn / AC1n (`acn_modes`; `acn` is the pair-basis
//!    reference recursion used by the tests).
//! 7. ffAC0 (`ffac0`): AC0 with the class-IIIa term from the pp channel; the
//!    pp part is computed in stage 5 while the all-MO factors are in memory.
//!
//! No four-index array is ever built. Memory is dominated by the dense pair
//! matrices (`K_+^(1)`, `K_-^(1)`, `g`: `3 n_pairs^2` doubles) and the factors
//! (`n_mo^2 x rank`); it is estimated before anything large is allocated.

use std::collections::BTreeMap;
use std::time::Instant;

use anyhow::{ensure, Result};

use super::ac0::ac0_energy_from_modes;
use super::acn_modes::acn_energy_modes;
use super::ffac0::pp_class_iiia;
use super::integral_classes::IntegralClass;
use super::kernel_sectors::full_kernels;
use super::mo_factors::MoFactors;
use super::mode_basis::ModeKernels;
use super::options::AcOptions;
use super::pair_space::{PairSpace, Sector};
use super::reference::AcReference;
use super::result::{AcResult, AcTimings, FfAc0Energies};
use super::series_convergence::{statuses, summary};
use super::zero_coupling::ZeroCoupling;
use crate::correlation::casscf::CasscfResult;
use crate::hamiltonian::hartree_fock::RhfResult;
use crate::integrals::cholesky_eri::CholeskyFactors;

/// AC on a single-state, closed-shell singlet, canonicalised CASSCF/CASCI.
///
/// `factors` are the Cholesky or RI three-index factors (the same ones the
/// CASSCF used, or a tighter/correlation-fitted set); `rhf` supplies the AO
/// core Hamiltonian.
pub fn restricted_ac(rhf: &RhfResult, casscf: &CasscfResult, factors: &CholeskyFactors, options: &AcOptions) -> Result<AcResult> {
    let spin_squared = casscf.state_spin_squared.first().copied().unwrap_or(0.0);
    if options.spin_orbital || spin_squared.abs() > 1.0e-6 || !casscf.ci_blocks.is_empty() {
        return restricted_ac_root(rhf, casscf, 0, factors, options, 0);
    }
    let start = Instant::now();
    let reference = AcReference::from_casscf(casscf, &rhf.core_hamiltonian, factors)?;
    let reference_seconds = start.elapsed().as_secs_f64();
    run(reference, factors, options, start, reference_seconds)
}

/// AC on one root of a (state-averaged or state-specific) singlet CASSCF:
/// the root's own RDMs, natural orbitals and Fock matrix
/// ([`AcReference::from_casscf_root`]); for an excited root the active-active
/// negative excitations are discarded as in GammCor (`active_response`).
/// `fixed_inactive` = the CASSCF's frozen inactive orbitals.
pub fn restricted_ac_root(
    rhf: &RhfResult,
    casscf: &CasscfResult,
    root: usize,
    factors: &CholeskyFactors,
    options: &AcOptions,
    fixed_inactive: usize,
) -> Result<AcResult> {
    // A multi-spin state average: the root's own block, as a one-block record.
    if !casscf.ci_blocks.is_empty() {
        let (view, local) = super::multi_spin::single_block_view(casscf, root)?;
        if options.verbosity > 0 {
            let (block, _) = super::multi_spin::locate(casscf, root)?;
            println!();
            println!(
                "  state {root} of the multi-spin state average = root {local} of the multiplicity-{} block",
                casscf.ci_blocks[block].multiplicity
            );
        }
        return restricted_ac_root(rhf, &view, local, factors, options, fixed_inactive);
    }
    let start = Instant::now();
    let spin_squared = casscf.state_spin_squared.get(root).copied().unwrap_or(0.0);
    let reference = if options.spin_orbital || spin_squared.abs() > 1.0e-6 {
        AcReference::from_casscf_root_spin_orbital(rhf, casscf, root, factors, fixed_inactive)?
    } else {
        AcReference::from_casscf_root(rhf, casscf, root, factors, fixed_inactive)?
    };
    let reference_seconds = start.elapsed().as_secs_f64();
    if options.verbosity > 0 {
        println!();
        println!(
            "  ===== AC on CASSCF root {root} (E = {:.10} Eh, <S^2> = {spin_squared:.4}, {}) =====",
            reference.reference_energy,
            match reference.convention {
                super::reference::SpinConvention::SpinFree => "spin-free",
                super::reference::SpinConvention::SpinOrbital => "spin orbitals",
            }
        );
    }
    run(reference, factors, options, start, reference_seconds)
}

/// AC on a prepared reference (spin-free or spin-orbital), e.g.
/// [`AcReference::from_uhf`] for the unrestricted single-reference limits.
pub fn ac_from_reference(reference: AcReference, factors: &CholeskyFactors, options: &AcOptions) -> Result<AcResult> {
    run(reference, factors, options, Instant::now(), 0.0)
}

/// AC on the `roots` lowest roots and the excitation energies (eV, relative to
/// root 0) of every computed variant, printed as one table.
pub fn restricted_ac_roots(
    rhf: &RhfResult,
    casscf: &CasscfResult,
    roots: usize,
    factors: &CholeskyFactors,
    options: &AcOptions,
    fixed_inactive: usize,
) -> Result<Vec<AcResult>> {
    ensure!(roots >= 1 && roots <= casscf.state_energies.len(), "@ac roots = {roots}, the CASSCF has {} state(s)", casscf.state_energies.len());
    let results: Vec<AcResult> =
        (0..roots).map(|root| restricted_ac_root(rhf, casscf, root, factors, options, fixed_inactive)).collect::<Result<_>>()?;
    if options.verbosity > 0 && roots > 1 {
        print_excitation_table_with_multiplicities(&results, &super::multi_spin::state_multiplicities(casscf));
    }
    Ok(results)
}

/// Excitation energies of every computed variant, relative to the first result.
pub fn print_excitation_table(results: &[AcResult]) {
    print_excitation_table_with_multiplicities(results, &[]);
}

/// As [`print_excitation_table`], with each root's multiplicity (singlet and
/// triplet roots of one multi-spin state average side by side: the gaps are
/// singlet-triplet gaps at common orbitals).
pub fn print_excitation_table_with_multiplicities(results: &[AcResult], multiplicities: &[usize]) {
    const HARTREE_TO_EV: f64 = 27.211_386_245_988;
    let Some(base) = results.first() else { return };
    let mixed = multiplicities.iter().any(|&m| m != multiplicities.first().copied().unwrap_or(1));
    println!();
    println!("  Adiabatic-connection excitation energies (eV, relative to root 0; state-specific AC on each root)");
    println!(
        "  {:>4}{} {:>18} {:>10} {:>10} {:>10} {:>10} {:>10} {:>9}",
        "root",
        if mixed { "  mult" } else { "" },
        "E(CASSCF)/Eh",
        "CASSCF",
        "AC0",
        "ffAC0",
        "ACn",
        "AC1n",
        "discarded"
    );
    let ev = |a: Option<f64>, b: Option<f64>| match (a, b) {
        (Some(x), Some(y)) => format!("{:>10.4}", (x - y) * HARTREE_TO_EV),
        _ => format!("{:>10}", "-"),
    };
    for (root, r) in results.iter().enumerate() {
        println!(
            "  {:>4}{} {:>18.10} {} {} {} {} {} {:>9}",
            root,
            if mixed { format!(" {:>5}", multiplicities.get(root).copied().unwrap_or(0)) } else { String::new() },
            r.reference_energy,
            ev(Some(r.reference_energy), Some(base.reference_energy)),
            ev(r.total_ac0(), base.total_ac0()),
            ev(r.total_ffac0(), base.total_ffac0()),
            ev(r.total_acn(), base.total_acn()),
            ev(r.total_ac1n(), base.total_ac1n()),
            r.discarded_active_modes.total()
        );
    }
    println!(
        "  Discarded counts refer to active-active zero-coupling modes dropped from the response."
    );
    for (root, r) in results.iter().enumerate() {
        if r.discarded_active_modes.total() > 0 {
            println!("    Root {root}   {}", r.discarded_active_modes);
        }
    }
    println!("  A dash means no validated total for this variant on this root or on root 0.");
}

/// AC on a closed-shell RHF determinant (empty active space): AC0 = MP2 and
/// the converged ACn agrees with the full phAC integral. For tests and limits.
pub fn rhf_ac(rhf: &RhfResult, factors: &CholeskyFactors, options: &AcOptions) -> Result<AcResult> {
    let start = Instant::now();
    let reference = AcReference::from_rhf(rhf, factors)?;
    let reference_seconds = start.elapsed().as_secs_f64();
    run(reference, factors, options, start, reference_seconds)
}

fn run(reference: AcReference, factors: &CholeskyFactors, options: &AcOptions, start: Instant, reference_seconds: f64) -> Result<AcResult> {
    let mut timings = AcTimings { reference: reference_seconds, ..AcTimings::default() };
    ensure!(options.ac0 || !options.ffac0, "ffAC0 is built on AC0: enable ac0 as well");
    if options.acn.is_some() {
        ensure!(
            options.order_tolerance.is_finite() && options.order_tolerance > 0.0,
            "AC order tolerance must be positive and finite (Eh)"
        );
    }
    let pairs = PairSpace::build_frozen(&reference, options.screening, options.frozen_core)?;
    let n_mo = reference.number_of_orbitals();
    let n_pairs = pairs.len() as f64;
    let rank = factors.rank() as f64;
    let n_act = reference.active.len() as f64;
    let estimate_mb = 8.0e-6
        * (3.0 * n_pairs * n_pairs
            + (n_mo * n_mo) as f64 * rank
            + 5.0 * (n_mo * n_mo) as f64 * n_act * n_act
            + 6.0 * n_pairs * rank);
    ensure!(
        estimate_mb <= options.max_memory_mb as f64,
        "AC needs about {estimate_mb:.0} MB ({} pairs, {} MOs, {} factors), above the {} MB budget",
        pairs.len(),
        n_mo,
        factors.rank(),
        options.max_memory_mb
    );

    let stage = Instant::now();
    let all: Vec<usize> = (0..n_mo).collect();
    let mo_factors = MoFactors::transform_for(factors, &reference, &all, &all)?;
    let active_integrals = MoFactors::transform_for(factors, &reference, &reference.active, &reference.active)?.dense_four_index();
    timings.factor_transform = stage.elapsed().as_secs_f64();

    let stage = Instant::now();
    let zero = ZeroCoupling::build(&reference, &pairs, &active_integrals)?;
    timings.zero_coupling = stage.elapsed().as_secs_f64();

    let stage = Instant::now();
    let mut kernels = full_kernels(&reference, &pairs, &mo_factors)?;
    timings.kernels = stage.elapsed().as_secs_f64();
    let replacement = if options.ffac0 {
        let replacement = match reference.convention {
            super::reference::SpinConvention::SpinFree => pp_class_iiia(&reference, &pairs, &zero, &mo_factors)?,
            super::reference::SpinConvention::SpinOrbital => {
                super::ffac0_spin::pp_class_iiia_spin_orbital(&reference, &pairs, &zero, &mo_factors)?
            }
        };
        timings.ffac0 = replacement.seconds;
        Some(replacement)
    } else {
        None
    };
    drop(mo_factors);
    let stage = Instant::now();
    zero.subtract_from(&mut kernels.plus, &mut kernels.minus);
    let modes = ModeKernels::new(&zero, &kernels.plus, &kernels.minus);
    // Only the mode-basis kernels are used from here on.
    kernels.plus = ndarray::Array2::zeros((0, 0));
    kernels.minus = ndarray::Array2::zeros((0, 0));
    timings.kernels += stage.elapsed().as_secs_f64();

    let mut ac0 = None;
    let mut ffac0 = None;
    let mut ac0_sectors = BTreeMap::new();
    if options.ac0 {
        let stage = Instant::now();
        let energy = ac0_energy_from_modes(&zero, &pairs, &modes, &kernels.pair_coulomb)?;
        timings.ac0 = stage.elapsed().as_secs_f64();
        let label = |key: u8| -> String {
            [Sector::Aa, Sector::Oa, Sector::Av, Sector::Ov]
                .into_iter()
                .find(|&s| super::ac0::sector_key(s) == key)
                .map(|s| s.label().to_string())
                .unwrap_or_default()
        };
        for ((a, b), value) in &energy.sectors {
            ac0_sectors.insert((label(*a), label(*b)), *value);
        }
        ac0 = Some(energy.correlation);
        if let Some(replacement) = replacement {
            // class IIIa of phAC0 = the active-active x inactive-virtual block
            let key = (super::ac0::sector_key(Sector::Aa), super::ac0::sector_key(Sector::Ov));
            let ph_iiia = energy.sectors.get(&key).copied().unwrap_or(0.0);
            ffac0 = Some(FfAc0Energies {
                correlation: energy.correlation - ph_iiia + replacement.pp_iiia,
                ph_iiia,
                pp_iiia: replacement.pp_iiia,
                smallest_denominator: replacement.smallest_denominator,
            });
        }
    }

    let mut acn = None;
    let mut acn_status = None;
    let mut ac1n_status = None;
    if let Some(acn_options) = &options.acn {
        let stage = Instant::now();
        let result = acn_energy_modes(&zero, &pairs, &modes, &kernels.scaled_factors, acn_options, options.max_memory_mb)?;
        timings.acn = stage.elapsed().as_secs_f64();
        let [a, b] = statuses(&result.order_traces, options.order_tolerance)?;
        acn_status = Some(a);
        ac1n_status = Some(b);
        acn = Some(result);
    }
    timings.total = start.elapsed().as_secs_f64();

    let result = AcResult {
        reference_energy: reference.reference_energy,
        ac0,
        ac0_sectors,
        acn,
        acn_status,
        ac1n_status,
        ffac0,
        discarded_active_modes: zero.active_discarded,
        pairs: pairs.len(),
        dropped_pairs: pairs.discarded.len(),
        factor_rank: factors.rank(),
        timings,
    };
    if options.verbosity > 0 {
        print_result(&result, &reference, &pairs, options);
    }
    Ok(result)
}

/// The printed report.
pub fn print_result(result: &AcResult, reference: &AcReference, pairs: &PairSpace, options: &AcOptions) {
    println!();
    println!("  Multireference adiabatic connection (ERPA, fixed reference RDMs, Dyall H0)");
    println!(
        "    orbitals: {} inactive ({} frozen core {}: not correlated; @ac frozen_core = none | auto | N), {} active, {} virtual; {} factors",
        reference.inactive.len(),
        pairs.frozen.len(),
        match reference.convention {
            super::reference::SpinConvention::SpinFree => "orbital(s)",
            super::reference::SpinConvention::SpinOrbital => "spin orbital(s)",
        },
        reference.active.len(),
        reference.virtual_orbitals.len(),
        result.factor_rank
    );
    println!(
        "    response pairs: {} kept ({} active-active, {} inactive-active, {} active-virtual, {} inactive-virtual), {} dropped",
        result.pairs,
        pairs.count(Sector::Aa),
        pairs.count(Sector::Oa),
        pairs.count(Sector::Av),
        pairs.count(Sector::Ov),
        result.dropped_pairs
    );
    println!("    screening: {:?}", options.screening);
    if reference.inactive_virtual_coupling > 1.0e-5 || reference.natural_orbital_residual > 1.0e-6 {
        println!(
            "    NOTE: max |f_ia| {:.1e}, natural-orbital residual {:.1e}: the orbitals are not stationary for this \
             state's Fock matrix (expected for a root of a state average, and for the separate alpha/beta Fock matrices \
             of an open-shell state; otherwise a loosely converged CASSCF). f_ia belongs to the perturbation; the \
             reference is not an exact eigenfunction of the Dyall H0.",
            reference.inactive_virtual_coupling, reference.natural_orbital_residual
        );
    }
    let discarded = result.discarded_active_modes;
    if discarded.total() > 0 {
        println!(
            "    Removed {} active-active modes at zero coupling ({discarded}).",
            discarded.total()
        );
        println!(
            "    Small positive ω² ≤ {:.1e} Eh², near-null |uᵀv| ≤ {:.1e}. AC energies use the retained modes.",
            super::active_response::SMALL_SQUARE, super::active_response::NULL_NORM
        );
    }
    println!("    E(reference)        {:20.10}", result.reference_energy);
    if let Some(ac0) = result.ac0 {
        println!("    E_corr(AC0)         {:20.10}", ac0);
        println!("    E(reference + AC0)  {:20.10}", result.reference_energy + ac0);
        if options.verbosity > 1 {
            for ((a, b), value) in &result.ac0_sectors {
                let class = match (sector_from_label(a), sector_from_label(b)) {
                    (Some(x), Some(y)) => IntegralClass::of_ph_sectors(x, y).map(|c| c.to_string()).unwrap_or_default(),
                    _ => String::new(),
                };
                println!("      {a:<16} x {b:<16} {value:+.10}  {class}");
            }
        }
    }
    if let Some(ff) = result.ffac0 {
        println!("    E_corr(ffAC0)       {:20.10}", ff.correlation);
        println!("    E(reference + ffAC0){:20.10}", result.reference_energy + ff.correlation);
        if ff.smallest_denominator < 0.05 {
            println!(
                "    NOTE: smallest pp denominator of the ffAC0 replacement is {:.2e} Eh (a negative two-electron \
                 attachment energy of this root): a possible intruder, inspect the IIIa term",
                ff.smallest_denominator
            );
        }
        if options.verbosity > 1 {
            println!(
                "      class IIIa (vo)(aa): phAC0 {:+.10} replaced by ppAC0 {:+.10} ({:+.10})",
                ff.ph_iiia,
                ff.pp_iiia,
                ff.pp_iiia - ff.ph_iiia
            );
        }
    }
    if let Some(acn) = &result.acn {
        if options.verbosity > 1 {
            println!("      Diagnostic partial sums (Eh)");
            println!("      {:>3} {:>18} {:>18} {:>18}", "n", "order trace", "E_corr(ACn)", "E_corr(AC1n)");
            for k in 0..acn.acn.len() {
                println!("      {:>3} {:>18.10} {:>18.10} {:>18.10}", k + 1, acn.order_traces[k], acn.acn[k], acn.ac1n[k]);
            }
        }
        let tol = options.order_tolerance;
        println!(
            "{}",
            summary(
                "ACn",
                result.acn_status,
                acn.correlation(),
                result.total_acn(),
                tol
            )
        );
        if let Some(&partial) = acn.ac1n.last() {
            println!(
                "{}",
                summary(
                    "AC1n",
                    result.ac1n_status,
                    partial,
                    result.total_ac1n(),
                    tol
                )
            );
        }
    }
    result.timings.report();
    if let Some(acn) = &result.acn {
        let t = &acn.timings;
        println!(
            "    ACn recursion: {} GEMMs {:.3} s ({:.1} GFlop/s), alpha = 0 blocks {:.3} s, other {:.3} s",
            t.gemm_count,
            t.gemm_seconds,
            t.gemm_rate(),
            t.zero_block_seconds,
            t.other_seconds
        );
    }
}

/// The [`Sector`] of a printed sector label.
fn sector_from_label(label: &str) -> Option<Sector> {
    [Sector::Aa, Sector::Oa, Sector::Av, Sector::Ov].into_iter().find(|s| s.label() == label)
}
