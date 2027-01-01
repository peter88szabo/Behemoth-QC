//! Timing on a real basis (ignored; run explicitly, release, 8 physical cores
//! -- on this machine's Ryzen the SMT siblings are 0-1, 2-3, ..., so `0-7`
//! would be only four cores):
//!
//! ```text
//! RUST_MIN_STACK=67108864 RAYON_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 taskset -c 0,2,4,6,8,10,12,14 \
//!   cargo test --release --lib correlation::ac::bench_tests -- --ignored --nocapture --test-threads=1
//! ```
//!
//! The 64 MB stack is needed from naphthalene/cc-pVDZ (180 functions) up: the
//! default 2 MB test-thread stack overflows before the AC code is reached.
//!
//! Each benchmark runs the production driver (verbosity 2: energies, ACn
//! series, per-stage timings) and then the pair-basis reference recursion
//! (`acn::acn_energy`) on the same ingredients, printing a before/after table
//! of the ACn step with GEMM counts and rates.

use std::time::Instant;

use anyhow::{ensure, Result};

use super::acn::acn_energy;
use super::kernel_sectors::full_kernels;
use super::mo_factors::MoFactors;
use super::options::AcOptions;
use super::pair_space::PairSpace;
use super::reference::AcReference;
use super::result::AcResult;
use super::zero_coupling::ZeroCoupling;
use crate::correlation::casci::AbInitioCasciActiveSpace;
use crate::correlation::casscf::initial_guess::reference_with_orbitals;
use crate::correlation::casscf::stability::StabilityAction;
use crate::correlation::casscf::{restricted_casscf, CasscfOptions, CasscfResult};
use crate::correlation::mp2::natural_orbitals::closed_shell_mp2_natural_orbitals_from_factors;
use crate::correlation::xtb_correlation_methods::casci::CasciOptions;
use crate::hamiltonian::hartree_fock::{restricted_hartree_fock, RhfBasisRepresentation, RhfOptions, RhfResult};
use crate::integrals::cholesky_eri::two_step::cholesky_two_step;
use crate::integrals::cholesky_eri::CholeskyFactors;
use crate::molecule::Molecule;

const PROPENAL: &str = "8
propenal
C 0.000000 0.000000 0.000000
C 0.000000 0.000000 1.335000
H 0.943102 0.000000 -0.544500
H 0.943102 0.000000 1.879500
H -0.943102 0.000000 1.879500
C -1.299038 0.000000 -0.750000
O -1.299038 0.000000 -1.970000
H -2.242140 0.000000 -0.205500
";

/// Idealised D2h naphthalene (C-C 1.40 A, C-H 1.09 A, xy plane).
const NAPHTHALENE: &str = "18
naphthalene
C 1.212436 1.400000 0.000000
H 1.212436 2.490000 0.000000
C 2.424871 0.700000 0.000000
H 3.368839 1.245000 0.000000
C 2.424871 -0.700000 0.000000
H 3.368839 -1.245000 0.000000
C 1.212436 -1.400000 0.000000
H 1.212436 -2.490000 0.000000
C -1.212436 1.400000 0.000000
H -1.212436 2.490000 0.000000
C -2.424871 0.700000 0.000000
H -3.368839 1.245000 0.000000
C -2.424871 -0.700000 0.000000
H -3.368839 -1.245000 0.000000
C -1.212436 -1.400000 0.000000
H -1.212436 -2.490000 0.000000
C 0.000000 0.700000 0.000000
C 0.000000 -0.700000 0.000000
";

/// Where the CASSCF starts.
enum Start {
    /// RHF canonical orbitals.
    Rhf,
    /// Natural orbitals of the unrelaxed MP2 density (`initguess = MP2-natorb`),
    /// which put the most fractionally occupied (pi) orbitals at the frontier.
    Mp2NaturalOrbitals,
}

#[test]
#[ignore]
fn bench_propenal_cas_6_6_cc_pvdz() -> Result<()> {
    benchmark("propenal", PROPENAL, 3, Start::Rhf)
}

#[test]
#[ignore]
fn bench_naphthalene_cas_10_10_cc_pvdz() -> Result<()> {
    benchmark("naphthalene", NAPHTHALENE, 5, Start::Mp2NaturalOrbitals)
}

/// RHF, Cholesky 1e-6, CASSCF(2k, 2k) on the k orbitals below and above the
/// Fermi level, then AC0 + ACn(10) through the driver and the pair-basis
/// comparison.
fn benchmark(name: &str, xyz: &str, half_active: usize, start: Start) -> Result<()> {
    let wall = Instant::now();
    let mut molecule = Molecule::new(xyz).charge(0).multi(1).basis("cc-pvdz");
    let rhf = restricted_hartree_fock(
        &mut molecule,
        &RhfOptions { verbosity: 0, basis_representation: RhfBasisRepresentation::Spherical, ..RhfOptions::default() },
    )?;
    let rhf_seconds = wall.elapsed().as_secs_f64();
    let eris = rhf.packed_ao_electron_repulsion_integrals.as_ref().unwrap();
    let stage = Instant::now();
    let factors = cholesky_two_step(eris, 1.0e-6)?;
    let cholesky_seconds = stage.elapsed().as_secs_f64();

    let stage = Instant::now();
    let guess = match start {
        Start::Rhf => None,
        Start::Mp2NaturalOrbitals => {
            let natural = closed_shell_mp2_natural_orbitals_from_factors(&rhf, &factors)?;
            let frontier = rhf.occupied_orbitals - half_active..rhf.occupied_orbitals + half_active;
            println!("  MP2 natural-orbital occupations of the active space: {:.4?}", &natural.occupations.as_slice().unwrap()[frontier]);
            Some(reference_with_orbitals(&rhf, natural.coefficients, natural.orbital_energies)?)
        }
    };
    let guess_seconds = stage.elapsed().as_secs_f64();
    let stage = Instant::now();
    let mut ci = CasciOptions { build_dense_hamiltonian: false, ..CasciOptions::default() };
    ci.davidson.tolerance = 1.0e-10;
    let active: Vec<usize> = (rhf.occupied_orbitals - half_active..rhf.occupied_orbitals + half_active).collect();
    let casscf = restricted_casscf(
        guess.as_ref().unwrap_or(&rhf),
        &factors,
        &CasscfOptions {
            active_space: AbInitioCasciActiveSpace::new(active),
            ci,
            verbosity: 0,
            stability: StabilityAction::Off,
            adaptive_ci_tolerance: false,
            ..CasscfOptions::default()
        },
    )?;
    let casscf_seconds = stage.elapsed().as_secs_f64();
    println!(
        "  {name}/cc-pVDZ ({} MOs): RHF {:.12} ({rhf_seconds:.2} s), Cholesky 1e-6 rank {} ({cholesky_seconds:.2} s), \
         guess {guess_seconds:.2} s, CASSCF({},{}) {:.10} ({} it, {casscf_seconds:.2} s, max|g| {:.1e})",
        rhf.molecular_orbitals.ncols(),
        rhf.total_energy,
        factors.rank(),
        2 * half_active,
        2 * half_active,
        casscf.energy,
        casscf.iterations,
        casscf.max_gradient
    );
    let options = AcOptions { verbosity: 2, ..AcOptions::default() };
    let result = super::driver::restricted_ac(&rhf, &casscf, &factors, &options)?;
    println!("  total wall {:.2} s (AC {:.2} s)", wall.elapsed().as_secs_f64(), result.timings.total);
    compare_with_pair_basis(&rhf, &casscf, &factors, &options, &result)
}

/// The pair-basis reference recursion on the driver's ingredients, and the
/// before/after table of the ACn step.
fn compare_with_pair_basis(
    rhf: &RhfResult,
    casscf: &CasscfResult,
    factors: &CholeskyFactors,
    options: &AcOptions,
    production: &AcResult,
) -> Result<()> {
    let reference = AcReference::from_casscf(casscf, &rhf.core_hamiltonian, factors)?;
    let pairs = PairSpace::build_screened(&reference, options.screening)?;
    let all: Vec<usize> = (0..reference.number_of_orbitals()).collect();
    let mo_factors = MoFactors::transform(factors, &reference.orbitals, &all, &all)?;
    let active_integrals =
        MoFactors::transform(factors, &reference.orbitals, &reference.active, &reference.active)?.dense_four_index();
    let zero = ZeroCoupling::build(&reference, &pairs, &active_integrals)?;
    let mut kernels = full_kernels(&reference, &pairs, &mo_factors)?;
    drop(mo_factors);
    zero.subtract_from(&mut kernels.plus, &mut kernels.minus);
    let pair = acn_energy(&zero, &pairs, &kernels.plus, &kernels.minus, &kernels.scaled_factors, &options.acn.unwrap())?;
    let modes = production.acn.as_ref().unwrap();

    let (a, b) = (&pair.timings, &modes.timings);
    let n = pair.acn.len();
    println!();
    println!("  ACn(n = {n}) step, {} pairs, {} factors", pairs.len(), factors.rank());
    println!("  {:<26} {:>20} {:>20}", "", "pair basis (before)", "mode basis 2n+1");
    println!("  {:<26} {:>20.10} {:>20.10}", "E_corr(ACn)", pair.correlation(), modes.correlation());
    println!("  {:<26} {:>20.10} {:>20.10}", "E_corr(AC1n)", pair.ac1n[n - 1], modes.ac1n[n - 1]);
    println!("  {:<26} {:>20} {:>20}", "GEMMs", a.gemm_count, b.gemm_count);
    println!("  {:<26} {:>20.1} {:>20.1}", "GEMM Tflop", a.gemm_flops * 1.0e-12, b.gemm_flops * 1.0e-12);
    println!("  {:<26} {:>20.3} {:>20.3}", "GEMM time / s", a.gemm_seconds, b.gemm_seconds);
    println!("  {:<26} {:>20.1} {:>20.1}", "GEMM rate / GFlop/s", a.gemm_rate(), b.gemm_rate());
    println!("  {:<26} {:>20.3} {:>20.3}", "alpha = 0 work / s", a.zero_block_seconds, b.zero_block_seconds);
    println!("  {:<26} {:>20.3} {:>20.3}", "other / s", a.other_seconds, b.other_seconds);
    println!("  {:<26} {:>20.3} {:>20.3}", "ACn total / s", a.total_seconds, b.total_seconds);
    println!("  {:<26} {:>20.2}", "speedup", a.total_seconds / b.total_seconds);
    let worst = pair.order_traces.iter().zip(&modes.order_traces).map(|(x, y)| (x - y).abs()).fold(0.0, f64::max);
    println!("  worst order-trace difference {worst:.1e}");
    ensure!(worst < 1.0e-9, "the production ACn differs from the pair-basis recursion by {worst:e}");
    Ok(())
}
