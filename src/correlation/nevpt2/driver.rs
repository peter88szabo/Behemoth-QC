//! SC-NEVPT2 on a canonicalised CASSCF (or CASCI) state.
//!
//! [`sc_nevpt2_with_factors`] is the single-state path: it takes the orbitals
//! and orbital energies the CASSCF canonicalisation produced. Several roots of
//! a state average go through [`super::state_specific::sc_nevpt2_roots`],
//! which re-canonicalises per root; both end in [`evaluate_root`].

use std::time::Instant;

use anyhow::{bail, ensure, Context, Result};
use ndarray::Array2;

use super::active_products::ActiveTensors;
use super::context::ClassParts;
use super::context::NevptContext;
use super::occupied_factors::OccupiedFactors;
use super::options::{DensityAlgorithm, FactorSource, NevptOptions, NevptVariant};
use super::result::{ClassEnergy, MetricRank, NevptResult, NevptTimings};
use super::{class_ij, class_ijr, class_ijrs, class_ir, class_rs, class_rsi, class_single_external};
use super::{pc_class_ij, pc_class_ijr, pc_class_ir, pc_class_rs, pc_class_rsi, pc_class_single_external};
use crate::correlation::casscf::orbital_integrals::OrbitalIntegrals;
use crate::correlation::casscf::CasscfResult;
use crate::hamiltonian::hartree_fock::RhfResult;
use crate::correlation::casscf::integral_source::CasscfIntegralSource;
use crate::integrals::cholesky_eri::two_step::cholesky_two_step;
use crate::integrals::cholesky_eri::CholeskyFactors;
use crate::molecule_integrals::PackedAoEri;

/// SC-NEVPT2 with the integrals decomposed here, to `options.factors`.
pub fn sc_nevpt2(
    reference: &RhfResult,
    casscf: &CasscfResult,
    ao_eris: &PackedAoEri,
    options: &NevptOptions,
) -> Result<NevptResult> {
    let start = Instant::now();
    let cholesky = decompose(ao_eris, options)?;
    let decomposition_seconds = start.elapsed().as_secs_f64();
    let mut result = sc_nevpt2_with_factors(reference, casscf, ao_eris, &cholesky, options)?;
    result.timings.factor_seconds += decomposition_seconds;
    result.timings.wall_seconds += decomposition_seconds;
    Ok(result)
}

/// The three-index factors `options.factors` asks for.
pub(super) fn decompose(ao_eris: &PackedAoEri, options: &NevptOptions) -> Result<CholeskyFactors> {
    options.validate_pc()?;
    match &options.factors {
        // Two-step: the same error bound as a full pivoted Cholesky, without
        // the N_pair^2 supermatrix.
        FactorSource::Cholesky { threshold } => cholesky_two_step(ao_eris, *threshold),
        FactorSource::Ri { auxiliary_basis } => {
            bail!("RI factors ({auxiliary_basis}) for SC-NEVPT2 are not wired yet; use the Cholesky source")
        }
    }
}

/// SC-NEVPT2 on Cholesky vectors already in hand -- the ones CASSCF used, when
/// it ran on them -- with `integrals` for the inactive Fock.
pub fn sc_nevpt2_with_factors(
    reference: &RhfResult,
    casscf: &CasscfResult,
    integrals: &dyn CasscfIntegralSource,
    cholesky: &CholeskyFactors,
    options: &NevptOptions,
) -> Result<NevptResult> {
    options.validate_pc()?;
    let wall = Instant::now();
    let mut timings = NevptTimings::default();
    ensure!(
        !casscf.orbital_energies.is_empty(),
        "SC-NEVPT2 needs canonical inactive and virtual orbitals: run CASSCF with canonicalise = true"
    );
    ensure!(casscf.ci_blocks.is_empty(), "SC-NEVPT2 on multi-spin state averages is not implemented");
    ensure!(
        casscf.state_energies.len() == 1,
        "a state average needs per-root canonical orbitals: use sc_nevpt2_roots"
    );
    ensure!(options.root < casscf.ci_vectors.ncols(), "root {} not in the CI solution", options.root);
    let spaces = OrbitalSpaces::of(casscf, options.frozen_core)?;

    let start = Instant::now();
    let fi = OrbitalIntegrals::build(
        &casscf.molecular_orbitals,
        &reference.core_hamiltonian,
        reference.nuclear_repulsion_energy,
        integrals,
        &spaces.inactive,
        &spaces.active,
    )?
    .inactive_fock;
    timings.factor_seconds = start.elapsed().as_secs_f64();

    let tensors = root_tensors(casscf, options.root, &spaces, options, &mut timings)?;
    Ok(evaluate_root(
        casscf,
        &spaces,
        options.root,
        &[],
        &casscf.molecular_orbitals,
        casscf.orbital_energies.clone(),
        fi,
        cholesky,
        tensors,
        options,
        timings,
        wall,
    )?
    .0)
}

/// Inactive (all, and correlated), active, virtual and occupied MO lists.
pub(super) struct OrbitalSpaces {
    pub inactive: Vec<usize>,
    pub active: Vec<usize>,
    /// Correlated inactive orbitals (frozen core removed).
    pub core: Vec<usize>,
    pub virtuals: Vec<usize>,
    pub occupied: Vec<usize>,
}

impl OrbitalSpaces {
    pub(super) fn of(casscf: &CasscfResult, frozen_core: usize) -> Result<Self> {
        let n_mo = casscf.molecular_orbitals.ncols();
        let inactive = casscf.inactive_orbitals.clone();
        let active = casscf.active_orbitals.clone();
        ensure!(frozen_core <= inactive.len(), "cannot freeze {} of {} inactive orbitals", frozen_core, inactive.len());
        let core = inactive[frozen_core..].to_vec();
        let mut is_occupied = vec![false; n_mo];
        for &o in inactive.iter().chain(&active) {
            is_occupied[o] = true;
        }
        let virtuals = (0..n_mo).filter(|p| !is_occupied[*p]).collect();
        let occupied = inactive.iter().chain(&active).copied().collect();
        Ok(Self { inactive, active, core, virtuals, occupied })
    }
}

/// The active-space density products of one root.
pub(super) fn root_tensors(
    casscf: &CasscfResult,
    root: usize,
    spaces: &OrbitalSpaces,
    options: &NevptOptions,
    timings: &mut NevptTimings,
) -> Result<ActiveTensors> {
    let start = Instant::now();
    let (n_alpha, n_beta) = electron_counts(casscf)?;
    let psi = casscf.ci_vectors.column(root).to_vec();
    let low_memory = options.densities == DensityAlgorithm::Blocked;
    let tensors = ActiveTensors::build(&psi, spaces.active.len(), n_alpha, n_beta, options.max_memory_mb, low_memory)?;
    timings.density_seconds += start.elapsed().as_secs_f64();
    Ok(tensors)
}

fn electron_counts(casscf: &CasscfResult) -> Result<(usize, usize)> {
    let first = casscf.determinants.first().ok_or_else(|| anyhow::anyhow!("no determinants"))?;
    Ok((first.alpha_bits.count_ones() as usize, first.beta_bits.count_ones() as usize))
}

/// The eight classes for one root, at fixed orbitals, orbital energies and
/// inactive Fock (all in the basis of `orbitals`), and, for QD-NEVPT2, the
/// coupling `<bra|H_eff|root>` to each root in `bras` (same basis, the
/// root's own denominators; [`super::quasi_degenerate`]).
#[allow(clippy::too_many_arguments)]
pub(super) fn evaluate_root(
    casscf: &CasscfResult,
    spaces: &OrbitalSpaces,
    root: usize,
    bras: &[usize],
    orbitals: &Array2<f64>,
    eps: Vec<f64>,
    fi: Array2<f64>,
    cholesky: &CholeskyFactors,
    tensors: ActiveTensors,
    options: &NevptOptions,
    mut timings: NevptTimings,
    wall: Instant,
) -> Result<(NevptResult, Vec<f64>)> {
    let start = Instant::now();
    let factors = OccupiedFactors::from_cholesky(cholesky, orbitals, &spaces.occupied)?;
    timings.factor_seconds += start.elapsed().as_secs_f64();

    let (n_alpha, n_beta) = electron_counts(casscf)?;
    let psi = casscf.ci_vectors.column(root).to_vec();
    let low_memory = options.densities == DensityAlgorithm::Blocked;
    let density_timings = tensors.timings;
    let start = Instant::now();
    let bra_vectors: Vec<Vec<f64>> = bras.iter().map(|&b| casscf.ci_vectors.column(b).to_vec()).collect();
    let transitions = bra_vectors
        .iter()
        .map(|bra| ActiveTensors::transition(bra, &psi, spaces.active.len(), n_alpha, n_beta))
        .collect::<Result<Vec<_>>>()?;
    timings.transition_seconds = start.elapsed().as_secs_f64();
    let bra_tensors: Vec<&ActiveTensors> = transitions.iter().collect();
    let bra_slices: Vec<&[f64]> = bra_vectors.iter().map(Vec::as_slice).collect();
    let factor_rank = factors.rank();
    let ctx = NevptContext::new(
        spaces.core.clone(),
        &spaces.inactive,
        spaces.active.clone(),
        spaces.virtuals.clone(),
        eps,
        fi,
        factors,
        tensors,
        options.zero_norm,
    );
    let class_start = Instant::now();
    let mut classes = Vec::new();
    // A PC class diagonalizes one active metric shared across all external
    // labels. Record that rank once per class and identify the root and class
    // when an error crosses the parallel contraction boundary.
    type RankedParts = (ClassParts, Option<MetricRank>);
    let mut run = |label: &'static str, class: &'static str, f: &dyn Fn() -> Result<RankedParts>| -> Result<()> {
        let start = Instant::now();
        let ((energy, couplings), pc_metric) = f()
            .with_context(|| format!("{} root {root} class {label} {class}", options.variant.label()))?;
        classes.push(ClassEnergy { label, class, energy, pc_metric, seconds: start.elapsed().as_secs_f64(), couplings });
        Ok(())
    };
    let none = || Ok(((0.0, vec![0.0; bras.len()]), None));
    let partially_contracted = options.variant == NevptVariant::PartiallyContracted;
    let threshold = options.linear_dependency;
    let pc = |energy: Result<super::pc_space::ClassPair>| energy.map(|e| ((e.pc, Vec::new()), Some(e.rank)));
    let sc = |parts| Ok((parts, None));
    run("Sr", "(-1)'", &none)?; // placeholder, filled below with Si
    run("Si", "(+1)'", &none)?;
    if partially_contracted {
        ensure!(bras.is_empty(), "QD-NEVPT2 with the partially contracted variant is not implemented");
        run("Sijrs", "(0)", &|| Ok(((class_ijrs::pc_energy(&ctx)?, Vec::new()), None)))?;
        run("Sijr", "(+1)", &|| pc(pc_class_ijr::energy(&ctx, threshold)))?;
        run("Srsi", "(-1)", &|| pc(pc_class_rsi::energy(&ctx, threshold)))?;
        run("Srs", "(-2)", &|| pc(pc_class_rs::energy(&ctx, threshold)))?;
        run("Sij", "(+2)", &|| pc(pc_class_ij::energy(&ctx, threshold)))?;
        run("Sir", "(0)'", &|| pc(pc_class_ir::energy(&ctx, threshold)))?;
    } else {
        run("Sijrs", "(0)", &|| sc(class_ijrs::evaluate(&ctx, &bra_tensors)))?;
        run("Sijr", "(+1)", &|| sc(class_ijr::evaluate(&ctx, &bra_tensors)))?;
        run("Srsi", "(-1)", &|| sc(class_rsi::evaluate(&ctx, &bra_tensors)))?;
        run("Srs", "(-2)", &|| sc(class_rs::evaluate(&ctx, &bra_tensors)))?;
        run("Sij", "(+2)", &|| sc(class_ij::evaluate(&ctx, &bra_tensors)))?;
        run("Sir", "(0)'", &|| sc(class_ir::evaluate(&ctx, &bra_tensors)))?;
    }
    let start = Instant::now();
    let ((e_r, c_r), (e_i, c_i)) = if partially_contracted {
        let single = pc_class_single_external::energies(&ctx, &psi, n_alpha, n_beta, threshold)
            .with_context(|| format!("PC-NEVPT2 root {root} single-external classes"))?;
        classes[0].pc_metric = Some(single.virtual_energy.rank);
        classes[1].pc_metric = Some(single.core_energy.rank);
        ((single.virtual_energy.pc, Vec::new()), (single.core_energy.pc, Vec::new()))
    } else {
        class_single_external::evaluate(&ctx, &psi, &bra_slices, n_alpha, n_beta, low_memory)?
    };
    let seconds = start.elapsed().as_secs_f64() / 2.0;
    classes[0].energy = e_r;
    classes[0].seconds = seconds;
    classes[0].couplings = c_r;
    classes[1].energy = e_i;
    classes[1].seconds = seconds;
    classes[1].couplings = c_i;
    timings.class_seconds = class_start.elapsed().as_secs_f64();
    let couplings: Vec<f64> = (0..bras.len()).map(|k| classes.iter().map(|c| c.couplings[k]).sum()).collect();

    let correlation_energy: f64 = classes.iter().map(|c| c.energy).sum();
    let reference_energy = if casscf.state_energies.len() == 1 { casscf.state_energies[0] } else { casscf.state_energies[root] };
    if partially_contracted {
        ensure!(correlation_energy.is_finite() && (reference_energy + correlation_energy).is_finite(),
            "non-finite PC-NEVPT2 energy at root {root}");
    }
    timings.wall_seconds = wall.elapsed().as_secs_f64();
    let result = NevptResult {
        root,
        classes,
        correlation_energy,
        reference_energy,
        total_energy: reference_energy + correlation_energy,
        factor_rank,
        timings,
    };
    if options.verbosity > 0 {
        println!();
        println!(
            "{}  root {}  ({} {})",
            options.variant.label(),
            result.root,
            result.factor_rank,
            // Both providers store B[AO pair,Q]. Only an RI build has
            // an auxiliary basis. This also covers reused CASSCF factors.
            if cholesky.auxiliary_basis.is_some() { "RI factors" } else { "Cholesky vectors" }
        );
        for c in &result.classes {
            println!("  {:<6} {:<6} {:18.10}   {:8.3} s", c.label, c.class, c.energy, c.seconds);
            if let Some(rank) = c.pc_metric {
                println!("         metric rank {} of {} ({} dropped)", rank.retained, rank.functions, rank.functions - rank.retained);
            }
        }
        println!("  E(2)           {:18.10}", result.correlation_energy);
        println!("  E(reference)   {:18.10}", result.reference_energy);
        println!("  E(total)       {:18.10}", result.total_energy);
        println!(
            "  densities/s: E_pq Psi {:.3}  E_rs E_tu Psi {:.3} (thread sum)  dgemm {:.3} (thread sum)  assembly {:.3}  derived {:.3}",
            density_timings.single_excitations,
            density_timings.double_excitations_thread_sum,
            density_timings.gemm_thread_sum,
            density_timings.assembly,
            density_timings.derived_densities
        );
        println!(
            "  timings/s: factors {:.3}  canonicalisation {:.3}  densities {:.3}  transition densities {:.3}  classes {:.3}  wall {:.3}",
            result.timings.factor_seconds,
            result.timings.canonicalisation_seconds,
            result.timings.density_seconds,
            result.timings.transition_seconds,
            result.timings.class_seconds,
            result.timings.wall_seconds
        );
    }
    Ok((result, couplings))
}
