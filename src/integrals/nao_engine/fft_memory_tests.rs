//! Small H₂ cases exercising the memory plan before, during and after SCF.

use super::*;
use crate::correlation::dft::functionals::Pbe;
use crate::integrals::nao_engine::{
    auxiliary::{generate_species_auxiliary, AuxiliaryOptions},
    grid::molecular_grid::NaoGridOptions,
    hartree::fft_hartree::{FftAssignment, FftMeshOrigin},
    numerical_gaussian::{species_from_gaussian_shells, GaussianShellSpec, TabulationOptions},
    rks_gradient::restricted_kohn_sham_gradient_nao,
    scf::AtomicOccupations,
    scf_dft::{restricted_kohn_sham_nao_with_coulomb, NaoCoulombMethod},
    xc::GgaModel,
};
use std::sync::Arc;

const NUCLEI: [([f64; 3], f64); 2] = [([0., 0., -0.7], 1.), ([0., 0., 0.7], 1.)];

/// A small molecule with many small batches forces multiple 64-batch
/// partial sums even with two workers. Distances are in bohr.
fn fixture() -> (NaoBasis, MolecularAuxiliary, NaoGrid, NaoRhfOptions) {
    let orbital = species_from_gaussian_shells(
        1,
        "FFT-memory",
        &[GaussianShellSpec {
            angular_momentum: 0,
            exponents: vec![3.42525091, 0.62391373, 0.16885540],
            coefficients: vec![0.15432897, 0.53532814, 0.44463454],
        }],
        &TabulationOptions::default(),
    )
    .unwrap();
    let aux = Arc::new(generate_species_auxiliary(&orbital, &AuxiliaryOptions::default()).unwrap());
    let centers = NUCLEI.map(|x| x.0);
    let basis = NaoBasis::new(&centers, &[orbital.clone(), orbital]).unwrap();
    let auxiliary = MolecularAuxiliary::new(&centers, &[aux.clone(), aux]).unwrap();
    let grid = NaoGrid::build(
        &centers,
        &[1, 1],
        &NaoGridOptions {
            radial_shells: 40,
            angular_exactness: 11,
            batch_size: 8,
            ..Default::default()
        }
        .covering(
            basis
                .shells()
                .iter()
                .map(|s| s.r_cut())
                .chain(auxiliary.placed().iter().map(|p| p.channel.r_cut())),
        ),
    )
    .unwrap();
    assert!(grid.batches().len() > 2 * 64);
    let options = NaoRhfOptions {
        atomic_occupations: Some(AtomicOccupations(vec![1.0, 1.0])),
        ..Default::default()
    };
    (basis, auxiliary, grid, options)
}

/// Keep the numerical operators fixed. Only memory and worker count vary.
/// A smooth assignment and centroid avoid force ambiguities at symmetry.
fn mesh(mib: usize) -> FftHartreeOptions {
    FftHartreeOptions {
        spacing: 0.8,
        max_memory_mb: mib,
        origin: FftMeshOrigin::Centroid,
        assignment: FftAssignment::Hermite,
        ..Default::default()
    }
}

/// Requested storage must equal Vec capacities, including index buffers
/// and batch descriptors, even after the active rows have been compacted.
#[test]
fn nao_fft_cache_capacity_matches_screened_preflight() {
    let (b, _, g, options) = fixture();
    for tol in [options.tolerances.orbital_value, f64::MAX] {
        for order in [
            DerivativeOrder::Value,
            DerivativeOrder::Gradient,
            DerivativeOrder::Hessian,
        ] {
            let layout = AoCacheLayout::for_grid(&b, &g, tol, order).unwrap();
            let mut cache = GridAoCache::build_parallel(&b, &g, tol, order);
            assert_eq!(cache.allocation_bytes(), Some(layout.bytes));
            cache.remove_exact_zero_rows();
            assert_eq!(cache.allocation_bytes(), Some(layout.bytes));
            assert!(layout.bytes > cache.stored_values() * 8);
            assert!(
                layout.bytes
                    <= GridAoCache::hessian_cache_bound_bytes(b.orbital_count(), &g).unwrap()
            );
        }
    }
}

/// A tiny or unrepresentable target must stop all three paths before the
/// AO build. A valid target is shared, so the FFT never receives it in full.
#[test]
fn nao_fft_memory_is_shared_and_rejects_insufficient_and_overflowing_inputs() {
    let (b, a, g, o) = fixture();
    let order = DerivativeOrder::Gradient;
    let layout = AoCacheLayout::for_grid(&b, &g, o.tolerances.orbital_value, order).unwrap();
    let workers = rayon::current_num_threads().min(g.batches().len());
    let shared = shared_bytes(&b, &g, NUCLEI.len(), &o, layout, workers).unwrap();
    let target = 256;
    for hybrid in [false, true] {
        let plan =
            FftMemoryPlan::for_scf(&b, &a, &g, &NUCLEI, &o, mesh(target), hybrid, order).unwrap();
        let fft = plan.fft.max_memory_mb * MIB;
        let reserved = shared + layout.bytes + fft + plan.exchange.unwrap_or(0);
        assert!(fft > 0 && fft < target * MIB);
        assert_eq!(plan.exchange.is_some(), hybrid);
        assert!(reserved <= target * MIB && target * MIB - reserved < MIB);
        let threshold = (shared + layout.bytes) / MIB;
        assert!(
            FftMemoryPlan::for_scf(&b, &a, &g, &NUCLEI, &o, mesh(threshold), hybrid, order)
                .unwrap_err()
                .to_string()
                .contains("AO cache")
        );
        // Sufficient for the shared portion alone. Still no room for
        // FFT fields or RI-K after the residual split and MiB rounding.
        assert!(FftMemoryPlan::for_scf(
            &b,
            &a,
            &g,
            &NUCLEI,
            &o,
            mesh(threshold + 1),
            hybrid,
            order
        )
        .is_err());
    }
    for mib in [1, usize::MAX] {
        for method in [
            NaoCoulombMethod::Fft(mesh(mib)),
            NaoCoulombMethod::FftWithGradient(mesh(mib)),
            NaoCoulombMethod::FftWithRiExchange(mesh(mib)),
        ] {
            let mut model = GgaModel::pure(Pbe);
            if matches!(method, NaoCoulombMethod::FftWithRiExchange(_)) {
                model.exchange_fraction = 0.25;
            }
            let err =
                restricted_kohn_sham_nao_with_coulomb(&b, &a, &g, &NUCLEI, 2, &model, &o, method)
                    .unwrap_err();
            let expected = if mib == 1 { "AO cache" } else { "overflow" };
            assert!(err.to_string().contains(expected), "{err}");
        }
    }
    assert!(GridAoCache::hessian_cache_bound_bytes(usize::MAX, &g).is_none());
    assert!(scf_bytes(usize::MAX, &o).is_none());
    assert!(worker_bytes(usize::MAX, NUCLEI.len(), layout).is_none());
    assert!(shared_bytes(&b, &g, NUCLEI.len(), &o, layout, usize::MAX).is_none());
}

/// Changing the budget or grouping of parallel partials must not change
/// physical observables. Compare the total RKS energy in Eh and all six
/// derivatives in Eh/bohr, including the low-memory force evaluation.
#[test]
fn nao_fft_small_budget_and_worker_count_preserve_the_observables() {
    let (b, a, g, o) = fixture();
    let model = GgaModel::pure(Pbe);
    let centers = NUCLEI.map(|x| x.0);
    let run = |mib, threads| {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        pool.install(|| {
            let mut state = restricted_kohn_sham_nao_with_coulomb(
                &b,
                &a,
                &g,
                &NUCLEI,
                2,
                &model,
                &o,
                NaoCoulombMethod::FftWithGradient(mesh(mib)),
            )
            .unwrap();
            let grad = restricted_kohn_sham_gradient_nao(
                &b, &a, &g, &centers, &NUCLEI, &state, &model, &o,
            )
            .unwrap();
            let remaining = state
                .fft_gradient
                .as_ref()
                .unwrap()
                .gradient_cache_budget_bytes;
            assert!(remaining < mib * MIB / 2);
            state
                .fft_gradient
                .as_mut()
                .unwrap()
                .gradient_cache_budget_bytes = 0;
            let uncached = restricted_kohn_sham_gradient_nao(
                &b, &a, &g, &centers, &NUCLEI, &state, &model, &o,
            )
            .unwrap();
            assert!(grad
                .iter()
                .zip(&uncached)
                .all(|(x, y)| (x - y).abs() < 5e-12));
            (state.total_energy, grad, remaining)
        })
    };
    let (large, g_large, room) = run(512, 1);
    let (small, g_small, reduced) = run(128, 2);
    let difference = g_large
        .iter()
        .zip(&g_small)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f64::max);
    eprintln!(
        "NAOBUDGET dE={:.6e} dG={difference:.6e} large={room} small={reduced}",
        (large - small).abs()
    );
    assert!(room > reduced && (large - small).abs() < 2e-12 && difference < 5e-11);
}

/// A saved force field can be evaluated under a different Rayon pool.
/// Charge scratch for the extra worker against the freed FFT space, then
/// simulate a large batch whose per-worker scratch exhausts that reserve.
/// Insufficient scratch must fail even when Hessian caching is disabled.
#[test]
fn nao_fft_gradient_rechecks_worker_memory_when_changing_pools() {
    let (b, a, g, o) = fixture();
    let model = GgaModel::pure(Pbe);
    let centers = NUCLEI.map(|x| x.0);
    let force = |state: &super::super::NaoRksResult| {
        restricted_kohn_sham_gradient_nao(&b, &a, &g, &centers, &NUCLEI, state, &model, &o)
    };
    let (mut state, serial, room) = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap()
        .install(|| {
            let state = restricted_kohn_sham_nao_with_coulomb(
                &b,
                &a,
                &g,
                &NUCLEI,
                2,
                &model,
                &o,
                NaoCoulombMethod::FftWithGradient(mesh(128)),
            )
            .unwrap();
            let serial = force(&state).unwrap();
            let room = state.fft_force_cache_bytes(&g).unwrap();
            (state, serial, room)
        });
    rayon::ThreadPoolBuilder::new()
        .num_threads(2)
        .build()
        .unwrap()
        .install(|| {
            let plan = state.fft_plan.unwrap();
            assert_eq!(plan.scf_workers, 1);
            assert_eq!(
                state.fft_force_cache_bytes(&g).unwrap(),
                room - plan.per_worker
            );
            let dual = force(&state).unwrap();
            assert!(serial.iter().zip(&dual).all(|(x, y)| (x - y).abs() < 5e-11));
            state.fft_plan.as_mut().unwrap().per_worker = room + 1;
            state
                .fft_gradient
                .as_mut()
                .unwrap()
                .gradient_cache_budget_bytes = 0;
            assert!(force(&state).unwrap_err().to_string().contains("scratch"));
        });
}
