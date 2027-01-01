//! Opt-in RI-V exact exchange accompanying FFT-Poisson J.
//!
//! This is **FFT-J + RI-K**, not FFT evaluation of pair-density exchange.
//! K uses the existing Coulomb-metric-fitted three-centre tensor and its
//! validated contractions. No four-index ERI tensor is materialized.
use anyhow::{Context, Result};
use ndarray::{Array2, ArrayView2};

use super::super::{
    auxiliary_basis::MolecularAuxiliary, eval::GridAoCache,
    ri_v::{metric::CoulombMetric, three_center::ThreeCenterTensor},
    scf::NaoRhfOptions, NaoBasis, NaoGrid,
};

pub(crate) struct RiExchange {
    tensor: ThreeCenterTensor,
}

impl RiExchange {
    /// Budget covers RI arrays/workspaces, not the caller's AO cache or FFT.
    pub fn build(
        basis: &NaoBasis,
        auxiliary: &MolecularAuxiliary,
        grid: &NaoGrid,
        cache: &GridAoCache,
        options: &NaoRhfOptions,
        budget: usize,
    ) -> Result<Self> {
        let n = basis.orbital_count();
        let a = auxiliary.function_count();
        let partials = partial_limit(n, a, grid.batches().iter()
            .map(|b| b.end - b.start).max().unwrap_or(0), budget)?;
        let start = std::time::Instant::now();
        let metric = CoulombMetric::build_with_partial_limit(
            auxiliary, grid, &options.metric, Some(partials),
        )?;
        let metric_seconds = start.elapsed().as_secs_f64();
        let start = std::time::Instant::now();
        let tensor = ThreeCenterTensor::build_cached_with_partial_limit(
            basis, auxiliary, grid, &metric, &options.tolerances, Some(cache), Some(partials),
        )?;
        if std::env::var_os("BEHEMOTH_NAO_PROFILE").is_some() {
            eprintln!("NAO FFT-J/RI-K setup: metric {metric_seconds:.6}s three-centre {:.6}s; {} auxiliaries, rank {}, {partials} bounded accumulators, RI budget {:.1} MiB",
                start.elapsed().as_secs_f64(), a, tensor.rank(), budget as f64 / 1048576.0);
            eprintln!("NAO FFT-J/RI-K metric: negative norm {:.6e}; auxiliary/grid convergence remains required",
                metric.negative_eigenvalue_norm());
        }
        Ok(Self { tensor })
    }

    pub fn rank(&self) -> usize { self.tensor.rank() }

    /// Spin-summed K[D]. Orbital shortcut is valid only for D = 2 Cocc Cocc^T.
    /// Mixed/initial densities must use the density path, including Broyden.
    pub fn matrix(&self, density: &Array2<f64>, occupied: Option<ArrayView2<'_, f64>>)
        -> Result<Array2<f64>>
    {
        match occupied {
            Some(c) => Ok(self.tensor.exchange_matrix(&c.to_owned())? * 2.0),
            None => self.tensor.exchange_matrix_from_density(density),
        }
    }
}

/// Conservative dense-array bound. Keep the partition independent of Rayon
/// thread count, and reject large jobs before metric/tensor allocations.
pub(crate) fn partial_limit(n: usize, a: usize, batch: usize, budget: usize) -> Result<usize> {
    anyhow::ensure!(n > 0 && a > 0 && batch > 0, "FFT-J/RI-K requires nonempty basis, auxiliaries and grid");
    let mul = |x: usize, y: usize| x.checked_mul(y).context("RI-K memory estimate overflow");
    let pair = mul(n, n.checked_add(1).context("RI-K dimension overflow")?)? / 2;
    let tensor = mul(mul(pair, a)?, 8)?;
    let metric = mul(mul(a, a)?, 8)?;
    // Current orbital contraction: Q/AO/AO slices + half transform + reordered
    // half transform + stored packed tensor; nocc <= n is a safe upper bound.
    let contraction = mul(mul(mul(n, n)?, a)?, 32)?;
    let batch_work = mul(mul(pair.checked_add(mul(2, a)?).context("RI-K size overflow")?, batch)?, 8)?;
    for partials in (1..=8).rev() {
        let setup = mul(tensor, 2 * partials + 3)?
            .checked_add(mul(metric, partials + 8)?)
            .and_then(|v| v.checked_add(batch_work.checked_mul(partials)?))
            .context("RI-K setup estimate overflow")?;
        if setup.max(contraction) <= budget { return Ok(partials); }
    }
    anyhow::bail!("FFT-J/RI-K dense workspace exceeds its {:.1} MiB RI budget ({} AOs, {} auxiliaries); increase --memory or use a smaller basis/system",
        budget as f64 / 1048576.0, n, a)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use crate::integrals::nao_engine::{
        auxiliary::{generate_species_auxiliary, AuxiliaryOptions},
        eval::DerivativeOrder, grid::molecular_grid::NaoGridOptions,
        numerical_gaussian::{species_from_gaussian_shells, GaussianShellSpec, TabulationOptions},
        scf::AtomicOccupations,
    };
    use super::super::fft_hartree::{FftHartree, FftHartreeOptions, FftMeshOrigin, FftAssignment};

    fn fixture() -> (NaoBasis, MolecularAuxiliary, NaoGrid, NaoRhfOptions) {
        let orbital = species_from_gaussian_shells(1, "FFT-RIK-oracle", &[
            GaussianShellSpec { angular_momentum: 0,
                exponents: vec![3.42525091, 0.62391373, 0.16885540],
                coefficients: vec![0.15432897, 0.53532814, 0.44463454] },
        ], &TabulationOptions::default()).unwrap();
        let aux = Arc::new(generate_species_auxiliary(&orbital, &AuxiliaryOptions::default()).unwrap());
        let centers = [[0.0, 0.0, -0.7], [0.0, 0.0, 0.7]];
        let basis = NaoBasis::new(&centers, &[orbital.clone(), orbital]).unwrap();
        let auxiliary = MolecularAuxiliary::new(&centers, &[aux.clone(), aux]).unwrap();
        let grid = NaoGrid::build(&centers, &[1, 1], &NaoGridOptions {
            radial_shells: 40, angular_exactness: 11, batch_size: 64, ..Default::default()
        }.covering(basis.shells().iter().map(|s| s.r_cut())
            .chain(auxiliary.placed().iter().map(|p| p.channel.r_cut())))).unwrap();
        let options = NaoRhfOptions {
            atomic_occupations: Some(AtomicOccupations(vec![1.0, 1.0])), ..Default::default()
        };
        (basis, auxiliary, grid, options)
    }

    #[test]
    fn fft_ri_exchange_matches_old_tensor_and_explicit_four_index_contraction() {
        let (basis, aux, grid, options) = fixture();
        let cache = GridAoCache::build(&basis, &grid, options.tolerances.orbital_value, DerivativeOrder::Gradient);
        let provider = RiExchange::build(&basis, &aux, &grid, &cache, &options, 256 << 20).unwrap();
        let metric = CoulombMetric::build(&aux, &grid, &options.metric).unwrap();
        let old = ThreeCenterTensor::build_cached(&basis, &aux, &grid, &metric, &options.tolerances, Some(&cache)).unwrap();
        let c = ndarray::array![[0.62], [0.44]];
        let density = c.dot(&c.t()) * 2.0;
        let ko = provider.matrix(&density, Some(c.view())).unwrap();
        let kd = provider.matrix(&density, None).unwrap();
        let old_k = old.exchange_matrix_from_density(&density).unwrap();
        for mu in 0..2 { for nu in 0..2 {
            let mut reference = 0.0;
            for la in 0..2 { for si in 0..2 {
                reference += density[(la,si)] * provider.tensor.electron_repulsion(mu,la,nu,si);
            }}
            assert!((kd[(mu,nu)] - reference).abs() < 1e-12);
            assert!((ko[(mu,nu)] - reference).abs() < 1e-12);
            assert!((old_k[(mu,nu)] - reference).abs() < 2e-8);
        }}
        // Non-projector, indefinite mixed densities are handled linearly.
        let other = ndarray::array![[0.17, -0.21], [-0.21, -0.08]];
        let combined = provider.matrix(&(&density + &other), None).unwrap();
        let sum = kd + provider.matrix(&other, None).unwrap();
        assert!(combined.iter().zip(&sum).all(|(a,b)| (a-b).abs() < 1e-12));
    }

    #[test]
    #[cfg(feature = "libxc")]
    fn fft_ri_exchange_pbe0_fock_is_total_energy_density_derivative() {
        use crate::correlation::dft::functionals::LibxcHybridGga;
        use crate::integrals::nao_engine::xc::{GgaModel, NaoXcModel};
        let (basis, aux, grid, options) = fixture();
        let cache = GridAoCache::build(&basis, &grid, options.tolerances.orbital_value, DerivativeOrder::Gradient);
        let provider = RiExchange::build(&basis, &aux, &grid, &cache, &options, 256 << 20).unwrap();
        let mut fft = FftHartree::new(&basis, &grid,
            &[([0.,0.,-0.7],1.), ([0.,0.,0.7],1.)], options.atomic_occupations.as_ref().unwrap(),
            FftHartreeOptions { spacing: 0.4, max_memory_mb: 256,
                origin: FftMeshOrigin::Centroid, assignment: FftAssignment::Hermite, ..Default::default() }).unwrap();
        let functional = LibxcHybridGga::new("hyb_gga_xc_pbeh").unwrap();
        let ax = functional.exact_exchange_fraction();
        assert_eq!(ax, 0.25);
        let model = GgaModel { functional, exchange_fraction: ax };
        let mut evaluate = |d: &Array2<f64>| {
            let k = provider.matrix(d, None).unwrap();
            let combined = model.evaluate_with_local_potential_cached(&basis, &grid, d.view(), None,
                &options.tolerances, &cache, &mut |rho| fft.potential(&grid, rho)).unwrap().unwrap();
            let energy = combined.local_energy + combined.xc_energy
                - 0.25 * ax * d.iter().zip(&k).map(|(d,k)| d*k).sum::<f64>();
            (energy, combined.matrix - 0.5 * ax * k)
        };
        let d = ndarray::array![[0.7, 0.2], [0.2, 0.6]];
        let (_, fock) = evaluate(&d);
        let step = 1e-5;
        for (mu,nu) in [(0,0), (1,1), (0,1)] {
            let mut plus = d.clone(); let mut minus = d.clone();
            plus[(mu,nu)] += step; minus[(mu,nu)] -= step;
            if mu != nu { plus[(nu,mu)] += step; minus[(nu,mu)] -= step; }
            let fd = (evaluate(&plus).0 - evaluate(&minus).0) / (2.0*step);
            let analytic = fock[(mu,nu)] * if mu == nu {1.0} else {2.0};
            assert!((fd-analytic).abs() < 2e-7, "({mu},{nu}) derivative {fd} != {analytic}");
        }
    }

    #[test]
    #[cfg(feature = "libxc")]
    fn fft_ri_exchange_hybrid_scf_converges_and_refuses_gradient_route() {
        use crate::correlation::dft::functionals::LibxcHybridGga;
        use crate::integrals::nao_engine::{xc::GgaModel,
            scf_dft::{restricted_kohn_sham_nao_with_coulomb, NaoCoulombMethod}};
        let (basis, aux, grid, options) = fixture();
        let model = GgaModel { functional: LibxcHybridGga::new("hyb_gga_xc_pbeh").unwrap(), exchange_fraction: 0.25 };
        let nuclei = [([0.,0.,-0.7],1.), ([0.,0.,0.7],1.)];
        let fft_options = FftHartreeOptions { spacing: 0.4, max_memory_mb: 512, ..Default::default() };
        let result = restricted_kohn_sham_nao_with_coulomb(&basis, &aux, &grid, &nuclei,
            2, &model, &options, NaoCoulombMethod::FftWithRiExchange(fft_options)).unwrap();
        assert!(result.total_energy.is_finite() && result.auxiliary_rank > 0);
        assert!(result.experimental_energy_only && result.fft_gradient.is_none());
        assert!(restricted_kohn_sham_nao_with_coulomb(&basis, &aux, &grid, &nuclei,
            2, &model, &options, NaoCoulombMethod::FftWithGradient(fft_options)).is_err());
        assert!(restricted_kohn_sham_nao_with_coulomb(&basis, &aux, &grid, &nuclei,
            2, &model, &options, NaoCoulombMethod::Fft(fft_options)).is_err());
    }
    #[test]
    fn ri_exchange_memory_is_bounded_and_overflow_checked() {
        assert!(partial_limit(300, 1000, 128, 1).is_err());
        assert!(partial_limit(usize::MAX, 2, 128, usize::MAX).is_err());
        assert_eq!(partial_limit(2, 8, 16, 1 << 20).unwrap(), 8);
    }
}
