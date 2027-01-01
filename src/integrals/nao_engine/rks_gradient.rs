//! Analytic nuclear gradient of the NAO restricted Kohn-Sham energy.
//!
//! For a converged closed-shell state with a pure functional,
//!
//! ```text
//! E = E_nuc + tr[D h] + E_J[D] + E_xc[D]
//!
//! dE/dR = dE_nuc/dR
//!       + sum_uv D_uv  d(T + V_nuc)_uv/dR      (Hellmann-Feynman, one-electron)
//!       + dE_J/dR                              (chosen Hartree backend, fixed D)
//!       + dE_xc/dR                             (at fixed D)
//!       - sum_uv Wg_uv dS_uv/dR                (Pulay)
//! ```
//!
//! with the energy-weighted density `Wg = 2 sum_i eps_i C_i C_i^T`. The Pulay
//! term is what accounts for the density's own response: the basis follows the
//! nuclei, so a converged `D` is not stationary with respect to nuclear motion
//! even though the energy is stationary with respect to `D`.
//!
//! Every constituent derivative here differentiates the *finite-grid* energy,
//! including the motion of the quadrature weights and of the grid points
//! themselves. The design notes are explicit that grid convergence does not
//! excuse omitting those, and the acceptance test is agreement with a finite
//! difference of the same finite-grid energy rather than with a physical force.

use anyhow::{bail, Context, Result};
use ndarray::Array2;

use super::auxiliary_basis::MolecularAuxiliary;
use super::basis::NaoBasis;
#[cfg(all(feature = "nao-fftw", target_os = "linux"))]
use super::eval::DerivativeOrder;
use super::eval::GridAoCache;
use super::grid::molecular_grid::NaoGrid;
use super::one_electron_gradient::{
    kinetic_gradient_contracted_cached, local_operator_gradient_contracted_cached,
    one_electron_pulay_gradient_contracted_cached, LocalOperator,
};
use super::ri_lvl::gradient::local_ri_gradient_contracted;
use super::ri_lvl::LocalRiOptions;
use super::ri_v::exchange_gradient::exchange_gradient_spin;
use super::ri_v::gradient::coulomb_gradient_contracted;
use super::scf::NaoRhfOptions;
use super::scf_dft::NaoRksResult;
use super::two_center_one_electron::overlap_kinetic_gradient_contracted;
use super::xc::NaoXcModel;

/// Analytic `dE/dR` for a converged NAO Kohn-Sham state, shaped `(atoms, 3)`.
///
/// `result` must come from the same basis, auxiliary set, grid, model and options.
/// FFT callers must request `NaoCoulombMethod::FftWithGradient` in the SCF.
/// Check the immutable reference before indexing any orbital, using a retained
/// field or constructing a cache. Independently rebuilt equal inputs are valid.
/// The returned components are energy derivatives in Hartree per bohr.
pub fn restricted_kohn_sham_gradient_nao(
    basis: &NaoBasis,
    auxiliary: &MolecularAuxiliary,
    grid: &NaoGrid,
    centers: &[[f64; 3]],
    nuclei: &[([f64; 3], f64)],
    result: &NaoRksResult,
    model: &dyn NaoXcModel,
    options: &NaoRhfOptions,
) -> Result<Array2<f64>> {
    if result.experimental_energy_only {
        bail!("no nuclear-gradient data retained: FFT requires NaoCoulombMethod::FftWithGradient; global-SBT remains energy-only");
    }
    if nuclei.len() != centers.len() {
        bail!(
            "{} nuclei but {} basis centers; external point charges are not yet \
             handled by this gradient",
            nuclei.len(),
            centers.len()
        );
    }

    result.validate_gradient_inputs(basis, auxiliary, grid, centers, nuclei, model, options)?;
    // A caller can install the force in a larger Rayon pool than the
    // SCF. Reserve any additional worker scratch before all allocations.
    #[cfg(all(feature = "nao-fftw", target_os = "linux"))]
    let force_cache_bytes = result.fft_force_cache_bytes(grid)?;
    let density = &result.density;
    let energy_weighted = energy_weighted_density(result);

    let mut gradient = nuclear_repulsion_gradient_for(nuclei);
    let profile_enabled = std::env::var_os("BEHEMOTH_NAO_PROFILE").is_some();
    let cache_start = std::time::Instant::now();
    #[cfg(all(feature = "nao-fftw", target_os = "linux"))]
    let cache = result.fft_gradient.as_ref().and_then(|context| {
        // The entire retained energy cache and a whole-grid Hessian cache
        // must never coexist. When either check fails, recompute the required
        // derivatives batchwise at the very same screening tolerance.
        let bound = GridAoCache::hessian_cache_bound_bytes(basis.orbital_count(), grid)?;
        if context.energy_ao_cache.is_some() || bound > force_cache_bytes {
            return None;
        }
        Some(GridAoCache::build_parallel(
            basis,
            grid,
            options.tolerances.orbital_value,
            DerivativeOrder::Hessian,
        ))
    });
    #[cfg(not(all(feature = "nao-fftw", target_os = "linux")))]
    let cache: Option<GridAoCache> = None;
    if profile_enabled {
        if let Some(cache) = &cache {
            eprintln!(
                "NAO gradient AO cache: {:.6}s {:.3} MiB payload (included in assembly)",
                cache_start.elapsed().as_secs_f64(),
                cache.stored_values() as f64 * 8.0 / 1048576.0
            );
        }
        #[cfg(all(feature = "nao-fftw", target_os = "linux"))]
        if result.fft_gradient.is_some() && cache.is_none() {
            eprintln!("NAO gradient AO cache: memory bound exceeded; exact uncached fallback");
        }
    }
    let mut timings = [0.0; 6];
    let mut stage = std::time::Instant::now();

    #[cfg(all(feature = "nao-fftw", target_os = "linux"))]
    let use_fft_gradient = result.fft_gradient.is_some();
    #[cfg(not(all(feature = "nao-fftw", target_os = "linux")))]
    let use_fft_gradient = false;
    let fused_one_electron = use_fft_gradient && result.two_center_one_electron.is_none();
    let mut fused_xc = false;

    if fused_one_electron {
        let combined = model.gradient_with_one_electron_cached(
            basis,
            grid,
            centers,
            nuclei,
            density.view(),
            energy_weighted.view(),
            &options.tolerances,
            cache.as_ref(),
        )?;
        let local = if let Some(combined) = combined {
            fused_xc = true;
            combined
        } else {
            one_electron_pulay_gradient_contracted_cached(
                basis,
                grid,
                centers,
                nuclei,
                density.view(),
                energy_weighted.view(),
                &options.tolerances,
                cache.as_ref(),
            )
        };
        gradient += &local;
        timings[0] = stage.elapsed().as_secs_f64();
    } else {
        if let Some(tables) = &result.two_center_one_electron {
            gradient = gradient
                + overlap_kinetic_gradient_contracted(
                    basis,
                    tables,
                    density.view(),
                    energy_weighted.view(),
                )?;
        } else {
            gradient = gradient
                + kinetic_gradient_contracted_cached(
                    basis,
                    grid,
                    centers,
                    density.view(),
                    &options.tolerances,
                    cache.as_ref(),
                );
        }
        timings[0] = stage.elapsed().as_secs_f64();
        stage = std::time::Instant::now();

        gradient = gradient
            + local_operator_gradient_contracted_cached(
                basis,
                grid,
                centers,
                density.view(),
                &LocalOperator::NuclearAttraction(nuclei),
                &options.tolerances,
                cache.as_ref(),
            );
        timings[1] = stage.elapsed().as_secs_f64();
        stage = std::time::Instant::now();

        // The retained pair path has already accumulated `D dT - W dS`.
        // Global RI-V retains the independently validated finite-grid fallback.
        if result.two_center_one_electron.is_none() {
            gradient = gradient
                - local_operator_gradient_contracted_cached(
                    basis,
                    grid,
                    centers,
                    energy_weighted.view(),
                    &LocalOperator::Identity,
                    &options.tolerances,
                    cache.as_ref(),
                );
        }
        timings[2] = stage.elapsed().as_secs_f64();
    }
    stage = std::time::Instant::now();
    let exchange_fraction = model.exchange_fraction();
    let occupied_count = result.occupied_count;
    let occupied = result
        .molecular_orbitals
        .slice(ndarray::s![.., ..occupied_count])
        .to_owned();
    let local_ri = result
        .tensor
        .as_ref()
        .is_some_and(|tensor| tensor.local_coefficients().is_some());

    #[cfg(all(feature = "nao-fftw", target_os = "linux"))]
    if let Some(context) = &result.fft_gradient {
        if exchange_fraction != 0.0 {
            bail!("FFT nuclear gradients require a pure functional");
        }
        gradient = gradient
            + context.gradient_cached(
                basis,
                grid,
                centers,
                density.view(),
                &options.tolerances,
                cache.as_ref(),
            )?;
        timings[3] = stage.elapsed().as_secs_f64();
    }

    if !use_fft_gradient {
        let metric = result
            .metric
            .as_ref()
            .context("result has no RI gradient metric")?;
        let tensor = result
            .tensor
            .as_ref()
            .context("result has no RI gradient tensor")?;

        if local_ri {
            // RI-LVL differentiates J and exact exchange together. Both use the
            // same pair-local dB/dV tables and are contracted before the small
            // derivative blocks are discarded.
            gradient = gradient
                + local_ri_gradient_contracted(
                    basis,
                    auxiliary,
                    metric,
                    tensor,
                    centers,
                    density.view(),
                    &occupied,
                    exchange_fraction,
                    &LocalRiOptions::default(),
                )?;
            timings[3] = stage.elapsed().as_secs_f64();
            timings[4] = 0.0;
        } else {
            gradient = gradient
                + coulomb_gradient_contracted(
                    basis,
                    auxiliary,
                    grid,
                    metric,
                    tensor,
                    centers,
                    density.view(),
                    &options.tolerances,
                )?;
            timings[3] = stage.elapsed().as_secs_f64();
            stage = std::time::Instant::now();

            // Exact exchange, when the functional mixes any in. The closed-shell
            // energy is 2 a_x E_x[C_occ] because both spin channels contribute the
            // same occupation-one term.
            if exchange_fraction != 0.0 {
                gradient = gradient
                    + 2.0
                        * exchange_fraction
                        * exchange_gradient_spin(
                            basis,
                            auxiliary,
                            grid,
                            metric,
                            tensor,
                            centers,
                            &occupied,
                            &options.tolerances,
                        )?;
            }
            timings[4] = stage.elapsed().as_secs_f64();
        }
    }
    stage = std::time::Instant::now();

    if !fused_xc {
        gradient = gradient
            + model
                .gradient_cached(
                    basis,
                    grid,
                    centers,
                    density.view(),
                    &options.tolerances,
                    cache.as_ref(),
                )
                .with_context(|| format!("exchange-correlation gradient for {}", model.name()))?;
        timings[5] = stage.elapsed().as_secs_f64();
    }
    if profile_enabled {
        if fused_xc {
            eprintln!(
                "NAO RKS gradient stages: one-electron+XC (T+V+Pulay+XC) {:.3}s J {:.3}s K {:.3}s",
                timings[0], timings[3], timings[4],
            );
        } else if fused_one_electron {
            eprintln!(
                "NAO RKS gradient stages: one-electron (T+V+Pulay) {:.3}s J {:.3}s K {:.3}s XC {:.3}s",
                timings[0], timings[3], timings[4], timings[5],
            );
        } else if local_ri {
            eprintln!(
                "NAO RKS gradient stages: two-centre T+Pulay {:.3}s nuclear {:.3}s RI-LVL J+K {:.3}s XC {:.3}s",
                timings[0], timings[1], timings[3], timings[5],
            );
        } else {
            eprintln!(
                "NAO RKS gradient stages: kinetic {:.3}s nuclear {:.3}s Pulay {:.3}s J {:.3}s K {:.3}s XC {:.3}s",
                timings[0], timings[1], timings[2], timings[3], timings[4], timings[5],
            );
        }
    }

    Ok(gradient)
}

/// `Wg = 2 sum_i^occ eps_i C_i C_i^T` for a closed-shell state.
///
/// Occupations come from the SCF input, not a rounded quadrature integral.
fn energy_weighted_density(result: &NaoRksResult) -> Array2<f64> {
    let n = result.molecular_orbitals.nrows();
    let occupied = result.occupied_count;
    let mut weighted = Array2::<f64>::zeros((n, n));
    for orbital in 0..occupied.min(result.orbital_energies.len()) {
        let energy = result.orbital_energies[orbital];
        for row in 0..n {
            let left = result.molecular_orbitals[(row, orbital)];
            if left == 0.0 {
                continue;
            }
            for column in 0..n {
                weighted[(row, column)] +=
                    2.0 * energy * left * result.molecular_orbitals[(column, orbital)];
            }
        }
    }
    weighted
}

/// `dE_nuc/dR` for point nuclei, shared with the unrestricted driver.
pub(crate) fn nuclear_repulsion_gradient_for(nuclei: &[([f64; 3], f64)]) -> Array2<f64> {
    let count = nuclei.len();
    let mut gradient = Array2::<f64>::zeros((count, 3));
    for a in 0..count {
        let (position_a, charge_a) = nuclei[a];
        for b in 0..count {
            if a == b {
                continue;
            }
            let (position_b, charge_b) = nuclei[b];
            let d = [
                position_a[0] - position_b[0],
                position_a[1] - position_b[1],
                position_a[2] - position_b[2],
            ];
            let distance = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
            if distance <= 0.0 {
                continue;
            }
            let factor = -charge_a * charge_b / (distance * distance * distance);
            for alpha in 0..3 {
                gradient[(a, alpha)] += factor * d[alpha];
            }
        }
    }
    gradient
}

#[cfg(test)]
#[path = "rks_gradient_reference_tests.rs"]
mod reference_tests;

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    #[cfg(feature = "libxc")]
    use crate::correlation::dft::functionals::LibxcMggaPair;
    use crate::correlation::dft::functionals::{Pbe, Svwn5};
    use crate::integrals::nao_engine::auxiliary::{
        generate_species_auxiliary, AuxiliaryOptions, SpeciesAuxiliary,
    };
    use crate::integrals::nao_engine::basis::SpeciesBasis;
    use crate::integrals::nao_engine::grid::molecular_grid::NaoGridOptions;
    use crate::integrals::nao_engine::numerical_gaussian::{
        auxiliary_generator_from_molecule, species_bases_from_molecule, AuxiliaryEnrichment,
        TabulationOptions,
    };
    use crate::integrals::nao_engine::scf_dft::restricted_kohn_sham_nao;
    use crate::integrals::nao_engine::tolerances::NaoTolerances;
    use crate::integrals::nao_engine::xc::{GgaModel, LdaModel, MggaModel};
    use crate::molecule::Molecule;

    fn exact_tolerances() -> NaoTolerances {
        NaoTolerances {
            orbital_value: 0.0,
            grid_weight: 0.0,
            ..NaoTolerances::default()
        }
    }

    pub(super) fn grid_options() -> NaoGridOptions {
        NaoGridOptions {
            radial_shells: 60,
            angular_exactness: 17,
            tolerances: exact_tolerances(),
            ..Default::default()
        }
    }

    pub(super) fn scf_options() -> NaoRhfOptions {
        let mut options = NaoRhfOptions {
            tolerances: exact_tolerances(),
            ..NaoRhfOptions::default()
        };
        // A loose SCF would put its own convergence error straight into the
        // finite difference, which is differenced over a 1e-4 bohr step.
        options.scf.energy_tolerance = 1.0e-12;
        options.scf.density_tolerance = 1.0e-10;
        // Suppress a charge oscillation in stretched minimal-basis H2.
        // Shift the virtual subspace only during the iteration. The solver
        // still checks the final determinant against the unshifted Fock
        // matrix, at the same density, gradient and energy tolerances.
        options.scf.level_shift = 0.25;
        options.scf.level_shift_removal_threshold = 0.0;
        options.scf.max_iterations = 200;
        options
    }

    #[cfg(all(feature = "nao-fftw", feature = "libxc", target_os = "linux"))]
    #[test]
    fn fft_total_pbe_gradient_matches_fully_reconverged_energies() {
        check_fft_total_pbe_gradient(false);
    }

    #[cfg(all(feature = "nao-fftw", feature = "libxc", target_os = "linux"))]
    #[test]
    fn fft_principal_batches_gradient_matches_fully_reconverged_energies() {
        check_fft_total_pbe_gradient(true);
    }

    #[cfg(all(feature = "nao-fftw", feature = "libxc", target_os = "linux"))]
    fn check_fft_total_pbe_gradient(principal: bool) {
        use crate::correlation::dft::functionals::LibxcGgaPair;
        use crate::integrals::nao_engine::{
            hartree::fft_hartree::FftHartreeOptions,
            scf::AtomicOccupations,
            scf_dft::{restricted_kohn_sham_nao_with_coulomb, NaoCoulombMethod},
        };
        // Mathematical small-basis oracle. Native species and XYZ/CLI tests
        // are separate: this is not a native-NAO performance benchmark.
        let (centers, numbers, _, orbital, aux_species) = pieces(
            "2
H2 generic orientation
H 0.13 -0.21 0.37
H 0.42 0.19 1.03
",
        );
        let mut options = scf_options();
        options.atomic_occupations = Some(AtomicOccupations(vec![1.0, 1.0]));
        options.scf.orbital_gradient_tolerance = 1e-10;
        let model = GgaModel::pure(LibxcGgaPair::new("gga_x_pbe", "gga_c_pbe").unwrap());
        let run = |centers: &[[f64; 3]], with_gradient: bool| {
            let (basis, auxiliary, grid) = assemble(centers, &numbers, &orbital, &aux_species);
            let grid = if principal {
                NaoGrid::build_parallel_principal(
                    centers,
                    &numbers,
                    &grid_options().covering(
                        basis
                            .shells()
                            .iter()
                            .map(|s| s.r_cut())
                            .chain(auxiliary.placed().iter().map(|p| p.channel.r_cut())),
                    ),
                )
                .unwrap()
            } else {
                grid
            };
            let nuclei: Vec<_> = centers.iter().map(|&c| (c, 1.0)).collect();
            let fft = FftHartreeOptions {
                spacing: 0.8,
                padding: 1.05,
                max_memory_mb: 512,
                ..Default::default()
            };
            let method = if with_gradient {
                NaoCoulombMethod::FftWithGradient(fft)
            } else {
                NaoCoulombMethod::Fft(fft)
            };
            let mut result = restricted_kohn_sham_nao_with_coulomb(
                &basis, &auxiliary, &grid, &nuclei, 2, &model, &options, method,
            )
            .unwrap();
            let g = with_gradient.then(|| {
                restricted_kohn_sham_gradient_nao(
                    &basis, &auxiliary, &grid, centers, &nuclei, &result, &model, &options,
                )
                .unwrap()
            });
            if let Some(cached) = &g {
                result
                    .fft_gradient
                    .as_mut()
                    .unwrap()
                    .gradient_cache_budget_bytes = 0;
                let uncached = restricted_kohn_sham_gradient_nao(
                    &basis, &auxiliary, &grid, centers, &nuclei, &result, &model, &options,
                )
                .unwrap();
                assert!(
                    cached
                        .iter()
                        .zip(uncached.iter())
                        .all(|(a, b)| (a - b).abs() < 5e-12),
                    "gradient cache changed a force component"
                );
                // Exercise the retained energy-cache path even on this small
                // oracle, where the ordinary Hessian cache fits by default.
                let mut energy_cache = GridAoCache::build_parallel(
                    &basis,
                    &grid,
                    options.tolerances.orbital_value,
                    DerivativeOrder::Gradient,
                );
                energy_cache.remove_exact_zero_rows();
                result.fft_gradient.as_mut().unwrap().energy_ao_cache = Some((
                    options.tolerances.orbital_value,
                    std::sync::Arc::new(energy_cache),
                ));
                let reused = restricted_kohn_sham_gradient_nao(
                    &basis, &auxiliary, &grid, centers, &nuclei, &result, &model, &options,
                )
                .unwrap();
                assert!(
                    cached
                        .iter()
                        .zip(&reused)
                        .all(|(a, b)| (a - b).abs() < 5e-12),
                    "retained energy AO cache changed a force component"
                );
            }
            if !with_gradient {
                assert!(result.fft_gradient.is_none());
                assert!(restricted_kohn_sham_gradient_nao(
                    &basis, &auxiliary, &grid, centers, &nuclei, &result, &model, &options
                )
                .is_err());
            }
            (result.total_energy, g)
        };
        let (energy, gradient) = run(&centers, true);
        let gradient = gradient.unwrap();
        assert_eq!(
            energy,
            run(&centers, false).0,
            "gradient opt-in changed the energy"
        );
        for axis in 0..3 {
            assert!(gradient.column(axis).sum().abs() < 2e-10);
        }
        for step in [3e-4, 3e-5] {
            let mut worst = 0.0_f64;
            for atom in 0..2 {
                for axis in 0..3 {
                    let mut plus = centers.clone();
                    let mut minus = centers.clone();
                    plus[atom][axis] += step;
                    minus[atom][axis] -= step;
                    let fd = (run(&plus, false).0 - run(&minus, false).0) / (2.0 * step);
                    worst = worst.max((fd - gradient[(atom, axis)]).abs());
                    assert!(
                        (fd - gradient[(atom, axis)]).abs() < 1e-7,
                        "step {step} atom {atom} axis {axis}: FD {fd:.12e}, gradient {:.12e}",
                        gradient[(atom, axis)]
                    );
                }
            }
            eprintln!(
                "FFT total PBE nuclear gradient: step {step:.1e}, max error {worst:.6e} Eh/bohr"
            );
        }
    }

    #[allow(clippy::type_complexity)]
    pub(super) fn pieces(
        geometry: &str,
    ) -> (
        Vec<[f64; 3]>,
        Vec<u32>,
        Vec<([f64; 3], f64)>,
        Vec<Arc<SpeciesBasis>>,
        Vec<Arc<SpeciesAuxiliary>>,
    ) {
        let mut molecule = Molecule::new(geometry).charge(0).multi(1).basis("sto-3g");
        let orbital =
            species_bases_from_molecule(&mut molecule, &TabulationOptions::default()).unwrap();
        let generators = auxiliary_generator_from_molecule(
            &mut molecule,
            &TabulationOptions::default(),
            &AuxiliaryEnrichment::default(),
        )
        .unwrap();
        let auxiliary: Vec<Arc<_>> = generators
            .iter()
            .map(|species| {
                Arc::new(generate_species_auxiliary(species, &AuxiliaryOptions::default()).unwrap())
            })
            .collect();
        let centers: Vec<[f64; 3]> = molecule.atom.iter().map(|atom| atom.coord).collect();
        let numbers: Vec<u32> = molecule
            .atom
            .iter()
            .map(|atom| u32::from(atom.nproton))
            .collect();
        let nuclei: Vec<([f64; 3], f64)> = molecule
            .atom
            .iter()
            .map(|atom| (atom.coord, f64::from(atom.nproton)))
            .collect();
        (centers, numbers, nuclei, orbital, auxiliary)
    }

    #[allow(clippy::type_complexity)]
    pub(super) fn assemble(
        centers: &[[f64; 3]],
        numbers: &[u32],
        orbital: &[Arc<SpeciesBasis>],
        auxiliary_species: &[Arc<SpeciesAuxiliary>],
    ) -> (NaoBasis, MolecularAuxiliary, NaoGrid) {
        let basis = NaoBasis::new(centers, orbital).unwrap();
        let auxiliary = MolecularAuxiliary::new(centers, auxiliary_species).unwrap();
        let cutoffs: Vec<f64> = basis
            .shells()
            .iter()
            .map(|shell| shell.r_cut())
            .chain(auxiliary.placed().iter().map(|p| p.channel.r_cut()))
            .collect();
        let grid = NaoGrid::build(centers, numbers, &grid_options().covering(cutoffs)).unwrap();
        (basis, auxiliary, grid)
    }

    fn total_energy(
        centers: &[[f64; 3]],
        numbers: &[u32],
        orbital: &[Arc<SpeciesBasis>],
        auxiliary_species: &[Arc<SpeciesAuxiliary>],
        electrons: usize,
    ) -> f64 {
        let (basis, auxiliary, grid) = assemble(centers, numbers, orbital, auxiliary_species);
        let nuclei: Vec<([f64; 3], f64)> = centers
            .iter()
            .zip(numbers)
            .map(|(&center, &z)| (center, f64::from(z)))
            .collect();
        restricted_kohn_sham_nao(
            &basis,
            &auxiliary,
            &grid,
            &nuclei,
            electrons,
            &LdaModel { functional: Svwn5 },
            &scf_options(),
        )
        .unwrap()
        .total_energy
    }

    fn pbe_energy(
        centers: &[[f64; 3]],
        numbers: &[u32],
        orbital: &[Arc<SpeciesBasis>],
        auxiliary_species: &[Arc<SpeciesAuxiliary>],
        electrons: usize,
    ) -> f64 {
        let (basis, auxiliary, grid) = assemble(centers, numbers, orbital, auxiliary_species);
        let nuclei: Vec<([f64; 3], f64)> = centers
            .iter()
            .zip(numbers)
            .map(|(&center, &z)| (center, f64::from(z)))
            .collect();
        restricted_kohn_sham_nao(
            &basis,
            &auxiliary,
            &grid,
            &nuclei,
            electrons,
            &GgaModel::pure(Pbe::default()),
            &scf_options(),
        )
        .unwrap()
        .total_energy
    }

    #[test]
    fn the_total_lda_force_matches_a_finite_difference_of_the_same_grid_energy() {
        // The acceptance test the design notes call for: not agreement with a
        // physical force, but with a finite difference of the very same
        // finite-grid energy, so an omitted partition or moving-point
        // derivative cannot hide behind quadrature error.
        //
        // The tolerance is set by the deliberately cheap grid this test uses,
        // not by the derivative. Refining 60/17 -> 90/29 takes the worst
        // component from 2.85e-6 to 6.24e-9 here, and from 1.36e-4 to 3.47e-6
        // on water. An omitted term would plateau under refinement instead of
        // falling with it, which is what makes that scaling the real evidence
        // of correctness.
        let geometry = "2
h2
H 0.0 0.0 0.0
H 0.0 0.0 1.4
";
        let electrons = 2usize;
        let (centers, numbers, nuclei, orbital, auxiliary_species) = pieces(geometry);
        let (basis, auxiliary, grid) = assemble(&centers, &numbers, &orbital, &auxiliary_species);

        let converged = restricted_kohn_sham_nao(
            &basis,
            &auxiliary,
            &grid,
            &nuclei,
            electrons,
            &LdaModel { functional: Svwn5 },
            &scf_options(),
        )
        .unwrap();

        let analytic = restricted_kohn_sham_gradient_nao(
            &basis,
            &auxiliary,
            &grid,
            &centers,
            &nuclei,
            &converged,
            &LdaModel { functional: Svwn5 },
            &scf_options(),
        )
        .unwrap();

        let step = 5.0e-4;
        let mut worst: f64 = 0.0;
        for atom in 0..centers.len() {
            for alpha in 0..3 {
                let mut plus = centers.clone();
                plus[atom][alpha] += step;
                let mut minus = centers.clone();
                minus[atom][alpha] -= step;
                let numeric =
                    (total_energy(&plus, &numbers, &orbital, &auxiliary_species, electrons)
                        - total_energy(&minus, &numbers, &orbital, &auxiliary_species, electrons))
                        / (2.0 * step);
                let difference = (numeric - analytic[(atom, alpha)]).abs();
                worst = worst.max(difference);
            }
        }
        assert!(
            worst < 5.0e-4,
            "worst total-force error {worst:.3e} Ha/bohr"
        );
    }

    #[test]
    fn the_total_force_sums_to_zero() {
        let geometry = "3
water
O 0.00000 0.00000 0.12008
H 0.00000 0.71604 -0.48061
H 0.00000 -0.71604 -0.48061
";
        let (centers, numbers, nuclei, orbital, auxiliary_species) = pieces(geometry);
        let (basis, auxiliary, grid) = assemble(&centers, &numbers, &orbital, &auxiliary_species);
        let converged = restricted_kohn_sham_nao(
            &basis,
            &auxiliary,
            &grid,
            &nuclei,
            10,
            &LdaModel { functional: Svwn5 },
            &scf_options(),
        )
        .unwrap();
        let gradient = restricted_kohn_sham_gradient_nao(
            &basis,
            &auxiliary,
            &grid,
            &centers,
            &nuclei,
            &converged,
            &LdaModel { functional: Svwn5 },
            &scf_options(),
        )
        .unwrap();
        for alpha in 0..3 {
            let sum: f64 = (0..centers.len()).map(|atom| gradient[(atom, alpha)]).sum();
            assert!(sum.abs() < 1.0e-6, "net force along {alpha} = {sum:.3e}");
        }
    }

    #[test]
    fn the_total_pbe_force_matches_a_finite_difference_of_the_same_grid_energy() {
        // The closed-shell PBE-class target. Same acceptance criterion as the
        // LDA case, but now exercising the sigma channel and the AO Hessians
        // through the whole force assembly rather than the XC term alone.
        let geometry = "2
h2
H 0.0 0.0 0.0
H 0.0 0.0 1.4
";
        let electrons = 2usize;
        let (centers, numbers, nuclei, orbital, auxiliary_species) = pieces(geometry);
        let (basis, auxiliary, grid) = assemble(&centers, &numbers, &orbital, &auxiliary_species);

        let converged = restricted_kohn_sham_nao(
            &basis,
            &auxiliary,
            &grid,
            &nuclei,
            electrons,
            &GgaModel::pure(Pbe::default()),
            &scf_options(),
        )
        .unwrap();
        let analytic = restricted_kohn_sham_gradient_nao(
            &basis,
            &auxiliary,
            &grid,
            &centers,
            &nuclei,
            &converged,
            &GgaModel::pure(Pbe::default()),
            &scf_options(),
        )
        .unwrap();

        let step = 5.0e-4;
        let mut worst: f64 = 0.0;
        for atom in 0..centers.len() {
            for alpha in 0..3 {
                let mut plus = centers.clone();
                plus[atom][alpha] += step;
                let mut minus = centers.clone();
                minus[atom][alpha] -= step;
                let numeric =
                    (pbe_energy(&plus, &numbers, &orbital, &auxiliary_species, electrons)
                        - pbe_energy(&minus, &numbers, &orbital, &auxiliary_species, electrons))
                        / (2.0 * step);
                worst = worst.max((numeric - analytic[(atom, alpha)]).abs());
            }
        }
        assert!(worst < 5.0e-4, "worst PBE force error {worst:.3e} Ha/bohr");
    }

    fn hybrid_energy(
        centers: &[[f64; 3]],
        numbers: &[u32],
        orbital: &[Arc<SpeciesBasis>],
        auxiliary_species: &[Arc<SpeciesAuxiliary>],
        electrons: usize,
    ) -> f64 {
        let (basis, auxiliary, grid) = assemble(centers, numbers, orbital, auxiliary_species);
        let nuclei: Vec<([f64; 3], f64)> = centers
            .iter()
            .zip(numbers)
            .map(|(&center, &z)| (center, f64::from(z)))
            .collect();
        restricted_kohn_sham_nao(
            &basis,
            &auxiliary,
            &grid,
            &nuclei,
            electrons,
            &hybrid_model(),
            &scf_options(),
        )
        .unwrap()
        .total_energy
    }

    /// A PBE0-shaped hybrid: PBE semilocal parts with a quarter exact exchange.
    fn hybrid_model() -> GgaModel<Pbe> {
        GgaModel {
            functional: Pbe::default(),
            exchange_fraction: 0.25,
        }
    }

    #[test]
    fn the_total_hybrid_force_matches_a_finite_difference_of_the_same_grid_energy() {
        // Closed-shell hybrid GGA: the semilocal channels plus the RI-V exact
        // exchange derivative, which is the piece with no LDA analogue.
        let geometry = "2
h2
H 0.0 0.0 0.0
H 0.0 0.0 1.4
";
        let electrons = 2usize;
        let (centers, numbers, nuclei, orbital, auxiliary_species) = pieces(geometry);
        let (basis, auxiliary, grid) = assemble(&centers, &numbers, &orbital, &auxiliary_species);

        let converged = restricted_kohn_sham_nao(
            &basis,
            &auxiliary,
            &grid,
            &nuclei,
            electrons,
            &hybrid_model(),
            &scf_options(),
        )
        .unwrap();
        let analytic = restricted_kohn_sham_gradient_nao(
            &basis,
            &auxiliary,
            &grid,
            &centers,
            &nuclei,
            &converged,
            &hybrid_model(),
            &scf_options(),
        )
        .unwrap();

        let step = 5.0e-4;
        let mut worst: f64 = 0.0;
        for atom in 0..centers.len() {
            for alpha in 0..3 {
                let mut plus = centers.clone();
                plus[atom][alpha] += step;
                let mut minus = centers.clone();
                minus[atom][alpha] -= step;
                let numeric =
                    (hybrid_energy(&plus, &numbers, &orbital, &auxiliary_species, electrons)
                        - hybrid_energy(&minus, &numbers, &orbital, &auxiliary_species, electrons))
                        / (2.0 * step);
                worst = worst.max((numeric - analytic[(atom, alpha)]).abs());
            }
        }
        assert!(
            worst < 5.0e-4,
            "worst hybrid force error {worst:.3e} Ha/bohr"
        );

        for alpha in 0..3 {
            let sum: f64 = (0..centers.len()).map(|a| analytic[(a, alpha)]).sum();
            assert!(sum.abs() < 1.0e-6, "net hybrid force {alpha} = {sum:.3e}");
        }
    }

    #[cfg(feature = "libxc")]
    fn tpss() -> LibxcMggaPair {
        LibxcMggaPair::new("mgga_x_tpss", "mgga_c_tpss").unwrap()
    }

    #[cfg(feature = "libxc")]
    fn mgga_energy(
        centers: &[[f64; 3]],
        numbers: &[u32],
        orbital: &[Arc<SpeciesBasis>],
        auxiliary_species: &[Arc<SpeciesAuxiliary>],
        electrons: usize,
        exchange_fraction: f64,
    ) -> f64 {
        let (basis, auxiliary, grid) = assemble(centers, numbers, orbital, auxiliary_species);
        let nuclei: Vec<([f64; 3], f64)> = centers
            .iter()
            .zip(numbers)
            .map(|(&center, &z)| (center, f64::from(z)))
            .collect();
        restricted_kohn_sham_nao(
            &basis,
            &auxiliary,
            &grid,
            &nuclei,
            electrons,
            &MggaModel {
                functional: tpss(),
                exchange_fraction,
            },
            &scf_options(),
        )
        .unwrap()
        .total_energy
    }

    #[cfg(feature = "libxc")]
    fn check_mgga_force(exchange_fraction: f64, tolerance: f64) {
        let geometry = "2
h2
H 0.0 0.0 0.0
H 0.0 0.0 1.4
";
        let electrons = 2usize;
        let (centers, numbers, nuclei, orbital, auxiliary_species) = pieces(geometry);
        let (basis, auxiliary, grid) = assemble(&centers, &numbers, &orbital, &auxiliary_species);
        let model = MggaModel {
            functional: tpss(),
            exchange_fraction,
        };

        let converged = restricted_kohn_sham_nao(
            &basis,
            &auxiliary,
            &grid,
            &nuclei,
            electrons,
            &model,
            &scf_options(),
        )
        .unwrap();
        let analytic = restricted_kohn_sham_gradient_nao(
            &basis,
            &auxiliary,
            &grid,
            &centers,
            &nuclei,
            &converged,
            &model,
            &scf_options(),
        )
        .unwrap();

        let step = 5.0e-4;
        let mut worst: f64 = 0.0;
        for atom in 0..centers.len() {
            for alpha in 0..3 {
                let mut plus = centers.clone();
                plus[atom][alpha] += step;
                let mut minus = centers.clone();
                minus[atom][alpha] -= step;
                let numeric = (mgga_energy(
                    &plus,
                    &numbers,
                    &orbital,
                    &auxiliary_species,
                    electrons,
                    exchange_fraction,
                ) - mgga_energy(
                    &minus,
                    &numbers,
                    &orbital,
                    &auxiliary_species,
                    electrons,
                    exchange_fraction,
                )) / (2.0 * step);
                worst = worst.max((numeric - analytic[(atom, alpha)]).abs());
            }
        }
        assert!(
            worst < tolerance,
            "worst meta-GGA force error {worst:.3e} Ha/bohr"
        );
        for alpha in 0..3 {
            let sum: f64 = (0..centers.len()).map(|a| analytic[(a, alpha)]).sum();
            assert!(sum.abs() < 1.0e-6, "net meta-GGA force {alpha} = {sum:.3e}");
        }
    }

    #[test]
    #[cfg(feature = "libxc")]
    fn the_total_mgga_force_matches_a_finite_difference() {
        // Pure tau-dependent meta-GGA, closed shell.
        check_mgga_force(0.0, 5.0e-4);
    }

    #[test]
    #[cfg(feature = "libxc")]
    fn the_total_hybrid_mgga_force_matches_a_finite_difference() {
        // Hybrid meta-GGA: every channel at once -- rho, sigma, tau, and RI-V
        // exact exchange.
        check_mgga_force(0.25, 5.0e-4);
    }
}
