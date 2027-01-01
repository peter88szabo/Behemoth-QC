//! Analytic nuclear gradient of the NAO unrestricted Kohn-Sham energy.
//!
//! ```text
//! dE/dR = dE_nuc/dR
//!       + sum_uv (D_a + D_b)_uv d(T + V_nuc)_uv/dR
//!       + dE_J/dR                                     (RI-V, total density)
//!       + dE_xc/dR                                    (spin-resolved)
//!       - sum_uv Wg_uv dS_uv/dR                       (Pulay)
//! ```
//!
//! with the energy-weighted density summed over spins,
//! `Wg = sum_s sum_i eps^s_i C^s_i C^s_i^T`, at occupation one per spin. The
//! Coulomb term sees only the total density, so it needs no spin resolution at
//! all; every spin dependence enters through the exchange-correlation term.

use anyhow::{bail, Context, Result};
use ndarray::Array2;

use super::auxiliary_basis::MolecularAuxiliary;
use super::basis::NaoBasis;
use super::grid::molecular_grid::NaoGrid;
use super::one_electron_gradient::{
    kinetic_gradient_contracted, local_operator_gradient_contracted, LocalOperator,
};
use super::ri_v::exchange_gradient::exchange_gradient_spin;
use super::ri_v::gradient::coulomb_gradient_contracted;
use super::scf::NaoRhfOptions;
use super::scf_uks::{NaoUksResult, NaoUksXcModel};

/// Analytic `dE/dR` for a converged NAO unrestricted state, `(atoms, 3)`.
#[allow(clippy::too_many_arguments)]
pub fn unrestricted_kohn_sham_gradient_nao(
    basis: &NaoBasis,
    auxiliary: &MolecularAuxiliary,
    grid: &NaoGrid,
    centers: &[[f64; 3]],
    nuclei: &[([f64; 3], f64)],
    result: &NaoUksResult,
    model: &dyn NaoUksXcModel,
    options: &NaoRhfOptions,
) -> Result<Array2<f64>> {
    if nuclei.len() != centers.len() {
        bail!(
            "{} nuclei but {} basis centers; external point charges are not yet \
             handled by this gradient",
            nuclei.len(),
            centers.len()
        );
    }

    let total_density = &result.alpha_density + &result.beta_density;
    let energy_weighted = energy_weighted_density(result);

    let mut gradient = super::rks_gradient::nuclear_repulsion_gradient_for(nuclei);

    gradient = gradient
        + kinetic_gradient_contracted(
            basis,
            grid,
            centers,
            total_density.view(),
            &options.tolerances,
        );
    gradient = gradient
        + local_operator_gradient_contracted(
            basis,
            grid,
            centers,
            total_density.view(),
            &LocalOperator::NuclearAttraction(nuclei),
            &options.tolerances,
        );
    gradient = gradient
        - local_operator_gradient_contracted(
            basis,
            grid,
            centers,
            energy_weighted.view(),
            &LocalOperator::Identity,
            &options.tolerances,
        );

    let metric = &result.metric;
    let tensor = &result.tensor;
    gradient = gradient
        + coulomb_gradient_contracted(
            basis,
            auxiliary,
            grid,
            metric,
            tensor,
            centers,
            total_density.view(),
            &options.tolerances,
        )?;

    // Exact exchange: one occupation-one term per spin channel.
    let exchange_fraction = model.exchange_fraction();
    if exchange_fraction != 0.0 {
        for (orbitals, occupied) in [
            (&result.alpha_orbitals, result.alpha_electrons),
            (&result.beta_orbitals, result.beta_electrons),
        ] {
            if occupied == 0 {
                continue;
            }
            let block = orbitals.slice(ndarray::s![.., ..occupied]).to_owned();
            gradient = gradient
                + exchange_fraction
                    * exchange_gradient_spin(
                        basis,
                        auxiliary,
                        grid,
                        metric,
                        tensor,
                        centers,
                        &block,
                        &options.tolerances,
                    )?;
        }
    }

    gradient = gradient
        + model
            .gradient_unrestricted(
                basis,
                grid,
                centers,
                &result.alpha_density,
                &result.beta_density,
                &options.tolerances,
            )
            .with_context(|| {
                format!(
                    "unrestricted exchange-correlation gradient for {}",
                    model.name()
                )
            })?;

    Ok(gradient)
}

/// `Wg = sum_s sum_i^occ_s eps^s_i C^s_i C^s_i^T`, occupation one per spin.
fn energy_weighted_density(result: &NaoUksResult) -> Array2<f64> {
    let n = result.alpha_orbitals.nrows();
    let mut weighted = Array2::<f64>::zeros((n, n));
    for (orbitals, energies, occupied) in [
        (
            &result.alpha_orbitals,
            &result.alpha_orbital_energies,
            result.alpha_electrons,
        ),
        (
            &result.beta_orbitals,
            &result.beta_orbital_energies,
            result.beta_electrons,
        ),
    ] {
        for orbital in 0..occupied.min(energies.len()) {
            let energy = energies[orbital];
            for row in 0..n {
                let left = orbitals[(row, orbital)];
                if left == 0.0 {
                    continue;
                }
                for column in 0..n {
                    weighted[(row, column)] += energy * left * orbitals[(column, orbital)];
                }
            }
        }
    }
    weighted
}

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
    use crate::integrals::nao_engine::scf_uks::unrestricted_kohn_sham_nao;
    use crate::integrals::nao_engine::tolerances::NaoTolerances;
    use crate::integrals::nao_engine::xc::{GgaModel, LdaModel, MggaModel};
    use crate::molecule::Molecule;

    /// BeH radical: a doublet whose singly-occupied orbital is a sigma, so it
    /// is non-degenerate and the finite difference is not fighting a density
    /// that hops between equivalent solutions the way OH's pi hole does. Two
    /// atoms keeps the twelve finite-difference SCF runs affordable at a grid
    /// fine enough to resolve the derivative.
    const BEH: &str = "2
beryllium hydride
Be 0.0 0.0 0.0
H 0.0 0.0 1.3426
";

    fn exact_tolerances() -> NaoTolerances {
        NaoTolerances {
            orbital_value: 0.0,
            grid_weight: 0.0,
            ..NaoTolerances::default()
        }
    }

    fn grid_options() -> NaoGridOptions {
        // Measured, not guessed: on CH3 the worst component falls
        // 1.18e-3 -> 7.25e-6 -> 4.74e-7 as the grid goes 60/17 -> 90/29 ->
        // 120/35. A coarse grid limits the comparison, not the derivative.
        NaoGridOptions {
            radial_shells: 90,
            angular_exactness: 29,
            tolerances: exact_tolerances(),
            ..Default::default()
        }
    }

    fn scf_options() -> NaoRhfOptions {
        let mut options = NaoRhfOptions::unrestricted_defaults();
        options.tolerances = exact_tolerances();
        options.scf.energy_tolerance = 1.0e-12;
        options.scf.orbital_gradient_tolerance = 1.0e-8;
        options
    }

    #[allow(clippy::type_complexity)]
    fn pieces(
        geometry: &str,
    ) -> (
        Vec<[f64; 3]>,
        Vec<u32>,
        Vec<([f64; 3], f64)>,
        Vec<Arc<SpeciesBasis>>,
        Vec<Arc<SpeciesAuxiliary>>,
    ) {
        let mut molecule = Molecule::new(geometry).charge(0).multi(2).basis("sto-3g");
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
            .map(|s| Arc::new(generate_species_auxiliary(s, &AuxiliaryOptions::default()).unwrap()))
            .collect();
        let centers: Vec<[f64; 3]> = molecule.atom.iter().map(|a| a.coord).collect();
        let numbers: Vec<u32> = molecule.atom.iter().map(|a| u32::from(a.nproton)).collect();
        let nuclei: Vec<([f64; 3], f64)> = molecule
            .atom
            .iter()
            .map(|a| (a.coord, f64::from(a.nproton)))
            .collect();
        (centers, numbers, nuclei, orbital, auxiliary)
    }

    #[allow(clippy::type_complexity)]
    fn assemble(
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
            .map(|s| s.r_cut())
            .chain(auxiliary.placed().iter().map(|p| p.channel.r_cut()))
            .collect();
        let grid = NaoGrid::build(centers, numbers, &grid_options().covering(cutoffs)).unwrap();
        (basis, auxiliary, grid)
    }

    fn energy_at(
        centers: &[[f64; 3]],
        numbers: &[u32],
        orbital: &[Arc<SpeciesBasis>],
        auxiliary_species: &[Arc<SpeciesAuxiliary>],
        model: &dyn NaoUksXcModel,
    ) -> f64 {
        let (basis, auxiliary, grid) = assemble(centers, numbers, orbital, auxiliary_species);
        let nuclei: Vec<([f64; 3], f64)> = centers
            .iter()
            .zip(numbers)
            .map(|(&c, &z)| (c, f64::from(z)))
            .collect();
        unrestricted_kohn_sham_nao(
            &basis,
            &auxiliary,
            &grid,
            &nuclei,
            3,
            2,
            model,
            &scf_options(),
        )
        .unwrap()
        .total_energy
    }

    fn check(model: &dyn NaoUksXcModel, tolerance: f64) {
        let (centers, numbers, nuclei, orbital, auxiliary_species) = pieces(BEH);
        let (basis, auxiliary, grid) = assemble(&centers, &numbers, &orbital, &auxiliary_species);
        let converged = unrestricted_kohn_sham_nao(
            &basis,
            &auxiliary,
            &grid,
            &nuclei,
            3,
            2,
            model,
            &scf_options(),
        )
        .unwrap();
        let analytic = unrestricted_kohn_sham_gradient_nao(
            &basis,
            &auxiliary,
            &grid,
            &centers,
            &nuclei,
            &converged,
            model,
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
                let numeric = (energy_at(&plus, &numbers, &orbital, &auxiliary_species, model)
                    - energy_at(&minus, &numbers, &orbital, &auxiliary_species, model))
                    / (2.0 * step);
                worst = worst.max((numeric - analytic[(atom, alpha)]).abs());
            }
        }
        assert!(
            worst < tolerance,
            "worst open-shell force error {worst:.3e} Ha/bohr"
        );

        for alpha in 0..3 {
            let sum: f64 = (0..centers.len()).map(|a| analytic[(a, alpha)]).sum();
            assert!(
                sum.abs() < 1.0e-6,
                "net open-shell force {alpha} = {sum:.3e}"
            );
        }
    }

    #[test]
    fn the_open_shell_lda_force_matches_a_finite_difference() {
        check(&LdaModel { functional: Svwn5 }, 5.0e-5);
    }

    #[test]
    fn the_open_shell_pbe_force_matches_a_finite_difference() {
        check(&GgaModel::pure(Pbe::default()), 5.0e-5);
    }

    #[test]
    fn the_open_shell_hybrid_force_matches_a_finite_difference() {
        // The full target: a PBE0-shaped hybrid on an open-shell doublet, so
        // the spin-resolved semilocal channels and one RI-V exact-exchange
        // derivative per spin all contribute at once.
        check(
            &GgaModel {
                functional: Pbe::default(),
                exchange_fraction: 0.25,
            },
            5.0e-5,
        );
    }

    #[cfg(feature = "libxc")]
    fn tpss() -> LibxcMggaPair {
        LibxcMggaPair::new("mgga_x_tpss", "mgga_c_tpss").unwrap()
    }

    #[test]
    #[cfg(feature = "libxc")]
    fn the_open_shell_mgga_force_matches_a_finite_difference() {
        // Pure tau-dependent meta-GGA on an open-shell doublet.
        check(&MggaModel::pure(tpss()), 5.0e-5);
    }

    #[test]
    #[cfg(feature = "libxc")]
    fn the_open_shell_hybrid_mgga_force_matches_a_finite_difference() {
        // The deepest rung reached here: spin-resolved rho, sigma, and tau
        // channels plus one RI-V exact-exchange derivative per spin.
        check(
            &MggaModel {
                functional: tpss(),
                exchange_fraction: 0.25,
            },
            5.0e-5,
        );
    }
}
