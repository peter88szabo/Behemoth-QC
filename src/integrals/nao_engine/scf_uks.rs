//! Unrestricted Kohn-Sham DFT driven by the NAO backend.
//!
//! ```text
//! F_s = H_core + J[D_a + D_b] - a_x K[D_s] + V_xc,s[D_a, D_b]
//! E   = tr[(D_a + D_b) H] + 1/2 tr[(D_a + D_b) J]
//!       - (a_x/2) sum_s tr[D_s K[D_s]] + E_xc + E_nuc
//! ```
//!
//! Spin densities use occupation one, not two, so `K` enters with coefficient
//! `a_x` rather than `a_x/2` as it does in the restricted closed-shell form.
//!
//! The restricted loop in `crate::solver::restricted_scf` cannot be reused
//! directly because it drives a single Fock matrix. Rather than duplicate its
//! convergence logic, this loop reuses the same primitives: the shared DIIS
//! accumulator and the same orthonormal-basis commutator error, applied to the
//! two spin channels stacked into one vector so they extrapolate together.

use anyhow::{bail, Context, Result};
use ndarray::Array2;

use crate::lowdin_gendiag::{diag_in_orthonormal_basis_with_linalg, lowdin_orthogonalizer};
use crate::numeric::linalg::{orthonormal_commutator_error_array2, Backend, LinAlg};
use crate::solver::diis::Diis;
use crate::solver::restricted_scf::apply_spin_level_shift;

use super::auxiliary_basis::MolecularAuxiliary;
use super::basis::NaoBasis;
use super::grid::molecular_grid::NaoGrid;
use super::one_electron::one_electron_matrices;
use super::ri_v::metric::CoulombMetric;
use super::ri_v::three_center::ThreeCenterTensor;
use super::scf::{
    initial_density_matrix, nuclear_repulsion_energy, symmetric_to_dense, NaoRhfOptions,
};
use super::xc::unrestricted::UksXcResult;

/// A spin-polarized exchange-correlation treatment.
pub trait NaoUksXcModel: Send + Sync {
    fn name(&self) -> &'static str;

    fn exchange_fraction(&self) -> f64 {
        0.0
    }

    fn evaluate_unrestricted(
        &self,
        basis: &NaoBasis,
        grid: &NaoGrid,
        alpha_density: &Array2<f64>,
        beta_density: &Array2<f64>,
        tolerances: &super::tolerances::NaoTolerances,
    ) -> Result<UksXcResult>;

    /// `dE_xc/dR` at fixed spin densities, shaped `(atoms, 3)`.
    fn gradient_unrestricted(
        &self,
        _basis: &NaoBasis,
        _grid: &NaoGrid,
        _centers: &[[f64; 3]],
        _alpha_density: &Array2<f64>,
        _beta_density: &Array2<f64>,
        _tolerances: &super::tolerances::NaoTolerances,
    ) -> Result<Array2<f64>> {
        bail!(
            "the unrestricted exchange-correlation gradient is not implemented for {}",
            self.name()
        )
    }
}

/// Converged unrestricted Kohn-Sham result.
#[derive(Clone, Debug)]
pub struct NaoUksResult {
    pub total_energy: f64,
    pub electronic_energy: f64,
    pub nuclear_repulsion: f64,
    pub exchange_correlation_energy: f64,
    pub alpha_orbital_energies: Vec<f64>,
    pub beta_orbital_energies: Vec<f64>,
    pub alpha_orbitals: Array2<f64>,
    pub beta_orbitals: Array2<f64>,
    pub alpha_density: Array2<f64>,
    pub beta_density: Array2<f64>,
    pub alpha_electrons: usize,
    pub beta_electrons: usize,
    pub iterations: usize,
    /// `<S^2>` for the converged determinant, a spin-contamination diagnostic.
    pub spin_squared: f64,
    /// Geometry-dependent RI objects retained for analytic gradients.
    pub(crate) metric: CoulombMetric,
    pub(crate) tensor: ThreeCenterTensor,
}

/// Runs unrestricted Kohn-Sham DFT in the NAO basis.
#[allow(clippy::too_many_arguments)]
pub fn unrestricted_kohn_sham_nao(
    basis: &NaoBasis,
    auxiliary: &MolecularAuxiliary,
    grid: &NaoGrid,
    nuclei: &[([f64; 3], f64)],
    alpha_electrons: usize,
    beta_electrons: usize,
    model: &dyn NaoUksXcModel,
    options: &NaoRhfOptions,
) -> Result<NaoUksResult> {
    let n = basis.orbital_count();
    if alpha_electrons > n || beta_electrons > n {
        bail!("{alpha_electrons}/{beta_electrons} electrons do not fit in {n} orbitals");
    }
    if alpha_electrons < beta_electrons {
        bail!("alpha must hold at least as many electrons as beta");
    }

    let linalg = LinAlg::new(Backend::Auto)
        .context("initializing linear algebra for NAO unrestricted Kohn-Sham")?;

    let (overlap_packed, kinetic_packed, nuclear_packed) =
        one_electron_matrices(basis, grid, nuclei, &options.tolerances)?;
    let overlap = symmetric_to_dense(&overlap_packed, n);
    let kinetic = symmetric_to_dense(&kinetic_packed, n);
    let nuclear = symmetric_to_dense(&nuclear_packed, n);
    let core = &kinetic + &nuclear;
    let orthogonalizer = lowdin_orthogonalizer(&overlap, options.overlap_eigenvalue_floor)
        .context("constructing the NAO Löwdin orthogonalizer")?;

    let metric = CoulombMetric::build(auxiliary, grid, &options.metric)?;
    let tensor = ThreeCenterTensor::build(basis, auxiliary, grid, &metric, &options.tolerances)?;
    let nuclear_repulsion = nuclear_repulsion_energy(nuclei);
    let exchange_fraction = model.exchange_fraction();

    // One closed-shell-style guess, split by spin population. The two channels
    // then separate on their own through the different Aufbau fillings, which
    // is what breaks the symmetry for an open-shell state.
    let total_electrons = alpha_electrons + beta_electrons;
    let guess = initial_density_matrix(
        &linalg,
        basis,
        &overlap,
        &core,
        &orthogonalizer,
        nuclei,
        total_electrons.max(1),
        options,
    )?;
    let scale = if total_electrons > 0 {
        1.0 / total_electrons as f64
    } else {
        0.0
    };
    let mut alpha_density = &guess * (alpha_electrons as f64 * scale);
    let mut beta_density = &guess * (beta_electrons as f64 * scale);

    let mut diis = Diis::new(options.scf.diis_subspace.max(2));
    let mut previous_energy = f64::INFINITY;
    let mut converged = false;
    let mut iterations = 0usize;
    // Kept so a failure can say *which* criterion did not settle, which is the
    // difference between a real bug and a system that needs a level shift.
    let mut last_energy_change = f64::INFINITY;
    let mut last_density_change = f64::INFINITY;
    let mut last_commutator = f64::INFINITY;

    let mut alpha_energies = Vec::new();
    let mut beta_energies = Vec::new();
    let mut alpha_orbitals = Array2::<f64>::zeros((n, n));
    let mut beta_orbitals = Array2::<f64>::zeros((n, n));
    let mut xc = UksXcResult {
        energy: 0.0,
        alpha: Array2::zeros((n, n)),
        beta: Array2::zeros((n, n)),
        alpha_electrons: 0.0,
        beta_electrons: 0.0,
    };
    let mut electronic_energy = 0.0;

    for iteration in 0..options.scf.max_iterations {
        iterations = iteration + 1;
        let total_density = &alpha_density + &beta_density;
        let coulomb = tensor.coulomb_matrix(&total_density)?;
        xc = model.evaluate_unrestricted(
            basis,
            grid,
            &alpha_density,
            &beta_density,
            &options.tolerances,
        )?;

        let mut fock_alpha = &core + &coulomb + &xc.alpha;
        let mut fock_beta = &core + &coulomb + &xc.beta;
        let mut exchange_energy = 0.0;
        if exchange_fraction != 0.0 {
            let k_alpha = tensor.exchange_matrix_from_density(&alpha_density)?;
            let k_beta = tensor.exchange_matrix_from_density(&beta_density)?;
            fock_alpha = fock_alpha - &(exchange_fraction * &k_alpha);
            fock_beta = fock_beta - &(exchange_fraction * &k_beta);
            exchange_energy = -0.5
                * exchange_fraction
                * (dot(&alpha_density, &k_alpha) + dot(&beta_density, &k_beta));
        }

        let energy = dot(&total_density, &core)
            + 0.5 * dot(&total_density, &coulomb)
            + exchange_energy
            + xc.energy;
        electronic_energy = energy;

        // DIIS on both channels together, so they extrapolate consistently.
        let error_alpha = orthonormal_commutator_error_array2(
            &linalg,
            &fock_alpha,
            &alpha_density,
            &overlap,
            &orthogonalizer,
        )?;
        let error_beta = orthonormal_commutator_error_array2(
            &linalg,
            &fock_beta,
            &beta_density,
            &overlap,
            &orthogonalizer,
        )?;
        let commutator_rms = {
            let total: f64 = error_alpha
                .iter()
                .chain(error_beta.iter())
                .map(|v| v * v)
                .sum();
            (total / (error_alpha.len() + error_beta.len()) as f64).sqrt()
        };

        if options.scf.use_acceleration && iteration + 1 >= options.scf.diis_start_iteration {
            let mut stacked = Vec::with_capacity(2 * n * n);
            stacked.extend(fock_alpha.iter().copied());
            stacked.extend(fock_beta.iter().copied());
            let mut stacked_error = error_alpha.clone();
            stacked_error.extend_from_slice(&error_beta);
            diis.push(stacked, stacked_error);
            if let Some(extrapolated) = diis.extrapolate() {
                fock_alpha = Array2::from_shape_vec((n, n), extrapolated[..n * n].to_vec())
                    .expect("square alpha Fock");
                fock_beta = Array2::from_shape_vec((n, n), extrapolated[n * n..].to_vec())
                    .expect("square beta Fock");
            }
        }

        // Level shift, using the same Saunders-Hillier projector the
        // restricted driver uses. An open-shell radical with a degenerate
        // singly-occupied set -- OH is the canonical case -- otherwise lets
        // the hole hop between the two pi orbitals forever: the energy and the
        // commutator both look converged while the density oscillates.
        if options.scf.level_shift > 0.0
            && commutator_rms > options.scf.level_shift_removal_threshold
        {
            apply_spin_level_shift(
                &linalg,
                &mut fock_alpha,
                &alpha_density,
                &overlap,
                options.scf.level_shift,
            );
            apply_spin_level_shift(
                &linalg,
                &mut fock_beta,
                &beta_density,
                &overlap,
                options.scf.level_shift,
            );
        }

        let (energies_a, orbitals_a) =
            diag_in_orthonormal_basis_with_linalg(&linalg, &fock_alpha, &orthogonalizer, 1)?;
        let (energies_b, orbitals_b) =
            diag_in_orthonormal_basis_with_linalg(&linalg, &fock_beta, &orthogonalizer, 1)?;

        let mut new_alpha = spin_density(&orbitals_a, alpha_electrons);
        let mut new_beta = spin_density(&orbitals_b, beta_electrons);
        if options.scf.density_damping > 0.0 {
            let keep = options.scf.density_damping;
            new_alpha = &new_alpha * (1.0 - keep) + &alpha_density * keep;
            new_beta = &new_beta * (1.0 - keep) + &beta_density * keep;
        }
        let density_change = ((&new_alpha - &alpha_density)
            .iter()
            .chain((&new_beta - &beta_density).iter())
            .map(|v| v * v)
            .sum::<f64>()
            / (2.0 * (n * n) as f64))
            .sqrt();

        alpha_density = new_alpha;
        beta_density = new_beta;
        alpha_energies = energies_a.to_vec();
        beta_energies = energies_b.to_vec();
        alpha_orbitals = orbitals_a;
        beta_orbitals = orbitals_b;

        let energy_change = (energy - previous_energy).abs();
        previous_energy = energy;
        last_energy_change = energy_change;
        last_density_change = density_change;
        last_commutator = commutator_rms;
        // Stationarity is [F, P] = 0 together with a settled energy. The
        // density RMS is recorded but deliberately not required, because an
        // open-shell state with a degenerate singly-occupied set has several
        // exactly equivalent solutions and the iteration can alternate between
        // them forever: OH/STO-3G sits at delta E = 0 and commutator 2e-11
        // while the density swaps its pi hole at RMS 0.17 every cycle. Either
        // solution is a correct answer, so demanding a static density would
        // reject a converged calculation. A density that moves while the
        // commutator is *not* small still fails, which is the case that
        // actually indicates trouble.
        if iteration > 0
            && energy_change < options.scf.energy_tolerance
            && commutator_rms < options.scf.orbital_gradient_tolerance
        {
            converged = true;
            break;
        }
    }

    if !converged {
        bail!(
            "NAO unrestricted Kohn-Sham did not converge in {} iterations: \
             delta E={last_energy_change:.3e} (need {:.1e}), \
             RMS delta P={last_density_change:.3e} (reported, not required; \
             a large value with a small commutator means degenerate solutions \
             are alternating), \
             RMS commutator={last_commutator:.3e} (need {:.1e})",
            options.scf.max_iterations,
            options.scf.energy_tolerance,
            options.scf.orbital_gradient_tolerance
        );
    }

    let spin_squared = spin_expectation(
        &linalg,
        &overlap,
        &alpha_orbitals,
        &beta_orbitals,
        alpha_electrons,
        beta_electrons,
    );

    Ok(NaoUksResult {
        total_energy: electronic_energy + nuclear_repulsion,
        electronic_energy,
        nuclear_repulsion,
        exchange_correlation_energy: xc.energy,
        alpha_orbital_energies: alpha_energies,
        beta_orbital_energies: beta_energies,
        alpha_orbitals,
        beta_orbitals,
        alpha_density,
        beta_density,
        alpha_electrons,
        beta_electrons,
        iterations,
        spin_squared,
        metric,
        tensor,
    })
}

#[inline]
fn dot(left: &Array2<f64>, right: &Array2<f64>) -> f64 {
    left.iter().zip(right.iter()).map(|(a, b)| a * b).sum()
}

/// `D_s = sum_i^occ c_i c_i^T`, occupation one.
fn spin_density(orbitals: &Array2<f64>, occupied: usize) -> Array2<f64> {
    let n = orbitals.nrows();
    let mut density = Array2::<f64>::zeros((n, n));
    for orbital in 0..occupied {
        for row in 0..n {
            let left = orbitals[(row, orbital)];
            if left == 0.0 {
                continue;
            }
            for column in 0..n {
                density[(row, column)] += left * orbitals[(column, orbital)];
            }
        }
    }
    density
}

/// `<S^2>` from the alpha-beta occupied overlap, the usual UHF expression.
fn spin_expectation(
    linalg: &LinAlg,
    overlap: &Array2<f64>,
    alpha_orbitals: &Array2<f64>,
    beta_orbitals: &Array2<f64>,
    alpha_electrons: usize,
    beta_electrons: usize,
) -> f64 {
    let difference = (alpha_electrons as f64 - beta_electrons as f64) / 2.0;
    let exact = difference * (difference + 1.0);
    if alpha_electrons == 0 || beta_electrons == 0 {
        return exact;
    }
    let occupied_alpha = alpha_orbitals
        .slice(ndarray::s![.., ..alpha_electrons])
        .to_owned();
    let occupied_beta = beta_orbitals
        .slice(ndarray::s![.., ..beta_electrons])
        .to_owned();
    let s_beta = linalg.matmul(overlap, &occupied_beta);
    let mixed = linalg.matmul(&occupied_alpha.t().to_owned(), &s_beta);
    let contamination: f64 = mixed.iter().map(|value| value * value).sum();
    exact + beta_electrons as f64 - contamination
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::correlation::dft::functionals::{Pbe, Svwn5};
    use crate::correlation::dft::{
        unrestricted_kohn_sham_gga, unrestricted_kohn_sham_lda, MolecularGridOptions, RksOptions,
    };
    use crate::integrals::nao_engine::auxiliary::{generate_species_auxiliary, AuxiliaryOptions};
    use crate::integrals::nao_engine::grid::molecular_grid::NaoGridOptions;
    use crate::integrals::nao_engine::numerical_gaussian::{
        auxiliary_generator_from_molecule, species_bases_from_molecule, AuxiliaryEnrichment,
        TabulationOptions,
    };
    use crate::integrals::nao_engine::xc::{GgaModel, LdaModel};
    use crate::molecule::Molecule;

    fn nao_run(
        geometry: &str,
        multiplicity: usize,
        alpha: usize,
        beta: usize,
        model: &dyn NaoUksXcModel,
    ) -> NaoUksResult {
        let mut molecule = Molecule::new(geometry)
            .charge(0)
            .multi(multiplicity)
            .basis("sto-3g");
        let orbital =
            species_bases_from_molecule(&mut molecule, &TabulationOptions::default()).unwrap();
        let generators = auxiliary_generator_from_molecule(
            &mut molecule,
            &TabulationOptions::default(),
            &AuxiliaryEnrichment::default(),
        )
        .unwrap();
        let auxiliary_species: Vec<Arc<_>> = generators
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
        let basis = NaoBasis::new(&centers, &orbital).unwrap();
        let auxiliary = MolecularAuxiliary::new(&centers, &auxiliary_species).unwrap();
        let cutoffs: Vec<f64> = basis
            .shells()
            .iter()
            .map(|shell| shell.r_cut())
            .chain(auxiliary.placed().iter().map(|p| p.channel.r_cut()))
            .collect();
        let grid = NaoGrid::build(
            &centers,
            &numbers,
            &NaoGridOptions {
                radial_shells: 110,
                angular_exactness: 35,
                ..Default::default()
            }
            .covering(cutoffs),
        )
        .unwrap();
        let options = NaoRhfOptions::unrestricted_defaults();
        unrestricted_kohn_sham_nao(
            &basis, &auxiliary, &grid, &nuclei, alpha, beta, model, &options,
        )
        .unwrap()
    }

    fn gaussian_grid() -> MolecularGridOptions {
        MolecularGridOptions {
            radial_points: 99,
            angular_points: 590,
            weight_cutoff: 0.0,
            ..MolecularGridOptions::default()
        }
    }

    /// OH radical: the smallest open-shell system with a real spin density.
    const OH: &str = "2
oh
O 0.0 0.0 0.0
H 0.0 0.0 0.9697
";

    /// Methyl radical: a doublet whose singly-occupied orbital is *not*
    /// degenerate, so it is a clean LDA oracle. Behemoth's own Gaussian UKS
    /// cannot converge OH/SVWN5 either -- it stalls with the same RMS 0.167
    /// density oscillation -- so OH is unusable as an LDA reference.
    const CH3: &str = "4
methyl
C 0.0000 0.0000 0.0000
H 1.0790 0.0000 0.0000
H -0.5395 0.9344 0.0000
H -0.5395 -0.9344 0.0000
";

    #[test]
    fn unrestricted_lda_matches_the_gaussian_reference() {
        let mut molecule = Molecule::new(CH3).charge(0).multi(2).basis("sto-3g");
        let gaussian = unrestricted_kohn_sham_lda(
            &mut molecule,
            &RksOptions {
                grid: gaussian_grid(),
                verbosity: 0,
                ..RksOptions::default()
            },
        )
        .unwrap();
        let nao = nao_run(CH3, 2, 5, 4, &LdaModel { functional: Svwn5 });
        let difference = (nao.total_energy - gaussian.total_energy).abs();
        assert!(
            difference < 2.0e-4,
            "NAO {} vs Gaussian {} (difference {difference:.3e})",
            nao.total_energy,
            gaussian.total_energy
        );
    }

    #[test]
    fn unrestricted_gga_matches_the_gaussian_reference() {
        let mut molecule = Molecule::new(OH).charge(0).multi(2).basis("sto-3g");
        let gaussian = unrestricted_kohn_sham_gga(
            &mut molecule,
            &RksOptions {
                grid: gaussian_grid(),
                verbosity: 0,
                ..RksOptions::default()
            },
            Pbe::default(),
            "PBE",
        )
        .unwrap();
        let nao = nao_run(OH, 2, 5, 4, &GgaModel::pure(Pbe::default()));
        let difference = (nao.total_energy - gaussian.total_energy).abs();
        assert!(
            difference < 2.0e-4,
            "NAO {} vs Gaussian {} (difference {difference:.3e})",
            nao.total_energy,
            gaussian.total_energy
        );
    }

    #[test]
    fn a_closed_shell_system_reproduces_the_restricted_answer() {
        // With equal spin populations the unrestricted solution must collapse
        // onto the restricted one; any drift indicates the spin channels are
        // not being fed identical potentials.
        use crate::integrals::nao_engine::scf_dft::restricted_kohn_sham_nao;
        let water = "3
water
O 0.00000 0.00000 0.12008
H 0.00000 0.71604 -0.48061
H 0.00000 -0.71604 -0.48061
";
        let unrestricted = nao_run(water, 1, 5, 5, &LdaModel { functional: Svwn5 });

        let mut molecule = Molecule::new(water).charge(0).multi(1).basis("sto-3g");
        let orbital =
            species_bases_from_molecule(&mut molecule, &TabulationOptions::default()).unwrap();
        let generators = auxiliary_generator_from_molecule(
            &mut molecule,
            &TabulationOptions::default(),
            &AuxiliaryEnrichment::default(),
        )
        .unwrap();
        let auxiliary_species: Vec<Arc<_>> = generators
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
        let basis = NaoBasis::new(&centers, &orbital).unwrap();
        let auxiliary = MolecularAuxiliary::new(&centers, &auxiliary_species).unwrap();
        let cutoffs: Vec<f64> = basis
            .shells()
            .iter()
            .map(|s| s.r_cut())
            .chain(auxiliary.placed().iter().map(|p| p.channel.r_cut()))
            .collect();
        let grid = NaoGrid::build(
            &centers,
            &numbers,
            &NaoGridOptions {
                radial_shells: 110,
                angular_exactness: 35,
                ..Default::default()
            }
            .covering(cutoffs),
        )
        .unwrap();
        let restricted = restricted_kohn_sham_nao(
            &basis,
            &auxiliary,
            &grid,
            &nuclei,
            10,
            &LdaModel { functional: Svwn5 },
            &NaoRhfOptions::default(),
        )
        .unwrap();
        let difference = (unrestricted.total_energy - restricted.total_energy).abs();
        assert!(
            difference < 1.0e-7,
            "UKS {} vs RKS {} (difference {difference:.3e})",
            unrestricted.total_energy,
            restricted.total_energy
        );
        assert!(
            unrestricted.spin_squared.abs() < 1.0e-8,
            "<S^2> = {} for a closed shell",
            unrestricted.spin_squared
        );
    }

    #[test]
    fn a_doublet_has_the_expected_spin_expectation() {
        // Exact <S^2> for a doublet is 0.75; a small positive excess is normal
        // spin contamination, a large one means the channels have collapsed.
        let nao = nao_run(OH, 2, 5, 4, &LdaModel { functional: Svwn5 });
        assert!(
            (nao.spin_squared - 0.75).abs() < 0.05,
            "<S^2> = {}",
            nao.spin_squared
        );
    }
}
