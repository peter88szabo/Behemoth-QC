//! Analytical nuclear gradients for unrestricted Hartree--Fock determinants.
//!
//! The UHF energy is stationary with respect to independent occupied--virtual
//! alpha and beta orbital rotations. Its first nuclear derivative therefore
//! needs no coupled-perturbed orbital response. The complete derivative is the
//! sum of spin-summed one-electron terms, spin-resolved Coulomb and exchange
//! terms, the overlap Pulay term, and nuclear repulsion.

use std::time::Instant;

use anyhow::{bail, Result};
use ndarray::Array2;

use crate::integrals::molecular_spherical_basis::MolecularSphericalBasis;
use crate::molecule::Molecule;
use crate::molecule_integrals::{CanonicalEriDerivativeDensity, PreparedMolecularOsIntegrals};

use super::gradient::{
    build_nuclear_repulsion_gradient, build_one_electron_gradient, build_pulay_gradient,
    OneElectronGradientBuild,
};
use super::options::{
    HartreeFockTwoElectronMode, RhfBasisRepresentation, RhfEriAlgorithm, RhfOptions,
};
use super::scf::{unrestricted_hartree_fock, UhfResult};
use super::uhf_gradient_result::UhfGradientResult;

/// Screening counters returned with a directly contracted ERI derivative.
#[derive(Clone, Copy, Debug, Default)]
struct UhfGradientEriStatistics {
    considered: usize,
    screened: usize,
    evaluated: usize,
}

/// Runs UHF and evaluates its analytical Cartesian nuclear gradient.
pub fn unrestricted_hartree_fock_gradient(
    molecule: &mut Molecule,
    options: &RhfOptions,
) -> Result<UhfGradientResult> {
    let calculation_start = Instant::now();
    let uhf = unrestricted_hartree_fock(molecule, options)?;
    let mut result = unrestricted_hartree_fock_gradient_from_result(molecule, uhf, options)?;
    result.wall_time_seconds = calculation_start.elapsed().as_secs_f64();
    if options.verbosity > 0 {
        print_uhf_gradient_result(molecule, &result);
    }
    Ok(result)
}

/// Evaluates an analytical gradient from an existing converged UHF result.
///
/// The molecule must contain the same geometry and basis representation that
/// generated the supplied wavefunction. This entry point avoids a second SCF
/// calculation when an application requests several post-SCF properties.
pub fn unrestricted_hartree_fock_gradient_from_result(
    molecule: &mut Molecule,
    uhf: UhfResult,
    options: &RhfOptions,
) -> Result<UhfGradientResult> {
    let preparation_start = Instant::now();
    if let HartreeFockTwoElectronMode::Rijk(fit) = &options.two_electron_mode {
        // Check the reference (including the auxiliary-basis identity and
        // geometry) before rebuilding the same screened Coulomb fit.
        super::hessian::Reference::unrestricted(molecule, &uhf, options)?;
        let provider = crate::correlation::rijk::RiJkProvider::prepare_with_memory_budget(
            molecule,
            options.basis_representation,
            fit,
            options.max_memory_mb,
        )?;
        let seconds = preparation_start.elapsed().as_secs_f64();
        return unrestricted_hartree_fock_gradient_with_provider(
            molecule,
            uhf,
            OpenShellGradientProvider::Fitted(&provider),
            seconds,
        );
    }
    if matches!(uhf.two_electron_mode, HartreeFockTwoElectronMode::Rijk(_)) {
        bail!("an RI-JK reference requires the matching fitted gradient model");
    }
    match options.eri_algorithm {
        RhfEriAlgorithm::ObaraSaika => {
            let mut engine = molecule.prepare_obara_saika_integrals(
                options.eri_screening_tolerance,
                options.eri_shell_screening,
            );
            let preparation_seconds = preparation_start.elapsed().as_secs_f64();
            unrestricted_hartree_fock_gradient_with_provider(
                molecule,
                uhf,
                OpenShellGradientProvider::Exact(&mut engine),
                preparation_seconds,
            )
        }
        RhfEriAlgorithm::McMurchieDavidson | RhfEriAlgorithm::HybridObaraSaika => {
            // McMurchie--Davidson remains an energy option. Its analytical ERI
            // derivative falls back to the validated hybrid Obara--Saika path,
            // exactly as in the established RHF gradient implementation.
            let mut engine = molecule.prepare_hybrid_obara_saika_integrals(
                options.eri_screening_tolerance,
                options.eri_shell_screening,
            );
            let preparation_seconds = preparation_start.elapsed().as_secs_f64();
            unrestricted_hartree_fock_gradient_with_provider(
                molecule,
                uhf,
                OpenShellGradientProvider::Exact(&mut engine),
                preparation_seconds,
            )
        }
    }
}

/// The same fixed-orbital derivative applies to independent UHF spin
/// orbitals and to the nested occupied spaces of a ROHF determinant.
pub(super) enum OpenShellGradientProvider<'a> {
    Exact(&'a mut PreparedMolecularOsIntegrals),
    Fitted(&'a crate::correlation::rijk::RiJkProvider),
}

/// Assembles every UHF gradient contribution around a selected provider.
fn unrestricted_hartree_fock_gradient_with_provider(
    molecule: &mut Molecule,
    uhf: UhfResult,
    provider: OpenShellGradientProvider<'_>,
    eri_gradient_preparation_seconds: f64,
) -> Result<UhfGradientResult> {
    if !uhf.converged {
        bail!("an analytical UHF gradient requires a converged wavefunction");
    }

    molecule.flatten_atom_orbital_info_for_hamiltonian();
    let atom_count = molecule.atom.len();
    let cartesian_nao = molecule.ao_data_flat.len();
    let spherical_basis = (uhf.basis_representation == RhfBasisRepresentation::Spherical)
        .then(|| MolecularSphericalBasis::new(molecule));
    let wavefunction_nao = spherical_basis
        .as_ref()
        .map(MolecularSphericalBasis::spherical_count)
        .unwrap_or(cartesian_nao);
    validate_uhf_gradient_dimensions(&uhf, wavefunction_nao)?;

    let gradient_start = Instant::now();

    // Both spin channels multiply the same one-electron Hamiltonian. Their
    // densities are therefore added before transforming to Cartesian AOs and
    // before evaluating kinetic and electron--nuclear derivatives.
    let OneElectronGradientBuild {
        gradient: one_electron_gradient,
        kinetic_seconds: kinetic_gradient_seconds,
        nuclear_attraction_seconds: nuclear_attraction_gradient_seconds,
        merge_seconds: one_electron_gradient_merge_seconds,
        total_seconds: one_electron_gradient_seconds,
    } = {
        let cartesian_density = if let Some(basis) = &spherical_basis {
            basis.back_transform_density(&uhf.density)?
        } else {
            uhf.density.clone()
        };
        build_one_electron_gradient(molecule, &cartesian_density)?
    };

    // Coulomb depends on the total density, while exchange couples only equal
    // spins. The coefficient object implements those rules for each canonical
    // eightfold-symmetric AO integral and contracts its derivative immediately.
    let two_electron_start = Instant::now();
    let (two_electron_gradient, eri_gradient_statistics) = match provider {
        OpenShellGradientProvider::Fitted(ri) => {
            // J sees D_alpha + D_beta. Each spin contributes its own
            // occupied exchange products with unit exchange fraction.
            let g = ri.unrestricted_gradient(
                molecule,
                &uhf.alpha_density,
                &uhf.beta_density,
                &uhf.alpha_molecular_orbitals,
                &uhf.beta_molecular_orbitals,
                &(0..uhf.alpha_electrons).collect::<Vec<_>>(),
                &(0..uhf.beta_electrons).collect::<Vec<_>>(),
                1.,
            )?;
            (g.total, UhfGradientEriStatistics::default())
        }
        OpenShellGradientProvider::Exact(engine) => {
            let derivative_density =
                OpenShellEriDerivativeDensity::new(&uhf.alpha_density, &uhf.beta_density)?;
            let gradient = if spherical_basis.is_some() {
                engine.build_direct_two_electron_gradient_spherical_with_density(
                    &derivative_density,
                    atom_count,
                )?
            } else {
                engine.build_direct_two_electron_gradient_with_density(
                    &derivative_density,
                    atom_count,
                )?
            };
            let statistics = engine.statistics();
            (
                gradient,
                UhfGradientEriStatistics {
                    considered: statistics.considered_shell_quartets,
                    screened: statistics.schwarz_screened_shell_quartets
                        + statistics.csam_screened_shell_quartets
                        + statistics.density_screened_shell_quartets,
                    evaluated: statistics.evaluated_shell_quartets,
                },
            )
        }
    };
    let two_electron_gradient_seconds = two_electron_start.elapsed().as_secs_f64();

    // Each spin channel has its own occupied orbital energies and coefficients.
    // Their weighted densities add because the overlap derivative is spin blind.
    let pulay_start = Instant::now();
    let weighted_density = uhf_energy_weighted_density(&uhf)?;
    let cartesian_weighted_density = if let Some(basis) = &spherical_basis {
        basis.back_transform_density(&weighted_density)?
    } else {
        weighted_density
    };
    let pulay_gradient = build_pulay_gradient(molecule, &cartesian_weighted_density)?;
    let pulay_gradient_seconds = pulay_start.elapsed().as_secs_f64();

    let nuclear_start = Instant::now();
    let nuclear_repulsion_gradient = build_nuclear_repulsion_gradient(molecule)?;
    let nuclear_repulsion_gradient_seconds = nuclear_start.elapsed().as_secs_f64();

    let embedding = crate::embedding::scf_gradient(molecule, uhf.embedding.as_ref(), &uhf.density)?;
    let mut gradient = vec![[0.0; 3]; atom_count];
    for atom in 0..atom_count {
        for axis in 0..3 {
            gradient[atom][axis] = one_electron_gradient[atom][axis]
                + two_electron_gradient[atom][axis]
                + pulay_gradient[atom][axis]
                + nuclear_repulsion_gradient[atom][axis]
                + embedding
                    .as_ref()
                    .map_or(0.0, |field| field.qm_gradient[atom][axis]);
        }
    }

    let gradient_seconds =
        eri_gradient_preparation_seconds + gradient_start.elapsed().as_secs_f64();
    let wall_time_seconds = uhf.wall_time_seconds + gradient_seconds;
    Ok(UhfGradientResult {
        embedding,
        uhf,
        gradient,
        one_electron_gradient,
        two_electron_gradient,
        pulay_gradient,
        nuclear_repulsion_gradient,
        eri_gradient_shell_quartets_considered: eri_gradient_statistics.considered,
        eri_gradient_shell_quartets_screened: eri_gradient_statistics.screened,
        eri_gradient_shell_quartets_evaluated: eri_gradient_statistics.evaluated,
        one_electron_gradient_seconds,
        kinetic_gradient_seconds,
        nuclear_attraction_gradient_seconds,
        one_electron_gradient_merge_seconds,
        two_electron_gradient_seconds,
        pulay_gradient_seconds,
        nuclear_repulsion_gradient_seconds,
        eri_gradient_preparation_seconds,
        gradient_seconds,
        wall_time_seconds,
    })
}

/// Validates every spin-resolved matrix needed by the derivative assembly.
fn validate_uhf_gradient_dimensions(uhf: &UhfResult, nao: usize) -> Result<()> {
    let square = (nao, nao);
    if uhf.alpha_density.dim() != square
        || uhf.beta_density.dim() != square
        || uhf.density.dim() != square
        || uhf.alpha_fock.dim() != square
        || uhf.beta_fock.dim() != square
        || uhf.alpha_molecular_orbitals.nrows() != nao
        || uhf.beta_molecular_orbitals.nrows() != nao
    {
        bail!("UHF gradient molecule and wavefunction dimensions do not match");
    }
    Ok(())
}

/// Builds the sum of alpha and beta occupied energy-weighted AO densities.
fn uhf_energy_weighted_density(uhf: &UhfResult) -> Result<Array2<f64>> {
    let nao = uhf.alpha_molecular_orbitals.nrows();
    if uhf.beta_molecular_orbitals.nrows() != nao
        || uhf.alpha_electrons > uhf.alpha_molecular_orbitals.ncols()
        || uhf.beta_electrons > uhf.beta_molecular_orbitals.ncols()
        || uhf.alpha_electrons > uhf.alpha_orbital_energies.len()
        || uhf.beta_electrons > uhf.beta_orbital_energies.len()
    {
        bail!("UHF occupied-orbital data are incomplete for the Pulay term");
    }

    let mut weighted = Array2::<f64>::zeros((nao, nao));
    add_spin_weighted_density(
        &mut weighted,
        &uhf.alpha_molecular_orbitals,
        &uhf.alpha_orbital_energies,
        uhf.alpha_electrons,
    );
    add_spin_weighted_density(
        &mut weighted,
        &uhf.beta_molecular_orbitals,
        &uhf.beta_orbital_energies,
        uhf.beta_electrons,
    );
    Ok(weighted)
}

/// Adds one spin channel to an energy-weighted AO density.
fn add_spin_weighted_density(
    weighted: &mut Array2<f64>,
    orbitals: &Array2<f64>,
    orbital_energies: &[f64],
    occupied: usize,
) {
    let nao = orbitals.nrows();
    for mu in 0..nao {
        for nu in 0..=mu {
            let mut value = 0.0;
            for orbital in 0..occupied {
                value +=
                    orbital_energies[orbital] * orbitals[(mu, orbital)] * orbitals[(nu, orbital)];
            }
            weighted[(mu, nu)] += value;
            if mu != nu {
                weighted[(nu, mu)] += value;
            }
        }
    }
}

/// Spin-resolved derivative of the UHF two-electron energy.
///
/// For one ordered chemists-notation integral, the Coulomb term uses the total
/// density and the exchange term uses alpha--alpha and beta--beta products.
/// Canonical ERI storage represents as many as eight distinct ordered tuples,
/// so the implementation explicitly sums the unique permutations. This also
/// handles every coincident-index case without fragile multiplicity branches.
pub(crate) struct OpenShellEriDerivativeDensity<'a> {
    alpha: &'a Array2<f64>,
    beta: &'a Array2<f64>,
    total: Array2<f64>,
    exact_exchange_fraction: f64,
}

impl<'a> OpenShellEriDerivativeDensity<'a> {
    pub(super) fn new(alpha: &'a Array2<f64>, beta: &'a Array2<f64>) -> Result<Self> {
        Self::new_with_exact_exchange_fraction(alpha, beta, 1.0)
    }

    pub(crate) fn new_with_exact_exchange_fraction(
        alpha: &'a Array2<f64>,
        beta: &'a Array2<f64>,
        exact_exchange_fraction: f64,
    ) -> Result<Self> {
        if alpha.dim() != beta.dim() {
            bail!("UHF ERI-gradient spin densities have inconsistent dimensions");
        }
        if !exact_exchange_fraction.is_finite() || exact_exchange_fraction < 0.0 {
            bail!("open-shell ERI-gradient exact-exchange fraction must be finite and nonnegative");
        }
        Ok(Self {
            alpha,
            beta,
            total: alpha + beta,
            exact_exchange_fraction,
        })
    }

    #[inline(always)]
    fn ordered_coefficient(&self, mu: usize, nu: usize, lambda: usize, sigma: usize) -> f64 {
        0.5 * self.total[(mu, nu)] * self.total[(lambda, sigma)]
            - 0.5
                * self.exact_exchange_fraction
                * (self.alpha[(mu, lambda)] * self.alpha[(nu, sigma)]
                    + self.beta[(mu, lambda)] * self.beta[(nu, sigma)])
    }
}

impl CanonicalEriDerivativeDensity for OpenShellEriDerivativeDensity<'_> {
    #[inline(always)]
    fn canonical_coefficient_with_pair_indices(
        &self,
        _pair_ab: usize,
        _pair_cd: usize,
        mu: usize,
        nu: usize,
        lambda: usize,
        sigma: usize,
    ) -> f64 {
        self.canonical_coefficient(mu, nu, lambda, sigma)
    }

    fn canonical_coefficient(&self, mu: usize, nu: usize, lambda: usize, sigma: usize) -> f64 {
        let permutations = [
            [mu, nu, lambda, sigma],
            [nu, mu, lambda, sigma],
            [mu, nu, sigma, lambda],
            [nu, mu, sigma, lambda],
            [lambda, sigma, mu, nu],
            [sigma, lambda, mu, nu],
            [lambda, sigma, nu, mu],
            [sigma, lambda, nu, mu],
        ];
        let mut unique = [[usize::MAX; 4]; 8];
        let mut unique_count = 0usize;
        let mut coefficient = 0.0;
        for permutation in permutations {
            if unique[..unique_count].contains(&permutation) {
                continue;
            }
            unique[unique_count] = permutation;
            unique_count += 1;
            coefficient += self.ordered_coefficient(
                permutation[0],
                permutation[1],
                permutation[2],
                permutation[3],
            );
        }
        coefficient
    }
}

/// Prints the gradient and the same timing decomposition used by RHF.
fn print_uhf_gradient_result(molecule: &Molecule, result: &UhfGradientResult) {
    println!();
    println!("Analytical UHF nuclear gradient");
    println!("Units: Hartree/bohr");
    println!("--------------------------------------------------------------------------");
    println!(" Atom  Element             X                  Y                  Z");
    println!("--------------------------------------------------------------------------");
    for (atom, components) in result.gradient.iter().enumerate() {
        println!(
            "{:5}  {:>7}  {:18.10e} {:18.10e} {:18.10e}",
            atom + 1,
            molecule.atom[atom].element,
            components[0],
            components[1],
            components[2]
        );
    }
    println!("--------------------------------------------------------------------------");
    println!(
        "Maximum component:                 {:14.6e} Hartree/bohr",
        result.maximum_component()
    );
    println!(
        "One-electron gradient time:        {:14.6} s",
        result.one_electron_gradient_seconds
    );
    println!(
        "  Kinetic derivative and contraction: {:11.6} s",
        result.kinetic_gradient_seconds
    );
    println!(
        "  Nuclear attraction and contraction: {:9.6} s",
        result.nuclear_attraction_gradient_seconds
    );
    println!(
        "ERI-gradient preparation time:    {:14.6} s",
        result.eri_gradient_preparation_seconds
    );
    println!(
        "Two-electron ERI gradient time:    {:14.6} s",
        result.two_electron_gradient_seconds
    );
    println!(
        "ERI-gradient shell quartets:      {:14} evaluated / {} considered",
        result.eri_gradient_shell_quartets_evaluated, result.eri_gradient_shell_quartets_considered
    );
    println!(
        "Pulay overlap gradient time:       {:14.6} s",
        result.pulay_gradient_seconds
    );
    println!(
        "Nuclear repulsion gradient time:   {:14.6} s",
        result.nuclear_repulsion_gradient_seconds
    );
    println!(
        "Complete gradient time:            {:14.6} s",
        result.gradient_seconds
    );
    println!(
        "UHF plus gradient wall time:       {:14.6} s",
        result.wall_time_seconds
    );
}

impl Molecule {
    /// Runs unrestricted Hartree--Fock followed by its analytical gradient.
    pub fn hartree_fock_unrestricted_gradient(
        &mut self,
        options: &RhfOptions,
    ) -> Result<UhfGradientResult> {
        unrestricted_hartree_fock_gradient(self, options)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hamiltonian::hartree_fock::restricted_hartree_fock_gradient;

    const H2: &str = "2
H2
H 0.0 0.0 0.0
H 0.0 0.0 0.740848
";
    const OH: &str = "2
OH doublet
O 0.0 0.0 0.0
H 0.0 0.0 0.9697
";

    fn exact_test_options() -> RhfOptions {
        RhfOptions {
            eri_screening_tolerance: 0.0,
            energy_tolerance: 1.0e-12,
            density_tolerance: 1.0e-10,
            verbosity: 0,
            ..RhfOptions::default()
        }
    }

    #[test]
    fn uhf_singlet_gradient_matches_rhf_limit() {
        let options = exact_test_options();
        let mut uhf_molecule = Molecule::new(H2).multi(1).basis("sto-3g");
        let mut rhf_molecule = Molecule::new(H2).multi(1).basis("sto-3g");
        let uhf = unrestricted_hartree_fock_gradient(&mut uhf_molecule, &options).unwrap();
        let rhf = restricted_hartree_fock_gradient(&mut rhf_molecule, &options).unwrap();

        for atom in 0..2 {
            for axis in 0..3 {
                assert!(
                    (uhf.gradient[atom][axis] - rhf.gradient[atom][axis]).abs() < 2.0e-9,
                    "atom={atom} axis={axis}: UHF={} RHF={}",
                    uhf.gradient[atom][axis],
                    rhf.gradient[atom][axis]
                );
            }
        }
    }

    #[test]
    fn uhf_oh_gradient_matches_energy_finite_difference() {
        let options = exact_test_options();
        let mut reference = Molecule::new(OH).charge(0).multi(2).basis("sto-3g");
        let analytic = unrestricted_hartree_fock_gradient(&mut reference, &options).unwrap();

        let step = 1.0e-4;
        let mut plus = Molecule::new(OH).charge(0).multi(2).basis("sto-3g");
        plus.atom[1].coord[2] += step;
        plus.xyz[1][2] += step;
        let plus_energy = unrestricted_hartree_fock(&mut plus, &options)
            .unwrap()
            .total_energy;

        let mut minus = Molecule::new(OH).charge(0).multi(2).basis("sto-3g");
        minus.atom[1].coord[2] -= step;
        minus.xyz[1][2] -= step;
        let minus_energy = unrestricted_hartree_fock(&mut minus, &options)
            .unwrap()
            .total_energy;

        let finite_difference = (plus_energy - minus_energy) / (2.0 * step);
        assert!(
            (analytic.gradient[1][2] - finite_difference).abs() < 2.0e-6,
            "analytic={} finite_difference={}",
            analytic.gradient[1][2],
            finite_difference
        );
    }
}
