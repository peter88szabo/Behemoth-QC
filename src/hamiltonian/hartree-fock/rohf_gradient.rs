//! Analytical nuclear gradients for Roothaan restricted open-shell Hartree--Fock.
//!
//! The ROHF determinant has a common spatial-orbital coefficient matrix, with
//! doubly occupied closed orbitals and alpha-only open orbitals. Its effective
//! Fock matrix is not unique, so its diagonalized eigenvalues must not be used
//! as the overlap Pulay weights. This implementation instead constructs the
//! symmetric orbital-Lagrange matrix from the physical alpha and beta Focks.
//!
//! The occupied-space stationarity equations follow Roothaan, Rev. Mod. Phys.
//! 32, 179 (1960). The distinction between this Lagrange matrix and arbitrary
//! effective-Fock eigenvalues is also emphasized by Tsuchimochi and Scuseria,
//! J. Chem. Phys. 133, 141102 (2010), in their constrained-UHF treatment of
//! ROHF.

use std::time::Instant;

use anyhow::{bail, Result};
use ndarray::Array2;

use crate::integrals::molecular_spherical_basis::MolecularSphericalBasis;
use crate::molecule::Molecule;

use super::gradient::{
    build_nuclear_repulsion_gradient, build_one_electron_gradient, build_pulay_gradient,
    OneElectronGradientBuild,
};
use super::options::{
    HartreeFockTwoElectronMode, RhfBasisRepresentation, RhfEriAlgorithm, RhfOptions,
};
use super::rohf_gradient_result::RohfGradientResult;
use super::scf::{restricted_open_shell_hartree_fock, rohf_stationarity_error, RohfResult};
use super::uhf_gradient::{OpenShellEriDerivativeDensity, OpenShellGradientProvider};

/// Screening counters returned with a directly contracted ERI derivative.
#[derive(Clone, Copy, Debug, Default)]
struct RohfGradientEriStatistics {
    considered: usize,
    screened: usize,
    evaluated: usize,
}

/// Runs ROHF and evaluates its analytical Cartesian nuclear gradient.
pub fn restricted_open_shell_hartree_fock_gradient(
    molecule: &mut Molecule,
    options: &RhfOptions,
) -> Result<RohfGradientResult> {
    let calculation_start = Instant::now();
    let rohf = restricted_open_shell_hartree_fock(molecule, options)?;
    let mut result =
        restricted_open_shell_hartree_fock_gradient_from_result(molecule, rohf, options)?;
    result.wall_time_seconds = calculation_start.elapsed().as_secs_f64();
    if options.verbosity > 0 {
        print_rohf_gradient_result(molecule, &result);
    }
    Ok(result)
}

/// Evaluates an analytical gradient from an existing converged ROHF result.
///
/// The molecule must retain the geometry and basis representation used for the
/// supplied common-orbital wavefunction. This avoids repeating SCF work when
/// more than one property is requested from the same ROHF determinant.
pub fn restricted_open_shell_hartree_fock_gradient_from_result(
    molecule: &mut Molecule,
    rohf: RohfResult,
    options: &RhfOptions,
) -> Result<RohfGradientResult> {
    let preparation_start = Instant::now();
    if let HartreeFockTwoElectronMode::Rijk(fit) = &options.two_electron_mode {
        // Check the reference (including the auxiliary-basis identity and
        // geometry) before rebuilding the same screened Coulomb fit.
        super::hessian::Reference::open_shell(molecule, &rohf, options)?;
        let provider = crate::correlation::rijk::RiJkProvider::prepare_with_memory_budget(
            molecule,
            options.basis_representation,
            fit,
            options.max_memory_mb,
        )?;
        let seconds = preparation_start.elapsed().as_secs_f64();
        return restricted_open_shell_hartree_fock_gradient_with_engine(
            molecule,
            rohf,
            options,
            OpenShellGradientProvider::Fitted(&provider),
            seconds,
        );
    }
    if matches!(rohf.two_electron_mode, HartreeFockTwoElectronMode::Rijk(_)) {
        bail!("an RI-JK reference requires the matching fitted gradient model");
    }
    match options.eri_algorithm {
        RhfEriAlgorithm::ObaraSaika => {
            let mut engine = molecule.prepare_obara_saika_integrals(
                options.eri_screening_tolerance,
                options.eri_shell_screening,
            );
            let preparation_seconds = preparation_start.elapsed().as_secs_f64();
            restricted_open_shell_hartree_fock_gradient_with_engine(
                molecule,
                rohf,
                options,
                OpenShellGradientProvider::Exact(&mut engine),
                preparation_seconds,
            )
        }
        RhfEriAlgorithm::McMurchieDavidson | RhfEriAlgorithm::HybridObaraSaika => {
            // McMurchie--Davidson remains an energy option. Its ERI derivative
            // falls back to the validated hybrid Obara--Saika derivative path,
            // matching the established RHF and UHF gradient behavior.
            let mut engine = molecule.prepare_hybrid_obara_saika_integrals(
                options.eri_screening_tolerance,
                options.eri_shell_screening,
            );
            let preparation_seconds = preparation_start.elapsed().as_secs_f64();
            restricted_open_shell_hartree_fock_gradient_with_engine(
                molecule,
                rohf,
                options,
                OpenShellGradientProvider::Exact(&mut engine),
                preparation_seconds,
            )
        }
    }
}

/// Assembles all ROHF derivative terms around one prepared ERI engine.
fn restricted_open_shell_hartree_fock_gradient_with_engine(
    molecule: &mut Molecule,
    rohf: RohfResult,
    options: &RhfOptions,
    provider: OpenShellGradientProvider<'_>,
    eri_gradient_preparation_seconds: f64,
) -> Result<RohfGradientResult> {
    if !rohf.converged {
        bail!("an analytical ROHF gradient requires a converged wavefunction");
    }

    molecule.flatten_atom_orbital_info_for_hamiltonian();
    let atom_count = molecule.atom.len();
    let cartesian_nao = molecule.ao_data_flat.len();
    let spherical_basis = (rohf.basis_representation == RhfBasisRepresentation::Spherical)
        .then(|| MolecularSphericalBasis::new(molecule));
    let wavefunction_nao = spherical_basis
        .as_ref()
        .map(MolecularSphericalBasis::spherical_count)
        .unwrap_or(cartesian_nao);
    validate_rohf_gradient_dimensions(&rohf, wavefunction_nao)?;

    // The SCF driver converges energy and density. A gradient additionally
    // needs the three independent ROHF orbital-stationarity blocks. Rejecting
    // a visibly nonstationary state avoids reporting a misleading force.
    let stationarity = stationarity_rms(&rohf_stationarity_error(
        &rohf.molecular_orbitals,
        &rohf.alpha_fock,
        &rohf.beta_fock,
        rohf.closed_orbitals,
        rohf.open_orbitals,
    ));
    let stationarity_limit = (100.0 * options.density_tolerance).max(1.0e-8);
    if stationarity > stationarity_limit {
        bail!(
            "ROHF wavefunction is not sufficiently stationary for an analytical gradient: RMS residual={stationarity:.3e}, required below {stationarity_limit:.3e}"
        );
    }

    let gradient_start = Instant::now();
    let OneElectronGradientBuild {
        gradient: one_electron_gradient,
        kinetic_seconds: kinetic_gradient_seconds,
        nuclear_attraction_seconds: nuclear_attraction_gradient_seconds,
        merge_seconds: one_electron_gradient_merge_seconds,
        total_seconds: one_electron_gradient_seconds,
    } = {
        let cartesian_density = if let Some(basis) = &spherical_basis {
            basis.back_transform_density(&rohf.density)?
        } else {
            rohf.density.clone()
        };
        build_one_electron_gradient(molecule, &cartesian_density)?
    };

    // The two-electron derivative of the ROHF energy is algebraically the UHF
    // expression evaluated with a common alpha/beta orbital set. Contract it
    // directly while each canonical ERI derivative is available.
    let two_electron_start = Instant::now();
    let (two_electron_gradient, eri_gradient_statistics) = match provider {
        OpenShellGradientProvider::Fitted(ri) => {
            // ROHF uses the same spatial orbitals for both spins. The
            // occupied lists are nested, so their exchange fits differ.
            let g = ri.unrestricted_gradient(
                molecule,
                &rohf.alpha_density,
                &rohf.beta_density,
                &rohf.molecular_orbitals,
                &rohf.molecular_orbitals,
                &(0..rohf.alpha_electrons).collect::<Vec<_>>(),
                &(0..rohf.beta_electrons).collect::<Vec<_>>(),
                1.,
            )?;
            (g.total, RohfGradientEriStatistics::default())
        }
        OpenShellGradientProvider::Exact(engine) => {
            let derivative_density =
                OpenShellEriDerivativeDensity::new(&rohf.alpha_density, &rohf.beta_density)?;
            let two_electron_gradient = if spherical_basis.is_some() {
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
            let eri_gradient_statistics = RohfGradientEriStatistics {
                considered: statistics.considered_shell_quartets,
                screened: statistics.schwarz_screened_shell_quartets
                    + statistics.csam_screened_shell_quartets
                    + statistics.density_screened_shell_quartets,
                evaluated: statistics.evaluated_shell_quartets,
            };
            (two_electron_gradient, eri_gradient_statistics)
        }
    };
    let two_electron_gradient_seconds = two_electron_start.elapsed().as_secs_f64();

    // The overlap derivative needs W = C Lambda C^T. Lambda is constructed
    // from the physical spin Focks and spin occupations, never from the
    // diagonal blocks of the nonunique Roothaan effective Fock.
    let pulay_start = Instant::now();
    let weighted_density = rohf_energy_weighted_density(&rohf)?;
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

    let embedding =
        crate::embedding::scf_gradient(molecule, rohf.embedding.as_ref(), &rohf.density)?;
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
    let wall_time_seconds = rohf.wall_time_seconds + gradient_seconds;
    Ok(RohfGradientResult {
        embedding,
        rohf,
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

/// Verifies that every matrix in the ROHF result belongs to this AO basis.
fn validate_rohf_gradient_dimensions(rohf: &RohfResult, nao: usize) -> Result<()> {
    let square = (nao, nao);
    if rohf.alpha_density.dim() != square
        || rohf.beta_density.dim() != square
        || rohf.density.dim() != square
        || rohf.alpha_fock.dim() != square
        || rohf.beta_fock.dim() != square
        || rohf.molecular_orbitals.dim() != square
    {
        bail!("ROHF gradient molecule and wavefunction dimensions do not match");
    }
    if rohf.closed_orbitals + rohf.open_orbitals > nao {
        bail!("ROHF occupied spaces exceed the wavefunction dimension");
    }
    Ok(())
}

/// Builds W = C Lambda C^T for the stationary high-spin ROHF determinant.
///
/// For an MO pair p,q, Lambda is the symmetrized derivative of the energy with
/// respect to the common-orbital orthonormality constraint:
///
/// Lambda_pq = 1/2 [n_alpha,p F_alpha,pq + n_beta,p F_beta,pq
///                  + n_alpha,q F_alpha,pq + n_beta,q F_beta,pq].
///
/// Consequently, Lambda_CC is F_alpha + F_beta and Lambda_OO is F_alpha.
/// The closed-open, closed-virtual, and open-virtual blocks vanish through the
/// Roothaan stationarity equations at convergence. Symmetrization retains the
/// correct occupied-block gauge while making the AO Pulay weight explicit.
fn rohf_energy_weighted_density(rohf: &RohfResult) -> Result<Array2<f64>> {
    let orbitals = &rohf.molecular_orbitals;
    let nao = orbitals.nrows();
    if orbitals.ncols() != nao
        || rohf.alpha_fock.dim() != (nao, nao)
        || rohf.beta_fock.dim() != (nao, nao)
        || rohf.closed_orbitals + rohf.open_orbitals > nao
    {
        bail!("ROHF occupied-orbital data are incomplete for the Pulay term");
    }

    let alpha_mo = orbitals.t().dot(&rohf.alpha_fock).dot(orbitals);
    let beta_mo = orbitals.t().dot(&rohf.beta_fock).dot(orbitals);
    let mut lambda = Array2::<f64>::zeros((nao, nao));
    for p in 0..nao {
        let alpha_p = usize::from(p < rohf.closed_orbitals + rohf.open_orbitals) as f64;
        let beta_p = usize::from(p < rohf.closed_orbitals) as f64;
        for q in 0..=p {
            let alpha_q = usize::from(q < rohf.closed_orbitals + rohf.open_orbitals) as f64;
            let beta_q = usize::from(q < rohf.closed_orbitals) as f64;
            let value = 0.5
                * ((alpha_p + alpha_q) * alpha_mo[(p, q)] + (beta_p + beta_q) * beta_mo[(p, q)]);
            lambda[(p, q)] = value;
            lambda[(q, p)] = value;
        }
    }
    Ok(orbitals.dot(&lambda).dot(&orbitals.t()))
}

/// Root mean square norm of the independent ROHF stationarity residual.
fn stationarity_rms(values: &[f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    (values.iter().map(|value| value * value).sum::<f64>() / values.len() as f64).sqrt()
}

/// Prints the ROHF gradient and the same timing decomposition used by RHF/UHF.
fn print_rohf_gradient_result(molecule: &Molecule, result: &RohfGradientResult) {
    println!();
    println!("Analytical ROHF nuclear gradient");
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
        "ROHF plus gradient wall time:      {:14.6} s",
        result.wall_time_seconds
    );
}

impl Molecule {
    /// Runs restricted open-shell Hartree--Fock followed by its gradient.
    pub fn hartree_fock_restricted_open_shell_gradient(
        &mut self,
        options: &RhfOptions,
    ) -> Result<RohfGradientResult> {
        restricted_open_shell_hartree_fock_gradient(self, options)
    }
}

#[cfg(test)]
mod tests {
    use super::restricted_open_shell_hartree_fock;
    use super::*;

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
    fn rohf_oh_gradient_matches_energy_finite_difference() {
        let options = exact_test_options();
        let mut reference = Molecule::new(OH).charge(0).multi(2).basis("sto-3g");
        let analytic =
            restricted_open_shell_hartree_fock_gradient(&mut reference, &options).unwrap();

        let step = 1.0e-4;
        let mut plus = Molecule::new(OH).charge(0).multi(2).basis("sto-3g");
        plus.atom[1].coord[2] += step;
        plus.xyz[1][2] += step;
        let plus_energy = restricted_open_shell_hartree_fock(&mut plus, &options)
            .unwrap()
            .total_energy;

        let mut minus = Molecule::new(OH).charge(0).multi(2).basis("sto-3g");
        minus.atom[1].coord[2] -= step;
        minus.xyz[1][2] -= step;
        let minus_energy = restricted_open_shell_hartree_fock(&mut minus, &options)
            .unwrap()
            .total_energy;

        let finite_difference = (plus_energy - minus_energy) / (2.0 * step);
        assert!(
            (analytic.gradient[1][2] - finite_difference).abs() < 3.0e-6,
            "analytic={} finite_difference={}",
            analytic.gradient[1][2],
            finite_difference
        );
    }
}
