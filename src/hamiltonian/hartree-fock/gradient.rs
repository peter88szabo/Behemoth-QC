//! Complete analytical restricted Hartree-Fock nuclear gradients.
//!
//! The implementation contracts every derivative as soon as it is produced.
//! One-electron AO pairs use triangular symmetry, and the two-electron term
//! visits only canonical shell quartets and canonical AO quartets. Consequently
//! no four-index derivative tensor or atom-by-AO-by-AO derivative matrix is
//! stored at any point.

use std::time::Instant;

use anyhow::{bail, Result};
use ndarray::Array2;
use rayon::prelude::*;

use crate::correlation::rijk::RiJkProvider;
use crate::integrals::kinetic_ao_pair_value_and_grad::kinetic_ao_pair_sym_value_and_grad;
use crate::integrals::molecular_spherical_basis::MolecularSphericalBasis;
use crate::integrals::nuclear_ao_pair_value_and_grad::nuclear_ao_pair_value_and_grad;
use crate::integrals::overlap::overlap_ao_pair_value_and_grad;
use crate::integrals::ri_jk::GaussianBasisIdentity;
use crate::integrals::ri_jk_gradient::RiJkGradientTimings;
use crate::molecule::Molecule;
use crate::molecule_integrals::PreparedMolecularOsIntegrals;

use super::gradient_result::RhfGradientResult;
use super::options::{
    HartreeFockTwoElectronMode, RhfBasisRepresentation, RhfEriAlgorithm, RhfOptions,
};
use super::result::RhfResult;
use super::scf::{restricted_hartree_fock_with_prepared_integrals, PreparedRhfGradient};

/// Runs closed-shell RHF and evaluates its analytical Cartesian gradient.
pub fn restricted_hartree_fock_gradient(
    molecule: &mut Molecule,
    options: &RhfOptions,
) -> Result<RhfGradientResult> {
    let calculation_start = Instant::now();
    let (rhf, mut prepared_integrals) =
        restricted_hartree_fock_with_prepared_integrals(molecule, options, true)?;
    super::scf::record_for_dynamics(molecule, &rhf);

    // Direct OS and hybrid SCF have already built shell-pair metadata and
    // Schwarz bounds. Reusing that context starts derivative contraction
    // immediately. Packed-ERI and McMurchie SCF retain the normal fallback.
    let mut result = match prepared_integrals.as_mut() {
        Some(PreparedRhfGradient::Exact(engine)) => {
            restricted_hartree_fock_gradient_from_prepared_integrals(molecule, rhf, engine)?
        }
        Some(PreparedRhfGradient::Rijk(provider)) => {
            restricted_hartree_fock_gradient_from_rijk(molecule, rhf, provider, 0.0)?
        }
        None => restricted_hartree_fock_gradient_from_result(molecule, rhf, options)?,
    };
    result.wall_time_seconds = calculation_start.elapsed().as_secs_f64();
    if options.verbosity > 0 {
        print_gradient_result(molecule, &result);
    }
    Ok(result)
}

#[derive(Clone, Debug, Default)]
struct GradientEriStatistics {
    considered: usize,
    screened: usize,
    evaluated: usize,
    rijk: Option<RiJkGradientTimings>,
}

/// Evaluates an analytical gradient from an already converged RHF wavefunction.
///
/// This entry point is useful when several properties are requested from one
/// SCF solution. The supplied molecule must have the same geometry and basis
/// that generated the wavefunction.
pub fn restricted_hartree_fock_gradient_from_result(
    molecule: &mut Molecule,
    rhf: RhfResult,
    options: &RhfOptions,
) -> Result<RhfGradientResult> {
    if rhf.reference_identity != GaussianBasisIdentity::for_scf(molecule, rhf.basis_representation) {
        bail!("RHF gradient reference has a different geometry, orbital basis, AO representation or external field");
    }
    let same_model = match (&rhf.two_electron_mode, &options.two_electron_mode) {
        (HartreeFockTwoElectronMode::Exact, HartreeFockTwoElectronMode::Exact) => true,
        (HartreeFockTwoElectronMode::Rijk(left), HartreeFockTwoElectronMode::Rijk(right)) => {
            left.auxiliary_basis_name == right.auxiliary_basis_name
        }
        _ => false,
    };
    if !same_model || rhf.basis_representation != options.basis_representation {
        bail!("RHF gradient options do not match the wavefunction's two-electron model or angular representation");
    }
    if let HartreeFockTwoElectronMode::Rijk(provider_options) = &rhf.two_electron_mode {
        let start = Instant::now();
        let provider = RiJkProvider::prepare_with_memory_budget(
            molecule,
            rhf.basis_representation,
            provider_options,
            options.max_memory_mb,
        )?;
        return restricted_hartree_fock_gradient_from_rijk(
            molecule,
            rhf,
            &provider,
            start.elapsed().as_secs_f64(),
        );
    }
    let spherical = rhf.basis_representation == RhfBasisRepresentation::Spherical;
    match options.eri_algorithm {
        RhfEriAlgorithm::ObaraSaika => {
            let mut engine = molecule.prepare_obara_saika_integrals(
                options.eri_screening_tolerance,
                options.eri_shell_screening,
            );
            restricted_hartree_fock_gradient_with_builder(
                molecule,
                rhf,
                move |_molecule, density, atom_count| {
                    let gradient = if spherical {
                        engine.build_direct_two_electron_gradient_spherical(density, atom_count)?
                    } else {
                        engine.build_direct_two_electron_gradient(density, atom_count)?
                    };
                    let statistics = engine.statistics();
                    Ok((
                        gradient,
                        GradientEriStatistics {
                            considered: statistics.considered_shell_quartets,
                            screened: statistics.schwarz_screened_shell_quartets
                                + statistics.csam_screened_shell_quartets
                                + statistics.density_screened_shell_quartets,
                            evaluated: statistics.evaluated_shell_quartets,
                            rijk: None,
                        },
                    ))
                },
            )
        }
        RhfEriAlgorithm::McMurchieDavidson | RhfEriAlgorithm::HybridObaraSaika => {
            let mut engine = molecule.prepare_hybrid_obara_saika_integrals(
                options.eri_screening_tolerance,
                options.eri_shell_screening,
            );
            restricted_hartree_fock_gradient_with_builder(
                molecule,
                rhf,
                move |_molecule, density, atom_count| {
                    let gradient = if spherical {
                        engine.build_direct_two_electron_gradient_spherical(density, atom_count)?
                    } else {
                        engine.build_direct_two_electron_gradient(density, atom_count)?
                    };
                    let statistics = engine.statistics();
                    Ok((
                        gradient,
                        GradientEriStatistics {
                            considered: statistics.considered_shell_quartets,
                            screened: statistics.schwarz_screened_shell_quartets
                                + statistics.csam_screened_shell_quartets
                                + statistics.density_screened_shell_quartets,
                            evaluated: statistics.evaluated_shell_quartets,
                            rijk: None,
                        },
                    ))
                },
            )
        }
    }
}

fn restricted_hartree_fock_gradient_from_rijk(
    molecule: &mut Molecule,
    rhf: RhfResult,
    provider: &RiJkProvider,
    setup_seconds: f64,
) -> Result<RhfGradientResult> {
    if !rhf.converged {
        bail!("an analytical RHF gradient requires a converged wavefunction");
    }
    let n = rhf.density.nrows();
    let o = rhf.occupied_orbitals;
    if rhf.fock.dim() != (n, n)
        || rhf.overlap.dim() != (n, n)
        || rhf.molecular_orbitals.nrows() != n
        || rhf.molecular_orbitals.ncols() < o
        || rhf.orbital_energies.len() < o
        || o == 0
    {
        bail!("invalid RI-JK RHF reference dimensions");
    }
    let c = rhf.molecular_orbitals.slice(ndarray::s![.., ..o]);
    let algebra = crate::numeric::linalg::LinAlg::new(crate::numeric::linalg::Backend::Auto)?;
    let fc = algebra.matmul_views(rhf.fock.view(), c);
    let sc = algebra.matmul_views(rhf.overlap.view(), c);
    let mut residual = 0.0;
    for mu in 0..n {
        for i in 0..o {
            residual += (fc[(mu, i)] - sc[(mu, i)] * rhf.orbital_energies[i]).powi(2);
        }
    }
    let rms = (residual / (n * o) as f64).sqrt();
    if !rms.is_finite() || rms > 1.0e-6 {
        bail!("RI-JK analytical gradient requires stationary canonical orbitals (F C - S C epsilon RMS={rms:e}); tighten the SCF thresholds");
    }
    let orbitals = rhf.molecular_orbitals.clone();
    let occupied = (0..rhf.occupied_orbitals).collect::<Vec<_>>();
    // A fitted energy must never be differentiated using exact ERIs. The
    // provider checks geometry, rank and D=2CC^T before contraction.
    let mut result =
        restricted_hartree_fock_gradient_with_builder(molecule, rhf, |mol, density, _| {
            let mut fitted =
                provider.restricted_gradient(mol, density, &orbitals, &occupied, 1.0)?;
            fitted.timings.setup_seconds = setup_seconds;
            Ok((
                fitted.total,
                GradientEriStatistics {
                    rijk: Some(fitted.timings),
                    ..Default::default()
                },
            ))
        })?;
    result.gradient_seconds += setup_seconds;
    result.wall_time_seconds += setup_seconds;
    Ok(result)
}

/// Evaluates a gradient using OS shell-pair and Schwarz data prepared by SCF.
fn restricted_hartree_fock_gradient_from_prepared_integrals(
    molecule: &mut Molecule,
    rhf: RhfResult,
    engine: &mut PreparedMolecularOsIntegrals,
) -> Result<RhfGradientResult> {
    let spherical = rhf.basis_representation == RhfBasisRepresentation::Spherical;
    restricted_hartree_fock_gradient_with_builder(
        molecule,
        rhf,
        |_molecule, density, atom_count| {
            let gradient = if spherical {
                engine.build_direct_two_electron_gradient_spherical(density, atom_count)?
            } else {
                engine.build_direct_two_electron_gradient(density, atom_count)?
            };
            let statistics = engine.statistics();
            Ok((
                gradient,
                GradientEriStatistics {
                    considered: statistics.considered_shell_quartets,
                    screened: statistics.schwarz_screened_shell_quartets
                        + statistics.csam_screened_shell_quartets
                        + statistics.density_screened_shell_quartets,
                    evaluated: statistics.evaluated_shell_quartets,
                    rijk: None,
                },
            ))
        },
    )
}

/// Assembles all RHF gradient terms around a selected two-electron builder.
fn restricted_hartree_fock_gradient_with_builder<F>(
    molecule: &mut Molecule,
    rhf: RhfResult,
    build_two_electron_gradient: F,
) -> Result<RhfGradientResult>
where
    F: FnOnce(&Molecule, &Array2<f64>, usize) -> Result<(Vec<[f64; 3]>, GradientEriStatistics)>,
{
    if !rhf.converged {
        bail!("an analytical RHF gradient requires a converged wavefunction");
    }
    molecule.flatten_atom_orbital_info_for_hamiltonian();
    let atom_count = molecule.atom.len();
    let cartesian_nao = molecule.ao_data_flat.len();
    let spherical_basis = (rhf.basis_representation == RhfBasisRepresentation::Spherical)
        .then(|| MolecularSphericalBasis::new(molecule));
    let wavefunction_nao = spherical_basis
        .as_ref()
        .map(MolecularSphericalBasis::spherical_count)
        .unwrap_or(cartesian_nao);
    if rhf.density.dim() != (wavefunction_nao, wavefunction_nao)
        || rhf.molecular_orbitals.nrows() != wavefunction_nao
    {
        bail!("RHF gradient molecule and wavefunction dimensions do not match");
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
            basis.back_transform_density(&rhf.density)?
        } else {
            rhf.density.clone()
        };
        build_one_electron_gradient(molecule, &cartesian_density)?
    };

    let two_electron_start = Instant::now();
    let (two_electron_gradient, eri_gradient_statistics) =
        build_two_electron_gradient(molecule, &rhf.density, atom_count)?;
    let two_electron_gradient_seconds = two_electron_start.elapsed().as_secs_f64();

    let pulay_start = Instant::now();
    let energy_weighted_density = energy_weighted_density(&rhf)?;
    let cartesian_energy_weighted_density = if let Some(basis) = &spherical_basis {
        basis.back_transform_density(&energy_weighted_density)?
    } else {
        energy_weighted_density
    };
    let pulay_gradient = build_pulay_gradient(molecule, &cartesian_energy_weighted_density)?;
    let pulay_gradient_seconds = pulay_start.elapsed().as_secs_f64();

    let nuclear_start = Instant::now();
    let nuclear_repulsion_gradient = build_nuclear_repulsion_gradient(molecule)?;
    let nuclear_repulsion_gradient_seconds = nuclear_start.elapsed().as_secs_f64();

    let embedding = crate::embedding::scf_gradient(molecule, rhf.embedding.as_ref(), &rhf.density)?;
    let mut gradient = vec![[0.0; 3]; atom_count];
    for atom in 0..atom_count {
        for axis in 0..3 {
            gradient[atom][axis] = one_electron_gradient[atom][axis]
                + two_electron_gradient[atom][axis]
                + pulay_gradient[atom][axis]
                + nuclear_repulsion_gradient[atom][axis]
                + embedding.as_ref().map_or(0.0, |field| field.qm_gradient[atom][axis]);
        }
    }

    let gradient_seconds = gradient_start.elapsed().as_secs_f64();
    let wall_time_seconds = rhf.wall_time_seconds + gradient_seconds;
    Ok(RhfGradientResult {
        embedding,
        rhf,
        gradient,
        one_electron_gradient,
        two_electron_gradient,
        rijk_gradient_timings: eri_gradient_statistics.rijk,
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
        gradient_seconds,
        wall_time_seconds,
    })
}

/// Density-contracted one-electron gradient and its internal timing breakdown.
pub(crate) struct OneElectronGradientBuild {
    pub(crate) gradient: Vec<[f64; 3]>,
    pub(crate) kinetic_seconds: f64,
    pub(crate) nuclear_attraction_seconds: f64,
    pub(crate) merge_seconds: f64,
    pub(crate) total_seconds: f64,
}

/// Contracts kinetic and ordinary electron-nuclear attraction derivatives.
pub(crate) fn build_one_electron_gradient(
    molecule: &Molecule,
    density: &Array2<f64>,
) -> Result<OneElectronGradientBuild> {
    let total_start = Instant::now();
    let atom_count = molecule.atom.len();
    let nao = molecule.ao_data_flat.len();
    let centers: Vec<[f64; 3]> = molecule.atom.iter().map(|atom| atom.coord).collect();
    let charges: Vec<f64> = molecule
        .atom
        .iter()
        .map(|atom| atom.effective_nuclear_charge() as f64)
        .collect();

    // Kinetic derivatives contain no operator centre. A separate AO-pair pass
    // measures the complete derivative and density-contraction cost without
    // placing clock reads inside the hot loop.
    let kinetic_start = Instant::now();
    let kinetic_partials = (0..nao).into_par_iter().map(|mu| {
        let mut kinetic_gradient = vec![[0.0; 3]; atom_count];
        let ao_mu = &molecule.ao_data_flat[mu];
        for nu in 0..=mu {
            let ao_nu = &molecule.ao_data_flat[nu];
            let pair_factor = if mu == nu { 1.0 } else { 2.0 };
            let weight = pair_factor * density[(mu, nu)];
            if weight == 0.0 {
                continue;
            }

            let (_, derivative_a, derivative_b) = kinetic_ao_pair_sym_value_and_grad(
                &ao_mu.lquant,
                &ao_nu.lquant,
                &ao_mu.exps,
                &ao_nu.exps,
                &ao_mu.coeffs,
                &ao_nu.coeffs,
                &ao_mu.center,
                &ao_nu.center,
            );
            for axis in 0..3 {
                kinetic_gradient[ao_mu.atomindex][axis] += weight * derivative_a[axis];
                kinetic_gradient[ao_nu.atomindex][axis] += weight * derivative_b[axis];
            }
        }
        kinetic_gradient
    }).collect::<Vec<_>>();
    let kinetic_gradient = merge_one_electron_rows(kinetic_partials, atom_count);
    let kinetic_seconds = kinetic_start.elapsed().as_secs_f64();

    // Attraction derivatives include both Gaussian centres and every nuclear
    // operator centre. This independently timed pass exposes the actual
    // one-electron integral bottleneck.
    let nuclear_attraction_start = Instant::now();
    let attraction_partials = (0..nao).into_par_iter().map(|mu| {
        let mut nuclear_attraction_gradient = vec![[0.0; 3]; atom_count];
        let ao_mu = &molecule.ao_data_flat[mu];
        for nu in 0..=mu {
            let ao_nu = &molecule.ao_data_flat[nu];
            let pair_factor = if mu == nu { 1.0 } else { 2.0 };
            let weight = pair_factor * density[(mu, nu)];
            if weight == 0.0 {
                continue;
            }

            let (_, derivative_a, derivative_b, derivative_nuclei) = nuclear_ao_pair_value_and_grad(
                &ao_mu.lquant,
                &ao_nu.lquant,
                &ao_mu.exps,
                &ao_nu.exps,
                &ao_mu.coeffs,
                &ao_nu.coeffs,
                &ao_mu.center,
                &ao_nu.center,
                &centers,
                &charges,
            );

            for axis in 0..3 {
                nuclear_attraction_gradient[ao_mu.atomindex][axis] += weight * derivative_a[axis];
                nuclear_attraction_gradient[ao_nu.atomindex][axis] += weight * derivative_b[axis];
            }
            for nucleus in 0..atom_count {
                for axis in 0..3 {
                    nuclear_attraction_gradient[nucleus][axis] +=
                        weight * derivative_nuclei[nucleus][axis];
                }
            }
        }
        nuclear_attraction_gradient
    }).collect::<Vec<_>>();
    let mut nuclear_attraction_gradient = merge_one_electron_rows(attraction_partials, atom_count);
    // The ECP correction has both basis-centre and potential-centre derivatives.
    // Contract with the same Cartesian spin-summed density as the Coulomb tail.
    let ecp_gradient = crate::integrals::ecp::contract_gradient(molecule, density)?;
    for (row, correction) in nuclear_attraction_gradient.iter_mut().zip(ecp_gradient) {
        for axis in 0..3 { row[axis] += correction[axis]; }
    }
    let nuclear_attraction_seconds = nuclear_attraction_start.elapsed().as_secs_f64();

    let merge_start = Instant::now();
    let mut gradient = kinetic_gradient;
    for atom in 0..atom_count {
        for axis in 0..3 {
            gradient[atom][axis] += nuclear_attraction_gradient[atom][axis];
        }
    }
    let merge_seconds = merge_start.elapsed().as_secs_f64();

    Ok(OneElectronGradientBuild {
        gradient,
        kinetic_seconds,
        nuclear_attraction_seconds,
        merge_seconds,
        total_seconds: total_start.elapsed().as_secs_f64(),
    })
}

/// Rayon collects the indexed AO rows in canonical order. Keep that order
/// in the final sum, independent of the worker count; no shared force writes.
fn merge_one_electron_rows(partials: Vec<Vec<[f64; 3]>>, atom_count: usize) -> Vec<[f64; 3]> {
    let mut total = vec![[0.0; 3]; atom_count];
    for partial in partials {
        for (atom, row) in total.iter_mut().zip(partial) {
            for axis in 0..3 {
                atom[axis] += row[axis];
            }
        }
    }
    total
}

/// Builds the occupied-orbital energy-weighted AO density.
fn energy_weighted_density(rhf: &RhfResult) -> Result<Array2<f64>> {
    let (nao, number_of_orbitals) = rhf.molecular_orbitals.dim();
    if rhf.occupied_orbitals > number_of_orbitals
        || rhf.occupied_orbitals > rhf.orbital_energies.len()
    {
        bail!("RHF occupied-orbital data are incomplete for the Pulay term");
    }

    let mut weighted = Array2::<f64>::zeros((nao, nao));
    for mu in 0..nao {
        for nu in 0..=mu {
            let mut value = 0.0;
            for orbital in 0..rhf.occupied_orbitals {
                value += 2.0
                    * rhf.orbital_energies[orbital]
                    * rhf.molecular_orbitals[(mu, orbital)]
                    * rhf.molecular_orbitals[(nu, orbital)];
            }
            weighted[(mu, nu)] = value;
            weighted[(nu, mu)] = value;
        }
    }
    Ok(weighted)
}

/// Contracts overlap derivatives with the negative energy-weighted density.
pub(crate) fn build_pulay_gradient(
    molecule: &Molecule,
    weighted_density: &Array2<f64>,
) -> Result<Vec<[f64; 3]>> {
    let atom_count = molecule.atom.len();
    let nao = molecule.ao_data_flat.len();
    if weighted_density.dim() != (nao, nao) {
        bail!("RHF Pulay density does not match the AO dimension");
    }
    let mut gradient = vec![[0.0; 3]; atom_count];

    for mu in 0..nao {
        let ao_mu = &molecule.ao_data_flat[mu];
        for nu in 0..=mu {
            let ao_nu = &molecule.ao_data_flat[nu];
            let pair_factor = if mu == nu { 1.0 } else { 2.0 };
            let weight = -pair_factor * weighted_density[(mu, nu)];
            if weight == 0.0 {
                continue;
            }
            let (_, overlap_a, overlap_b) = overlap_ao_pair_value_and_grad(
                &ao_mu.lquant,
                &ao_nu.lquant,
                &ao_mu.exps,
                &ao_nu.exps,
                &ao_mu.coeffs,
                &ao_nu.coeffs,
                &ao_mu.center,
                &ao_nu.center,
            );
            for axis in 0..3 {
                gradient[ao_mu.atomindex][axis] += weight * overlap_a[axis];
                gradient[ao_nu.atomindex][axis] += weight * overlap_b[axis];
            }
        }
    }
    Ok(gradient)
}

/// Differentiates the classical pairwise nuclear-repulsion energy.
pub(crate) fn build_nuclear_repulsion_gradient(molecule: &Molecule) -> Result<Vec<[f64; 3]>> {
    let mut gradient = vec![[0.0; 3]; molecule.atom.len()];
    for atom_a in 0..molecule.atom.len() {
        for atom_b in 0..atom_a {
            let displacement = [
                molecule.atom[atom_a].coord[0] - molecule.atom[atom_b].coord[0],
                molecule.atom[atom_a].coord[1] - molecule.atom[atom_b].coord[1],
                molecule.atom[atom_a].coord[2] - molecule.atom[atom_b].coord[2],
            ];
            let distance_squared = displacement.iter().map(|value| value * value).sum::<f64>();
            if distance_squared <= f64::EPSILON {
                bail!("RHF nuclear gradient is undefined for coincident atoms");
            }
            let inverse_distance_cubed = 1.0 / (distance_squared * distance_squared.sqrt());
            let charge_product =
                molecule.atom[atom_a].effective_nuclear_charge() as f64 * molecule.atom[atom_b].effective_nuclear_charge() as f64;
            for axis in 0..3 {
                let component = charge_product * displacement[axis] * inverse_distance_cubed;
                gradient[atom_a][axis] -= component;
                gradient[atom_b][axis] += component;
            }
        }
    }
    Ok(gradient)
}

fn print_gradient_result(molecule: &Molecule, result: &RhfGradientResult) {
    println!();
    println!("Analytical RHF nuclear gradient");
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
        "  One-electron gradient merge:         {:9.6} s",
        result.one_electron_gradient_merge_seconds
    );
    println!(
        "Two-electron ERI gradient time:    {:14.6} s",
        result.two_electron_gradient_seconds
    );
    if let Some(t) = &result.rijk_gradient_timings {
        println!(
            "RI-JK analytical gradient: {} auxiliaries, rank {}, {} panels",
            t.auxiliary_functions, t.metric_rank, t.auxiliary_panels
        );
        println!(
            "  RI domain rebuild:               {:14.6} s",
            t.setup_seconds
        );
        println!(
            "  Density projection and solve:    {:14.6} s",
            t.projection_seconds
        );
        println!(
            "  Occupied-pair transform:         {:14.6} s",
            t.occupied_transform_seconds
        );
        println!(
            "  Exchange metric solve:           {:14.6} s",
            t.metric_solve_seconds
        );
        println!(
            "  Metric adjoint:                  {:14.6} s",
            t.metric_adjoint_seconds
        );
        println!(
            "  Three-center adjoint:            {:14.6} s",
            t.three_center_adjoint_seconds
        );
        println!(
            "  Three-center derivative:         {:14.6} s",
            t.three_center_derivative_seconds
        );
        println!(
            "  Metric derivative:               {:14.6} s",
            t.metric_derivative_seconds
        );
        println!(
            "  RI derivative shell blocks: {} triples / {} metric pairs",
            t.three_center_shell_triples, t.metric_shell_pairs
        );
    } else {
        println!(
            "ERI-gradient shell quartets:      {:14} evaluated / {} considered",
            result.eri_gradient_shell_quartets_evaluated,
            result.eri_gradient_shell_quartets_considered
        );
    }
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
        "RHF plus gradient wall time:       {:14.6} s",
        result.wall_time_seconds
    );
}

impl Molecule {
    /// Runs closed-shell RHF followed by its analytical nuclear gradient.
    pub fn hartree_fock_closed_shell_gradient(
        &mut self,
        options: &RhfOptions,
    ) -> Result<RhfGradientResult> {
        restricted_hartree_fock_gradient(self, options)
    }
}

#[cfg(test)]
#[path = "gradient_rijk_tests.rs"]
mod rijk_tests;
