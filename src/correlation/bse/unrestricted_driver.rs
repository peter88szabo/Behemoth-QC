//! BSE@G0W0 on an unrestricted reference.
//!
//! Mirrors the restricted driver: build the integrals once, run GW through
//! them keeping `rho`, contract the static kernel, assemble the spin-conserved
//! `A` matrix and diagonalise it.
//!
//! # Why the dipoles are built here rather than inside the solver
//!
//! Transition dipoles need the AO dipole integrals, which need the molecule
//! and its basis representation -- neither of which the BSE machinery has any
//! other use for. Passing a `&mut Molecule` through the kernel and matrix
//! builders to reach one contraction at the end would put a mutable borrow of
//! the molecule across the whole calculation. Building them here and handing
//! down the finished occupied-virtual blocks keeps that borrow to one call.

use std::time::Instant;

use anyhow::{anyhow, ensure, Result};
use ndarray::{s, Array2};

use super::bse_timings::BseTimings;
use super::oscillator::{
    transition_properties, unrestricted_configuration_dipoles, TransitionProperties,
    UNRESTRICTED_FACTOR,
};
use super::restricted_driver::BseOptions;
use super::coupling::unrestricted_bse_coupling_matrix;
use super::dynamical::{unrestricted_dynamical_corrections, DynamicalCorrection};
use super::linear_response::solve_linear_response;
use super::static_kernel_unrestricted::unrestricted_static_screened_kernel;
use super::tda_unrestricted::{
    solve_unrestricted_bse_tda, unrestricted_bse_tda_matrix, UnrestrictedBseTdaSolution,
};
use crate::correlation::dft::UksResult;
use crate::correlation::gw::{
    reference_from_unrestricted_hartree_fock, reference_from_unrestricted_kohn_sham,
    unrestricted_evgw, unrestricted_kohn_sham_static_shift, unrestricted_g0w0_split,
    unrestricted_split_windows_for, ExchangeCorrelationShift, FittedGwIntegrals,
    FourCentreGwIntegrals, GwIntegrals, GwOrbitalWindows, GwReference, OrbitalWindow,
    UnrestrictedG0W0Result,
};
use crate::hamiltonian::hartree_fock::UhfResult;
use crate::molecule_integrals::PackedAoEri;
use crate::integrals::ri_jk::InCoreRiJk;
use super::restricted_driver::BseSelfConsistency;
use crate::molecule::Molecule;
use crate::numeric::memory::default_max_memory_mb;
use crate::properties::dipolemoment::ao_dipole_matrices;

/// What an open-shell Tamm-Dancoff BSE calculation produces.
#[derive(Clone, Debug)]
pub struct UnrestrictedBseResult {
    /// The spin-conserved excitations. There is no singlet/triplet split.
    pub spin_conserved: UnrestrictedBseTdaSolution,
    /// Transition dipoles and oscillator strengths, when dipoles were built.
    pub transitions: Option<TransitionProperties>,
    /// First-order dynamical corrections, when requested.
    pub dynamical: Option<Vec<DynamicalCorrection>>,
    /// The GW calculation underneath, with its own timing breakdown.
    pub gw: UnrestrictedG0W0Result,
    /// The self-consistency history, when the GW step was iterated.
    ///
    /// `None` for `BSE@G0W0`, which has no cycles to report.
    pub self_consistency: Option<BseSelfConsistency>,
    pub timings: BseTimings,
}

/// BSE@G0W0 on an unrestricted Hartree-Fock reference, exact four-centre.
pub fn open_shell_bse_tda(
    molecule: &mut Molecule,
    result: &UhfResult,
    ao_eris: &PackedAoEri,
    options: &BseOptions,
) -> Result<UnrestrictedBseResult> {
    let reference = reference_from_unrestricted_hartree_fock(result)?;
    let windows = windows(result, options)?;
    let integrals =
        FourCentreGwIntegrals::with_split_windows(ao_eris, &reference, windows.clone())?;
    run(
        &integrals,
        molecule,
        hartree_fock_orbitals(result),
        &ExchangeCorrelationShift::NotNeeded,
        &reference,
        &windows,
        options,
    )
}

/// BSE@G0W0 on an unrestricted Hartree-Fock reference, density-fitted.
pub fn open_shell_bse_tda_fitted(
    molecule: &mut Molecule,
    result: &UhfResult,
    provider: &InCoreRiJk,
    options: &BseOptions,
) -> Result<UnrestrictedBseResult> {
    let reference = reference_from_unrestricted_hartree_fock(result)?;
    let windows = windows(result, options)?;
    let integrals = FittedGwIntegrals::with_split_windows(
        provider,
        &reference,
        windows.clone(),
        default_max_memory_mb(),
    )?;
    run(
        &integrals,
        molecule,
        hartree_fock_orbitals(result),
        &ExchangeCorrelationShift::NotNeeded,
        &reference,
        &windows,
        options,
    )
}

/// The orbital data a BSE run needs from whichever open-shell reference it
/// was given.
struct OpenShellOrbitals<'a> {
    coefficients: [&'a ndarray::Array2<f64>; 2],
    occupied: [usize; 2],
    basis_representation: crate::hamiltonian::hartree_fock::RhfBasisRepresentation,
}

/// BSE@G0W0 on an unrestricted Kohn-Sham reference, exact four-centre.
///
/// As in the restricted case the `Sig_x - v_xc` correction is built here from
/// exact integrals: a Kohn-Sham reference's orbital energies carry `v_xc`, and
/// omitting the correction shifts every quasiparticle energy, and so every
/// excitation, by electronvolts.
pub fn open_shell_kohn_sham_bse_tda(
    molecule: &mut Molecule,
    result: &UksResult,
    options: &BseOptions,
) -> Result<UnrestrictedBseResult> {
    let ao_eris = result
        .packed_ao_electron_repulsion_integrals
        .as_ref()
        .ok_or_else(|| {
            anyhow!(
                "the four-centre BSE backend needs the packed AO integrals the SCF retains; \
                 re-run the SCF with a conventional ERI algorithm or use the RI backend"
            )
        })?;
    let reference = reference_from_unrestricted_kohn_sham(result)?;
    let split = kohn_sham_windows(result, options)?;
    let green = [*split[0].green(), *split[1].green()];
    let shift = unrestricted_kohn_sham_static_shift(result, &green)?;
    let integrals =
        FourCentreGwIntegrals::with_split_windows(ao_eris, &reference, split.clone())?;
    run(
        &integrals,
        molecule,
        kohn_sham_orbitals(result),
        &ExchangeCorrelationShift::PerSpinOrbital(shift),
        &reference,
        &split,
        options,
    )
}

/// BSE@G0W0 on an unrestricted Kohn-Sham reference, density-fitted.
pub fn open_shell_kohn_sham_bse_tda_fitted(
    molecule: &mut Molecule,
    result: &UksResult,
    provider: &InCoreRiJk,
    options: &BseOptions,
) -> Result<UnrestrictedBseResult> {
    let reference = reference_from_unrestricted_kohn_sham(result)?;
    let split = kohn_sham_windows(result, options)?;
    let green = [*split[0].green(), *split[1].green()];
    let shift = unrestricted_kohn_sham_static_shift(result, &green)?;
    let integrals = FittedGwIntegrals::with_split_windows(
        provider,
        &reference,
        split.clone(),
        default_max_memory_mb(),
    )?;
    run(
        &integrals,
        molecule,
        kohn_sham_orbitals(result),
        &ExchangeCorrelationShift::PerSpinOrbital(shift),
        &reference,
        &split,
        options,
    )
}

fn kohn_sham_windows(
    result: &UksResult,
    options: &BseOptions,
) -> Result<[GwOrbitalWindows; 2]> {
    unrestricted_split_windows_for(
        result.alpha_molecular_orbitals.ncols(),
        [result.alpha_electrons, result.beta_electrons],
        &[
            result.alpha_orbital_energies.clone(),
            result.beta_orbital_energies.clone(),
        ],
        &options.gw,
    )
}


/// `BSE@qsGW` on relaxed open-shell orbitals.
///
/// See [`super::restricted_driver::closed_shell_bse_tda_on_orbitals`] for why
/// this takes orbitals rather than a converged GW result: on the orbitals
/// `qsGW` converged, a one-shot GW *is* the converged answer, so the ordinary
/// machinery runs against them and the screening, excitation densities and
/// kernel are all built from the relaxed orbitals.
#[allow(clippy::too_many_arguments)]
pub fn open_shell_bse_tda_on_orbitals(
    molecule: &mut Molecule,
    ao_eris: &PackedAoEri,
    coefficients: [&ndarray::Array2<f64>; 2],
    orbital_energies: [&[f64]; 2],
    occupied: [usize; 2],
    basis_representation: crate::hamiltonian::hartree_fock::RhfBasisRepresentation,
    options: &BseOptions,
) -> Result<UnrestrictedBseResult> {
    let reference = crate::correlation::gw::GwReference::try_unrestricted(
        [coefficients[0].clone(), coefficients[1].clone()],
        [orbital_energies[0].to_vec(), orbital_energies[1].to_vec()],
        occupied,
        false,
        1.0,
    )?;
    let split = unrestricted_split_windows_for(
        coefficients[0].ncols(),
        occupied,
        &[
            orbital_energies[0].to_vec(),
            orbital_energies[1].to_vec(),
        ],
        &options.gw,
    )?;
    let integrals =
        FourCentreGwIntegrals::with_split_windows(ao_eris, &reference, split.clone())?;
    // The screening and kernel are rebuilt from the relaxed orbitals, but the
    // BSE diagonal takes the **converged qsGW eigenvalues**. Re-solving the
    // frequency-dependent quasiparticle equation here would give a different
    // spectrum: qsGW converged a static self-energy, not that equation.
    let mut options = options.clone();
    options.self_consistency = None;
    options.quasiparticle_energies = Some(vec![orbital_energies[0].to_vec(), orbital_energies[1].to_vec()]);
    run(
        &integrals,
        molecule,
        OpenShellOrbitals {
            coefficients,
            occupied,
            basis_representation,
        },
        &ExchangeCorrelationShift::NotNeeded,
        &reference,
        &split,
        &options,
    )
}

fn hartree_fock_orbitals(result: &UhfResult) -> OpenShellOrbitals<'_> {
    OpenShellOrbitals {
        coefficients: [
            &result.alpha_molecular_orbitals,
            &result.beta_molecular_orbitals,
        ],
        occupied: [result.alpha_electrons, result.beta_electrons],
        basis_representation: result.basis_representation,
    }
}

fn kohn_sham_orbitals(result: &UksResult) -> OpenShellOrbitals<'_> {
    OpenShellOrbitals {
        coefficients: [
            &result.alpha_molecular_orbitals,
            &result.beta_molecular_orbitals,
        ],
        occupied: [result.alpha_electrons, result.beta_electrons],
        basis_representation: result.basis_representation,
    }
}

fn windows(result: &UhfResult, options: &BseOptions) -> Result<[GwOrbitalWindows; 2]> {
    unrestricted_split_windows_for(
        result.alpha_molecular_orbitals.ncols(),
        [result.alpha_electrons, result.beta_electrons],
        &[
            result.alpha_orbital_energies.clone(),
            result.beta_orbital_energies.clone(),
        ],
        &options.gw,
    )
}

fn run(
    integrals: &dyn GwIntegrals,
    molecule: &mut Molecule,
    orbitals: OpenShellOrbitals<'_>,
    shift: &ExchangeCorrelationShift,
    reference: &GwReference,
    split: &[GwOrbitalWindows; 2],
    options: &BseOptions,
) -> Result<UnrestrictedBseResult> {
    // The pair metric and both spin factors are for one spatial-orbital set.
    ensure!(!options.cbse, "cBSE requires a restricted closed-shell Kohn-Sham reference");
    for spin in 0..2 {
        let green = split[spin].green().active_orbitals();
        let screening = split[spin].screening().active_orbitals();
        ensure!(
            screening.start >= green.start && screening.end <= green.end,
            "the spin-{spin} screening window ({}..{}) must lie inside its Green's function \
             window ({}..{}): a screening orbital with no quasiparticle energy has nothing to \
             put on the BSE diagonal",
            screening.start,
            screening.end,
            green.start,
            green.end
        );
    }

    let overall = Instant::now();
    let mut timings = BseTimings::default();

    let mut gw_options = options.gw.g0w0;
    gw_options.retain_excitation_densities = true;

    let stage = Instant::now();
    // The only difference between `BSE@G0W0` and `BSE@evGW`: which GW is run.
    // Everything downstream reads the same `UnrestrictedG0W0Result`, because
    // that is what the self-consistent driver converges to.
    let (gw, self_consistency) = match options.self_consistency.as_ref() {
        Some(evgw) => {
            let converged =
                unrestricted_evgw(integrals, reference, split, shift, &gw_options, evgw)?;
            // Reject the last unconverged iterate before constructing either BSE block.
            evgw.require_converged(converged.name(), converged.converged, &converged.history)?;
            let record = BseSelfConsistency {
                history: converged.history,
                iterations: converged.iterations,
                converged: converged.converged,
                frozen_screening: converged.frozen_screening,
            };
            (converged.g0w0, Some(record))
        }
        None => (
            unrestricted_g0w0_split(integrals, reference, split, shift, &gw_options)?,
            None,
        ),
    };
    timings.gw = stage.elapsed().as_secs_f64();

    let densities = gw.excitation_densities.as_ref().ok_or_else(|| {
        anyhow!("the GW step was asked to retain rho^s(p,q,m) but did not return it")
    })?;

    // `rho` spans each Green's function window; the kernel is indexed in the
    // screening windows, so take that corner when they differ.
    let mut sliced = Vec::with_capacity(2);
    let mut quasiparticle: Vec<Vec<f64>> = Vec::with_capacity(2);
    for spin in 0..2 {
        let green = split[spin].green();
        let screening = split[spin].screening();
        let offset = screening.active_orbitals().start - green.active_orbitals().start;
        let count = screening.active_orbital_count();
        sliced.push(if offset == 0 && count == green.active_orbital_count() {
            densities[spin].clone()
        } else {
            densities[spin]
                .slice(s![offset..offset + count, offset..offset + count, ..])
                .to_owned()
        });
        // `BSE@qsGW` supplies the relaxed Fock eigenvalues; see
        // `BseOptions::quasiparticle_energies` for why a fresh GW solve on the
        // relaxed orbitals is the wrong thing.
        quasiparticle.push(match options.quasiparticle_energies.as_ref() {
            Some(supplied) => {
                let range = screening.active_orbitals();
                ensure!(
                    supplied.len() == 2 && supplied[spin].len() >= range.end,
                    "the supplied quasiparticle energies must be two channels spanning at least \
                     {} orbitals",
                    range.end
                );
                supplied[spin][range].to_vec()
            }
            None => gw.quasiparticle[spin].energies[offset..offset + count].to_vec(),
        });
    }
    let sliced: [_; 2] = sliced
        .try_into()
        .map_err(|_| anyhow!("two spin channels were built"))?;

    let screening_windows: [&OrbitalWindow; 2] =
        [split[0].screening(), split[1].screening()];

    let stage = Instant::now();
    let kernel = unrestricted_static_screened_kernel(
        &sliced,
        &gw.excitations,
        screening_windows,
        options.kernel_broadening,
    )?;
    timings.static_kernel = stage.elapsed().as_secs_f64();

    let stage = Instant::now();
    let matrix = unrestricted_bse_tda_matrix(
        integrals,
        [&quasiparticle[0], &quasiparticle[1]],
        screening_windows,
        &kernel,
    )?;
    let coupling = if options.tamm_dancoff {
        None
    } else {
        Some(unrestricted_bse_coupling_matrix(
            integrals,
            screening_windows,
            &sliced,
            &gw.excitations,
            options.kernel_broadening,
        )?)
    };
    timings.matrix_build = stage.elapsed().as_secs_f64();

    let alpha_pairs = screening_windows[0].particle_hole_dimension();
    let stage = Instant::now();
    // Full BSE keeps `X+Y` in `amplitudes`, which the oscillator strengths
    // contract. The first-order dynamical correction is a dynamical-TDA one
    // (QuAcK `dTDA = T`, as in the closed-shell driver): it contracts the
    // resonant `X = [(X+Y) + (X-Y)]/2` alone. Passing `X+Y` there shifted the
    // lowest water triplet by -0.1923 eV instead of the restricted -0.1671 eV.
    let mut resonant: Option<ndarray::Array2<f64>> = None;
    let spin_conserved = match coupling {
        None => solve_unrestricted_bse_tda(&matrix, alpha_pairs)?,
        Some(coupling) => {
            let full = solve_linear_response(&matrix, &coupling)?;
            resonant = Some((&full.x_plus_y + &full.x_minus_y) * 0.5);
            UnrestrictedBseTdaSolution {
                excitations: full.excitations,
                amplitudes: full.x_plus_y,
                alpha_pairs,
            }
        }
    };
    timings.diagonalisation = stage.elapsed().as_secs_f64();

    let dynamical = if options.dynamical {
        let stage = Instant::now();
        let corrections = unrestricted_dynamical_corrections(
            resonant.as_ref().unwrap_or(&spin_conserved.amplitudes),
            &spin_conserved.excitations,
            &kernel,
            &sliced,
            &gw.excitations,
            [&quasiparticle[0], &quasiparticle[1]],
            screening_windows,
            options.kernel_broadening,
            options.roots,
        )?;
        timings.dynamical = stage.elapsed().as_secs_f64();
        Some(corrections)
    } else {
        None
    };

    // Propagated rather than swallowed: a spectrum whose oscillator strengths
    // silently vanished looks exactly like one where every state is dark.
    let configuration = unrestricted_dipoles(molecule, &orbitals, screening_windows)?;
    let transitions = Some(transition_properties(
        &spin_conserved.excitations,
        &spin_conserved.amplitudes,
        &configuration,
        UNRESTRICTED_FACTOR,
    )?);

    timings.total = overall.elapsed().as_secs_f64();
    Ok(UnrestrictedBseResult {
        spin_conserved,
        transitions,
        dynamical,
        gw,
        self_consistency,
        timings,
    })
}

/// Occupied-virtual dipole blocks of both spin channels, in pair order.
fn unrestricted_dipoles(
    molecule: &mut Molecule,
    reference: &OpenShellOrbitals<'_>,
    windows: [&OrbitalWindow; 2],
) -> Result<Array2<f64>> {
    let ao = ao_dipole_matrices(molecule, reference.basis_representation)?;
    let coefficients = reference.coefficients;
    let occupied = reference.occupied;

    let mut blocks = Vec::with_capacity(2);
    for spin in 0..2 {
        let orbitals = coefficients[spin].ncols();
        let occ = coefficients[spin].slice(s![.., 0..occupied[spin]]);
        let virt = coefficients[spin].slice(s![.., occupied[spin]..orbitals]);
        let transformed: [Array2<f64>; 3] =
            std::array::from_fn(|axis| occ.t().dot(&ao[axis].dot(&virt)));
        blocks.push(transformed);
    }
    unrestricted_configuration_dipoles([&blocks[0], &blocks[1]], windows)
}
