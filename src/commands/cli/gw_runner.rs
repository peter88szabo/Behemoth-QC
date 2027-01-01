//! Running and reporting a GW calculation from the command line.
//!
//! Four entry points, one per reference: restricted and unrestricted,
//! Hartree-Fock and Kohn-Sham. They differ only in how the reference is
//! adapted; the printing below is shared.
//!
//! # What gets printed, and why
//!
//! The table carries `Z` in its own column rather than hiding it behind a
//! diagnostic flag. `Z` is the fraction of spectral weight in the peak that
//! was reported, and a quasiparticle energy with `Z = 0.11` is not a
//! quasiparticle energy in any useful sense -- it is one of several solutions,
//! chosen by where the root finder happened to start. A user reading only the
//! energies would have no way to know that.
//!
//! When the weight falls below [`super::gw::DEFAULT_WEIGHT_WARNING`] the
//! affected orbitals are named explicitly, together with the suggestion that
//! actually resolves it: the spectral-scan solver, which finds every solution
//! and reports the heaviest.

use anyhow::{bail, Result};

use behemoth::correlation::dft::{RksResult, UksResult};
use behemoth::correlation::bse::closed_shell_bse_tda_on_orbitals;
use behemoth::reference::{OrbitalReferenceAdapter, ReferenceMethod};

use super::output_files::{closed_shell_qsgw_orbitals, open_shell_qsgw_orbitals, write_bse_orbitals, ScfFrame};
use behemoth::correlation::bse::open_shell_bse_tda_on_orbitals;
use behemoth::correlation::bse::{
    closed_shell_bse_tda, closed_shell_bse_tda_fitted, closed_shell_kohn_sham_bse_tda,
    closed_shell_kohn_sham_bse_tda_fitted, open_shell_kohn_sham_bse_tda,
    open_shell_kohn_sham_bse_tda_fitted, unrestricted_dominant_contributions, dominant_contributions, open_shell_bse_tda,
    open_shell_bse_tda_fitted, orbital_label, BseResult, BseSpin, BseTdaSolution,
    DynamicalCorrection, TransitionProperties, UnrestrictedBseResult,
};
use behemoth::correlation::gw::OrbitalWindow;
use behemoth::correlation::gw::{
    closed_shell_evgw, closed_shell_evgw_fitted, closed_shell_kohn_sham_evgw,
    closed_shell_kohn_sham_evgw_fitted, open_shell_evgw, open_shell_evgw_fitted,
    open_shell_kohn_sham_evgw, open_shell_kohn_sham_evgw_fitted, EvGwIteration,
};
use behemoth::correlation::gw::{
    closed_shell_kohn_sham_qsgw, closed_shell_qsgw, kohn_sham_windows_for,
    open_shell_kohn_sham_qsgw, open_shell_qsgw, unrestricted_split_windows_for, windows_for,
    QsGwResult, UnrestrictedQsGwIntegrals, UnrestrictedQsGwResult,
};
use behemoth::correlation::gw::{
    restricted_hartree_fock_rpa_spectrum, restricted_kohn_sham_rpa_spectrum,
    unrestricted_hartree_fock_rpa_spectrum, unrestricted_kohn_sham_rpa_spectrum,
    ResponseKernel, ResponseStability, RpaSpectrumResult,
};
use behemoth::properties::canonical_orbital_labels::{
    canonical_orbital_interpretations, CanonicalOrbitalLabelInput,
};
use behemoth::reference::ao_to_atom_mapping;
use ndarray::Array2;
use behemoth::correlation::gw::{
    restricted_hartree_fock_galmig_g0wc, restricted_kohn_sham_galmig_g0wc,
    unrestricted_hartree_fock_galmig_g0wc, unrestricted_kohn_sham_galmig_g0wc, GalMigTotalEnergy, GalMigVariant,
    restricted_hartree_fock_drpa, restricted_kohn_sham_drpa, unrestricted_hartree_fock_drpa,
    unrestricted_kohn_sham_drpa, DirectRpaIntegrals, DirectRpaRoute, DirectRpaTotalEnergy,
    closed_shell_g0w0_contour, closed_shell_kohn_sham_g0w0_contour, ContourG0W0Result,
    common_orbital_g0w0, common_orbital_g0w0_fitted,
    reference_from_restricted_open_shell_hartree_fock,
    closed_shell_g0w0, closed_shell_g0w0_fitted, closed_shell_kohn_sham_g0w0,
    closed_shell_kohn_sham_g0w0_fitted, open_shell_g0w0, open_shell_g0w0_fitted,
    open_shell_kohn_sham_g0w0, open_shell_kohn_sham_g0w0_fitted, G0W0Result,
    QuasiparticleEnergies, QuasiparticleSolver, UnrestrictedG0W0Result,
};
use behemoth::hamiltonian::hartree_fock::RhfBasisRepresentation;
use behemoth::integrals::ri_jk::InCoreRiJk;
use behemoth::hamiltonian::hartree_fock::{
    build_packed_eris_for_representation, RhfResult, RohfResult, UhfResult,
};
use behemoth::molecule::Molecule;
use behemoth::symmetry::molecule::{configuration_terms, ConfigurationSpectrum};

use super::Cli;

const HARTREE_TO_EV: f64 = 27.211_386_245_988;
/// `h c` in eV nm, for the wavelength column the response spectra print.
const EV_NM_PRODUCT: f64 = 1239.841_984_332_0028;

/// GW on a converged closed-shell Hartree-Fock reference.
pub(crate) fn run_restricted_hartree_fock(
    molecule: &mut Molecule,
    cli: &Cli,
    result: &RhfResult,
) -> Result<()> {
    let resolved = with_frozen_core(cli, molecule, result.occupied_orbitals)?;
    let cli = &resolved;
    if cli.gw.ring_series {
        let provider = fitting_domain(molecule, cli, result.basis_representation)?;
        let analysis = behemoth::correlation::ring_series::restricted_ring_series(
            result,
            &provider,
            cli.gw.frozen_core,
            &cli.gw.ring_series_options,
        )?;
        super::ring_series_report::print_ring_series("RHF", &ring_series_auxiliary_name(cli), cli.gw.frozen_core, &analysis);
    }
    if cli.gw.galmig {
        let provider = optional_fitting_domain(molecule, cli, result.basis_representation)?;
        let eris = result.packed_ao_electron_repulsion_integrals.as_ref();
        let energy = restricted_hartree_fock_galmig_g0wc(
            result,
            integral_source(cli, provider.as_ref(), eris)?,
            &cli.gw.galmig_options(),
        )?;
        print_galmig(cli, "RHF", &energy);
    }
    if let Some(route) = cli.gw.direct_rpa {
        let provider = rpa_energy_fitting_domain(molecule, cli, result.basis_representation)?;
        let eris = result.packed_ao_electron_repulsion_integrals.as_ref();
        let energy = restricted_hartree_fock_drpa(
            result,
            integral_source(cli, provider.as_ref(), eris)?,
            &cli.gw.direct_rpa_options(route),
        )?;
        print_rpa_energy(cli, "RHF", route, &energy)?;
    }
    if cli.gw.rpa_spectrum {
        let provider = optional_fitting_domain(molecule, cli, result.basis_representation)?;
        let eris = result.packed_ao_electron_repulsion_integrals.as_ref();
        let source = integral_source(cli, provider.as_ref(), eris)?;
        let spectrum = restricted_hartree_fock_rpa_spectrum(
            molecule,
            result,
            source,
            &cli.gw.options(),
            &cli.gw.rpa_spectrum_options(),
        )?;
        print_rpa_spectrum(cli, "RHF", &spectrum);
    }
    if cli.gw.bse {
        // The fit fixes the starting determinant. Quasiparticle iterations,
        // orbital output and frontier diagnostics must all see the same fit.
        let fit_clock = std::time::Instant::now();
        let mp2 = if cli.gw.mp2_reference {
            let basis = cli.basis.as_deref().ok_or_else(||anyhow::anyhow!("supply one orbital basis for the MP2 density fit"))?;
            let aux = super::super::auxiliary_basis_for(basis)?;
            let fit = behemoth::correlation::bse::Mp2DensityReference::from_rhf(
                molecule, result, &aux, cli.gw.mp2_fit_lambda.unwrap_or(1.0e-3),
                cli.max_memory_mb.unwrap_or_else(behemoth::numeric::memory::default_max_memory_mb),
            )?;
            println!("  MP2 potential basis {}", fit.basis);
            println!("  Relaxed MP2 target, frozen core {}, correlation {:.10} Eh", fit.frozen_orbitals, fit.correlation_energy);
            println!("  Local MP2 fit converged in {} updates, relative residual {:.3e}",fit.iterations,fit.residual);
            Some(fit)
        } else {None};
        let fit_seconds = if mp2.is_some() { fit_clock.elapsed().as_secs_f64() } else { 0.0 };
        let (reference, coefficients, energies) = match &mp2 {
            Some(fit) => ("MP2",fit.coefficients(),fit.energies()),
            None => ("RHF", &result.molecular_orbitals,result.orbital_energies.as_slice()),
        };
        let (bse, relaxed) = if cli.gw.qsgw {
            let controls = cli.gw.self_consistent_options();
            let windows = match &mp2 {
                Some(fit) => fit.windows(result.occupied_orbitals, &controls)?,
                None => windows_for(result, &controls)?,
            };
            let guess = behemoth::correlation::gw::QsGwMeanField {
                core_hamiltonian: &result.core_hamiltonian,
                overlap: &result.overlap,
                coefficients,
                orbital_energies: energies,
                occupied_orbitals: result.occupied_orbitals,
                overlap_eigenvalue_floor: 1.0e-10,
            };
            let (bse, qsgw) = bse_on_qsgw_orbitals(
                molecule, cli, &format!("qsGW@{reference}"), &guess, &windows, None,
                result.packed_ao_electron_repulsion_integrals.as_ref(),
                result.basis_representation,
            )?;
            (bse, Some(qsgw))
        } else if let Some(fit) = &mp2 {
            use behemoth::correlation::bse::{closed_shell_mp2_reference_bse,closed_shell_mp2_reference_bse_fitted};
            let spectrum = if cli.gw.fitted {
                let provider=fitting_domain(molecule,cli,result.basis_representation)?;
                closed_shell_mp2_reference_bse_fitted(molecule,result,fit,&provider,&cli.gw.bse_options())?
            } else {
                closed_shell_mp2_reference_bse(molecule,result,fit,&cli.gw.bse_options())?
            };
            (spectrum,None)
        } else if cli.gw.fitted {
            let provider = fitting_domain(molecule, cli, result.basis_representation)?;
            (closed_shell_bse_tda_fitted(molecule, result, &provider, &cli.gw.bse_options())?, None)
        } else {
            require_packed_integrals(result.packed_ao_electron_repulsion_integrals.is_some())?;
            (closed_shell_bse_tda(molecule, result, &cli.gw.bse_options())?, None)
        };
        print_header(cli, reference);
        print_bse_self_consistency(reference, &bse);
        let view = BseReferenceView {
            method: if mp2.is_some() { "RHF + MP2 density fit" } else { "RHF" },
            total_energy: result.total_energy,
            iterations: result.iterations,
            converged: result.converged,
            coefficients: relaxed.as_ref().map_or(coefficients, |q| &q.coefficients),
            overlap: &result.overlap,
            basis_representation: result.basis_representation,
            timings: [
                result.one_electron_integral_seconds,
                result.ao_eri_build_seconds,
                result.fock_build_seconds,
                result.scf_seconds,
                result.wall_time_seconds + fit_seconds,
            ],
        };
        print_bse(
            cli,
            molecule,
            &view,
            &bse,
            relaxed.as_ref().map_or(energies, |q| &q.orbital_energies),
            result.occupied_orbitals,
        );
        cli.gw.dipole.report(result.converged, relaxed.as_ref().map(|q| q.converged),
            || bse.dipole_response())?;
        // The orbitals the spectrum is solved in: qsGW's, or the SCF's.
        let frame = ScfFrame {
            method: if mp2.is_some(){ReferenceMethod::Mp2Density}else{ReferenceMethod::Rhf},
            overlap: &result.overlap,
            basis_representation: result.basis_representation,
            total_energy: result.total_energy,
        };
        let orbitals = match relaxed.as_ref() {
            Some(qsgw) => closed_shell_qsgw_orbitals(molecule, qsgw, result.occupied_orbitals, &frame),
            None if mp2.is_some() => {
                use behemoth::reference::orbital_sets::{closed_shell_orbital_reference,ClosedShellOrbitalSet};
                closed_shell_orbital_reference(molecule,&ClosedShellOrbitalSet {
                    method: frame.method, coefficients, orbital_energies: energies,
                    occupied: result.occupied_orbitals, overlap: frame.overlap,
                    basis_representation: frame.basis_representation, total_energy: frame.total_energy,
                    converged: result.converged,
                })
            }
            None => result.to_orbital_reference(molecule),
        };
        write_bse_orbitals(cli, molecule, orbitals);
        return Ok(());
    }
    if !cli.gw.enabled {
        return Ok(());
    }
    if cli.gw.contour {
        let provider = fitting_domain(molecule, cli, result.basis_representation)?;
        let gw = closed_shell_g0w0_contour(
            result,
            &provider,
            &cli.gw.options(),
            &cli.gw.quadrature,
        )?;
        print_header(cli, "RHF");
        print_contour(cli, &gw, &result.orbital_energies, result.occupied_orbitals);
        return Ok(());
    }
    if cli.gw.qsgw {
        require_packed_integrals(result.packed_ao_electron_repulsion_integrals.is_some())?;
        let windows = windows_for(result, &cli.gw.self_consistent_options())?;
        let qsgw = closed_shell_qsgw(
            result,
            &windows,
            &cli.gw.self_consistent_options().g0w0,
            &cli.gw.evgw_options(),
        )?;
        cli.gw.evgw_options().require_converged(qsgw.name(), qsgw.converged, &qsgw.history)?;
        print_qsgw(cli, "RHF", &qsgw, result.occupied_orbitals);
        return Ok(());
    }
    if cli.gw.evgw {
        let evgw = if cli.gw.fitted {
            let provider = fitting_domain(molecule, cli, result.basis_representation)?;
            closed_shell_evgw_fitted(result, &provider, &cli.gw.self_consistent_options(), &cli.gw.evgw_options())?
        } else {
            require_packed_integrals(result.packed_ao_electron_repulsion_integrals.is_some())?;
            closed_shell_evgw(result, &cli.gw.self_consistent_options(), &cli.gw.evgw_options())?
        };
        cli.gw.evgw_options().require_converged(evgw.name(), evgw.converged, &evgw.history)?;
        print_header(cli, "RHF");
        print_self_consistency(
            &format!("{}@RHF", evgw.name()),
            &RpaSelfConsistency {
                history: &evgw.history,
                iterations: evgw.iterations,
                threshold: cli.gw.self_consistency_threshold,
            },
        );
        print_restricted(cli, &evgw.g0w0, &result.orbital_energies, result.occupied_orbitals);
        evgw.timings.report(evgw.name());
        return Ok(());
    }
    let gw = if cli.gw.fitted {
        let provider = fitting_domain(molecule, cli, result.basis_representation)?;
        closed_shell_g0w0_fitted(result, &provider, &cli.gw.options())?
    } else {
        require_packed_integrals(result.packed_ao_electron_repulsion_integrals.is_some())?;
        closed_shell_g0w0(result, &cli.gw.options())?
    };
    print_header(cli, "RHF");
    print_restricted(cli, &gw, &result.orbital_energies, result.occupied_orbitals);
    Ok(())
}

/// GW on a converged closed-shell Kohn-Sham reference.
pub(crate) fn run_restricted_kohn_sham(
    molecule: &mut Molecule,
    cli: &Cli,
    result: &RksResult,
) -> Result<()> {
    let resolved = with_frozen_core(cli, molecule, result.occupied_orbitals)?;
    let cli = &resolved;
    if cli.gw.ring_series {
        let provider = fitting_domain(molecule, cli, result.basis_representation)?;
        let analysis = behemoth::correlation::ring_series::restricted_kohn_sham_ring_series(
            result,
            &provider,
            cli.gw.frozen_core,
            &cli.gw.ring_series_options,
        )?;
        super::ring_series_report::print_ring_series("RKS", &ring_series_auxiliary_name(cli), cli.gw.frozen_core, &analysis);
    }
    if cli.gw.galmig {
        let provider = optional_fitting_domain(molecule, cli, result.basis_representation)?;
        let eris = result.packed_ao_electron_repulsion_integrals.as_ref();
        let energy = restricted_kohn_sham_galmig_g0wc(
            result,
            integral_source(cli, provider.as_ref(), eris)?,
            &cli.gw.galmig_options(),
        )?;
        print_galmig(cli, "RKS", &energy);
    }
    if let Some(route) = cli.gw.direct_rpa {
        let provider = rpa_energy_fitting_domain(molecule, cli, result.basis_representation)?;
        let eris = result.packed_ao_electron_repulsion_integrals.as_ref();
        let energy = restricted_kohn_sham_drpa(
            result,
            integral_source(cli, provider.as_ref(), eris)?,
            &cli.gw.direct_rpa_options(route),
        )?;
        print_rpa_energy(cli, "RKS", route, &energy)?;
    }
    if cli.gw.rpa_spectrum {
        let provider = optional_fitting_domain(molecule, cli, result.basis_representation)?;
        let eris = result.packed_ao_electron_repulsion_integrals.as_ref();
        let source = integral_source(cli, provider.as_ref(), eris)?;
        let spectrum = restricted_kohn_sham_rpa_spectrum(
            molecule,
            result,
            source,
            &cli.gw.options(),
            &cli.gw.rpa_spectrum_options(),
        )?;
        print_rpa_spectrum(cli, "RKS", &spectrum);
    }
    if !cli.gw.enabled {
        return Ok(());
    }
    // Both paths need the packed integrals: fitting removes the four-index MO
    // transform, but `Sig_x - v_xc` is still built exactly.
    require_packed_integrals(result.packed_ao_electron_repulsion_integrals.is_some())?;
    if cli.gw.bse {
        let (bse, relaxed) = if cli.gw.qsgw {
            let windows = kohn_sham_windows_for(result, &cli.gw.self_consistent_options())?;
            let guess = behemoth::correlation::gw::QsGwMeanField {
                core_hamiltonian: &result.core_hamiltonian,
                overlap: &result.overlap,
                coefficients: &result.molecular_orbitals,
                orbital_energies: &result.orbital_energies,
                occupied_orbitals: result.occupied_orbitals,
                overlap_eigenvalue_floor: 1.0e-10,
            };
            let (bse, qsgw) = bse_on_qsgw_orbitals(
                molecule, cli, "qsGW@RKS", &guess, &windows, Some(result),
                result.packed_ao_electron_repulsion_integrals.as_ref(),
                result.basis_representation,
            )?;
            (bse, Some(qsgw))
        } else if cli.gw.fitted {
            let provider = fitting_domain(molecule, cli, result.basis_representation)?;
            (closed_shell_kohn_sham_bse_tda_fitted(
                molecule,
                result,
                &provider,
                &cli.gw.bse_options(),
            )?, None)
        } else {
            (closed_shell_kohn_sham_bse_tda(molecule, result, &cli.gw.bse_options())?, None)
        };
        print_header(cli, "RKS");
        print_bse_self_consistency("RKS", &bse);
        let view = BseReferenceView {
            method: "RKS",
            total_energy: result.total_energy,
            iterations: result.iterations,
            converged: result.converged,
            coefficients: relaxed.as_ref().map_or(&result.molecular_orbitals, |q| &q.coefficients),
            overlap: &result.overlap,
            basis_representation: result.basis_representation,
            timings: [
                result.timings.one_electron_integral_seconds,
                result.timings.ao_eri_build_seconds,
                result.timings.coulomb_build_seconds
                    + result.timings.exact_exchange_build_seconds
                    + result.timings.fused_xc_seconds,
                result.timings.scf_seconds,
                result.timings.total_seconds,
            ],
        };
        print_bse(
            cli,
            molecule,
            &view,
            &bse,
            relaxed.as_ref().map_or(&result.orbital_energies, |q| &q.orbital_energies),
            result.occupied_orbitals,
        );
        cli.gw.dipole.report(result.converged, relaxed.as_ref().map(|q| q.converged),
            || bse.dipole_response())?;
        // The orbitals the spectrum is solved in: qsGW's, or the SCF's.
        let frame = ScfFrame {
            method: ReferenceMethod::Rks,
            overlap: &result.overlap,
            basis_representation: result.basis_representation,
            total_energy: result.total_energy,
        };
        let orbitals = match relaxed.as_ref() {
            Some(qsgw) => closed_shell_qsgw_orbitals(molecule, qsgw, result.occupied_orbitals, &frame),
            None => result.to_orbital_reference(molecule),
        };
        write_bse_orbitals(cli, molecule, orbitals);
        return Ok(());
    }
    if cli.gw.contour {
        let provider = fitting_domain(molecule, cli, result.basis_representation)?;
        let gw = closed_shell_kohn_sham_g0w0_contour(
            result,
            &provider,
            &cli.gw.options(),
            &cli.gw.quadrature,
        )?;
        print_header(cli, "RKS");
        print_contour(cli, &gw, &result.orbital_energies, result.occupied_orbitals);
        return Ok(());
    }
    if cli.gw.qsgw {
        let windows = kohn_sham_windows_for(result, &cli.gw.self_consistent_options())?;
        let qsgw = closed_shell_kohn_sham_qsgw(
            result,
            &windows,
            &cli.gw.self_consistent_options().g0w0,
            &cli.gw.evgw_options(),
        )?;
        cli.gw.evgw_options().require_converged(qsgw.name(), qsgw.converged, &qsgw.history)?;
        print_qsgw(cli, "RKS", &qsgw, result.occupied_orbitals);
        return Ok(());
    }
    if cli.gw.evgw {
        let evgw = if cli.gw.fitted {
            let provider = fitting_domain(molecule, cli, result.basis_representation)?;
            closed_shell_kohn_sham_evgw_fitted(
                result,
                &provider,
                &cli.gw.self_consistent_options(),
                &cli.gw.evgw_options(),
            )?
        } else {
            closed_shell_kohn_sham_evgw(result, &cli.gw.self_consistent_options(), &cli.gw.evgw_options())?
        };
        cli.gw.evgw_options().require_converged(evgw.name(), evgw.converged, &evgw.history)?;
        print_header(cli, "RKS");
        print_self_consistency(
            &format!("{}@RKS", evgw.name()),
            &RpaSelfConsistency {
                history: &evgw.history,
                iterations: evgw.iterations,
                threshold: cli.gw.self_consistency_threshold,
            },
        );
        print_restricted(cli, &evgw.g0w0, &result.orbital_energies, result.occupied_orbitals);
        evgw.timings.report(evgw.name());
        return Ok(());
    }
    let gw = if cli.gw.fitted {
        let provider = fitting_domain(molecule, cli, result.basis_representation)?;
        closed_shell_kohn_sham_g0w0_fitted(result, &provider, &cli.gw.options())?
    } else {
        closed_shell_kohn_sham_g0w0(result, &cli.gw.options())?
    };
    print_header(cli, "RKS");
    print_restricted(cli, &gw, &result.orbital_energies, result.occupied_orbitals);
    Ok(())
}

/// GW on a converged open-shell Hartree-Fock reference.
///
/// `UhfResult` does not retain the packed AO integrals the way every other
/// conventional path does, so they are rebuilt here. That is an `O(N^4)` cost
/// the user did not ask for twice, and the right fix is in the SCF rather
/// than here.
pub(crate) fn run_unrestricted_hartree_fock(
    molecule: &mut Molecule,
    cli: &Cli,
    result: &UhfResult,
) -> Result<()> {
    let resolved = with_frozen_core(cli, molecule, result.alpha_electrons.min(result.beta_electrons))?;
    let cli = &resolved;
    refuse_open_shell_ring_series(cli)?;
    if cli.gw.galmig {
        let provider = optional_fitting_domain(molecule, cli, result.basis_representation)?;
        let eris = build_packed_eris_for_representation(molecule, result.basis_representation);
        let energy = unrestricted_hartree_fock_galmig_g0wc(
            result,
            &eris,
            integral_source(cli, provider.as_ref(), Some(&eris))?,
            &cli.gw.galmig_options(),
        )?;
        print_galmig(cli, "UHF", &energy);
    }
    if let Some(route) = cli.gw.direct_rpa {
        let provider = rpa_energy_fitting_domain(molecule, cli, result.basis_representation)?;
        // `UhfResult` does not retain the packed integrals, so the reference
        // energy needs its own build regardless of the integral source.
        let eris = build_packed_eris_for_representation(molecule, result.basis_representation);
        let energy = unrestricted_hartree_fock_drpa(
            result,
            &eris,
            integral_source(cli, provider.as_ref(), Some(&eris))?,
            &cli.gw.direct_rpa_options(route),
        )?;
        print_rpa_energy(cli, "UHF", route, &energy)?;
    }
    if cli.gw.rpa_spectrum {
        let provider = optional_fitting_domain(molecule, cli, result.basis_representation)?;
        // `UhfResult` retains no packed integrals, so they are rebuilt here in
        // the representation the SCF converged in.
        let eris = build_packed_eris_for_representation(molecule, result.basis_representation);
        let source = integral_source(cli, provider.as_ref(), Some(&eris))?;
        let spectrum = unrestricted_hartree_fock_rpa_spectrum(
            molecule,
            result,
            source,
            &cli.gw.options(),
            &cli.gw.rpa_spectrum_options(),
        )?;
        print_rpa_spectrum(cli, "UHF", &spectrum);
    }
    if !cli.gw.enabled {
        return Ok(());
    }
    refuse_open_shell_contour(cli)?;
    if cli.gw.bse {
        let mut relaxed: Option<UnrestrictedQsGwResult> = None;
        let bse = if cli.gw.qsgw {
            // Relax the orbitals first: the BSE kernel is built from W, which
            // is built from orbitals, so only qsGW can move it.
            let eris = build_packed_eris_for_representation(molecule, result.basis_representation);
            let split = unrestricted_split_windows_for(
                result.alpha_molecular_orbitals.ncols(),
                [result.alpha_electrons, result.beta_electrons],
                &[
                    result.alpha_orbital_energies.clone(),
                    result.beta_orbital_energies.clone(),
                ],
                &cli.gw.self_consistent_options(),
            )?;
            let provider = optional_fitting_domain(molecule, cli, result.basis_representation)?;
            let source = match provider.as_ref() {
                Some(fitted) => UnrestrictedQsGwIntegrals::Fitted(fitted),
                None => UnrestrictedQsGwIntegrals::Exact(&eris),
            };
            let qsgw = open_shell_qsgw(
                result,
                &source,
                &split,
                &cli.gw.self_consistent_options().g0w0,
                &cli.gw.evgw_options(),
            )?;
            cli.gw.evgw_options().require_converged(qsgw.name(), qsgw.converged, &qsgw.history)?;
            let bse = open_shell_bse_tda_on_orbitals(
                molecule,
                &eris,
                [&qsgw.coefficients[0], &qsgw.coefficients[1]],
                [&qsgw.orbital_energies[0], &qsgw.orbital_energies[1]],
                [result.alpha_electrons, result.beta_electrons],
                result.basis_representation,
                &cli.gw.bse_options(),
            )?;
            relaxed = Some(qsgw);
            bse
        } else if cli.gw.fitted {
            let provider = fitting_domain(molecule, cli, result.basis_representation)?;
            open_shell_bse_tda_fitted(molecule, result, &provider, &cli.gw.bse_options())?
        } else {
            let integrals = build_packed_eris_for_representation(molecule, result.basis_representation);
            open_shell_bse_tda(molecule, result, &integrals, &cli.gw.bse_options())?
        };
        print_header(cli, "UHF");
        if let Some(qsgw) = relaxed.as_ref() {
            print_self_consistency(
                "qsGW@UHF",
                &RpaSelfConsistency {
                    history: &qsgw.history,
                    iterations: qsgw.iterations,
                    threshold: cli.gw.evgw_options().convergence,
                },
            );
        }
        let reference_energies: [&[f64]; 2] = match relaxed.as_ref() {
            Some(qsgw) => [&qsgw.orbital_energies[0], &qsgw.orbital_energies[1]],
            None => [&result.alpha_orbital_energies, &result.beta_orbital_energies],
        };
        print_unrestricted(cli, &bse.gw, reference_energies);
        print_unrestricted_bse(
            &bse,
            if cli.gw.bse_tamm_dancoff { "TDA" } else { "full" },
            cli.gw.bse_roots,
            cli.gw.qsgw,
        );
        cli.gw.dipole.report(result.converged, relaxed.as_ref().map(|q| q.converged),
            || bse.dipole_response())?;
        // The orbitals the spectrum is solved in: qsGW's, or the SCF's.
        let frame = ScfFrame {
            method: ReferenceMethod::Uhf,
            overlap: &result.overlap,
            basis_representation: result.basis_representation,
            total_energy: result.total_energy,
        };
        let orbitals = match relaxed.as_ref() {
            Some(qsgw) => open_shell_qsgw_orbitals(molecule, qsgw, [result.alpha_electrons, result.beta_electrons], &frame),
            None => result.to_orbital_reference(molecule),
        };
        write_bse_orbitals(cli, molecule, orbitals);
        return Ok(());
    }
    if cli.gw.qsgw {
        let eris = build_packed_eris_for_representation(molecule, result.basis_representation);
        let split = unrestricted_split_windows_for(
            result.alpha_molecular_orbitals.ncols(),
            [result.alpha_electrons, result.beta_electrons],
            &[
                result.alpha_orbital_energies.clone(),
                result.beta_orbital_energies.clone(),
            ],
            &cli.gw.self_consistent_options(),
        )?;
        let provider = optional_fitting_domain(molecule, cli, result.basis_representation)?;
        let source = match provider.as_ref() {
            Some(fitted) => UnrestrictedQsGwIntegrals::Fitted(fitted),
            None => UnrestrictedQsGwIntegrals::Exact(&eris),
        };
        let qsgw = open_shell_qsgw(
            result,
            &source,
            &split,
            &cli.gw.self_consistent_options().g0w0,
            &cli.gw.evgw_options(),
        )?;
        cli.gw.evgw_options().require_converged(qsgw.name(), qsgw.converged, &qsgw.history)?;
        print_unrestricted_qsgw(cli, "UHF", &qsgw);
        return Ok(());
    }
    if cli.gw.evgw {
        let evgw = if cli.gw.fitted {
            let provider = fitting_domain(molecule, cli, result.basis_representation)?;
            open_shell_evgw_fitted(
                result,
                &provider,
                &cli.gw.self_consistent_options(),
                &cli.gw.evgw_options(),
            )?
        } else {
            let integrals =
                build_packed_eris_for_representation(molecule, result.basis_representation);
            open_shell_evgw(
                result,
                &integrals,
                &cli.gw.self_consistent_options(),
                &cli.gw.evgw_options(),
            )?
        };
        cli.gw.evgw_options().require_converged(evgw.name(), evgw.converged, &evgw.history)?;
        print_header(cli, "UHF");
        print_self_consistency(
            &format!("{}@UHF", evgw.name()),
            &RpaSelfConsistency {
                history: &evgw.history,
                iterations: evgw.iterations,
                threshold: cli.gw.self_consistency_threshold,
            },
        );
        print_unrestricted(
            cli,
            &evgw.g0w0,
            [&result.alpha_orbital_energies, &result.beta_orbital_energies],
        );
        evgw.timings.report(evgw.name());
        return Ok(());
    }
    let gw = if cli.gw.fitted {
        let provider = fitting_domain(molecule, cli, result.basis_representation)?;
        open_shell_g0w0_fitted(result, &provider, &cli.gw.options())?
    } else {
        let integrals = build_packed_eris_for_representation(molecule, result.basis_representation);
        open_shell_g0w0(result, &integrals, &cli.gw.options())?
    };
    print_header(cli, "UHF");
    print_unrestricted(
        cli,
        &gw,
        [&result.alpha_orbital_energies, &result.beta_orbital_energies],
    );
    Ok(())
}

/// GW on a converged restricted open-shell Hartree-Fock reference.
///
/// The orbitals are semicanonicalized on the way in, so this reaches the same
/// open-shell machinery as UHF. Like the UHF path it rebuilds the packed AO
/// integrals, which `RohfResult` does not retain.
pub(crate) fn run_restricted_open_shell_hartree_fock(
    molecule: &mut Molecule,
    cli: &Cli,
    result: &RohfResult,
) -> Result<()> {
    let resolved = with_frozen_core(cli, molecule, result.alpha_electrons.min(result.beta_electrons))?;
    let cli = &resolved;
    refuse_open_shell_ring_series(cli)?;
    refuse_open_shell_contour(cli)?;
    if cli.gw.direct_rpa.is_some() {
        bail!(
            "dRPA and phRPAx total energies are not wired for a restricted open-shell reference: the \
             exchange-only reference energy has no ROHF form in this module yet. The \
             quasiparticle calculation (`method = HF gw`) does work on ROHF."
        );
    }
    // Only G0W0 is wired for ROHF; these used to fall through to it silently.
    let unsupported: Vec<&str> = [
        (cli.gw.bse, "BSE"),
        (cli.gw.evgw, "evGW"),
        (cli.gw.evgw_frozen_screening, "evGW0"),
        (cli.gw.qsgw, "qsGW"),
        (cli.gw.rpa_spectrum, "RPA spectra"),
        (cli.gw.galmig, "Galitskii-Migdal"),
    ]
    .into_iter()
    .filter_map(|(requested, name)| requested.then_some(name))
    .collect();
    if !unsupported.is_empty() {
        bail!(
            "{} not implemented on a restricted open-shell reference: the ROHF path runs \
             G0W0 only. Use `method = UHF` (the same open-shell machinery, every GW, BSE and \
             RPA variant) or `method = HF gw` for ROHF quasiparticle energies.",
            unsupported.join(", ") + if unsupported.len() == 1 { " is" } else { " are" }
        );
    }
    if !cli.gw.enabled {
        return Ok(());
    }
    let gw = if cli.gw.fitted {
        let provider = fitting_domain(molecule, cli, result.basis_representation)?;
        common_orbital_g0w0_fitted(result, &provider, &cli.gw.options())?
    } else {
        let integrals = build_packed_eris_for_representation(molecule, result.basis_representation);
        common_orbital_g0w0(result, &integrals, &cli.gw.options())?
    };
    print_header(cli, "ROHF");
    // The quasiparticle energies are in the semicanonical basis, so the
    // reference column has to be too. Taking the diagonal of `C^T F_sigma C`
    // in the SCF's own orbitals would pair each quasiparticle energy with a
    // reference energy belonging to a different orbital.
    let reference = reference_from_restricted_open_shell_hartree_fock(result)?;
    print_unrestricted(
        cli,
        &gw,
        [
            &reference.orbital_energies[0],
            &reference.orbital_energies[1],
        ],
    );
    Ok(())
}

/// GW on a converged open-shell Kohn-Sham reference.
pub(crate) fn run_unrestricted_kohn_sham(
    molecule: &mut Molecule,
    cli: &Cli,
    result: &UksResult,
) -> Result<()> {
    let resolved = with_frozen_core(cli, molecule, result.alpha_electrons.min(result.beta_electrons))?;
    let cli = &resolved;
    refuse_open_shell_ring_series(cli)?;
    require_packed_integrals(result.packed_ao_electron_repulsion_integrals.is_some())?;
    if cli.gw.galmig {
        let provider = optional_fitting_domain(molecule, cli, result.basis_representation)?;
        let eris = result.packed_ao_electron_repulsion_integrals.as_ref();
        let energy = unrestricted_kohn_sham_galmig_g0wc(
            result,
            integral_source(cli, provider.as_ref(), eris)?,
            &cli.gw.galmig_options(),
        )?;
        print_galmig(cli, "UKS", &energy);
    }
    if let Some(route) = cli.gw.direct_rpa {
        let provider = rpa_energy_fitting_domain(molecule, cli, result.basis_representation)?;
        let eris = result.packed_ao_electron_repulsion_integrals.as_ref();
        let energy = unrestricted_kohn_sham_drpa(
            result,
            integral_source(cli, provider.as_ref(), eris)?,
            &cli.gw.direct_rpa_options(route),
        )?;
        print_rpa_energy(cli, "UKS", route, &energy)?;
    }
    if cli.gw.rpa_spectrum {
        let provider = optional_fitting_domain(molecule, cli, result.basis_representation)?;
        let eris = result.packed_ao_electron_repulsion_integrals.as_ref();
        let source = integral_source(cli, provider.as_ref(), eris)?;
        let spectrum = unrestricted_kohn_sham_rpa_spectrum(
            molecule,
            result,
            source,
            &cli.gw.options(),
            &cli.gw.rpa_spectrum_options(),
        )?;
        print_rpa_spectrum(cli, "UKS", &spectrum);
    }
    if !cli.gw.enabled {
        return Ok(());
    }
    refuse_open_shell_contour(cli)?;
    if cli.gw.bse {
        let mut relaxed: Option<UnrestrictedQsGwResult> = None;
        let bse = if cli.gw.qsgw {
            let split = unrestricted_split_windows_for(
                result.alpha_molecular_orbitals.ncols(),
                [result.alpha_electrons, result.beta_electrons],
                &[
                    result.alpha_orbital_energies.clone(),
                    result.beta_orbital_energies.clone(),
                ],
                &cli.gw.self_consistent_options(),
            )?;
            let uks_eris = result
                .packed_ao_electron_repulsion_integrals
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!(
                    "qsGW needs the packed AO integrals this Kohn-Sham reference did not keep"
                ))?;
            let provider = optional_fitting_domain(molecule, cli, result.basis_representation)?;
            let source = match provider.as_ref() {
                Some(fitted) => UnrestrictedQsGwIntegrals::Fitted(fitted),
                None => UnrestrictedQsGwIntegrals::Exact(uks_eris),
            };
            let qsgw = open_shell_kohn_sham_qsgw(
                result,
                &source,
                &split,
                &cli.gw.self_consistent_options().g0w0,
                &cli.gw.evgw_options(),
            )?;
            cli.gw.evgw_options().require_converged(qsgw.name(), qsgw.converged, &qsgw.history)?;
            let ao_eris = result
                .packed_ao_electron_repulsion_integrals
                .as_ref()
                .ok_or_else(|| {
                    anyhow::anyhow!(
                        "BSE@qsGW needs the packed AO integrals this Kohn-Sham reference did \
                         not keep; re-run it with exact two-electron integrals"
                    )
                })?;
            let bse = open_shell_bse_tda_on_orbitals(
                molecule,
                ao_eris,
                [&qsgw.coefficients[0], &qsgw.coefficients[1]],
                [&qsgw.orbital_energies[0], &qsgw.orbital_energies[1]],
                [result.alpha_electrons, result.beta_electrons],
                result.basis_representation,
                &cli.gw.bse_options(),
            )?;
            relaxed = Some(qsgw);
            bse
        } else if cli.gw.fitted {
            let provider = fitting_domain(molecule, cli, result.basis_representation)?;
            open_shell_kohn_sham_bse_tda_fitted(
                molecule,
                result,
                &provider,
                &cli.gw.bse_options(),
            )?
        } else {
            open_shell_kohn_sham_bse_tda(molecule, result, &cli.gw.bse_options())?
        };
        print_header(cli, "UKS");
        if let Some(qsgw) = relaxed.as_ref() {
            print_self_consistency(
                "qsGW@UKS",
                &RpaSelfConsistency {
                    history: &qsgw.history,
                    iterations: qsgw.iterations,
                    threshold: cli.gw.evgw_options().convergence,
                },
            );
        }
        let reference_energies: [&[f64]; 2] = match relaxed.as_ref() {
            Some(qsgw) => [&qsgw.orbital_energies[0], &qsgw.orbital_energies[1]],
            None => [&result.alpha_orbital_energies, &result.beta_orbital_energies],
        };
        print_unrestricted(cli, &bse.gw, reference_energies);
        print_unrestricted_bse(
            &bse,
            if cli.gw.bse_tamm_dancoff { "TDA" } else { "full" },
            cli.gw.bse_roots,
            cli.gw.qsgw,
        );
        cli.gw.dipole.report(result.converged, relaxed.as_ref().map(|q| q.converged),
            || bse.dipole_response())?;
        // The orbitals the spectrum is solved in: qsGW's, or the SCF's.
        let frame = ScfFrame {
            method: ReferenceMethod::Uks,
            overlap: &result.overlap,
            basis_representation: result.basis_representation,
            total_energy: result.total_energy,
        };
        let orbitals = match relaxed.as_ref() {
            Some(qsgw) => open_shell_qsgw_orbitals(molecule, qsgw, [result.alpha_electrons, result.beta_electrons], &frame),
            None => result.to_orbital_reference(molecule),
        };
        write_bse_orbitals(cli, molecule, orbitals);
        return Ok(());
    }
    if cli.gw.qsgw {
        let split = unrestricted_split_windows_for(
            result.alpha_molecular_orbitals.ncols(),
            [result.alpha_electrons, result.beta_electrons],
            &[
                result.alpha_orbital_energies.clone(),
                result.beta_orbital_energies.clone(),
            ],
            &cli.gw.self_consistent_options(),
        )?;
        let uks_eris = result
            .packed_ao_electron_repulsion_integrals
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!(
                "qsGW needs the packed AO integrals this Kohn-Sham reference did not keep"
            ))?;
        let provider = optional_fitting_domain(molecule, cli, result.basis_representation)?;
        let source = match provider.as_ref() {
            Some(fitted) => UnrestrictedQsGwIntegrals::Fitted(fitted),
            None => UnrestrictedQsGwIntegrals::Exact(uks_eris),
        };
        let qsgw = open_shell_kohn_sham_qsgw(
            result,
            &source,
            &split,
            &cli.gw.self_consistent_options().g0w0,
            &cli.gw.evgw_options(),
        )?;
        cli.gw.evgw_options().require_converged(qsgw.name(), qsgw.converged, &qsgw.history)?;
        print_unrestricted_qsgw(cli, "UKS", &qsgw);
        return Ok(());
    }
    if cli.gw.evgw {
        let evgw = if cli.gw.fitted {
            let provider = fitting_domain(molecule, cli, result.basis_representation)?;
            open_shell_kohn_sham_evgw_fitted(
                result,
                &provider,
                &cli.gw.self_consistent_options(),
                &cli.gw.evgw_options(),
            )?
        } else {
            open_shell_kohn_sham_evgw(
                result,
                &cli.gw.self_consistent_options(),
                &cli.gw.evgw_options(),
            )?
        };
        cli.gw.evgw_options().require_converged(evgw.name(), evgw.converged, &evgw.history)?;
        print_header(cli, "UKS");
        print_self_consistency(
            &format!("{}@UKS", evgw.name()),
            &RpaSelfConsistency {
                history: &evgw.history,
                iterations: evgw.iterations,
                threshold: cli.gw.self_consistency_threshold,
            },
        );
        print_unrestricted(
            cli,
            &evgw.g0w0,
            [&result.alpha_orbital_energies, &result.beta_orbital_energies],
        );
        evgw.timings.report(evgw.name());
        return Ok(());
    }
    let gw = if cli.gw.fitted {
        let provider = fitting_domain(molecule, cli, result.basis_representation)?;
        open_shell_kohn_sham_g0w0_fitted(result, &provider, &cli.gw.options())?
    } else {
        open_shell_kohn_sham_g0w0(result, &cli.gw.options())?
    };
    print_header(cli, "UKS");
    print_unrestricted(
        cli,
        &gw,
        [&result.alpha_orbital_energies, &result.beta_orbital_energies],
    );
    Ok(())
}

/// The correlation-fitting domain GW's fitted backend contracts.
///
/// The ring-series analysis on a closed-shell reference.
fn ring_series_auxiliary_name(cli: &Cli) -> String {
    cli.gw.auxiliary_basis.clone().unwrap_or_else(|| {
        cli.basis
            .as_deref()
            .and_then(|basis| crate::advanced::auxiliary_basis_for(basis).ok())
            .unwrap_or_else(|| "unknown".to_string())
    })
}

/// The ring-series analysis is closed-shell only for now.
fn refuse_open_shell_ring_series(cli: &Cli) -> Result<()> {
    if cli.gw.ring_series {
        bail!(
            "`method = HF dRPA-ring-series` is implemented for closed-shell (RHF or RKS) references \
             only; an open-shell reference has spin-blocked transitions the analysis does not \
             yet build"
        );
    }
    Ok(())
}

/// Named explicitly with `--gw-aux`, or resolved from the orbital basis by the
/// project's `<basis>-rifit` convention -- the same one RI-MP2 uses, and for
/// the same reason: these are correlation blocks, not Fock-matrix blocks.
fn fitting_domain(
    molecule: &Molecule,
    cli: &Cli,
    representation: RhfBasisRepresentation,
) -> Result<InCoreRiJk> {
    let basis = match &cli.gw.auxiliary_basis {
        Some(name) => name.clone(),
        None => {
            let orbital_basis = cli.basis.as_deref().ok_or_else(|| {
                anyhow::anyhow!(
                    "fitted GW needs an auxiliary basis; name one with `@gw aux = BASIS`, or \
                     give the orbital basis so that `<basis>-rifit` can be resolved"
                )
            })?;
            crate::advanced::auxiliary_basis_for(orbital_basis)?
        }
    };
    InCoreRiJk::new(molecule, &basis, representation)
}

/// Contour deformation is restricted-only for now.
///
/// The open-shell *screening* exists -- `screening_unrestricted` builds the
/// spin-blocked problem -- but its imaginary-axis counterpart does not, and
/// pretending otherwise by running the alpha channel alone would be wrong by
/// the whole beta contribution to `W`.
fn refuse_open_shell_contour(cli: &Cli) -> Result<()> {
    if cli.gw.regularization == Some(super::gw::GwRegularizationChoice::Srg) {
        bail!(
            "`@gw regularization = srg` is implemented for closed-shell \
             RHF/RKS G0W0 and evGW only; drop it for this open-shell reference."
        );
    }
    if cli.gw.contour {
        bail!(
            "contour deformation is implemented for closed-shell references only; the \
             imaginary-axis screening has no open-shell form yet. Use the spectral self-energy \
             (`@gw self_energy = spectral`) for this reference."
        );
    }
    Ok(())
}

/// Prepare the integral source for the correlation energy alone. The
/// imaginary-axis dRPA integral requires density fitting even if a separate
/// CIS or TDHF spectrum uses exact integrals. Both paths use the same AO
/// representation and SCF reference.
fn rpa_energy_fitting_domain(
    molecule: &Molecule,
    cli: &Cli,
    representation: RhfBasisRepresentation,
) -> Result<Option<InCoreRiJk>> {
    cli.gw
        .rpa_energy_fitted()
        .then(|| fitting_domain(molecule, cli, representation))
        .transpose()
}

/// A fitting domain, built only when one is actually needed.
fn optional_fitting_domain(
    molecule: &Molecule,
    cli: &Cli,
    representation: RhfBasisRepresentation,
) -> Result<Option<InCoreRiJk>> {
    if cli.gw.fitted {
        Ok(Some(fitting_domain(molecule, cli, representation)?))
    } else {
        Ok(None)
    }
}

/// Chooses between the fitted and exact integral sources.
fn integral_source<'a>(
    cli: &Cli,
    provider: Option<&'a InCoreRiJk>,
    eris: Option<&'a behemoth::molecule_integrals::PackedAoEri>,
) -> Result<DirectRpaIntegrals<'a>> {
    if let Some(provider) = provider {
        return Ok(DirectRpaIntegrals::Fitted(provider));
    }
    let _ = cli;
    match eris {
        Some(eris) => Ok(DirectRpaIntegrals::Exact(eris)),
        None => bail!(
            "a direct-RPA correlation energy needs either the packed AO integrals the \
             conventional SCF retains, or a fitting domain (`@gw integrals = fitted`)"
        ),
    }
}

/// The total-energy breakdown.
///
/// The reference energy is printed piece by piece, and the Kohn-Sham case
/// prints the SCF energy alongside it with the difference labelled. That
/// difference is `E_x^exact - E_xc^DFA`, and showing it is the clearest way to
/// make visible that exact exchange really was substituted -- adding an RPA
/// correlation energy to a Kohn-Sham total energy is the standard way to get
/// this badly and quietly wrong.
fn print_rpa_energy(
    cli: &Cli,
    reference: &str,
    route: DirectRpaRoute,
    energy: &DirectRpaTotalEnergy,
) -> Result<()> {
    println!();
    // The energy and its ledger entry must describe the kernel passed to
    // the energy solver, independently of any later spectrum.
    let (heading, label) = if cli.gw.rpa_energy_kernel == ResponseKernel::Exchange {
        ("phRPAx", "phRPAx")
    } else {
        ("Direct RPA", "dRPA")
    };
    println!("{heading} total energy @ {reference}");
    println!("  {}", cli.gw.direct_rpa_description(route));
    println!();
    println!("  Exchange-only reference energy");
    println!("    One-electron        {:>20.9} Eh", energy.reference.one_electron);
    println!("    Coulomb             {:>20.9} Eh", energy.reference.coulomb);
    println!("    Exact exchange      {:>20.9} Eh", energy.reference.exchange);
    println!(
        "    Nuclear repulsion   {:>20.9} Eh",
        energy.reference.nuclear_repulsion
    );
    println!("    {}", "-".repeat(44));
    println!("    E_EXX               {:>20.9} Eh", energy.reference.total());
    let substitution = energy.exchange_substitution();
    if substitution.abs() > 1.0e-9 {
        println!(
            "    (SCF total energy   {:>20.9} Eh; exact exchange substituted for the",
            energy.self_consistent_field
        );
        println!(
            "     density functional, a difference of {:+.9} Eh)",
            substitution
        );
    } else {
        println!(
            "    (equals the SCF total energy {:.9} Eh, as it must for Hartree-Fock)",
            energy.self_consistent_field
        );
    }
    println!();
    for channel in &energy.channels {
        let weight = if channel.contributes { "" } else { " (zero Coulomb weight)" };
        println!("    {:<18}{:>20.9} Eh{weight}", channel.name, channel.correlation);
        if !channel.is_stable() {
            println!("  WARNING: unstable phRPAx {} response{weight}", channel.name);
            if let ResponseStability::Coupled { lowest_a_minus_b, lowest_a_plus_b, .. } = channel.full_coupling {
                println!("    At full coupling: min(A-B) = {lowest_a_minus_b:.9} Eh, min(A+B) = {lowest_a_plus_b:.9} Eh");
            }
            if let Some(lambda) = channel.first_unstable_coupling {
                println!("    First unstable coupling sampled: {lambda:.9}");
            }
        }
    }
    // Never use a diagnostic continuation as a physical energy. A restricted
    // Coulomb ACFD triplet has exactly zero weight even if it is unstable.
    let total = energy.checked_total()?;
    println!("  {label} correlation      {:>20.9} Eh", energy.correlation);
    println!("  {}", "=".repeat(46));
    println!("  {label} total energy     {total:>20.9} Eh");
    super::energy_ledger::record(label, total);
    energy.timings.report();
    Ok(())
}

fn require_packed_integrals(present: bool) -> Result<()> {
    if !present {
        bail!(
            "GW needs the packed AO integrals the conventional SCF retains; this reference used \
             a fitted two-electron model that does not keep them. Re-run with exact two-electron \
             integrals (`two_electron = exact` inside `@scf`)."
        );
    }
    Ok(())
}

/// The same rule the SCF sections use, so every major block of the output is
/// framed identically.
const CALCULATION_RULE: &str =
    "============================================================================";

/// A banner in the SCF sections' style.
fn print_banner(title: &str) {
    println!();
    println!("{CALCULATION_RULE}");
    println!("{title:^76}");
    println!("{CALCULATION_RULE}");
}

/// Distinguish the static qsGW spectrum from the diagnostic Dyson
/// table on the same restricted orbitals. Only the reference column
/// contains the eigenvalues used by BSE@qsGW.
fn print_header(cli: &Cli, reference: &str) {
    if cli.gw.qsgw && cli.gw.bse && matches!(reference, "RHF" | "RKS" | "MP2") {
        print_banner(&format!("BSE on qsGW orbitals @ {reference}"));
        println!("  BSE uses the static qsGW eigenvalues in the reference column.");
        println!("  The G0W0 column is a separate diagnostic on those orbitals.");
    } else {
        print_banner(&format!("{} quasiparticle calculation @ {reference}", qp_column_label(cli)));
    }
    println!("  {}", cli.gw.description());
}

/// The GW table covers the same orbitals as the SCF one, by construction:
/// the two are meant to be compared row for row, and a separate constant here
/// would eventually drift from it.
use behemoth::utils::frontier_orbital_table::{frontier_window, set_frontier_window};

/// Name the actual quasiparticle column. For a qsGW solution the orbital
/// energies already carry the self-consistent spectrum, and the second
/// column is only the one-shot diagnostic on that final determinant.
fn qp_column_label(cli: &Cli) -> &'static str {
    if cli.gw.qsgw || !cli.gw.evgw { "G0W0" }
    else if cli.gw.evgw_frozen_screening { "evGW0" }
    else { "evGW" }
}

fn print_restricted(
    cli: &Cli,
    gw: &G0W0Result,
    orbital_energies: &[f64],
    occupied: usize,
) {
    let start = gw.window.active_orbitals().start;
    print_frontier_orbitals(gw, orbital_energies, start, occupied, qp_column_label(cli));
    crate::advanced::records::quasiparticles(
        "restricted", start, occupied,
        &gw.quasiparticle.energies, &gw.quasiparticle.renormalisation,
    );
    warn_about_weights(cli, &gw.quasiparticle, start, None);
}

/// Reference and quasiparticle orbital energies side by side, restricted to
/// the frontier.
///
/// The full table ran to every orbital in the basis, which on anything larger
/// than a test molecule buries the ten rows anyone reads. The states that
/// matter for a spectrum are the ones the particle-hole space is built from,
/// and those sit at the gap; the deep core and the high virtuals are exactly
/// where the quasiparticle equation is least trustworthy anyway, as the
/// spectral-weight warning underneath says.
/// Applies the `frontier_orbitals` keyword before anything prints a table.
/// The CLI with the GW frozen core resolved for this molecule, announced.
///
/// Every correlation method, the GW family included (G0W0/evGW/qsGW, BSE,
/// dRPA, ACFD), freezes the chemical core of the shared NWChem table
/// (`correlation::frozen_core`) by default; `gw_frozen_core = none` correlates
/// every electron (MolGW's and QuAcK's default), a number that many orbitals.
fn with_frozen_core(cli: &Cli, molecule: &Molecule, occupied: usize) -> Result<Cli> {
    let mut resolved = cli.clone();
    resolved.gw = cli.gw.resolved(molecule, occupied)?;
    let frozen = resolved.gw.frozen_core;
    println!(
        "  GW-family frozen core: {frozen} occupied orbital(s) not correlated ({} electrons, frozen_core = {})",
        2 * frozen, cli.gw.frozen_core_policy
    );
    Ok(resolved)
}

pub(crate) fn apply_frontier_window(cli: &Cli) {
    set_frontier_window(cli.gw.frontier_orbitals);
}

fn print_frontier_orbitals(
    gw: &G0W0Result,
    orbital_energies: &[f64],
    start: usize,
    occupied: usize,
    label: &str,
) {
    println!();
    println!("Orbital energies: reference against {label} quasiparticle");
    println!(
        "  ----------------------------------------------------------------------------------"
    );
    println!(
        "    MO  Label        Occ      E_ref (eV)      E_QP (eV)     Sig_c (eV)      Z_renorm"
    );
    println!(
        "  ----------------------------------------------------------------------------------"
    );

    let window = frontier_window();
    let first = occupied.saturating_sub(window);
    let last = occupied
        .saturating_add(window)
        .min(gw.window.active_orbitals().end);
    for absolute in first..last {
        if absolute < start {
            continue;
        }
        let local = absolute - start;
        let Some(&quasiparticle) = gw.quasiparticle.energies.get(local) else {
            continue;
        };
        let correlation = gw.self_energy.correlation.get(local).copied().unwrap_or(0.0);
        let weight = gw
            .quasiparticle
            .renormalisation
            .get(local)
            .copied()
            .unwrap_or(0.0);
        let reference = orbital_energies.get(absolute).copied().unwrap_or(0.0);
        // `E_ref` and `E_QP` sit next to each other: the whole point of the
        // table is the shift between them, and a reader should not have to
        // jump two columns to subtract.
        println!(
            "  {:>4}  {:<11}  {:>3}  {:>14.6} {:>14.6} {:>14.6} {:>13.6}",
            absolute + 1,
            orbital_label(absolute, occupied),
            if absolute < occupied { 2 } else { 0 },
            reference * HARTREE_TO_EV,
            quasiparticle * HARTREE_TO_EV,
            correlation * HARTREE_TO_EV,
            weight
        );
    }
    println!(
        "  ----------------------------------------------------------------------------------"
    );

    let reference_gap = orbital_energies
        .get(occupied)
        .zip(orbital_energies.get(occupied - 1))
        .map(|(lumo, homo)| (lumo - homo) * HARTREE_TO_EV)
        .unwrap_or(f64::NAN);
    println!();
    println!("  HOMO            reference {:>14.6} eV     {label} {:>14.6} eV",
        orbital_energies.get(occupied - 1).copied().unwrap_or(0.0) * HARTREE_TO_EV,
        gw.homo() * HARTREE_TO_EV);
    println!("  LUMO            reference {:>14.6} eV     {label} {:>14.6} eV",
        orbital_energies.get(occupied).copied().unwrap_or(0.0) * HARTREE_TO_EV,
        gw.lumo() * HARTREE_TO_EV);
    println!("  Fundamental gap reference {:>14.6} eV     {label} {:>14.6} eV",
        reference_gap,
        gw.gap() * HARTREE_TO_EV);
    println!(
        "  Ionisation potential {:>20.6} eV",
        gw.ionisation_potential() * HARTREE_TO_EV
    );
    println!(
        "  Electron affinity {:>23.6} eV",
        gw.electron_affinity() * HARTREE_TO_EV
    );
}

fn print_unrestricted(
    cli: &Cli,
    gw: &UnrestrictedG0W0Result,
    orbital_energies: [&[f64]; 2],
) {
    for spin in 0..2 {
        let start = gw.windows[spin].active_orbitals().start;
        print_channel(
            cli,
            Some(spin),
            &gw.quasiparticle[spin],
            &gw.self_energy[spin].correlation,
            orbital_energies[spin],
            start,
            gw.windows[spin].occupied_orbitals(),
            1,
        );
    }
    let (homo_spin, homo) = gw.highest_occupied();
    let (lumo_spin, lumo) = gw.lowest_unoccupied();
    println!();
    println!(
        "  HOMO {:>36.6} eV  ({})",
        homo * HARTREE_TO_EV,
        spin_name(homo_spin)
    );
    println!(
        "  LUMO {:>36.6} eV  ({})",
        lumo * HARTREE_TO_EV,
        spin_name(lumo_spin)
    );
    println!("  Fundamental gap {:>25.6} eV", gw.gap() * HARTREE_TO_EV);
    println!(
        "  Ionisation potential {:>20.6} eV",
        gw.ionisation_potential() * HARTREE_TO_EV
    );
    println!(
        "  Electron affinity {:>23.6} eV",
        gw.electron_affinity() * HARTREE_TO_EV
    );
    print_correlation_energies(gw.rpa_correlation_energy, gw.galitskii_migdal_energy);
    for spin in 0..2 {
        warn_about_weights(
            cli,
            &gw.quasiparticle[spin],
            gw.windows[spin].active_orbitals().start,
            Some(spin),
        );
    }
    gw.timings.report();
}

fn spin_name(spin: usize) -> &'static str {
    if spin == 0 {
        "alpha"
    } else {
        "beta"
    }
}

#[allow(clippy::too_many_arguments)]
fn print_channel(
    cli: &Cli,
    spin: Option<usize>,
    quasiparticle: &QuasiparticleEnergies,
    correlation: &[f64],
    orbital_energies: &[f64],
    start: usize,
    occupied: usize,
    occupancy: usize,
) {
    crate::advanced::records::quasiparticles(
        spin.map(spin_name).unwrap_or("restricted"), start, occupied,
        &quasiparticle.energies, &quasiparticle.renormalisation,
    );
    println!();
    match spin {
        Some(spin) => println!("  Spin {} channel", spin_name(spin)),
        None => {}
    }
    println!(
        "  ------------------------------------------------------------------------------"
    );
    println!(
        "   Orb  Occ      e_SCF (eV)     Sig_c (eV)            Z       e_QP (eV)   Conv"
    );
    println!(
        "  ------------------------------------------------------------------------------"
    );
    for (local, energy) in quasiparticle.energies.iter().enumerate() {
        let absolute = start + local;
        let occupancy = if absolute < occupied { occupancy } else { 0 };
        println!(
            "  {:>4}  {:>3}  {:>14.6} {:>14.6} {:>12.6} {:>15.6}   {}",
            absolute + 1,
            occupancy,
            orbital_energies[absolute] * HARTREE_TO_EV,
            correlation[local] * HARTREE_TO_EV,
            quasiparticle.renormalisation[local],
            energy * HARTREE_TO_EV,
            if quasiparticle.converged[local] {
                "yes"
            } else {
                "NO"
            }
        );
    }
    println!(
        "  ------------------------------------------------------------------------------"
    );

    // The scan is the only solver that knows about other solutions, so it is
    // the only one that can report them.
    if cli.gw.solver == QuasiparticleSolver::SpectralScan {
        let multiple = quasiparticle.with_multiple_solutions();
        if !multiple.is_empty() {
            println!();
            println!("  Additional solutions of the quasiparticle equation (energy eV, weight Z):");
            for local in multiple {
                let listed: Vec<String> = quasiparticle.roots[local]
                    .iter()
                    .skip(1)
                    .map(|root| {
                        format!("{:.4} ({:.4})", root.energy * HARTREE_TO_EV, root.weight)
                    })
                    .collect();
                println!("   Orb {:>4}:  {}", start + local + 1, listed.join("   "));
            }
        }
    }
}

/// Galitskii–Migdal energy with the requested screening spectrum.
fn print_galmig(cli: &Cli, reference: &str, energy: &GalMigTotalEnergy) {
    let _ = cli;
    println!();
    println!("{} total energy @ {reference}", energy.variant.name());
    println!(
        "  Galitskii-Migdal energy expression with the one-shot G0 and the {}.",
        energy.variant.screening_description()
    );
    if energy.variant == GalMigVariant::G0Wc {
        println!("  This is NOT the dRPA correlation energy: it weights every ring diagram 1,");
        println!("  where the adiabatic connection weights the n-ring 1/n. It equals the dRPA");
        println!("  potential energy U_c = dE_dRPA/dl at l = 1 and is already twice direct MP2");
        println!("  at second order.");
    } else {
        println!("  Diagnostic Galitskii-Migdal trace with the phRPAx excitation spectrum.");
        println!("  For a phRPAx correlation energy use phRPAx or phRPAx-ACFD.");
    }
    println!();
    println!("  Exchange-only reference energy");
    println!("    One-electron        {:>20.9} Eh", energy.reference.one_electron);
    println!("    Coulomb             {:>20.9} Eh", energy.reference.coulomb);
    println!("    Exact exchange      {:>20.9} Eh", energy.reference.exchange);
    println!("    Nuclear repulsion   {:>20.9} Eh", energy.reference.nuclear_repulsion);
    println!("    {}", "-".repeat(44));
    println!("    E_EXX               {:>20.9} Eh", energy.reference.total());
    println!();
    let label = if energy.variant == GalMigVariant::G0Wc {
        "GalMig"
    } else {
        energy.variant.name()
    };
    println!("  {label} correlation    {:>20.9} Eh", energy.correlation);
    // A negative screening pole that carries no excitation density is
    // harmless and common open-shell; one that carries weight is not.
    if energy.negative_poles.abs() > 1.0e-9 {
        println!(
            "    of which from poles below zero {:>12.9} Eh   <- see warning",
            energy.negative_poles
        );
    }
    println!("  {}", "=".repeat(46));
    println!("  {label} total energy   {:>20.9} Eh", energy.total());
    super::energy_ledger::record(label, energy.total());
    if energy.negative_poles.abs() > 1.0e-9 {
        print_negative_pole_warning(energy.negative_poles, energy.correlation);
    }
    energy.timings.report();
}

/// The boxed warning a load-bearing negative screening pole earns.
fn print_negative_pole_warning(contribution: f64, correlation: f64) {
    let share = if correlation.abs() > 0.0 {
        100.0 * contribution / correlation
    } else {
        0.0
    };
    println!();
    println!("  +--------------------------------------------------------------------------+");
    println!("  |  WARNING: screening pole below zero                                      |");
    println!("  +--------------------------------------------------------------------------+");
    println!(
        "  |  {:<72}|",
        format!("Contribution: {contribution:+.9} Eh ({share:.1}% of the correlation energy)")
    );
    println!("  |  {:<72}|", "");
    println!("  |  {:<72}|", "The screened interaction W was built from a response problem with a");
    println!("  |  {:<72}|", "root below zero, so W has a pole on the wrong side of the real axis");
    println!("  |  {:<72}|", "and is not a physical screened interaction. The figure above is how");
    println!("  |  {:<72}|", "much of the Galitskii-Migdal energy came from it.");
    println!("  |  {:<72}|", "");
    println!("  |  {:<72}|", "A negative root that carries no excitation density is harmless and");
    println!("  |  {:<72}|", "this warning does not appear for it -- a triplet-like root of an");
    println!("  |  {:<72}|", "open-shell manifold cancels between spins and contributes exactly");
    println!("  |  {:<72}|", "zero. This one does not cancel.");
    println!("  |  {:<72}|", "");
    println!("  |  {:<72}|", "Remedy: a stability-checked reference, or the direct screening");
    println!("  |  {:<72}|", "(method = HF GalMig), whose A - B is a positive diagonal by construction.");
    println!("  +--------------------------------------------------------------------------+");
}

/// The contour-deformation table.
///
/// Reports no Galitskii-Migdal energy, because that path does not compute one.
fn print_contour(
    cli: &Cli,
    gw: &ContourG0W0Result,
    orbital_energies: &[f64],
    occupied: usize,
) {
    let start = gw.window.active_orbitals().start;
    print_channel(
        cli,
        None,
        &gw.quasiparticle,
        &gw.correlation_self_energy,
        orbital_energies,
        start,
        occupied,
        2,
    );
    println!();
    println!("  HOMO {:>36.6} eV", gw.homo() * HARTREE_TO_EV);
    println!("  LUMO {:>36.6} eV", gw.lumo() * HARTREE_TO_EV);
    println!("  Fundamental gap {:>25.6} eV", gw.gap() * HARTREE_TO_EV);
    println!(
        "  Ionisation potential {:>20.6} eV",
        gw.ionisation_potential() * HARTREE_TO_EV
    );
    println!(
        "  Electron affinity {:>23.6} eV",
        gw.electron_affinity() * HARTREE_TO_EV
    );
    println!();
    println!(
        "  RPA correlation energy (adiabatic connection) {:>7.9} Eh",
        gw.rpa_correlation_energy
    );
    println!(
        "  Galitskii-Migdal correlation energy:  not computed on the contour path"
    );
    warn_about_weights(cli, &gw.quasiparticle, start, None);
    gw.timings.report();
}

/// The BSE spectrum, its underlying quasiparticle gap, and both timings.
/// Everything the BSE report needs from whichever reference it was built on.
///
/// A view rather than a generic: Hartree-Fock and Kohn-Sham results share no
/// trait and differ in their timing structs, but the report wants the same six
/// numbers from each, and spelling them out here keeps the printer from
/// growing a branch per reference kind.
pub(crate) struct BseReferenceView<'a> {
    pub method: &'static str,
    pub total_energy: f64,
    pub iterations: usize,
    pub converged: bool,
    pub coefficients: &'a Array2<f64>,
    pub overlap: &'a Array2<f64>,
    pub basis_representation: RhfBasisRepresentation,
    /// One-electron, AO ERI, Fock build, complete SCF, whole reference.
    pub timings: [f64; 5],
}

fn print_bse(
    cli: &Cli,
    molecule: &mut Molecule,
    result: &BseReferenceView<'_>,
    bse: &BseResult,
    orbital_energies: &[f64],
    occupied: usize,
) {
    print_reference_summary(
        result.method,
        result.total_energy,
        result.iterations,
        result.converged,
        bse.gw.rpa_correlation_energy,
        bse.gw.galitskii_migdal_energy,
    );
    print_restricted(cli, &bse.gw, orbital_energies, occupied);

    let characters = if cli.gw.bse_chemical_labels {
        let occupations: Vec<f64> = (0..result.coefficients.ncols())
            .map(|orbital| if orbital < occupied { 2.0 } else { 0.0 })
            .collect();
        orbital_characters(
            molecule,
            result.basis_representation,
            result.overlap,
            result.coefficients,
            &occupations,
            orbital_energies,
        )
        .unwrap_or_default()
    } else {
        Vec::new()
    };

    let method = if bse.cbse {
        println!();
        println!("  cBSE  Correlation-augmented Bethe-Salpeter equation");
        println!("  GW gaps with W_KS from full direct RPA and adiabatic PBE correlation");
        println!("  Spin projection  f_c(aa) + f_c(ab) for singlets, f_c(aa) - f_c(ab) for triplets");
        println!("  Holzer and Klopper, J. Chem. Phys. 149, 101101 (2018), Eq. (4), DOI 10.1063/1.5051028");
        "cBSE"
    } else {
        "BSE"
    };
    let name = format!(
        "{method}@{}-{}",
        bse_underlying_gw(cli.gw.qsgw, bse.self_consistency.as_ref().map(|record| record.name())),
        if cli.gw.bse_tamm_dancoff {
            "TDA"
        } else {
            "full"
        }
    );

    let terms = bse_terms(cli, molecule, result, bse, orbital_energies);
    print_bse_spectrum(cli, bse, &name, &terms);
    crate::advanced::records::collect(|out| {
        let skipped = bse.unstable_channels.iter().map(|(spin, reason)| {
            serde_json::json!({"spin": spin.label(), "reason": reason})
        }).collect();
        out.insert("unstable_channels".into(), serde_json::Value::Array(skipped));
    });
    for (spin, reason) in &bse.unstable_channels {
        println!();
        println!("  WARNING: {name} {} channel left out: {reason}", spin.label());
        println!("  The other requested channel is stable and is reported above.");
    }

    // The dynamical correction is a separate table: it applies to the roots
    // the static spectrum already listed, and interleaving two energies per
    // row would make the static spectrum harder to read for the common case
    // where the correction was not requested.
    for (slot, solution) in [bse.singlet.as_ref(), bse.triplet.as_ref()]
        .into_iter()
        .enumerate()
    {
        let (Some(solution), Some(corrections)) = (solution, bse.dynamical[slot].as_ref())
        else {
            continue;
        };
        print_dynamical_corrections(&name, solution.spin.label(), corrections);
    }

    // The decompositions stay one block per channel: interleaving them would
    // put two different physical manifolds in one list of configurations, and
    // the whole point of reading them is to compare like with like.
    for solution in [bse.singlet.as_ref(), bse.triplet.as_ref()]
        .into_iter()
        .flatten()
    {
        let transitions = match solution.spin {
            BseSpin::Singlet => bse.singlet_transitions.as_ref(),
            BseSpin::Triplet => None,
        };
        print_bse_assignments(
            &name,
            solution,
            &bse.gw.screening_window,
            transitions,
            &characters,
            cli.gw.bse_roots.min(solution.excitations.len()),
        );
    }

    // Every timing together at the end, reference included: the point of
    // collecting them here is that the three stages can be weighed against
    // each other, which needs the SCF cost in the same place.
    print_reference_timings(result);
    bse.gw.timings.report();
    bse.timings.report();
    println!();
    println!(
        "  {:<38}{:>7.3} s",
        "Reference + GW + BSE", result.timings[4] + bse.timings.total
    );
}

/// The SCF's own stage breakdown, repeated beside the GW and BSE ones.
///
/// It is already printed in the SCF section, but hundreds of lines earlier and
/// in a different layout. Repeating it here in the same shape is what makes
/// the three comparable at a glance -- which of reference, screening or
/// excitation dominates is the first question anyone asks of a BSE run.
fn print_reference_timings(result: &BseReferenceView<'_>) {
    let total = result.timings[4];
    let percentage = |part: f64| if total > 0.0 { 100.0 * part / total } else { 0.0 };
    println!();
    println!("  Reference ({}) timing breakdown", result.method);
    for (label, value) in [
        ("One-electron integrals", result.timings[0]),
        ("AO ERI build", result.timings[1]),
        ("Fock construction", result.timings[2]),
        ("Complete SCF phase", result.timings[3]),
    ] {
        if value > 0.0 {
            println!("    {label:<38}{value:>7.3} s  ({:>5.1}%)", percentage(value));
        }
    }
    println!("    {:<38}{total:>7.3} s", "Total");
}

/// What the reference determinant cost and what correlation it carries.
///
/// Printed above the orbital table rather than buried in the SCF section,
/// because a BSE spectrum is only as good as the reference underneath it and
/// the two correlation energies are the cheapest check that the screening is
/// sane: `Ec(RPA)` and `Ec(GM)` should differ by a factor of roughly 1.8, and
/// a ratio far from that means the particle-hole problem is misbehaving.
fn print_reference_summary(
    method: &str,
    total_energy: f64,
    iterations: usize,
    converged: bool,
    rpa: f64,
    galitskii_migdal: f64,
) {
    println!();
    println!("Reference summary");
    println!("  ----------------------------------------------------------------");
    println!("  {:<32}{:>20}", "Method", method);
    println!(
        "  {:<32}{:>20}",
        "SCF iterations to convergence",
        if converged {
            iterations.to_string()
        } else {
            format!("{iterations} (NOT converged)")
        }
    );
    println!(
        "  {:<32}{:>20.10} Eh",
        "SCF total energy", total_energy
    );
    println!("  {:<32}{:>20.9} Eh", "RPA correlation energy", rpa);
    println!(
        "  {:<32}{:>20.9} Eh",
        "Galitskii-Migdal correlation", galitskii_migdal
    );
    if rpa.abs() > 0.0 {
        println!(
            "  {:<32}{:>20.3}",
            "GM / RPA ratio",
            galitskii_migdal / rpa
        );
    }
    println!("  ----------------------------------------------------------------");
}

/// The bracketed Pipek-Mezey chemical character the sTDA report prints, one
/// entry per molecular orbital.
///
/// Built here rather than inside the BSE driver because it needs the molecule,
/// its AO-to-atom map and its atom labels -- none of which the correlation
/// module has any other use for. Failure is not fatal: a spectrum without the
/// annotation is still a spectrum, so the caller falls back to a blank column.
fn orbital_characters(
    molecule: &mut Molecule,
    basis: RhfBasisRepresentation,
    overlap: &Array2<f64>,
    coefficients: &Array2<f64>,
    occupations: &[f64],
    mo_energies: &[f64],
) -> Result<Vec<String>> {
    molecule.flatten_atom_orbital_info_for_hamiltonian();
    let ao_to_atom = ao_to_atom_mapping(molecule, basis);
    let atom_labels: Vec<String> = molecule
        .atom
        .iter()
        .map(|atom| atom.element.clone())
        .collect();
    let atom_coords_bohr: Vec<[f64; 3]> = molecule.atom.iter().map(|atom| atom.coord).collect();

    let interpretations = canonical_orbital_interpretations(CanonicalOrbitalLabelInput {
        overlap,
        coefficients,
        occupations,
        mo_energies,
        ao_to_atom: &ao_to_atom,
        atom_labels: &atom_labels,
        atom_coords_bohr: Some(&atom_coords_bohr),
        ao_kinds: None,
    })?;
    Ok(interpretations
        .into_iter()
        .map(|interpretation| interpretation.label)
        .collect())
}

/// The excitation spectrum, one table whichever channels were requested.
///
/// # Why the two spin manifolds share a table
///
/// Singlets and triplets of the same molecule are one spectrum, and the
/// question a reader has is where the triplets fall *relative to* the
/// singlets -- how many triplet states wedge in below S1, whether a triplet
/// sits just under a bright singlet. Two tables sorted separately answer that
/// only by manual interleaving. One table sorted by energy, with the
/// multiplicity in its own column, answers it by inspection.
///
/// `Root` numbers the merged list; each channel's own index is kept in the
/// `#` column so the decomposition blocks below can still be found.

/// The direct RPA spectrum, printed in the same table BSE uses.
fn print_rpa_spectrum(cli: &Cli, reference: &str, result: &RpaSpectrumResult) {
    let method = match (result.spectrum.exchange, result.spectrum.tamm_dancoff) {
        (false, false) => "dRPA",
        (false, true) => "dRPA-TDA",
        (true, false) => "phRPAx",
        (true, true) => "phRPAx-TDA",
    };
    let channels: Vec<SpectrumChannel<'_>> = result
        .spectrum
        .manifolds
        .iter()
        .map(|manifold| SpectrumChannel {
            symbol: manifold.symbol,
            label: manifold.name,
            excitations: &manifold.excitations,
            strengths: manifold
                .transitions
                .as_ref()
                .map(|properties| properties.oscillator_strengths.as_slice()),
            configurations: manifold.amplitudes.ncols(),
            alpha_weights: manifold.alpha_weights.as_deref(),
            terms: None,
        })
        .collect();
    print_spectrum(
        &format!("{method}@{reference} excitation spectrum"),
        &channels,
        cli.gw.bse_roots,
    );
    let negative: usize = result
        .spectrum
        .manifolds
        .iter()
        .map(|manifold| manifold.negative_roots())
        .sum();
    if negative > 0 {
        print_negative_root_warning(method, negative, result.spectrum.tamm_dancoff);
    }
    result.timings.report(method);
}

/// The boxed warning a negative excitation energy earns.
fn print_negative_root_warning(method: &str, count: usize, _tamm_dancoff: bool) {
    println!();
    println!("  +--------------------------------------------------------------------------+");
    println!("  |  WARNING: negative excitation energies                                   |");
    println!("  +--------------------------------------------------------------------------+");
    println!("  |  {:<72}|", format!("{count} root(s) of the {method} spectrum came out below zero."));
    println!("  |  {:<72}|", "");
    println!("  |  {:<72}|", "A negative root means A has a negative eigenvalue, so the reference");
    println!("  |  {:<72}|", "is not a minimum for this kernel. It is the same statement the full");
    println!("  |  {:<72}|", "problem makes by refusing an indefinite A - B, reached from the one");
    println!("  |  {:<72}|", "direction Tamm-Dancoff leaves open.");
    println!("  +--------------------------------------------------------------------------+");
}


/// The self-consistency history, printed above the quasiparticle table.
///
/// Print the raw, unmixed error in eV. For restricted qsGW this is
/// the largest absolute element of the full static matrix residual,
/// including same-subspace rotations. For evGW it is an energy change.
fn print_self_consistency(name: &str, result: &RpaSelfConsistency<'_>) {
    print_banner(&format!("{name} self-consistency"));
    if matches!(name, "qsGW@RHF" | "qsGW@RKS") {
        println!("  R = C^T F(qsGW) C - diag(e), evaluated before extrapolation");
        println!("  Cycle       max |R| / eV        HOMO / eV        LUMO / eV       gap / eV");
    } else {
        println!("  Cycle      max |dE| / eV        HOMO / eV        LUMO / eV       gap / eV");
    }
    for step in result.history {
        println!(
            "  {:4}   {:16.6}  {:15.5}  {:15.5}  {:13.5}",
            step.iteration,
            step.max_change * HARTREE_TO_EV,
            step.homo * HARTREE_TO_EV,
            step.lumo * HARTREE_TO_EV,
            (step.lumo - step.homo) * HARTREE_TO_EV
        );
    }
    println!();
    if let Some(last) = result.history.last().filter(|step| step.satellites > 0) {
        println!(
            "  {} orbital(s) have no quasiparticle (Z below @gw sc_satellite_weight): each carries its \
             reference energy plus the shift of the nearest quasiparticle; @gw sc_satellite_weight = 0 \
             solves them as QuAcK does.",
            last.satellites
        );
    }
    if result.threshold.is_finite() {
        println!(
            "  Converged in {} cycles to {:.3e} eV.",
            result.iterations,
            result.threshold * HARTREE_TO_EV
        );
    } else {
        println!("  Converged in {} cycles.", result.iterations);
    }
}

/// Use the same interaction for the Fock build, Sigma and the static
/// spectrum. In particular, a fitted single point must reproduce the
/// energy differentiated in a fitted geometry calculation.
fn bse_on_qsgw_orbitals(
    molecule: &mut Molecule,
    cli: &Cli,
    label: &str,
    guess: &behemoth::correlation::gw::QsGwMeanField<'_>,
    windows: &behemoth::correlation::gw::GwOrbitalWindows,
    start: Option<&RksResult>,
    ao: Option<&behemoth::molecule_integrals::PackedAoEri>,
    rep: RhfBasisRepresentation,
) -> Result<(BseResult, QsGwResult)> {
    use behemoth::correlation::bse::closed_shell_bse_tda_on_orbitals_fitted;
    use behemoth::correlation::gw::{
        restricted_qsgw, FittedQsGwSource, FourCentreQsGwSource, QsGwIntegralSource,
    };
    let ri = cli.gw.fitted.then(|| fitting_domain(molecule, cli, rep)).transpose()?;
    let source: Box<dyn QsGwIntegralSource + '_> = match &ri {
        Some(provider) => Box::new(FittedQsGwSource { provider }),
        None => Box::new(FourCentreQsGwSource {
            ao_eris: ao.ok_or_else(|| anyhow::anyhow!("qsGW needs packed four-centre integrals"))?,
        }),
    };
    let controls = cli.gw.evgw_options();
    let qs = restricted_qsgw(
        source.as_ref(), guess, windows, &cli.gw.self_consistent_options().g0w0, &controls,
    )?;
    controls.require_converged(qs.name(), qs.converged, &qs.history)?;
    print_self_consistency(
        label,
        &RpaSelfConsistency {
            history: &qs.history,
            iterations: qs.iterations,
            threshold: controls.convergence,
        },
    );
    let bse = match &ri {
        Some(provider) if cli.gw.cbse => behemoth::correlation::bse::closed_shell_qsgw_cbse_fitted(
            molecule,provider,start.ok_or_else(||anyhow::anyhow!("cBSE requires a KS reference"))?,&qs,&cli.gw.bse_options())?,
        Some(provider) => closed_shell_bse_tda_on_orbitals_fitted(
            molecule, provider, &qs.coefficients, &qs.orbital_energies,
            guess.occupied_orbitals, rep, &cli.gw.bse_options(),
        )?,
        None => closed_shell_bse_tda_on_orbitals(
            molecule, ao.expect("four-centre source checked above"), &qs.coefficients,
            &qs.orbital_energies, guess.occupied_orbitals, rep, &cli.gw.bse_options(),
        )?,
    };
    Ok((bse, qs))
}

/// Prints an open-shell `qsGW` result.
fn print_unrestricted_qsgw(
    cli: &Cli,
    reference: &str,
    result: &UnrestrictedQsGwResult,
) {
    print_header(cli, reference);
    print_self_consistency(
        &format!("qsGW@{reference}"),
        &RpaSelfConsistency {
            history: &result.history,
            iterations: result.iterations,
            threshold: cli.gw.evgw_options().convergence,
        },
    );
    // The relaxed eigenvalues are the reference column: after qsGW the
    // starting functional's own eigenvalues are no longer what the
    // quasiparticle energies were measured against.
    print_unrestricted(
        cli,
        &result.g0w0,
        [&result.orbital_energies[0], &result.orbital_energies[1]],
    );
    result.timings.report("qsGW");
}

/// Prints a `qsGW` result: convergence, quasiparticle table, timings.
///
/// The orbital energies shown in the reference column are the **relaxed**
/// ones, not the mean field's: after `qsGW` the starting functional's
/// eigenvalues are no longer what the quasiparticle energies were measured
/// against, and showing them would invite a meaningless `Sig_c` column.
fn print_qsgw(cli: &Cli, reference: &str, result: &QsGwResult, occupied: usize) {
    print_header(cli, reference);
    print_self_consistency(
        &format!("qsGW@{reference}"),
        &RpaSelfConsistency {
            history: &result.history,
            iterations: result.iterations,
            threshold: cli.gw.evgw_options().convergence,
        },
    );
    print_restricted(cli, &result.g0w0, &result.orbital_energies, occupied);
    result.timings.report("qsGW");
}

/// Prints the GW self-consistency underneath a BSE spectrum, when there was
/// one. Silent for `BSE@G0W0`, which has no cycles to show.
fn print_bse_self_consistency(reference: &str, bse: &BseResult) {
    let Some(record) = bse.self_consistency.as_ref() else {
        return;
    };
    print_self_consistency(
        &format!("{}@{reference}", record.name()),
        &RpaSelfConsistency {
            history: &record.history,
            iterations: record.iterations,
            threshold: f64::NAN,
        },
    );
}

/// What the self-consistency report needs, independent of which variant
/// produced it, so evGW and qsGW print through one function.
struct RpaSelfConsistency<'a> {
    history: &'a [EvGwIteration],
    iterations: usize,
    threshold: f64,
}

/// One spin manifold, as the spectrum table reads it.
///
/// Both BSE and RPA produce exactly this, so both print through
/// [`print_spectrum`] rather than through two printers that drift apart. The
/// user asked for one format; one format means one function.
struct SpectrumChannel<'a> {
    /// `S` or `T`, prefixed to that channel's own root index.
    symbol: char,
    /// The name shown in the banner.
    label: &'a str,
    excitations: &'a [f64],
    /// Absent for a manifold that is dark by symmetry.
    strengths: Option<&'a [f64]>,
    configurations: usize,
    /// Alpha share per state. When present the `State` column is replaced by
    /// an `alpha wt` one, which is how the open-shell BSE report already
    /// prints a spectrum whose states are not spin eigenstates.
    alpha_weights: Option<&'a [f64]>,
    /// Symmetry terms per root (`behemoth::symmetry`), e.g. `2^1A1`.
    terms: Option<&'a [Option<String>]>,
}

/// The merged excitation table, ascending in energy across all manifolds.
fn print_spectrum(banner: &str, channels: &[SpectrumChannel<'_>], roots: usize) {
    // Keep channel-local one-based indices even after merging singlets and
    // triplets. Never infer the numerical weights from the rounded labels.
    crate::advanced::records::collect(|out| {
        let mut states = Vec::new();
        for channel in channels {
            for (i, &e) in channel.excitations.iter().take(roots).enumerate() {
                let row = serde_json::json!({
                    "root": i + 1, "spin": channel.label,
                    "energy_hartree": e, "energy_ev": e * HARTREE_TO_EV,
                    "oscillator_strength": channel.strengths.and_then(|s| s.get(i)),
                    "alpha_weight": channel.alpha_weights.and_then(|w| w.get(i)),
                    "symmetry": channel.terms.and_then(|t| t.get(i)),
                });
                states.push((e, row));
            }
        }
        states.sort_by(|a, b| a.0.total_cmp(&b.0));
        out.insert("spectrum_method".into(), serde_json::json!(banner));
        out.insert("excitations".into(), serde_json::Value::Array(
            states.into_iter().map(|(_, row)| row).collect()
        ));
    });
    struct Row {
        /// `S3`, `T7`: the spin symbol with that channel's own index, which is
        /// how an excited state is named everywhere else in the literature.
        /// For an open-shell reference it is the alpha weight instead.
        state: String,
        energy: f64,
        strength: Option<f64>,
        term: Option<String>,
    }
    let open_shell = channels
        .iter()
        .any(|channel| channel.alpha_weights.is_some());

    let mut rows: Vec<Row> = Vec::new();
    let mut configurations = 0usize;
    let mut names: Vec<&str> = Vec::new();
    let mut available = 0usize;

    for channel in channels {
        configurations = channel.configurations;
        names.push(channel.label);
        available += channel.excitations.len();
        let shown = roots.min(channel.excitations.len());
        for (root, &energy) in channel.excitations.iter().take(shown).enumerate() {
            rows.push(Row {
                state: match channel.alpha_weights {
                    Some(weights) => format!("{:.3}", weights[root]),
                    None => format!("{}{}", channel.symbol, root + 1),
                },
                energy,
                strength: channel.strengths.map(|values| values[root]),
                term: channel.terms.and_then(|terms| terms.get(root).cloned().flatten()),
            });
        }
    }
    rows.sort_by(|left, right| left.energy.total_cmp(&right.energy));

    print_banner(&format!("{banner} ({})", names.join(" + ")));
    println!("  Configurations: {configurations}");
    let labelled = channels.iter().any(|channel| channel.terms.is_some_and(|terms| terms.iter().any(Option::is_some)));
    println!(
        "  Root     {}    Energy / eV  Wavelength / nm  Oscillator strength{}",
        if open_shell { "alpha wt" } else { "State   " },
        if labelled { "  Symmetry" } else { "" }
    );
    for (index, row) in rows.iter().enumerate() {
        let energy_ev = row.energy * HARTREE_TO_EV;
        let wavelength = if energy_ev > 0.0 {
            EV_NM_PRODUCT / energy_ev
        } else {
            f64::INFINITY
        };
        // Five decimals on the energy is already well past where the method
        // is meaningful -- BSE@G0W0 errors are tenths of an electronvolt --
        // and the extra digits only made the column hard to scan.
        let strength = match row.strength {
            Some(value) => format!("{value:.6}"),
            None => "dark".to_string(),
        };
        let term = if labelled { format!("     {}", row.term.as_deref().unwrap_or("?")) } else { String::new() };
        println!(
            "  {:4}     {:<8}  {:13.5}  {:13.2}  {strength:>14}{term}",
            index + 1,
            row.state,
            energy_ev,
            wavelength
        );
    }

    if available > rows.len() {
        println!("    ... {} further roots", available - rows.len());
    }
}

fn print_bse_spectrum(cli: &Cli, bse: &BseResult, name: &str, terms: &[Vec<Option<String>>; 2]) {
    let mut channels: Vec<SpectrumChannel<'_>> = Vec::new();
    if let Some(solution) = bse.singlet.as_ref() {
        channels.push(SpectrumChannel {
            symbol: 'S',
            label: "singlet",
            excitations: &solution.excitations,
            strengths: bse
                .singlet_transitions
                .as_ref()
                .map(|properties| properties.oscillator_strengths.as_slice()),
            configurations: solution.amplitudes.ncols(),
            alpha_weights: None,
            terms: Some(&terms[0]),
        });
    }
    if let Some(solution) = bse.triplet.as_ref() {
        channels.push(SpectrumChannel {
            symbol: 'T',
            label: "triplet",
            excitations: &solution.excitations,
            // Dark by symmetry, not by computation.
            strengths: None,
            configurations: solution.amplitudes.ncols(),
            alpha_weights: None,
            terms: Some(&terms[1]),
        });
    }
    print_spectrum(
        &format!("{name} excitation spectrum"),
        &channels,
        cli.gw.bse_roots,
    );
}

/// Symmetry terms of the closed-shell BSE roots, `[singlet, triplet]`
/// (`behemoth::symmetry`): the point group is detected and announced once.
/// Both RHF and RKS callers pass the relaxed coefficients and eigenvalues
/// (Eh) for qsGW. Use this same frame for the orbital characters and the
/// pair amplitudes, including a dark state with zero transition dipole.
/// The symmetry analyser leaves a term unset if it cannot be assigned.
fn bse_terms(cli: &Cli, molecule: &Molecule, result: &BseReferenceView<'_>, bse: &BseResult, orbital_energies: &[f64]) -> [Vec<Option<String>>; 2] {
    let solutions = [bse.singlet.as_ref(), bse.triplet.as_ref()];
    let unlabelled = || solutions.map(|solution| vec![None; solution.map_or(0, |s| s.excitations.len())]);
    if cli.gw.qsgw {
        println!();
        println!("  Using the relaxed qsGW orbitals for BSE symmetry assignments.");
    }
    let window = &bse.gw.screening_window;
    let configurations: Vec<(usize, usize)> = window.active_occupied().flat_map(|i| window.active_virtual().map(move |a| (i, a))).collect();
    let present: Vec<(usize, &BseTdaSolution)> = solutions.iter().enumerate().filter_map(|(slot, s)| s.map(|s| (slot, s))).collect();
    let vectors: Vec<Array2<f64>> = present.iter().map(|(_, s)| s.amplitudes.t().to_owned()).collect();
    let spectra: Vec<ConfigurationSpectrum<'_>> = present
        .iter()
        .zip(&vectors)
        .map(|((_, s), v)| ConfigurationSpectrum {
            vectors: v.view(),
            energies: &s.excitations,
            multiplicity: if s.spin == BseSpin::Singlet { 1 } else { 3 },
        })
        .collect();
    let mut terms = unlabelled();
    let labelled = configuration_terms(molecule, result.basis_representation, result.coefficients.view(), orbital_energies, &configurations, &spectra);
    for ((slot, _), spectrum_terms) in present.iter().zip(labelled) {
        terms[*slot] = spectrum_terms;
    }
    terms
}

/// The first-order dynamical correction, one row per corrected root.
fn print_dynamical_corrections(
    name: &str,
    channel: &str,
    corrections: &[DynamicalCorrection],
) {
    print_banner(&format!("{name} dynamical correction ({channel})"));
    crate::advanced::records::collect(|out| {
        let data = out.entry("dynamical_corrections").or_insert_with(|| serde_json::json!({}));
        data[channel] = serde_json::Value::Array(corrections.iter().enumerate().map(|(i, c)| {
            serde_json::json!({
                "root": i + 1, "static_hartree": c.static_energy,
                "corrected_hartree": c.corrected_energy,
                "shift_hartree": c.shift, "renormalisation": c.renormalisation,
            })
        }).collect());
    });
    println!("  First-order perturbation on the static roots; Z renormalises it.");
    println!();
    println!(
        "  Root       static / eV   corrected / eV        shift / eV             Z"
    );
    for (root, correction) in corrections.iter().enumerate() {
        println!(
            "  {:4}  {:16.5}  {:15.5}  {:16.5}  {:12.5}",
            root + 1,
            correction.static_energy * HARTREE_TO_EV,
            correction.corrected_energy * HARTREE_TO_EV,
            correction.shift * HARTREE_TO_EV,
            correction.renormalisation
        );
    }
    // A Z far from one means first-order perturbation theory is being asked
    // to do more than it can, which is worth saying rather than leaving the
    // reader to notice.
    if let Some(worst) = corrections
        .iter()
        .map(|correction| (correction.renormalisation - 1.0).abs())
        .max_by(f64::total_cmp)
    {
        if worst > 0.2 {
            println!();
            println!(
                "  Warning: Z departs from one by up to {worst:.2}. The correction is a first-"
            );
            println!(
                "  order estimate and should not be trusted where Z is far from one."
            );
        }
    }
}

/// The orbital-to-orbital decomposition, in the layout the sTDA report uses.
fn print_bse_assignments(
    name: &str,
    solution: &BseTdaSolution,
    window: &OrbitalWindow,
    transitions: Option<&TransitionProperties>,
    characters: &[String],
    shown: usize,
) {
    const MAX_TERMS: usize = 3;
    const MIN_WEIGHT: f64 = 0.01;
    let labelled = !characters.is_empty();

    println!();
    println!("============================================================================");
    println!("                  Dominant {name} root decompositions");
    println!("============================================================================");
    println!();
    println!("Assignment guide");
    println!("----------------");
    println!("  Canonical orbital : MO number and HOMO/LUMO-relative name.");
    if !labelled {
        println!("  Chemical label    : not requested. `@bse chemical_labels = true` adds a");
        println!("                      Pipek-Mezey character per orbital; it costs a few");
        println!("                      seconds of localization, often more than the BSE.");
    }
    if labelled {
    println!("  Chemical label    : bracketed Pipek-Mezey character assigned to the");
    println!("                      canonical orbital; it is not a localized-orbital");
    println!("                      transition.");
    println!("  Caution           : the chemical label is a CRUDE AUTOMATIC SUGGESTION.");
    println!("                      It comes from projecting a canonical orbital onto");
    println!("                      Pipek-Mezey localized orbitals, which is a heuristic:");
    println!("                      delocalized, mixed and Rydberg-like orbitals are");
    println!("                      routinely mislabelled. Inspect the orbitals visually");
    println!("                      before quoting any excited-state assignment.");
    }
    println!(
        "  Contributions     : up to {MAX_TERMS} per root, each >= {:.2}% after normalization.",
        100.0 * MIN_WEIGHT
    );
    println!();
    println!("Root summaries and leading configurations");
    println!("----------------------------------------------------------------------------");

    let occupied = window.occupied_orbitals();
    let character = |orbital: usize| -> String {
        if !labelled {
            return String::new();
        }
        format!(
            "[{}]",
            characters
                .get(orbital)
                .map(String::as_str)
                .unwrap_or("unknown")
        )
    };
    // Both character columns are padded to the widest entry actually printed,
    // so the arrows line up whatever the labels turn out to be.
    let mut occupied_width = 0usize;
    let mut virtual_width = 0usize;
    for root in 0..shown {
        for contribution in
            dominant_contributions(&solution.amplitudes, window, root, MAX_TERMS, MIN_WEIGHT)
        {
            occupied_width = occupied_width.max(character(contribution.occupied).len());
            virtual_width = virtual_width.max(character(contribution.virtual_orbital).len());
        }
    }

    for (root, &energy) in solution.excitations.iter().take(shown).enumerate() {
        let energy_ev = energy * HARTREE_TO_EV;
        let wavelength = if energy_ev > 0.0 {
            EV_NM_PRODUCT / energy_ev
        } else {
            f64::INFINITY
        };
        let strength = match transitions {
            Some(properties) => format!("{:.5}", properties.oscillator_strengths[root]),
            None => "dark".to_string(),
        };
        println!(
            "Root {:<3} {:<7} = {:>10.4} eV  {:>10.2} nm  f = {}",
            root + 1,
            solution.spin.label(),
            energy_ev,
            wavelength,
            strength
        );
        let rows = dominant_contributions(&solution.amplitudes, window, root, MAX_TERMS, MIN_WEIGHT);
        if rows.is_empty() {
            println!("           no assignment above threshold");
        } else {
            for contribution in rows {
                println!(
                    "    {:>4} {:<10} {:<occupied_width$} ==> {:>4} {:<10} {:<virtual_width$} {:>6.2}%",
                    contribution.occupied + 1,
                    orbital_label(contribution.occupied, occupied),
                    character(contribution.occupied),
                    contribution.virtual_orbital + 1,
                    orbital_label(contribution.virtual_orbital, occupied),
                    character(contribution.virtual_orbital),
                    100.0 * contribution.normalized_weight,
                    occupied_width = occupied_width,
                    virtual_width = virtual_width
                );
            }
        }
        println!();
    }

    if labelled {
        println!("----------------------------------------------------------------------------");
        println!("  Reminder: the bracketed chemical labels above are an automatic Pipek-Mezey");
        println!("  suggestion, not a determination. They are meant to orient the reader, and");
        println!("  must be confirmed by looking at the orbitals before being published.");
        println!("----------------------------------------------------------------------------");
    }
}

/// The open-shell BSE spectrum. There is no singlet/triplet split, so the
/// alpha weight is printed instead: it says whether a state is genuinely
/// mixed or localised in one spin channel.
/// The GW a BSE spectrum sits on: qsGW when the orbitals were relaxed before
/// the BSE, evGW/evGW0 when the result records it, one-shot G0W0 otherwise.
/// The closed-shell banner used to say BSE@G0W0 for all of them.
fn bse_underlying_gw(qsgw: bool, recorded: Option<&'static str>) -> &'static str {
    if qsgw {
        "qsGW"
    } else {
        recorded.unwrap_or("G0W0")
    }
}

fn print_unrestricted_bse(bse: &UnrestrictedBseResult, label: &str, roots: usize, qsgw: bool) {
    if let Some(record) = bse.self_consistency.as_ref() {
        print_self_consistency(
            &format!("{}@open-shell", record.name()),
            &RpaSelfConsistency {
                history: &record.history,
                iterations: record.iterations,
                threshold: f64::NAN,
            },
        );
    }
    const MAX_TERMS: usize = 3;
    const MIN_WEIGHT: f64 = 0.01;

    let solution = &bse.spin_conserved;
    let shown = roots.min(solution.excitations.len());
    // Name the spectrum after the GW that actually ran, not after G0W0.
    let underlying = bse_underlying_gw(qsgw, bse.self_consistency.as_ref().map(|record| record.name()));
    let name = format!("BSE@{underlying}-{label}");
    crate::advanced::records::collect(|out| {
        let states = solution.excitations.iter().take(shown).enumerate().map(|(i, e)| {
            serde_json::json!({
                "root": i + 1, "spin": "spin-conserved", "alpha_weight": solution.alpha_weight(i),
                "energy_hartree": e, "energy_ev": e * HARTREE_TO_EV,
                "oscillator_strength": bse.transitions.as_ref().and_then(|t| t.oscillator_strengths.get(i)),
            })
        }).collect();
        out.insert("spectrum_method".into(), serde_json::json!(name));
        out.insert("excitations".into(), serde_json::Value::Array(states));
    });
    let windows = &bse.gw.screening_windows;

    // The same columns as the closed-shell table. There is no singlet/triplet
    // split here, so the `State` column carries the alpha weight instead: it
    // says whether a state lives in one spin channel or is genuinely mixed,
    // which is the open-shell analogue of the question `S`/`T` answers.
    print_banner(&format!("{name} excitation spectrum (spin-conserved)"));
    println!("  Configurations: {}", solution.amplitudes.ncols());
    println!(
        "  Root     alpha wt    Energy / eV  Wavelength / nm  Oscillator strength"
    );
    for (root, &energy) in solution.excitations.iter().take(shown).enumerate() {
        let energy_ev = energy * HARTREE_TO_EV;
        let wavelength = if energy_ev > 0.0 {
            EV_NM_PRODUCT / energy_ev
        } else {
            f64::INFINITY
        };
        let strength = bse
            .transitions
            .as_ref()
            .map(|properties| format!("{:.6}", properties.oscillator_strengths[root]))
            .unwrap_or_else(|| "n/a".to_string());
        println!(
            "  {:4}     {:>8.3}  {:13.5}  {:13.2}  {strength:>14}",
            root + 1,
            solution.alpha_weight(root).unwrap_or(0.0),
            energy_ev,
            wavelength
        );
    }
    if solution.excitations.len() > shown {
        println!("    ... {} further roots", solution.excitations.len() - shown);
    }

    println!();
    println!("============================================================================");
    println!("                  Dominant {name} root decompositions");
    println!("============================================================================");
    println!();
    println!("Assignment guide");
    println!("----------------");
    println!("  Canonical orbital : MO number within its spin channel, HOMO/LUMO-relative");
    println!("                      name, and (a) or (b) for the channel itself.");
    println!("  Alpha weight      : share of the state carried by the alpha channel. Near");
    println!("                      0.5 means genuinely mixed; near 0 or 1 means localised");
    println!("                      in one channel, often a sign of spin contamination.");
    println!(
        "  Contributions     : up to {MAX_TERMS} per root, each >= {:.2}% after normalization.",
        100.0 * MIN_WEIGHT
    );
    println!();
    println!("Root summaries and leading configurations");
    println!("----------------------------------------------------------------------------");

    for (root, &energy) in solution.excitations.iter().take(shown).enumerate() {
        let energy_ev = energy * HARTREE_TO_EV;
        let wavelength = if energy_ev > 0.0 {
            EV_NM_PRODUCT / energy_ev
        } else {
            f64::INFINITY
        };
        let strength = bse
            .transitions
            .as_ref()
            .map(|properties| format!("{:.5}", properties.oscillator_strengths[root]))
            .unwrap_or_else(|| "n/a".to_string());
        println!(
            "Root {:<3} {:>10.4} eV  {:>10.2} nm  f = {}   alpha wt = {:.3}",
            root + 1,
            energy_ev,
            wavelength,
            strength,
            solution.alpha_weight(root).unwrap_or(0.0)
        );
        let rows = unrestricted_dominant_contributions(
            &solution.amplitudes,
            [&windows[0], &windows[1]],
            root,
            MAX_TERMS,
            MIN_WEIGHT,
        );
        if rows.is_empty() {
            println!("           no assignment above threshold");
        } else {
            for contribution in rows {
                let channel = if contribution.spin == 0 { "a" } else { "b" };
                let occupied = windows[contribution.spin].occupied_orbitals();
                println!(
                    "    {:>4} {:<10} ==> {:>4} {:<10}  ({channel})  {:>6.2}%",
                    contribution.occupied + 1,
                    orbital_label(contribution.occupied, occupied),
                    contribution.virtual_orbital + 1,
                    orbital_label(contribution.virtual_orbital, occupied),
                    100.0 * contribution.normalized_weight
                );
            }
        }
        println!();
    }
    if let Some(corrections) = bse.dynamical.as_ref() {
        print_dynamical_corrections(&name, "spin-conserved", corrections);
    }
    bse.gw.timings.report();
    bse.timings.report();
}

fn print_correlation_energies(rpa: f64, galitskii_migdal: f64) {
    println!();
    println!("  RPA correlation energy (screening) {:>18.9} Eh", rpa);
    println!(
        "  Galitskii-Migdal correlation energy {:>17.9} Eh",
        galitskii_migdal
    );
}

/// Collapses a sorted index list into `5, 26, 30, 32-76`.
///
/// A GW run on a modest basis flags dozens of high virtuals at once, and the
/// comma-separated form wrapped over four lines of the output for no
/// information: the reader wants to know *which region* is affected, and a
/// contiguous run says that in four characters.
fn format_orbital_ranges(indices: &[usize]) -> String {
    let mut ranges: Vec<String> = Vec::new();
    let mut start = 0usize;
    while start < indices.len() {
        let mut end = start;
        while end + 1 < indices.len() && indices[end + 1] == indices[end] + 1 {
            end += 1;
        }
        if end == start {
            ranges.push(indices[start].to_string());
        } else {
            ranges.push(format!("{}-{}", indices[start], indices[end]));
        }
        start = end + 1;
    }
    ranges.join(", ")
}

fn warn_about_weights(
    cli: &Cli,
    quasiparticle: &QuasiparticleEnergies,
    start: usize,
    spin: Option<usize>,
) {
    let poor = quasiparticle.poorly_defined(cli.gw.weight_warning);
    if poor.is_empty() {
        return;
    }
    let orbitals: Vec<usize> = poor.iter().map(|local| start + local + 1).collect();
    let channel = match spin {
        Some(spin) => format!(" (spin {})", spin_name(spin)),
        None => String::new(),
    };

    println!();
    println!("  +--------------------------------------------------------------------------+");
    println!("  |  WARNING: low spectral weight                                            |");
    println!("  +--------------------------------------------------------------------------+");
    println!(
        "  |  {:<72}|",
        format!("{} of {} orbitals have Z < {:.2}{channel}", orbitals.len(),
                quasiparticle.energies.len(), cli.gw.weight_warning)
    );
    println!("  |  {:<72}|", format!("Affected: {}", format_orbital_ranges(&orbitals)));
    println!("  |  {:<72}|", "");
    println!("  |  {:<72}|", "Z is the share of spectral weight carried by the peak that was");
    println!("  |  {:<72}|", "reported. A low Z means the quasiparticle equation had several");
    println!("  |  {:<72}|", "solutions and this one is not clearly the physical peak, so the");
    println!("  |  {:<72}|", "energy is a rough guide rather than a quasiparticle energy.");
    println!("  |  {:<72}|", "");
    println!("  |  {:<72}|", "Deep core states and high virtuals do this routinely; frontier");
    println!("  |  {:<72}|", "orbitals normally do not. Check whether any affected orbital");
    println!("  |  {:<72}|", "actually enters the property you care about before worrying.");
    if cli.gw.solver != QuasiparticleSolver::SpectralScan {
        println!("  |  {:<72}|", "");
        println!("  |  {:<72}|", "Remedy: @gw solver = scan finds every solution and reports the");
        println!("  |  {:<72}|", "one carrying the most weight.");
    }
    println!("  +--------------------------------------------------------------------------+");
}
