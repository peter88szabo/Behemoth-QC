//! Direct RPA and phRPAx ground-state total energies.
//!
//! Molecular RPA, Furche, <https://doi.org/10.1063/1.2977789>.
//! Ring amplitudes, Scuseria, Henderson and Sorensen,
//! <https://doi.org/10.1063/1.3043729>.
//!
//! Direct RPA supports two equivalent expressions for the correlation energy.
//! * **plasmon** --- `Ec = (sum_m Om_m - tr A)/2`, from the explicitly
//!   diagonalised particle-hole spectrum. Free inside a spectral `GW`
//!   calculation, `O(n_S^3)` on its own.
//! * **ACFD** --- `Ec = (1/2 pi) int dw [ln det(1 - chi0) + tr chi0]`, from
//!   the polarisability on the imaginary axis. Free inside a
//!   contour-deformation `GW` calculation, `O(N_w N_aux^2 n_S)` on its own.
//!
//! They agree. Which is cheaper depends on the system: the crossover sits near
//! `n_S = sqrt(N_w) N_aux`, so for small molecules the plasmon route wins by a
//! large factor and for large ones the ACFD route wins by a larger one.
//!
//! For phRPAx the plasmon formula and the two ACFD contractions have
//! distinct spin weights. See the coupling_constant_acfd module.
//!
//! # Scope
//!
//! It does not compute quasiparticle energies. A total energy needs only the
//! correlation energy, and the self-energy, the excitation densities and the
//! quasiparticle equation are all avoidable -- so they are avoided. Asking for
//! `gw` as well runs both.
//!
//! # The reference energy
//!
//! Supplied by [`super::total_energy`], and it is the part most easily got
//! wrong: an RPA correlation energy belongs on top of an *exchange-only*
//! reference, never on top of a Kohn-Sham total energy.

use std::time::Instant;

use anyhow::{bail, ensure, Result};

use super::imaginary_quadrature::{ImaginaryQuadrature, ImaginaryQuadratureOptions};
use super::integrals::GwIntegrals;
use super::integrals_four_centre::FourCentreGwIntegrals;
use super::integrals_ri::FittedGwIntegrals;
use super::orbital_window::OrbitalWindow;
use super::reference::{GwReference, GwSpin};
use super::restricted_driver::{
    kohn_sham_window_for, reference_from_restricted_hartree_fock,
    reference_from_restricted_kohn_sham, window_for, GwOptions,
};
use ndarray::Array2;

use super::coupling_constant_acfd::{
    coupling_constant_integral, AcfdKernel, CouplingConstantIntegral,
};
use super::response_solver::ResponseStability;
use super::screening::{direct_rpa_screening, ResponseKernel, ScreeningOptions};
use super::screening_imaginary::ImaginaryAxisScreening;
use super::screening_unrestricted::unrestricted_direct_rpa_screening;
use super::total_energy::{
    restricted_hartree_fock_reference_energy, restricted_kohn_sham_reference_energy,
    unrestricted_hartree_fock_reference_energy, unrestricted_kohn_sham_reference_energy,
    DirectRpaRoute, DirectRpaTotalEnergy,
};
use super::unrestricted_driver::{
    reference_from_unrestricted_hartree_fock, reference_from_unrestricted_kohn_sham,
    unrestricted_windows_for,
};
use crate::correlation::dft::{RksResult, UksResult};
use crate::hamiltonian::hartree_fock::{RhfResult, UhfResult};
use crate::integrals::ri_jk::InCoreRiJk;
use crate::molecule_integrals::PackedAoEri;

/// Where the two-electron integrals come from.
#[derive(Clone, Copy)]
pub enum DirectRpaIntegrals<'a> {
    /// Four-centre integrals for plasmon energies and phRPAx-ACFD.
    /// The imaginary-axis direct RPA implementation requires fitted integrals.
    Exact(&'a PackedAoEri),
    /// A density-fitting domain, which both routes accept.
    Fitted(&'a InCoreRiJk),
}

/// Options for direct RPA or static particle-hole RPA with exchange.
#[derive(Clone, Copy, Debug)]
pub struct DirectRpaOptions {
    pub frozen_core: usize,
    pub frozen_virtual: usize,
    pub route: DirectRpaRoute,
    pub screening: ScreeningOptions,
    pub quadrature: ImaginaryQuadratureOptions,
    /// Which kernel the coupling-constant route contracts against `P_l`.
    ///
    /// Unused by direct RPA's imaginary-axis route, which has only one kernel.
    pub acfd_kernel: AcfdKernel,
    /// Gauss-Legendre nodes on [0, 1] for phRPAx-ACFD. The default of 21
    /// matches the reference calculations with QuAcK.
    pub coupling_constant_nodes: usize,
}

impl Default for DirectRpaOptions {
    fn default() -> Self {
        Self {
            frozen_core: 0,
            frozen_virtual: 0,
            route: DirectRpaRoute::Plasmon,
            screening: ScreeningOptions::default(),
            quadrature: ImaginaryQuadratureOptions::default(),
            acfd_kernel: AcfdKernel::default(),
            coupling_constant_nodes: 21,
        }
    }
}

impl DirectRpaOptions {
    fn as_gw_options(&self) -> GwOptions {
        GwOptions {
            frozen_core: self.frozen_core,
            frozen_virtual: self.frozen_virtual,
            ..GwOptions::default()
        }
    }
}

/// One particle-hole RPAx manifold. On a restricted determinant the
/// Coulomb integral cancels from A−B in both spin blocks. It survives in
/// the singlet A+B, so a triplet instability can leave the singlet intact.
#[derive(Clone, Copy, Debug)]
pub struct RpaxChannel {
    /// Restricted singlet or triplet, unrestricted spin-conserved or spin-flip.
    pub name: &'static str,
    /// Contribution in Eh. A continued trace from an unstable response
    /// is diagnostic only. Use `Self::is_stable` before interpreting it.
    pub correlation: f64,
    /// Minimum A−B eigenvalue in Eh over the solve or the ACFD nodes
    /// and endpoints. Retained for callers of the original interface.
    pub lowest_a_minus_b: Option<f64>,
    /// Signed physical tests at λ=1, including the independent A+B test.
    pub full_coupling: ResponseStability,
    /// First failing sample of the ACFD path, including λ=0 and λ=1.
    /// Plasmon energies test only full coupling.
    pub first_unstable_coupling: Option<f64>,
    /// False for the identically zero restricted Coulomb ACFD triplet.
    /// Its instability must be reported even though it cannot affect Ec.
    pub contributes: bool,
}

impl RpaxChannel {
    /// Record the physical endpoint and the earliest failing sample,
    /// independently of the number and order of integration nodes.
    fn from_integral(
        name: &'static str,
        integral: &CouplingConstantIntegral,
        contributes: bool,
    ) -> Self {
        let lowest_a_minus_b = integral.full_coupling.lowest_a_minus_b().map(|full| {
            integral
                .points
                .iter()
                .filter_map(|p| p.lowest_a_minus_b)
                .fold(full.min(integral.lowest_gap), f64::min)
        });
        Self {
            name,
            correlation: integral.correlation,
            lowest_a_minus_b,
            full_coupling: integral.full_coupling,
            first_unstable_coupling: integral.first_unstable_coupling(),
            contributes,
        }
    }

    /// The sign checks apply to the response even if its contraction vanishes.
    pub fn is_stable(&self) -> bool {
        self.full_coupling.is_stable() && self.first_unstable_coupling.is_none()
    }
}

/// Wall times in seconds for the selected direct RPA or phRPAx route.

#[derive(Clone, Copy, Debug, Default)]
pub struct DirectRpaTimings {
    /// Building the exchange-only reference energy: one Fock-like build.
    pub reference_energy: f64,
    /// Transforming integrals to the molecular-orbital basis.
    ///
    /// The `(ia|jb)` block on the plasmon route; the three-index factors
    /// `B^Q_ia` on the adiabatic-connection route.
    pub integral_transform: f64,
    /// Filling `A` and `B`. Plasmon route only.
    pub matrix_build: f64,
    /// The `nS x nS` eigenproblem. Plasmon route only, and usually the
    /// dominant cost once `nS` is more than a few hundred.
    pub diagonalisation: f64,
    /// The imaginary-frequency sweep: `chi0` plus one Cholesky per point.
    /// Adiabatic-connection route only.
    pub quadrature: f64,
    pub total: f64,
}

impl DirectRpaTimings {
    fn percentage(&self, part: f64) -> f64 {
        if self.total > 0.0 {
            100.0 * part / self.total
        } else {
            0.0
        }
    }

    /// Prints the breakdown, skipping stages a route does not have.
    pub fn report(&self) {
        println!();
        println!("  RPA timing breakdown");
        for (label, value) in [
            ("Exchange-only reference energy", self.reference_energy),
            ("Integral transform", self.integral_transform),
            ("A and B matrix build", self.matrix_build),
            ("Particle-hole diagonalisation", self.diagonalisation),
            ("Quadrature", self.quadrature),
        ] {
            if value > 0.0 {
                println!(
                    "    {label:<34} {value:>9.3} s  ({:>5.1}%)",
                    self.percentage(value)
                );
            }
        }
        println!("    {:<34} {:>9.3} s", "Total", self.total);
    }
}

/// The integral engine either route needs, exact or fitted.
fn build_integrals<'a>(
    integrals: DirectRpaIntegrals<'a>,
    reference: &'a GwReference,
    windows: &[OrbitalWindow; 2],
) -> Result<Box<dyn GwIntegrals + 'a>> {
    Ok(match integrals {
        DirectRpaIntegrals::Exact(eris) => Box::new(FourCentreGwIntegrals::new(
            eris,
            reference,
            windows.clone(),
        )?),
        DirectRpaIntegrals::Fitted(provider) => Box::new(FittedGwIntegrals::new(
            provider,
            reference,
            windows.clone(),
        )?),
    })
}

/// `A`, `B` and the orbital-energy gaps for one kernel choice.
///
/// Extracted because the plasmon and coupling-constant routes must build these
/// the same way; a second copy is how the two routes come to disagree.
fn channel_matrices(
    built: &dyn GwIntegrals,
    reference: &GwReference,
    windows: &[OrbitalWindow; 2],
    kernel: ResponseKernel,
) -> Result<(Array2<f64>, Array2<f64>, Vec<f64>)> {
    match reference.spin {
        GwSpin::Restricted => {
            let gaps = super::screening::particle_hole_energies(
                &reference.orbital_energies[0],
                &windows[0],
            )?;
            let (a, b) = super::screening::response_matrices(
                built,
                &reference.orbital_energies[0],
                &windows[0],
                0,
                kernel,
            )?;
            Ok((a, b, gaps))
        }
        GwSpin::Unrestricted => {
            let gaps = super::screening_unrestricted::unrestricted_particle_hole_energies(
                &reference.orbital_energies,
                windows,
            )?;
            let (a, b) = super::screening_unrestricted::unrestricted_response_matrices(
                built,
                &reference.orbital_energies,
                windows,
                kernel,
            )?;
            Ok((a, b, gaps))
        }
    }
}

/// The name of a spin-adapted manifold, for reporting.
fn manifold_name(channel: ResponseKernel, unrestricted: bool) -> &'static str {
    if unrestricted {
        "spin-conserved"
    } else if channel == ResponseKernel::Exchange {
        "singlet"
    } else {
        "triplet"
    }
}

/// Compute the direct-RPA correlation energy and timing breakdown.
/// Preserve the density-channel API. The reference-specific drivers
/// below provide per-manifold stability data for exchange calculations.
pub fn direct_rpa_correlation_energy(
    reference: &GwReference,
    windows: &[OrbitalWindow; 2],
    integrals: DirectRpaIntegrals<'_>,
    options: &DirectRpaOptions,
) -> Result<(f64, DirectRpaTimings)> {
    ensure!(
        options.screening.kernel == ResponseKernel::Direct,
        "direct RPA energies require the density channel"
    );
    let (correlation, timings, _) =
        rpa_energy_with_channels(reference, windows, integrals, options)?;
    Ok((correlation, timings))
}

/// Exchange energies include the diagnostics needed by checked_total.
fn rpa_energy_with_channels(
    reference: &GwReference,
    windows: &[OrbitalWindow; 2],
    integrals: DirectRpaIntegrals<'_>,
    options: &DirectRpaOptions,
) -> Result<(f64, DirectRpaTimings, Vec<RpaxChannel>)> {
    let mut timings = DirectRpaTimings::default();
    let overall = Instant::now();
    // Empty for direct RPA, which has one manifold and cannot be unstable:
    // its `A - B` is the diagonal of positive orbital-energy gaps.
    let mut channels: Vec<RpaxChannel> = Vec::new();

    ensure!(
        matches!(options.screening.kernel, ResponseKernel::Direct | ResponseKernel::Exchange),
        "Choose the direct or exchange kernel for an RPA energy. Spin selection applies to spectra only."
    );
    let correlation = match options.route {
        DirectRpaRoute::Plasmon => {
            let built = build_integrals(integrals, reference, windows)?;
            let unrestricted = reference.spin == GwSpin::Unrestricted;
            // Keep one pair of matrices live. The unrestricted pair index
            // already contains both spin-conserving blocks.
            let kernels: &[ResponseKernel] = match (options.screening.kernel, unrestricted) {
                (ResponseKernel::Direct, _) => &[ResponseKernel::Direct],
                (_, true) => &[ResponseKernel::Exchange],
                (_, false) => &[ResponseKernel::Exchange, ResponseKernel::ExchangeTriplet],
            };
            let mut total = 0.0;
            for &channel in kernels {
                let build = Instant::now();
                let (a, b, gaps) = channel_matrices(built.as_ref(), reference, windows, channel)?;
                timings.matrix_build += build.elapsed().as_secs_f64();
                let solve = Instant::now();
                if channel == ResponseKernel::Direct {
                    total += super::screening::direct_rpa_correlation_energy_only(
                        &a,
                        &b,
                        &gaps,
                        options.screening.tamm_dancoff,
                    )?;
                } else {
                    let trace = a.diag().iter().sum::<f64>();
                    let (excitations, full_coupling) =
                        super::response_solver::response_excitations_only(
                            &a,
                            &b,
                            options.screening.tamm_dancoff,
                        )?;
                    let contribution = 0.5 * (excitations.iter().sum::<f64>() - trace);
                    ensure!(contribution.is_finite(), "non-finite phRPAx plasmon trace");
                    total += contribution;
                    channels.push(RpaxChannel {
                        name: manifold_name(channel, unrestricted),
                        correlation: contribution,
                        lowest_a_minus_b: full_coupling.lowest_a_minus_b(),
                        full_coupling,
                        first_unstable_coupling: None,
                        contributes: true,
                    });
                }
                timings.diagonalisation += solve.elapsed().as_secs_f64();
            }
            total
        }
        // Direct RPA integrates the coupling analytically. With static
        // exchange the ACFD branch instead integrates the response at fixed λ.
        DirectRpaRoute::AdiabaticConnection
            if options.screening.kernel == ResponseKernel::Direct =>
        {
            let DirectRpaIntegrals::Fitted(provider) = integrals else {
                bail!(
                    "dRPA-ACFD requires three-index fitted integrals for the imaginary-frequency response. \
                     Select fitted integrals or use HF dRPA-plasmon."
                );
            };
            if options.screening.tamm_dancoff {
                bail!(
                    "the adiabatic-connection route builds the screening on the imaginary axis, \
                     where there is no Tamm-Dancoff variant to select"
                );
            }
            let transform = Instant::now();
            let screening = ImaginaryAxisScreening::new(provider, reference, windows)?;
            timings.integral_transform = transform.elapsed().as_secs_f64();

            let sweep = Instant::now();
            let quadrature = ImaginaryQuadrature::new(&options.quadrature)?;
            let energy = screening.correlation_energy(&quadrature)?;
            timings.quadrature = sweep.elapsed().as_secs_f64();
            energy
        }
        // phRPAx: integrate the coupling constant explicitly, one response solve
        // per node, summing the same two spin-adapted manifolds the plasmon
        // route sums.
        DirectRpaRoute::AdiabaticConnection => {
            let built = build_integrals(integrals, reference, windows)?;

            let build = Instant::now();
            // The Coulomb-only kernel is a different contraction of the same
            // integrals, so it has to be built rather than extracted; only the
            // singlet manifold needs it.
            let coulomb = if options.acfd_kernel == AcfdKernel::Coulomb {
                Some(
                    channel_matrices(built.as_ref(), reference, windows, ResponseKernel::Direct)?.1,
                )
            } else {
                None
            };
            timings.matrix_build = build.elapsed().as_secs_f64();

            let sweep = Instant::now();
            let unrestricted = reference.spin == GwSpin::Unrestricted;
            let mut total = 0.0;
            for channel in [ResponseKernel::Exchange, ResponseKernel::ExchangeTriplet] {
                let (a, b, gaps) = channel_matrices(built.as_ref(), reference, windows, channel)?;
                let integral = coupling_constant_integral(
                    &a,
                    &b,
                    &gaps,
                    channel,
                    coulomb.as_ref(),
                    options.acfd_kernel,
                    options.coupling_constant_nodes,
                    options.screening.tamm_dancoff,
                )?;
                total += integral.correlation;
                let contributes = !(channel == ResponseKernel::ExchangeTriplet
                    && options.acfd_kernel == AcfdKernel::Coulomb);
                channels.push(RpaxChannel::from_integral(
                    manifold_name(channel, unrestricted),
                    &integral,
                    contributes,
                ));
                if unrestricted {
                    // The spin-conserving manifold holds the singlet and the
                    // M_s = 0 triplet only; the M_s = +-1 triplets are in the
                    // spin-flip manifold. A Coulomb-only kernel has no
                    // spin-flip term (the transition density carries no
                    // charge), so it is needed for the antisymmetrized kernel
                    // alone. Without it closed-shell water gave 1/2 (S + T)
                    // instead of the restricted 1/2 S + 3/2 T.
                    if options.acfd_kernel == AcfdKernel::Antisymmetrized {
                        let (a, b, gaps) =
                            super::spin_flip_response::unrestricted_spin_flip_response(
                                built.as_ref(),
                                &reference.orbital_energies,
                                windows,
                            )?;
                        let integral = coupling_constant_integral(
                            &a,
                            &b,
                            &gaps,
                            ResponseKernel::Exchange,
                            None,
                            options.acfd_kernel,
                            options.coupling_constant_nodes,
                            options.screening.tamm_dancoff,
                        )?;
                        total += integral.correlation;
                        channels.push(RpaxChannel::from_integral("spin-flip", &integral, true));
                    }
                    break;
                }
            }
            timings.quadrature = sweep.elapsed().as_secs_f64();
            total
        }
    };
    ensure!(correlation.is_finite(), "non-finite RPA correlation energy");

    timings.total = overall.elapsed().as_secs_f64();
    Ok((correlation, timings, channels))
}

/// Direct-RPA total energy on a restricted Hartree-Fock reference.
pub fn restricted_hartree_fock_drpa(
    result: &RhfResult,
    integrals: DirectRpaIntegrals<'_>,
    options: &DirectRpaOptions,
) -> Result<DirectRpaTotalEnergy> {
    let reference = reference_from_restricted_hartree_fock(result)?;
    let window = window_for(result, &options.as_gw_options())?;
    let (correlation, mut timings, channels) =
        rpa_energy_with_channels(&reference, &[window.clone(), window], integrals, options)?;
    let started = Instant::now();
    let reference_energy = restricted_hartree_fock_reference_energy(result)?;
    timings.reference_energy = started.elapsed().as_secs_f64();
    timings.total += timings.reference_energy;
    Ok(DirectRpaTotalEnergy {
        reference: reference_energy,
        correlation,
        route: options.route,
        self_consistent_field: result.total_energy,
        timings,
        channels,
    })
}

/// Direct-RPA total energy on a restricted Kohn-Sham reference.
pub fn restricted_kohn_sham_drpa(
    result: &RksResult,
    integrals: DirectRpaIntegrals<'_>,
    options: &DirectRpaOptions,
) -> Result<DirectRpaTotalEnergy> {
    let reference = reference_from_restricted_kohn_sham(result)?;
    let window = kohn_sham_window_for(result, &options.as_gw_options())?;
    let (correlation, mut timings, channels) =
        rpa_energy_with_channels(&reference, &[window.clone(), window], integrals, options)?;
    let started = Instant::now();
    let reference_energy = restricted_kohn_sham_reference_energy(result)?;
    timings.reference_energy = started.elapsed().as_secs_f64();
    timings.total += timings.reference_energy;
    Ok(DirectRpaTotalEnergy {
        reference: reference_energy,
        correlation,
        route: options.route,
        self_consistent_field: result.total_energy,
        timings,
        channels,
    })
}

/// Direct-RPA total energy on an unrestricted Hartree-Fock reference.
pub fn unrestricted_hartree_fock_drpa(
    result: &UhfResult,
    ao_eris: &PackedAoEri,
    integrals: DirectRpaIntegrals<'_>,
    options: &DirectRpaOptions,
) -> Result<DirectRpaTotalEnergy> {
    let reference = reference_from_unrestricted_hartree_fock(result)?;
    let windows = unrestricted_windows_for(
        result.alpha_molecular_orbitals.ncols(),
        [result.alpha_electrons, result.beta_electrons],
        &options.as_gw_options(),
    )?;
    let (correlation, mut timings, channels) =
        rpa_energy_with_channels(&reference, &windows, integrals, options)?;
    let started = Instant::now();
    let reference_energy = unrestricted_hartree_fock_reference_energy(result, ao_eris)?;
    timings.reference_energy = started.elapsed().as_secs_f64();
    timings.total += timings.reference_energy;
    Ok(DirectRpaTotalEnergy {
        reference: reference_energy,
        correlation,
        route: options.route,
        self_consistent_field: result.total_energy,
        timings,
        channels,
    })
}

/// Direct-RPA total energy on an unrestricted Kohn-Sham reference.
pub fn unrestricted_kohn_sham_drpa(
    result: &UksResult,
    integrals: DirectRpaIntegrals<'_>,
    options: &DirectRpaOptions,
) -> Result<DirectRpaTotalEnergy> {
    let reference = reference_from_unrestricted_kohn_sham(result)?;
    let windows = unrestricted_windows_for(
        result.alpha_molecular_orbitals.ncols(),
        [result.alpha_electrons, result.beta_electrons],
        &options.as_gw_options(),
    )?;
    let (correlation, mut timings, channels) =
        rpa_energy_with_channels(&reference, &windows, integrals, options)?;
    let started = Instant::now();
    let reference_energy = unrestricted_kohn_sham_reference_energy(result)?;
    timings.reference_energy = started.elapsed().as_secs_f64();
    timings.total += timings.reference_energy;
    Ok(DirectRpaTotalEnergy {
        reference: reference_energy,
        correlation,
        route: options.route,
        self_consistent_field: result.total_energy,
        timings,
        channels,
    })
}
