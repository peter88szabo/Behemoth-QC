//! Galitskii–Migdal energies from a one-shot Green function.
//!
//! V. M. Galitskii and A. B. Migdal, Sov. Phys. JETP 7, 96 (1958),
//! <https://www.jetp.ras.ru/cgi-bin/dn/e_007_01_0096.pdf>.
//! The selected screening model is an additional approximation.
//!
//! The direct-screening formulas below apply to GalMig-G0Wc. GalMig-phRPAx
//! replaces its poles and amplitudes with the phRPAx spectrum as a diagnostic.
//! The direct-ring identity below holds only for GalMig-G0Wc.
//!
//! The name states the two things that determine the number: the **GalMig**
//! energy expression, and the **G0Wc** self-energy it is evaluated with --
//! one-shot `G_0` with the *direct*-RPA correlation part `W_c` of the screened
//! interaction. Both halves are choices, and other combinations are perfectly
//! sensible: a different kernel in the screening, or a
//! self-consistent `G`, would give a different Galitskii--Migdal energy.
//! Naming the method after the formula alone would make those
//! indistinguishable.
//!
//! ```text
//! E^GM = E_EXX[{phi}] + Ec^GM,
//! Ec^GM = -4 sum_{i,a,m} rho(a,i,m)^2 / (eps_a - eps_i + Om_m)
//! ```
//!
//! for a closed shell, with the factor four replaced by one and the spin
//! channels summed explicitly in the unrestricted case.
//!
//! # This is a ring-only energy, but it is not the dRPA energy
//!
//! `Sig_c = i G_0 W_c` is built from the *direct* RPA screened interaction, so
//! the diagrams summed here are the same rings dRPA sums. The weights are not.
//! Expanding the ACFD logarithm gives the `n`-ring a weight `1/n`, which is
//! what the coupling-constant integration `int_0^1 lambda^(n-1) dlambda`
//! produces; `Ec^GM = (1/2) Tr[Sig_c G_0] = -(1/2 pi) int_0^inf Tr[chi_0 W_c]`
//! gives every ring weight one. That integrand is the coupling-strength
//! derivative of the ACFD energy, so
//!
//! ```text
//! Ec^GM = dE_dRPA(l)/dl at l = 1 = U_c = sum_n n E^(n)
//! ```
//!
//! the dRPA potential energy of correlation, identically in the coupling. The
//! two differ already at second order: `Ec^GM` starts at twice the direct MP2
//! term. On water/cc-pVDZ that is `-0.4127` against `-0.2305` Eh; the
//! ring-series analysis (`method = HF dRPA-ring-series`) prints `U_c` from the
//! frequency sweep, and it equals this module's energy to the printed 1e-9 Eh
//!
//! # What it is good for
//!
//! One-shot `G0W0` does not sit at the stationary point of any energy
//! functional, so `Ec^GM` on `G_0` is not variational and is a poor total
//! energy. Its proper home is self-consistent `GW`, where it becomes the
//! stationary functional. Until that exists, treat this as a diagnostic on the
//! Green's function rather than as a competitor to dRPA.
//!
//! # Cost
//!
//! Unavoidably more expensive than dRPA: the correlation energy needs the
//! excitation densities `rho(p,q,m)`, which dRPA never builds. That is the
//! `n^2 nS` object, so this path carries GW's memory profile -- measured at
//! 2.5 to 3 times the dRPA routes -- even though it never solves a
//! quasiparticle equation, which a total energy has no use for.

use std::time::Instant;

use anyhow::{bail, Result};

use super::drpa::DirectRpaIntegrals;
use super::excitation_density::occupied_virtual_excitation_density;

use super::integrals::GwIntegrals;
use super::integrals_four_centre::FourCentreGwIntegrals;
use super::integrals_ri::FittedGwIntegrals;
use super::orbital_window::OrbitalWindow;
use super::reference::{GwReference, GwSpin};
use super::restricted_driver::{
    kohn_sham_window_for, reference_from_restricted_hartree_fock,
    reference_from_restricted_kohn_sham, window_for, GwOptions,
};
use super::screening::{direct_rpa_screening, ResponseKernel, ScreeningOptions};
use super::screening_unrestricted::unrestricted_direct_rpa_screening;
use super::self_energy::DEFAULT_BROADENING;
use super::total_energy::{
    restricted_hartree_fock_reference_energy, restricted_kohn_sham_reference_energy,
    unrestricted_hartree_fock_reference_energy, unrestricted_kohn_sham_reference_energy,
    ExchangeOnlyReferenceEnergy,
};
use super::unrestricted_driver::{
    reference_from_unrestricted_hartree_fock, reference_from_unrestricted_kohn_sham,
    unrestricted_windows_for,
};
use crate::correlation::dft::{RksResult, UksResult};
use crate::hamiltonian::hartree_fock::{RhfResult, UhfResult};
use crate::molecule_integrals::PackedAoEri;

/// Everything a Galitskii--Migdal energy calculation is told.
#[derive(Clone, Copy, Debug)]
pub struct GalMigG0WcOptions {
    pub frozen_core: usize,
    pub frozen_virtual: usize,
    pub screening: ScreeningOptions,
    pub broadening: f64,
}

impl Default for GalMigG0WcOptions {
    fn default() -> Self {
        Self {
            frozen_core: 0,
            frozen_virtual: 0,
            screening: ScreeningOptions::default(),
            broadening: DEFAULT_BROADENING,
        }
    }
}

impl GalMigG0WcOptions {
    fn as_gw_options(&self) -> GwOptions {
        GwOptions {
            frozen_core: self.frozen_core,
            frozen_virtual: self.frozen_virtual,
            ..GwOptions::default()
        }
    }
}

/// Where a Galitskii--Migdal calculation spent its time.
#[derive(Clone, Copy, Debug, Default)]
pub struct GalMigTimings {
    pub reference_energy: f64,
    /// Building and diagonalising the particle-hole problem.
    pub screening: f64,
    /// Contracting `rho(p,q,m)` -- the stage dRPA does not need at all.
    pub excitation_density: f64,
    /// The sum over poles that gives `Ec^GM`.
    pub correlation_energy: f64,
    pub total: f64,
}

impl GalMigTimings {
    fn percentage(&self, part: f64) -> f64 {
        if self.total > 0.0 {
            100.0 * part / self.total
        } else {
            0.0
        }
    }

    pub fn report(&self) {
        println!();
        println!("  Galitskii-Migdal timing breakdown");
        for (label, value) in [
            ("Exchange-only reference energy", self.reference_energy),
            ("Screening (build + diagonalise)", self.screening),
            ("Excitation densities", self.excitation_density),
            ("Correlation energy (pole sum)", self.correlation_energy),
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

/// Choice of screening spectrum in the Galitskii–Migdal trace.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GalMigVariant {
    /// Direct RPA screening with one-shot G₀.
    G0Wc,
    /// Diagnostic evaluated with the static particle-hole exchange spectrum.
    G0Wx,
}

impl GalMigVariant {
    /// Which variant a screening kernel produces.
    pub fn from_kernel(kernel: ResponseKernel) -> Self {
        match kernel {
            ResponseKernel::Exchange | ResponseKernel::ExchangeTriplet => Self::G0Wx,
            ResponseKernel::Direct | ResponseKernel::DirectTriplet => Self::G0Wc,
        }
    }

    /// The screening this variant's `W` was built from.
    pub fn screening_description(&self) -> &'static str {
        match self {
            Self::G0Wc => "direct-RPA Wc",
            Self::G0Wx => "phRPAx Wc (rings and exchange)",
        }
    }

    pub fn name(&self) -> &'static str {
        match self {
            GalMigVariant::G0Wc => "GalMig-G0Wc",
            GalMigVariant::G0Wx => "GalMig-phRPAx",
        }
    }
}

/// A Galitskii--Migdal total energy and the pieces it was assembled from.
#[derive(Clone, Copy, Debug)]
pub struct GalMigTotalEnergy {
    /// Which variant this is; printed so a result is never ambiguous.
    pub variant: GalMigVariant,
    /// The share of [`Self::correlation`] contributed by screening poles below
    /// zero; see
    /// [`super::self_energy::galitskii_migdal_negative_pole_contribution`].
    pub negative_poles: f64,
    pub reference: ExchangeOnlyReferenceEnergy,
    pub correlation: f64,
    pub self_consistent_field: f64,
    pub timings: GalMigTimings,
}

impl GalMigTotalEnergy {
    pub fn total(&self) -> f64 {
        self.reference.total() + self.correlation
    }

    /// `E_x^exact - E_xc^DFA`; zero for a Hartree-Fock reference.
    pub fn exchange_substitution(&self) -> f64 {
        self.reference.total() - self.self_consistent_field
    }
}

/// The Galitskii--Migdal correlation energy alone.
pub fn galmig_g0wc_correlation_energy(
    reference: &GwReference,
    windows: &[OrbitalWindow; 2],
    integrals: DirectRpaIntegrals<'_>,
    options: &GalMigG0WcOptions,
) -> Result<(f64, GalMigTimings, f64)> {
    let mut timings = GalMigTimings::default();
    let overall = Instant::now();
    // How much of the answer came from screening poles below zero. Zero on a
    // well-behaved screening, and zero as well when a negative root carries no
    // excitation density -- which is the usual open-shell case.
    let mut negative_poles = 0.0f64;

    let built: Box<dyn GwIntegrals + '_> = match integrals {
        DirectRpaIntegrals::Exact(eris) => {
            Box::new(FourCentreGwIntegrals::new(eris, reference, windows.clone())?)
        }
        DirectRpaIntegrals::Fitted(provider) => {
            Box::new(FittedGwIntegrals::new(provider, reference, windows.clone())?)
        }
    };

    let correlation = match reference.spin {
        GwSpin::Restricted => {
            let stage = Instant::now();
            let screening = direct_rpa_screening(
                built.as_ref(),
                &reference.orbital_energies[0],
                &windows[0],
                0,
                &options.screening,
            )?;
            timings.screening = stage.elapsed().as_secs_f64();

            // Only the occupied-virtual block of `rho` enters `Ec^GM`, and it
            // comes from the `(ia|jb)` integrals the screening already used.
            let stage = Instant::now();
            let density = occupied_virtual_excitation_density(
                built.as_ref(),
                &windows[0],
                &screening.x_plus_y,
                0,
            )?;
            timings.excitation_density = stage.elapsed().as_secs_f64();

            let stage = Instant::now();
            let energy = super::self_energy::galitskii_migdal_from_occupied_virtual(
                &density,
                &screening.excitations,
                &reference.orbital_energies[0],
                &windows[0],
                options.broadening,
                4.0,
            )?;
            timings.correlation_energy = stage.elapsed().as_secs_f64();
            negative_poles = super::self_energy::galitskii_migdal_negative_pole_contribution(
                &density,
                &screening.excitations,
                &reference.orbital_energies[0],
                &windows[0],
                options.broadening,
                4.0,
            )?;
            energy
        }
        GwSpin::Unrestricted => {
            let stage = Instant::now();
            let screening = unrestricted_direct_rpa_screening(
                built.as_ref(),
                &reference.orbital_energies,
                windows,
                &options.screening,
            )?;
            timings.screening = stage.elapsed().as_secs_f64();

            // As in the restricted case, only the occupied-virtual block of
            // each spin's `rho` enters the energy. Both spin classes of the
            // transition vectors contribute, so the contraction runs over the
            // full `nSt` columns while the stored density stays `n_occ n_virt`.
            let stage = Instant::now();
            let densities = super::excitation_density_unrestricted::
                unrestricted_occupied_virtual_excitation_density(
                    built.as_ref(),
                    windows,
                    &screening.x_plus_y,
                    screening.alpha_pairs,
                )?;
            timings.excitation_density = stage.elapsed().as_secs_f64();

            let stage = Instant::now();
            let mut energy = 0.0;
            for spin in 0..2 {
                energy += super::self_energy::galitskii_migdal_from_occupied_virtual(
                    &densities[spin],
                    &screening.excitations,
                    &reference.orbital_energies[spin],
                    &windows[spin],
                    options.broadening,
                    1.0,
                )?;
                negative_poles +=
                    super::self_energy::galitskii_migdal_negative_pole_contribution(
                        &densities[spin],
                        &screening.excitations,
                        &reference.orbital_energies[spin],
                        &windows[spin],
                        options.broadening,
                        1.0,
                    )?;
            }
            timings.correlation_energy = stage.elapsed().as_secs_f64();
            energy
        }
    };

    if !correlation.is_finite() {
        bail!(
            "the Galitskii-Migdal correlation energy came out as {correlation}; a screening pole \
             coincides with a particle-hole gap, so the sum needs a non-zero broadening"
        );
    }
    timings.total = overall.elapsed().as_secs_f64();
    Ok((correlation, timings, negative_poles))
}

fn assemble(
    reference: ExchangeOnlyReferenceEnergy,
    correlation: f64,
    scf: f64,
    mut timings: GalMigTimings,
    reference_seconds: f64,
    variant: GalMigVariant,
    negative_poles: f64,
) -> GalMigTotalEnergy {
    timings.reference_energy = reference_seconds;
    timings.total += reference_seconds;
    GalMigTotalEnergy {
        variant,
        negative_poles,
        reference,
        correlation,
        self_consistent_field: scf,
        timings,
    }
}

/// Galitskii--Migdal total energy on a restricted Hartree-Fock reference.
pub fn restricted_hartree_fock_galmig_g0wc(
    result: &RhfResult,
    integrals: DirectRpaIntegrals<'_>,
    options: &GalMigG0WcOptions,
) -> Result<GalMigTotalEnergy> {
    let reference = reference_from_restricted_hartree_fock(result)?;
    let window = window_for(result, &options.as_gw_options())?;
    let (correlation, timings, negative_poles) = galmig_g0wc_correlation_energy(
        &reference,
        &[window.clone(), window],
        integrals,
        options,
    )?;
    let started = Instant::now();
    let energy = restricted_hartree_fock_reference_energy(result)?;
    Ok(assemble(
        energy,
        correlation,
        result.total_energy,
        timings,
        started.elapsed().as_secs_f64(),
        GalMigVariant::from_kernel(options.screening.kernel),
        negative_poles,
    ))
}

/// Galitskii--Migdal total energy on a restricted Kohn-Sham reference.
pub fn restricted_kohn_sham_galmig_g0wc(
    result: &RksResult,
    integrals: DirectRpaIntegrals<'_>,
    options: &GalMigG0WcOptions,
) -> Result<GalMigTotalEnergy> {
    let reference = reference_from_restricted_kohn_sham(result)?;
    let window = kohn_sham_window_for(result, &options.as_gw_options())?;
    let (correlation, timings, negative_poles) = galmig_g0wc_correlation_energy(
        &reference,
        &[window.clone(), window],
        integrals,
        options,
    )?;
    let started = Instant::now();
    let energy = restricted_kohn_sham_reference_energy(result)?;
    Ok(assemble(
        energy,
        correlation,
        result.total_energy,
        timings,
        started.elapsed().as_secs_f64(),
        GalMigVariant::from_kernel(options.screening.kernel),
        negative_poles,
    ))
}

/// Galitskii--Migdal total energy on an unrestricted Hartree-Fock reference.
pub fn unrestricted_hartree_fock_galmig_g0wc(
    result: &UhfResult,
    ao_eris: &PackedAoEri,
    integrals: DirectRpaIntegrals<'_>,
    options: &GalMigG0WcOptions,
) -> Result<GalMigTotalEnergy> {
    let reference = reference_from_unrestricted_hartree_fock(result)?;
    let windows = unrestricted_windows_for(
        result.alpha_molecular_orbitals.ncols(),
        [result.alpha_electrons, result.beta_electrons],
        &options.as_gw_options(),
    )?;
    let (correlation, timings, negative_poles) =
        galmig_g0wc_correlation_energy(&reference, &windows, integrals, options)?;
    let started = Instant::now();
    let energy = unrestricted_hartree_fock_reference_energy(result, ao_eris)?;
    Ok(assemble(
        energy,
        correlation,
        result.total_energy,
        timings,
        started.elapsed().as_secs_f64(),
        GalMigVariant::from_kernel(options.screening.kernel),
        negative_poles,
    ))
}

/// Galitskii--Migdal total energy on an unrestricted Kohn-Sham reference.
pub fn unrestricted_kohn_sham_galmig_g0wc(
    result: &UksResult,
    integrals: DirectRpaIntegrals<'_>,
    options: &GalMigG0WcOptions,
) -> Result<GalMigTotalEnergy> {
    let reference = reference_from_unrestricted_kohn_sham(result)?;
    let windows = unrestricted_windows_for(
        result.alpha_molecular_orbitals.ncols(),
        [result.alpha_electrons, result.beta_electrons],
        &options.as_gw_options(),
    )?;
    let (correlation, timings, negative_poles) =
        galmig_g0wc_correlation_energy(&reference, &windows, integrals, options)?;
    let started = Instant::now();
    let energy = unrestricted_kohn_sham_reference_energy(result)?;
    Ok(assemble(
        energy,
        correlation,
        result.total_energy,
        timings,
        started.elapsed().as_secs_f64(),
        GalMigVariant::from_kernel(options.screening.kernel),
        negative_poles,
    ))
}
