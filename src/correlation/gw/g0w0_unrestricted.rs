//! One-shot G0W0 from an unrestricted reference.
//!
//! The same four stages as the restricted driver, with one difference that
//! decides the whole shape of the file: **the screening is shared and the
//! self-energy is not.**
//!
//! `W` is a property of the system, not of a spin: its particle-hole space is
//! the union of both channels, and an alpha excitation screens a beta hole
//! exactly as it screens an alpha one. So the RPA is solved once, over `nSt`
//! pairs. `G`, by contrast, is diagonal in spin, so the self-energy and the
//! quasiparticle equation are solved per channel, twice.
//!
//! That is why [`super::self_energy_unrestricted::UnrestrictedSpectralSelfEnergy`]
//! is built for one spin at a time: the quasiparticle solvers then apply
//! unchanged, including the MolGW-style spectral scan.
//!
//! # Open-shell frontier orbitals
//!
//! The HOMO is the highest occupied quasiparticle energy of *either* channel
//! and the LUMO the lowest virtual of either, which for a doublet are
//! generally in different channels. Taking them from one channel is a common
//! way to produce a gap that is wrong by an exchange splitting.

use std::time::Instant;

use anyhow::{bail, ensure, Result};
use ndarray::Array3;

use super::excitation_density_unrestricted::unrestricted_excitation_density_split;
use super::g0w0::{ExchangeCorrelationShift, G0W0Options};
use super::gw_timings::GwTimings;
use super::integrals::GwIntegrals;
use super::orbital_window::OrbitalWindow;
use super::orbital_windows::GwOrbitalWindows;
use super::quasiparticle::{
    no_static_shift, solve_quasiparticle_equation, QuasiparticleEnergies,
};
use super::reference::{GwReference, GwSpin};
use super::screening_unrestricted::unrestricted_direct_rpa_screening;
use super::self_energy::SelfEnergyDiagonal;
use super::self_energy_unrestricted::UnrestrictedSpectralSelfEnergy;

/// What a one-shot open-shell GW calculation produces.
#[derive(Clone, Debug)]
pub struct UnrestrictedG0W0Result {
    /// Solved quasiparticle spectra, one per spin channel.
    pub quasiparticle: [QuasiparticleEnergies; 2],
    /// The direct-RPA correlation energy of the shared screening.
    pub rpa_correlation_energy: f64,
    /// The Galitskii-Migdal correlation energy, summed over both channels.
    pub galitskii_migdal_energy: f64,
    /// `Sig_c` and `Z` on the mean-field energies, per channel.
    pub self_energy: [SelfEnergyDiagonal; 2],
    /// The shared excitation spectrum, `nSt` entries.
    pub excitations: Vec<f64>,
    /// `rho^s(p,q,m)` per spin, present only when
    /// [`super::g0w0::G0W0Options::retain_excitation_densities`] asked for it.
    pub excitation_densities: Option<[Array3<f64>; 2]>,
    pub windows: [OrbitalWindow; 2],
    /// The windows the screening was built in, which a BSE kernel is indexed
    /// in and which may be narrower than [`Self::windows`].
    pub screening_windows: [OrbitalWindow; 2],
    /// Where the time went, reported by default.
    pub timings: GwTimings,
}

impl UnrestrictedG0W0Result {
    /// The highest occupied quasiparticle energy, and which channel it is in.
    pub fn highest_occupied(&self) -> (usize, f64) {
        let candidates: Vec<(usize, f64)> = (0..2)
            .filter(|spin| self.windows[*spin].active_occupied_count() > 0)
            .map(|spin| {
                let index = self.windows[spin].active_occupied_count() - 1;
                (spin, self.quasiparticle[spin].energies[index])
            })
            .collect();
        candidates
            .into_iter()
            .fold((0, f64::NEG_INFINITY), |best, candidate| {
                if candidate.1 > best.1 {
                    candidate
                } else {
                    best
                }
            })
    }

    /// The lowest unoccupied quasiparticle energy, and its channel.
    pub fn lowest_unoccupied(&self) -> (usize, f64) {
        let candidates: Vec<(usize, f64)> = (0..2)
            .filter(|spin| self.windows[*spin].active_virtual_count() > 0)
            .map(|spin| {
                let index = self.windows[spin].active_occupied_count();
                (spin, self.quasiparticle[spin].energies[index])
            })
            .collect();
        candidates
            .into_iter()
            .fold((0, f64::INFINITY), |best, candidate| {
                if candidate.1 < best.1 {
                    candidate
                } else {
                    best
                }
            })
    }

    pub fn homo(&self) -> f64 {
        self.highest_occupied().1
    }

    pub fn lumo(&self) -> f64 {
        self.lowest_unoccupied().1
    }

    pub fn gap(&self) -> f64 {
        self.lumo() - self.homo()
    }

    pub fn ionisation_potential(&self) -> f64 {
        -self.homo()
    }

    pub fn electron_affinity(&self) -> f64 {
        -self.lumo()
    }
}

/// Runs one-shot GW on an unrestricted reference.
pub fn unrestricted_g0w0(
    integrals: &dyn GwIntegrals,
    reference: &GwReference,
    windows: &[OrbitalWindow; 2],
    shift: &ExchangeCorrelationShift,
    options: &G0W0Options,
) -> Result<UnrestrictedG0W0Result> {
    let split = [
        GwOrbitalWindows::shared(windows[0]),
        GwOrbitalWindows::shared(windows[1]),
    ];
    unrestricted_g0w0_split(integrals, reference, &split, shift, options)
}

/// [`unrestricted_g0w0`] with each spin's Green's function and screening
/// windows truncated independently.
///
/// `W` is not spin resolved -- one screening serves both channels -- but its
/// particle-hole space is still built from the two spins' occupied-virtual
/// blocks, so each channel carries its own `W` window alongside its `G` one.
pub fn unrestricted_g0w0_split(
    integrals: &dyn GwIntegrals,
    reference: &GwReference,
    split: &[GwOrbitalWindows; 2],
    shift: &ExchangeCorrelationShift,
    options: &G0W0Options,
) -> Result<UnrestrictedG0W0Result> {
    let _clock = crate::correlation::gw::clock::GwClock::start();
    let windows = [*split[0].green(), *split[1].green()];
    let windows = &windows;
    let screening_windows = [*split[0].screening(), *split[1].screening()];
    ensure!(
        reference.spin == GwSpin::Unrestricted,
        "the unrestricted G0W0 driver needs an open-shell reference; a closed-shell one is \
         cheaper through the restricted driver, which solves half the problem"
    );
    for spin in 0..2 {
        ensure!(
            windows[spin].total_orbitals() == reference.orbitals(),
            "the spin-{spin} orbital window covers {} orbitals but the reference has {}",
            windows[spin].total_orbitals(),
            reference.orbitals()
        );
        ensure!(
            windows[spin].occupied_orbitals() == reference.occupied[spin],
            "the spin-{spin} window has {} occupied orbitals but the reference has {}",
            windows[spin].occupied_orbitals(),
            reference.occupied[spin]
        );
    }

    let static_shift: [Vec<f64>; 2] = match shift {
        ExchangeCorrelationShift::NotNeeded => {
            if reference.is_kohn_sham {
                bail!(
                    "this is a Kohn-Sham reference, so its orbital energies carry v_xc rather \
                     than the exchange self-energy; running GW without the Sig_x - v_xc \
                     correction would shift every quasiparticle energy by several \
                     electronvolts without failing"
                );
            }
            [
                no_static_shift(windows[0].active_orbital_count()),
                no_static_shift(windows[1].active_orbital_count()),
            ]
        }
        ExchangeCorrelationShift::PerSpinOrbital(values) => {
            for spin in 0..2 {
                ensure!(
                    values[spin].len() == windows[spin].active_orbital_count(),
                    "the spin-{spin} Sig_x - v_xc correction covers {} orbitals but its active \
                     window has {}",
                    values[spin].len(),
                    windows[spin].active_orbital_count()
                );
            }
            values.clone()
        }
        ExchangeCorrelationShift::PerOrbital(_) => bail!(
            "an open-shell reference needs a Sig_x - v_xc correction for each spin channel; a \
             single-channel one would apply the alpha correction to the beta orbitals"
        ),
    };

    let overall = Instant::now();
    let mut timings = GwTimings::default();

    // One screening for both channels: W is not spin resolved.
    let stage = Instant::now();
    let screening = unrestricted_direct_rpa_screening(
        integrals,
        &reference.orbital_energies,
        &screening_windows,
        &options.screening,
    )?;
    timings.screening = stage.elapsed().as_secs_f64();

    let stage = Instant::now();
    let densities = unrestricted_excitation_density_split(
        integrals,
        split,
        &screening.x_plus_y,
        screening.alpha_pairs,
    )?;
    timings.excitation_density = stage.elapsed().as_secs_f64();

    // Two self-energies: G is diagonal in spin.
    let mut quasiparticle = Vec::with_capacity(2);
    let mut diagonals = Vec::with_capacity(2);
    let mut galitskii_migdal = 0.0;
    for spin in 0..2 {
        let spectral = UnrestrictedSpectralSelfEnergy::new(
            spin,
            &reference.orbital_energies[spin],
            &windows[spin],
            &screening.excitations,
            &densities[spin],
            options.broadening,
        )?;
        let stage = Instant::now();
        let diagonal = spectral.diagonal()?;
        galitskii_migdal += diagonal.galitskii_migdal;
        timings.self_energy += stage.elapsed().as_secs_f64();

        let stage = Instant::now();
        quasiparticle.push(solve_quasiparticle_equation(
            &spectral,
            &static_shift[spin],
            &options.quasiparticle,
        )?);
        timings.quasiparticle += stage.elapsed().as_secs_f64();
        diagonals.push(diagonal);
    }
    timings.total = overall.elapsed().as_secs_f64();

    let [beta_qp, alpha_qp] = [
        quasiparticle.pop().expect("two channels were solved"),
        quasiparticle.pop().expect("two channels were solved"),
    ];
    let [beta_sigma, alpha_sigma] = [
        diagonals.pop().expect("two channels were solved"),
        diagonals.pop().expect("two channels were solved"),
    ];

    Ok(UnrestrictedG0W0Result {
        screening_windows,
        excitation_densities: if options.retain_excitation_densities {
            Some(densities)
        } else {
            None
        },
        quasiparticle: [alpha_qp, beta_qp],
        rpa_correlation_energy: screening.correlation_energy,
        galitskii_migdal_energy: galitskii_migdal,
        self_energy: [alpha_sigma, beta_sigma],
        excitations: screening.excitations,
        windows: windows.clone(),
        timings,
    })
}
