//! Eigenvalue-self-consistent GW on an open-shell reference.
//!
//! The restricted case is in [`super::evgw`], and the physics note there
//! applies unchanged: the reference spectrum stays fixed as the quasiparticle
//! equation's inhomogeneity while the previous cycle's energies set the poles
//! of `G` and the gaps that build `W`.
//!
//! # What the open shell adds
//!
//! One screening, two self-energies. `W` is not spin resolved -- the
//! particle-hole space spans both channels and produces a single set of
//! excitations -- but `G` is diagonal in spin, so each channel gets its own
//! `Sig_c` and its own quasiparticle solve.
//!
//! That coupling is what makes the open-shell iteration different in practice
//! rather than merely twice as long: an alpha quasiparticle energy moves the
//! shared screening, which moves every beta quasiparticle energy on the next
//! cycle. Convergence is therefore measured over both channels together, and
//! one channel converging is not a signal to stop.

use std::time::Instant;

use anyhow::{bail, ensure, Result};

use crate::solver::diis::Diis;

use super::evgw::{EvGwIteration, EvGwOptions, EvGwTimings};
use super::evgw_satellites::{stalled, SatelliteScissor};
use super::excitation_density_unrestricted::unrestricted_excitation_density_split;
use super::g0w0::{ExchangeCorrelationShift, G0W0Options};
use super::g0w0_unrestricted::UnrestrictedG0W0Result;
use super::gw_timings::GwTimings;
use super::integrals::GwIntegrals;
use super::orbital_windows::GwOrbitalWindows;
use super::quasiparticle::{no_static_shift, solve_quasiparticle_equation_seeded};
use super::reference::{GwReference, GwSpin};
use super::screening_unrestricted::unrestricted_direct_rpa_screening;
use super::self_energy_unrestricted::UnrestrictedSpectralSelfEnergy;

/// What an open-shell `evGW` calculation produces.
#[derive(Clone, Debug)]
pub struct UnrestrictedEvGwResult {
    /// The converged cycle, in the shape one-shot GW returns.
    pub g0w0: UnrestrictedG0W0Result,
    pub iterations: usize,
    pub converged: bool,
    pub history: Vec<EvGwIteration>,
    pub frozen_screening: bool,
    pub timings: EvGwTimings,
}

impl UnrestrictedEvGwResult {
    pub fn name(&self) -> &'static str {
        if self.frozen_screening {
            "evGW0"
        } else {
            "evGW"
        }
    }
}

/// Eigenvalue-self-consistent GW on an unrestricted reference.
pub fn unrestricted_evgw(
    integrals: &dyn GwIntegrals,
    reference: &GwReference,
    split: &[GwOrbitalWindows; 2],
    shift: &ExchangeCorrelationShift,
    g0w0: &G0W0Options,
    options: &EvGwOptions,
) -> Result<UnrestrictedEvGwResult> {
    let _clock = crate::correlation::gw::clock::GwClock::start();
    let windows = [*split[0].green(), *split[1].green()];
    let screening_windows = [*split[0].screening(), *split[1].screening()];
    ensure!(
        reference.spin == GwSpin::Unrestricted,
        "the unrestricted evGW driver needs an open-shell reference; a closed-shell one is \
         cheaper through the restricted driver, which solves half the problem"
    );
    for spin in 0..2 {
        ensure!(
            windows[spin].total_orbitals() == reference.orbitals(),
            "the spin-{spin} orbital window covers {} orbitals but the reference has {}",
            windows[spin].total_orbitals(),
            reference.orbitals()
        );
    }
    ensure!(
        options.max_iterations > 0,
        "evGW needs at least one cycle, got max_iterations = 0"
    );

    let static_shift: [Vec<f64>; 2] = match shift {
        ExchangeCorrelationShift::NotNeeded => {
            if reference.is_kohn_sham {
                bail!(
                    "this is a Kohn-Sham reference, so its orbital energies carry v_xc rather \
                     than the exchange self-energy; running evGW without the Sig_x - v_xc \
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
    let mut timings = EvGwTimings::default();
    let mut history = Vec::with_capacity(options.max_iterations);

    let base_energies = reference.orbital_energies.clone();
    let mut current = base_energies.clone();

    let mut diis = Diis::new(options.diis_vectors.max(1));
    let mut converged = false;
    let mut last: Option<UnrestrictedG0W0Result> = None;
    let mut iterations = 0usize;

    // Root following per spin channel; see the restricted driver.
    let mut previous_roots: [Option<Vec<f64>>; 2] = [None, None];
    let mut satellites = [0usize, 1].map(|spin| SatelliteScissor::new(windows[spin].active_orbital_count()));
    // Off until the plain iteration stalls; see the restricted driver.
    let mut scissor_engaged = false;
    for iteration in 1..=options.max_iterations {
        iterations = iteration;
        let mut cycle = GwTimings::default();
        let cycle_start = Instant::now();

        let screening_energies = if options.frozen_screening {
            &base_energies
        } else {
            &current
        };

        // One screening for both channels: W is not spin resolved.
        let stage = Instant::now();
        let screening = unrestricted_direct_rpa_screening(
            integrals,
            screening_energies,
            &screening_windows,
            &g0w0.screening,
        )?;
        cycle.screening = stage.elapsed().as_secs_f64();

        let stage = Instant::now();
        let densities = unrestricted_excitation_density_split(
            integrals,
            split,
            &screening.x_plus_y,
            screening.alpha_pairs,
        )?;
        cycle.excitation_density = stage.elapsed().as_secs_f64();

        // Two self-energies: G is diagonal in spin.
        let mut quasiparticle = Vec::with_capacity(2);
        let mut satellite_count = 0usize;
        let mut diagonals = Vec::with_capacity(2);
        let mut galitskii_migdal = 0.0;
        for spin in 0..2 {
            let spectral = UnrestrictedSpectralSelfEnergy::with_base_energies(
                spin,
                &current[spin],
                &base_energies[spin],
                &windows[spin],
                &screening.excitations,
                &densities[spin],
                g0w0.broadening,
            )?;
            let stage = Instant::now();
            let diagonal = spectral.diagonal()?;
            galitskii_migdal += diagonal.galitskii_migdal;
            cycle.self_energy += stage.elapsed().as_secs_f64();

            let stage = Instant::now();
            // Seed from the previous cycle's roots; see the restricted driver.
            let start = windows[spin].active_orbitals().start;
            let seed: Vec<f64> = previous_roots[spin]
                .clone()
                .unwrap_or_else(|| current[spin][start..start + windows[spin].active_orbital_count()].to_vec());
            let mut solved = solve_quasiparticle_equation_seeded(
                &spectral,
                &static_shift[spin],
                &g0w0.quasiparticle,
                Some(&seed),
            )?;
            if scissor_engaged {
                let active = windows[spin].active_orbitals();
                satellite_count += satellites[spin].apply(
                    &mut solved,
                    &reference.orbital_energies[spin][active],
                    windows[spin].active_occupied_count(),
                    options.satellite_weight,
                );
            }
            previous_roots[spin] = Some(solved.energies.clone());
            quasiparticle.push(solved);
            cycle.quasiparticle += stage.elapsed().as_secs_f64();
            diagonals.push(diagonal);
        }
        cycle.total = cycle_start.elapsed().as_secs_f64();

        timings.screening += cycle.screening;
        timings.excitation_density += cycle.excitation_density;
        timings.self_energy += cycle.self_energy;
        timings.quasiparticle += cycle.quasiparticle;

        // Both channels together: the shared screening couples them, so one
        // of them settling says nothing about the other.
        let mut max_change = 0.0f64;
        for spin in 0..2 {
            let start = windows[spin].active_orbitals().start;
            for (local, &energy) in quasiparticle[spin].energies.iter().enumerate() {
                max_change = max_change.max((energy - current[spin][start + local]).abs());
            }
        }

        // The frontier of an open shell can sit in either channel.
        let (homo, lumo) = frontier(&quasiparticle, &windows);
        history.push(EvGwIteration {
            iteration,
            max_change,
            homo,
            lumo,
            rpa_correlation_energy: screening.correlation_energy,
            satellites: satellite_count,
        });
        history.last().expect("just pushed").print_progress(
            if options.frozen_screening { "evGW0 (unrestricted)" } else { "evGW (unrestricted)" },
            "max|dE_QP|",
            options.max_iterations,
            options.convergence,
            cycle_start.elapsed().as_secs_f64(),
        );

        let [beta_qp, alpha_qp] = [
            quasiparticle.pop().expect("two channels were solved"),
            quasiparticle.pop().expect("two channels were solved"),
        ];
        let [beta_sigma, alpha_sigma] = [
            diagonals.pop().expect("two channels were solved"),
            diagonals.pop().expect("two channels were solved"),
        ];

        let result = UnrestrictedG0W0Result {
            screening_windows,
            excitation_densities: if g0w0.retain_excitation_densities {
                Some(densities)
            } else {
                None
            },
            quasiparticle: [alpha_qp, beta_qp],
            rpa_correlation_energy: screening.correlation_energy,
            galitskii_migdal_energy: galitskii_migdal,
            self_energy: [alpha_sigma, beta_sigma],
            excitations: screening.excitations,
            windows,
            timings: cycle,
        };

        if max_change <= options.convergence {
            converged = true;
            last = Some(result);
            break;
        }
        if !scissor_engaged && options.satellite_weight > 0.0 && stalled(&history) {
            scissor_engaged = true;
            diis.clear();
            super::evgw::announce_satellite_scissor(iteration, options.satellite_weight);
        }

        // DIIS over both channels at once: they are one fixed-point problem,
        // and extrapolating them separately would let the subspaces disagree
        // about which cycle they are on.
        let mut updated = Vec::new();
        let mut errors = Vec::new();
        for spin in 0..2 {
            let start = windows[spin].active_orbitals().start;
            for (local, &energy) in result.quasiparticle[spin].energies.iter().enumerate() {
                updated.push(energy);
                errors.push(energy - current[spin][start + local]);
            }
        }
        let next = if options.diis_vectors > 1 {
            diis.push(updated.clone(), errors);
            diis.extrapolate().unwrap_or(updated)
        } else {
            updated
        };
        let mut cursor = 0usize;
        for spin in 0..2 {
            let start = windows[spin].active_orbitals().start;
            for local in 0..result.quasiparticle[spin].energies.len() {
                current[spin][start + local] = next[cursor];
                cursor += 1;
            }
        }

        last = Some(result);
    }

    let result = last.expect("at least one cycle runs");
    timings.total = overall.elapsed().as_secs_f64();

    Ok(UnrestrictedEvGwResult {
        g0w0: result,
        iterations,
        converged,
        history,
        frozen_screening: options.frozen_screening,
        timings,
    })
}

/// The highest occupied and lowest virtual quasiparticle energies across both
/// spin channels, which for an open shell need not be in the same one.
pub(super) fn frontier(
    quasiparticle: &[super::quasiparticle::QuasiparticleEnergies],
    windows: &[super::orbital_window::OrbitalWindow; 2],
) -> (f64, f64) {
    let mut homo = f64::NEG_INFINITY;
    let mut lumo = f64::INFINITY;
    for spin in 0..2 {
        let occupied = windows[spin].active_occupied_count();
        if occupied > 0 {
            homo = homo.max(quasiparticle[spin].energies[occupied - 1]);
        }
        if occupied < quasiparticle[spin].energies.len() {
            lumo = lumo.min(quasiparticle[spin].energies[occupied]);
        }
    }
    (homo, lumo)
}
