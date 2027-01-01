//! Eigenvalue-self-consistent GW (`evGW`).
//!
//! # What is made self-consistent, and what is not
//!
//! One-shot GW evaluates `Sig_c` once on the mean-field spectrum. Its answer
//! therefore depends on the functional that produced that spectrum -- the
//! starting-point dependence that is the dominant error in `G0W0` ionisation
//! potentials, and the reason a `BSE@G0W0` spectrum inherits an arbitrary
//! choice made before GW began.
//!
//! `evGW` removes it by iterating the quasiparticle energies back into both
//! `G` and `W`:
//!
//! ```text
//! e_p^QP = e_p^ref + [Sig_x - v_xc]_p + Sig_c(p, e_p^QP; e^old, W[e^old])
//! ```
//!
//! Three energies appear and they are not interchangeable:
//!
//! * `e^ref` -- the reference spectrum, **fixed** for the whole calculation.
//!   It is the inhomogeneity of the quasiparticle equation, not a starting
//!   guess. Iterating it as well would add each cycle's self-energy on top of
//!   the previous cycle's answer instead of replacing it, and the iteration
//!   would converge to something that is not `evGW`.
//! * `e^old` -- the previous cycle's quasiparticle energies. These set the
//!   poles of `G` in `Sig_c` and the particle-hole gaps that build `W`.
//! * `e^QP` -- the root being solved for, which becomes the next `e^old`.
//!
//! The orbitals never change. That is precisely what separates `evGW` from
//! `qsGW`: here only the eigen*values* are updated, so the excitation
//! densities `rho(p,q,m)` move only through `X+Y`, and every integral
//! transform is done once and reused for every cycle. `qsGW` changes the
//! orbitals and so must redo it.
//!
//! # evGW against evGW0
//!
//! [`EvGwOptions::frozen_screening`] keeps `W` at the reference spectrum and
//! iterates only `G`, which is `evGW0`. It is cheaper -- one screening solve
//! instead of one per cycle -- and it is the better-behaved of the two when
//! the reference is a semilocal functional whose gaps are far too small,
//! because updating `W` with those gaps tends to overshoot. It is not merely
//! an approximation to `evGW`: the two converge to different answers, and
//! which is closer to experiment is a question about the reference, not about
//! the algorithm.
//!
//! # Convergence
//!
//! The iteration is on a vector of orbital energies, so DIIS applies directly
//! with the energy change as the error vector. Without it the iteration
//! oscillates on systems whose screening is sensitive to the gap, which is
//! most of the interesting ones.

use std::time::Instant;

use anyhow::{bail, ensure, Result};

use crate::solver::diis::Diis;

use super::evgw_satellites::{stalled, SatelliteScissor};
use super::excitation_density::excitation_density_split;
use super::g0w0::{ExchangeCorrelationShift, G0W0Options, G0W0Result};
use super::gw_timings::GwTimings;
use super::integrals::GwIntegrals;
use super::orbital_windows::GwOrbitalWindows;
use super::quasiparticle::{no_static_shift, solve_quasiparticle_equation_seeded};
use super::reference::{GwReference, GwSpin};
use super::screening::direct_rpa_screening;
use super::self_energy::SpectralSelfEnergy;

/// How the eigenvalue self-consistency is run.
#[derive(Clone, Debug)]
pub struct EvGwOptions {
    /// Cycles before giving up.
    pub max_iterations: usize,
    /// Convergence threshold on `max |e^QP - e^old|`, in hartree.
    pub convergence: f64,
    /// DIIS subspace size; zero disables extrapolation.
    pub diis_vectors: usize,
    /// Keep `W` at the reference spectrum and iterate only `G`, which is
    /// `evGW0`.
    pub frozen_screening: bool,
    /// Linear mixing of the effective Fock matrix, `qsGW` only.
    ///
    /// `F_used = (1 - d) F_new + d F_previous`. Zero disables it.
    /// Eigenvalue self-consistency does not need it -- `evGW` converges in
    /// under ten cycles on its own -- but `qsGW` moves the orbitals, and a
    /// self-energy built from orbitals that are themselves still moving is
    /// the classic oscillating fixed point. QuAcK's qsGW fails to converge on
    /// water/cc-pVDZ without damping too.
    pub damping: f64,
    /// Once the plain iteration stalls, an evGW root with quasiparticle
    /// weight `Z` below this has no quasiparticle (a satellite) and takes its
    /// reference energy plus the shift of the nearest quasiparticle of the
    /// same occupation ([`super::evgw_satellites`]). A run that converges
    /// without it never sees it. 0 solves every root as QuAcK does always,
    /// which on satellite-rich spectra has no fixed point.
    pub satellite_weight: f64,
    /// How the static `qsGW` self-energy is regularised
    /// ([`super::self_energy_matrix::QsRegularization`]); SRG with `s = 500`
    /// by default. Unused by `evGW`.
    pub qs_regularization: super::self_energy_matrix::QsRegularization,
}

impl EvGwOptions {
    /// Require a converged outer GW cycle before using its quasiparticles.
    ///
    /// The low-level GW solvers return a history even on iteration exhaustion.
    /// A spectrum, total energy or subsequent calculation needs a fixed point.
    /// This test is independent of the per-orbital spectral-weight diagnostics.
    pub fn require_converged(
        &self,
        method: &str,
        converged: bool,
        history: &[EvGwIteration],
    ) -> Result<()> {
        let Some(last) = history.last() else {
            bail!("{method} did not converge. No self-consistency cycles completed.");
        };
        ensure!(
            converged && last.max_change.is_finite(),
            "{method} did not converge after {} {}. Final residual {:.6e} Eh, \
             target {:.6e} Eh. Inspect the iteration history and raise sc_iterations \
             in @gw if the residual is still decreasing.",
            last.iteration,
            if last.iteration == 1 { "cycle" } else { "cycles" },
            last.max_change,
            self.convergence,
        );
        Ok(())
    }
}

impl Default for EvGwOptions {
    fn default() -> Self {
        Self {
            max_iterations: 64,
            // 1e-6 Eh is 27 microelectronvolts, far below where GW means
            // anything, and is what QuAcK's `thresh` defaults to.
            convergence: 1.0e-6,
            diis_vectors: 5,
            frozen_screening: false,
            damping: 0.0,
            satellite_weight: DEFAULT_SATELLITE_WEIGHT,
            qs_regularization: super::self_energy_matrix::QsRegularization::default(),
        }
    }
}

/// Default [`EvGwOptions::satellite_weight`].
pub const DEFAULT_SATELLITE_WEIGHT: f64 = 0.1;

/// Printed once, when a stalled evGW engages the satellite scissor.
pub(crate) fn announce_satellite_scissor(iteration: usize, threshold: f64) {
    println!(
        "  evGW stalled at cycle {iteration} (the residual stopped halving): orbitals without a \
         quasiparticle (Z < {threshold}) now take the scissor shift of their nearest quasiparticle, \
         DIIS restarted; @gw sc_satellite_weight = 0 keeps solving every root (QuAcK)"
    );
}

/// One cycle's summary, for the convergence table.
#[derive(Clone, Copy, Debug)]
pub struct EvGwIteration {
    pub iteration: usize,
    /// `max |e^QP - e^old|` in hartree.
    pub max_change: f64,
    pub homo: f64,
    pub lumo: f64,
    /// The screening's direct-RPA correlation energy, which moves with `W`.
    pub rpa_correlation_energy: f64,
    /// Orbitals without a quasiparticle this cycle (evGW only; zero for qsGW).
    pub satellites: usize,
}

impl EvGwIteration {
    /// One progress line per cycle, printed as the cycle ends, in the units of
    /// the convergence table printed at the end (eV): a self-consistent GW run
    /// otherwise says nothing until its last cycle, which can be an hour away.
    /// `residual` names what `max_change` measures.
    pub(crate) fn print_progress(&self, method: &str, residual: &str, max_iterations: usize, convergence: f64, seconds: f64) {
        const HARTREE_TO_EV: f64 = 27.211_386_245_988;
        println!(
            "  {method} cycle {:>3}/{max_iterations}: {residual} {:.3e} eV (target {:.1e})  HOMO {:.5} eV  LUMO {:.5} eV  gap {:.5} eV  E_c(RPA) {:.8} Eh  {:.1} s",
            self.iteration,
            self.max_change * HARTREE_TO_EV,
            convergence * HARTREE_TO_EV,
            self.homo * HARTREE_TO_EV,
            self.lumo * HARTREE_TO_EV,
            (self.lumo - self.homo) * HARTREE_TO_EV,
            self.rpa_correlation_energy,
            seconds
        );
        if self.satellites > 0 {
            println!("      {} orbital(s) without a quasiparticle (Z below @gw sc_satellite_weight) scissor-shifted", self.satellites);
        }
    }
}

/// Where an `evGW` calculation spent its time.
#[derive(Clone, Copy, Debug, Default)]
pub struct EvGwTimings {
    /// Every screening solve summed. One in total with
    /// [`EvGwOptions::frozen_screening`], otherwise one per cycle.
    pub screening: f64,
    /// Every excitation-density build summed.
    pub excitation_density: f64,
    /// Every self-energy evaluation summed.
    pub self_energy: f64,
    /// Every quasiparticle solve summed.
    pub quasiparticle: f64,
    pub total: f64,
}

impl EvGwTimings {
    fn percentage(&self, part: f64) -> f64 {
        if self.total > 0.0 {
            100.0 * part / self.total
        } else {
            0.0
        }
    }

    pub fn report(&self, label: &str) {
        println!();
        println!("  {label} timing breakdown");
        for (name, value) in [
            ("Screening (all cycles)", self.screening),
            ("Excitation densities (all cycles)", self.excitation_density),
            ("Self-energy (all cycles)", self.self_energy),
            ("Quasiparticle solve (all cycles)", self.quasiparticle),
        ] {
            if value > 0.0 {
                println!(
                    "    {name:<38}{value:>7.3} s  ({:>5.1}%)",
                    self.percentage(value)
                );
            }
        }
        println!("    {:<38}{:>7.3} s", "Total", self.total);
    }
}

/// What an `evGW` calculation produces.
#[derive(Clone, Debug)]
pub struct EvGwResult {
    /// The converged cycle, in the same shape one-shot GW returns, so every
    /// consumer -- the report, BSE, the total energies -- takes it unchanged.
    pub g0w0: G0W0Result,
    /// Full orbital spectrum (hartree) used to construct the last W. The
    /// output QP diagonal may still differ by the convergence tolerance.
    /// Preserving these O(N) energies lets a static optical calculation
    /// recover precisely that W without retaining the transition tensor.
    pub screening_energies: Vec<f64>,
    pub iterations: usize,
    pub converged: bool,
    pub history: Vec<EvGwIteration>,
    /// Whether `W` was held at the reference spectrum (`evGW0`).
    pub frozen_screening: bool,
    pub timings: EvGwTimings,
}

impl EvGwResult {
    /// The name this variant should be reported under.
    pub fn name(&self) -> &'static str {
        if self.frozen_screening {
            "evGW0"
        } else {
            "evGW"
        }
    }
}

/// Eigenvalue-self-consistent GW on a restricted reference.
///
/// # Errors
///
/// Fails if the reference is open-shell, if the window does not match it, or
/// if a Kohn-Sham reference arrives without its `Sig_x - v_xc` correction.
/// Not converging is **not** an error: the result comes back with
/// [`EvGwResult::converged`] false and the history attached, because a
/// non-converged evGW is diagnostic information rather than a failure with
/// nothing to show.
pub fn restricted_evgw(
    integrals: &dyn GwIntegrals,
    reference: &GwReference,
    windows: &GwOrbitalWindows,
    shift: &ExchangeCorrelationShift,
    g0w0: &G0W0Options,
    options: &EvGwOptions,
) -> Result<EvGwResult> {
    Ok(restricted_evgw_with_modes(integrals, reference, windows, shift, g0w0, options, None)?.0)
}

/// One optional read of the initial RPA densities and poles (hartree)
/// before updating any eigenvalue. This lets cBSE contract the KS screening
/// while it is available without saving a second full rho(p,q,m) tensor,
/// repeating the RPA solve or changing the evGW self-consistency equations.
type InitialScreening<'a> = dyn FnMut(&ndarray::Array3<f64>, &[f64]) -> Result<()> + 'a;

/// Retain the final W eigenvectors (dimensionless X+Y, modes in rows) for
/// an optional response calculation. They must come from the same iteration as rho, including in
/// evGW0 and on diagnostic non-converged returns. No previous mode matrix
/// survives a DIIS step. All GW energies and residuals remain in hartree.
pub(crate) fn restricted_evgw_with_modes(
    integrals: &dyn GwIntegrals,
    reference: &GwReference,
    windows: &GwOrbitalWindows,
    shift: &ExchangeCorrelationShift,
    g0w0: &G0W0Options,
    options: &EvGwOptions,
    mut initial_screening: Option<&mut InitialScreening<'_>>,
) -> Result<(EvGwResult, ndarray::Array2<f64>)> {
    let _clock = crate::correlation::gw::clock::GwClock::start();
    let window = windows.green();
    ensure!(
        reference.spin == GwSpin::Restricted,
        "the restricted evGW driver needs a closed-shell reference; an open-shell one has two \
         independent spin channels and belongs in the unrestricted driver"
    );
    ensure!(
        window.total_orbitals() == reference.orbitals(),
        "the orbital window covers {} orbitals but the reference has {}",
        window.total_orbitals(),
        reference.orbitals()
    );
    ensure!(
        options.max_iterations > 0,
        "evGW needs at least one cycle, got max_iterations = 0"
    );

    let base_energies = &reference.orbital_energies[0];
    let static_shift = match shift {
        ExchangeCorrelationShift::NotNeeded => {
            if reference.is_kohn_sham {
                bail!(
                    "this is a Kohn-Sham reference, so its orbital energies carry v_xc rather \
                     than the exchange self-energy; running evGW without the Sig_x - v_xc \
                     correction would shift every quasiparticle energy by several \
                     electronvolts without failing"
                );
            }
            no_static_shift(window.active_orbital_count())
        }
        ExchangeCorrelationShift::PerOrbital(values) => {
            ensure!(
                values.len() == window.active_orbital_count(),
                "the Sig_x - v_xc correction covers {} orbitals but the active window has {}",
                values.len(),
                window.active_orbital_count()
            );
            values.clone()
        }
        ExchangeCorrelationShift::PerSpinOrbital(_) => bail!(
            "a per-spin Sig_x - v_xc correction belongs to the unrestricted driver; the \
             restricted one has a single channel"
        ),
    };

    let overall = Instant::now();
    let mut timings = EvGwTimings::default();
    let mut history = Vec::with_capacity(options.max_iterations);

    // The poles of `G`. Frozen orbitals keep their reference energies for the
    // whole calculation, which is what freezing them means.
    let mut current = base_energies.clone();
    let active = window.active_orbitals();

    let mut diis = Diis::new(options.diis_vectors.max(1));
    let mut converged = false;
    let mut last = None;
    let mut iterations = 0usize;
    // Root following: each orbital's Newton solve starts from its own raw
    // root of the previous cycle (see below).
    let mut previous_roots: Option<Vec<f64>> = None;
    let active_reference: Vec<f64> = base_energies[active.clone()].to_vec();
    let mut satellites = SatelliteScissor::new(active_reference.len());
    // Off until the plain iteration stalls (`evgw_satellites::stalled`).
    let mut scissor_engaged = false;

    for iteration in 1..=options.max_iterations {
        iterations = iteration;
        let mut cycle = GwTimings::default();
        let cycle_start = Instant::now();

        // `evGW0` holds `W` at the reference spectrum; `evGW` rebuilds it from
        // the current quasiparticle energies.
        let screening_energies: &[f64] = if options.frozen_screening {
            base_energies
        } else {
            &current
        };

        let stage = Instant::now();
        let screening = direct_rpa_screening(
            integrals,
            screening_energies,
            windows.screening(),
            0,
            &g0w0.screening,
        )?;
        cycle.screening = stage.elapsed().as_secs_f64();

        let stage = Instant::now();
        let density = excitation_density_split(integrals, windows, &screening.x_plus_y, 0)?;
        cycle.excitation_density = stage.elapsed().as_secs_f64();
        if let Some(observe) = initial_screening.take() {
            observe(&density, &screening.excitations)?;
        }

        let stage = Instant::now();
        // Poles from the current cycle, base from the reference: the two
        // energies the quasiparticle equation keeps apart.
        let spectral = SpectralSelfEnergy::with_base_energies(
            &current,
            base_energies,
            window,
            &screening.excitations,
            &density,
            g0w0.broadening,
        )?
        .with_regularisation(g0w0.regularisation)?;
        let self_energy = spectral.diagonal()?;
        cycle.self_energy = stage.elapsed().as_secs_f64();

        let stage = Instant::now();
        // Seed Newton from the previous cycle's *raw* roots (root following),
        // not from the DIIS-extrapolated poles. An orbital with several
        // low-weight solutions (a satellite region) otherwise lands on a
        // different one whenever the extrapolation moves its seed into another
        // basin: water/cc-pVDZ evGW@PBE, orbital 21 (~88 eV, Z 0.003-0.13),
        // hopped between 88.9, 89.4 and 90.4 eV for 13 cycles and held the
        // residual near 2 eV (31 cycles in all); dHPALD/cc-pVDZ evGW@PBE did
        // not converge in 64. The first cycle starts from the reference. A
        // satellite's seed is its scissor energy (`evgw_satellites`).
        let seed: Vec<f64> = previous_roots.clone().unwrap_or_else(|| current[active.clone()].to_vec());
        let mut quasiparticle = solve_quasiparticle_equation_seeded(
            &spectral,
            &static_shift,
            &g0w0.quasiparticle,
            Some(&seed),
        )?;
        let satellite_count = if scissor_engaged {
            satellites.apply(
                &mut quasiparticle,
                &active_reference,
                window.active_occupied_count(),
                options.satellite_weight,
            )
        } else {
            0
        };
        previous_roots = Some(quasiparticle.energies.clone());
        cycle.quasiparticle = stage.elapsed().as_secs_f64();
        cycle.total = cycle_start.elapsed().as_secs_f64();

        timings.screening += cycle.screening;
        timings.excitation_density += cycle.excitation_density;
        timings.self_energy += cycle.self_energy;
        timings.quasiparticle += cycle.quasiparticle;

        // The change that decides convergence is measured on the raw solve,
        // before DIIS touches it: extrapolated energies are not a cycle's
        // answer and would report a convergence the iteration has not reached.
        let mut max_change = 0.0f64;
        for (local, &energy) in quasiparticle.energies.iter().enumerate() {
            max_change = max_change.max((energy - current[active.start + local]).abs());
        }

        let homo_local = window.active_occupied_count() - 1;
        history.push(EvGwIteration {
            iteration,
            max_change,
            homo: quasiparticle.energies[homo_local],
            lumo: quasiparticle.energies[homo_local + 1],
            rpa_correlation_energy: screening.correlation_energy,
            satellites: satellite_count,
        });
        history.last().expect("just pushed").print_progress(
            if options.frozen_screening { "evGW0" } else { "evGW" },
            "max|dE_QP|",
            options.max_iterations,
            options.convergence,
            cycle_start.elapsed().as_secs_f64(),
        );

        let result = G0W0Result {
            excitation_densities: if g0w0.retain_excitation_densities {
                Some(density)
            } else {
                None
            },
            screening_window: *windows.screening(),
            quasiparticle,
            rpa_correlation_energy: screening.correlation_energy,
            galitskii_migdal_energy: self_energy.galitskii_migdal,
            self_energy,
            excitations: screening.excitations,
            window: window.clone(),
            timings: cycle,
        };

        if max_change <= options.convergence {
            converged = true;
            last = Some((result, screening.x_plus_y, screening_energies.to_vec()));
            break;
        }
        if !scissor_engaged && options.satellite_weight > 0.0 && stalled(&history) {
            scissor_engaged = true;
            diis.clear();
            announce_satellite_scissor(iteration, options.satellite_weight);
        }

        // Feed the raw step to DIIS, then take the extrapolated energies as
        // the next cycle's poles.
        let updated: Vec<f64> = result.quasiparticle.energies.clone();
        let errors: Vec<f64> = updated
            .iter()
            .enumerate()
            .map(|(local, energy)| energy - current[active.start + local])
            .collect();
        let next = if options.diis_vectors > 1 {
            diis.push(updated.clone(), errors);
            diis.extrapolate().unwrap_or(updated)
        } else {
            updated
        };
        // An unconverged final iteration also records the spectrum it
        // evaluated, before writing the new DIIS guess into current.
        if iteration == options.max_iterations {
            last = Some((result, screening.x_plus_y, screening_energies.to_vec()));
            break;
        }
        for (local, energy) in next.into_iter().enumerate() {
            current[active.start + local] = energy;
        }

    }

    let (result, modes, screening_energies) = last.expect("at least one cycle runs");
    timings.total = overall.elapsed().as_secs_f64();

    let output = EvGwResult {
        g0w0: result,
        screening_energies,
        iterations,
        converged,
        history,
        frozen_screening: options.frozen_screening,
        timings,
    };
    Ok((output, modes))
}
