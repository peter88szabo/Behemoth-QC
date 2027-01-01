//! evGW orbitals without a quasiparticle: the satellite scissor.
//!
//! # The defect it fixes
//!
//! An orbital whose quasiparticle equation has no root with appreciable
//! spectral weight (`Z ~ 0`) has no quasiparticle: every root Newton can find
//! sits beside a pole `e_r -+ Om_m` of the self-energy. In evGW those poles are
//! built from the previous cycle's energies -- including other satellites' --
//! so a satellite chases a pole that chases another satellite with a gain of
//! about one, and it hops whenever two poles cross. There is no fixed point to
//! converge to. dHPALD/cc-pVDZ evGW@PBE, 2026-10-03: a dozen virtuals at
//! 29-48 eV with `Z = 0.000` moved 0.1-0.6 eV per cycle and held the residual
//! at 0.16-2.6 eV for 30 cycles, with root following, with DIIS bypassed for
//! them, and with their linearised energy substituted (all measured, see
//! the reference calculation).
//!
//! # What is done instead
//!
//! What the production evGW codes do with the states they do not iterate
//! (Fiesta and Turbomole scissor-shift them, MolGW leaves them at the
//! reference): a satellite takes its reference energy plus the quasiparticle
//! shift of the nearest quasiparticle of the same occupation,
//!
//! ```text
//! e_p = e_p^ref + (e_q^QP - e_q^ref),   q = argmin |e_p^ref - e_q^ref|, Z_q >= threshold
//! ```
//!
//! which is a smooth function of converging quasiparticle energies, so the
//! satellites converge with them. It is also where the orbital's next Newton
//! solve starts, so an orbital that does have a quasiparticle there (the
//! first cycle starts from the reference, which with a semilocal start can be
//! 3 eV off and land on a satellite) recovers it.
//!
//! Classification has hysteresis: an orbital becomes a satellite below
//! `threshold` and becomes a quasiparticle again only at
//! `SATELLITE_RELEASE_FACTOR * threshold`, so an orbital whose `Z` hovers at
//! the threshold cannot flip between a pole-pinned root and its scissor value
//! every few cycles (the 3 eV jumps of the rejected linearised replacement).
//!
//! # Only when the plain iteration stalls
//!
//! Low weight alone is not the defect. Water/cc-pVDZ evGW@RHF has four
//! virtuals at 65-105 eV with `Z = 0.03-0.09` whose roots are perfectly
//! stable -- QuAcK and Behemoth both converge in 10 cycles -- and scissoring
//! them anyway moves HOMO and LUMO 1.2 meV off QuAcK. So the drivers solve
//! every root as QuAcK does and engage the scissor only once the iteration
//! stalls ([`stalled`]); from then on it stays engaged and DIIS restarts.
//! A calculation that converges without it is QuAcK's calculation.

use super::evgw::EvGwIteration;
use super::quasiparticle::QuasiparticleEnergies;

/// No stall test before this many cycles: the first few evGW cycles move by
/// electronvolts whatever happens.
pub(crate) const STALL_MIN_CYCLES: usize = 8;
/// The best residual must at least halve within this many cycles.
pub(crate) const STALL_WINDOW: usize = 4;

/// Whether the plain iteration has stalled: from cycle [`STALL_MIN_CYCLES`]
/// on, the best residual of the last [`STALL_WINDOW`] cycles is not below
/// half the best of every cycle before them -- no new record by a factor of
/// two in four cycles. Records, not the latest value: DIIS makes a converging
/// residual non-monotonic (water/cc-pVDZ evGW@PBE: 0.050, 0.055, 0.016 eV at
/// cycles 8-10, then converged at 12), and a test against the latest cycle
/// flags that. dHPALD/cc-pVDZ evGW@PBE went 3.87, 4.50, 2.86, 2.74, 3.21,
/// 2.30, 2.08, 1.44 eV (stalled at cycle 8) and hovered at 0.16-0.53 eV for
/// twenty more cycles.
pub(crate) fn stalled(history: &[EvGwIteration]) -> bool {
    let cycles = history.len();
    if cycles < STALL_MIN_CYCLES.max(STALL_WINDOW + 1) {
        return false;
    }
    let best = |steps: &[EvGwIteration]| steps.iter().map(|step| step.max_change).fold(f64::INFINITY, f64::min);
    best(&history[cycles - STALL_WINDOW..]) > 0.5 * best(&history[..cycles - STALL_WINDOW])
}

/// A satellite becomes a quasiparticle again only when its Newton root, seeded
/// at the scissor energy, has `Z >= SATELLITE_RELEASE_FACTOR * threshold`.
pub(crate) const SATELLITE_RELEASE_FACTOR: f64 = 3.0;

/// Which orbitals of one spin channel are satellites, kept across cycles for
/// the hysteresis.
#[derive(Clone, Debug)]
pub(crate) struct SatelliteScissor {
    satellite: Vec<bool>,
}

impl SatelliteScissor {
    pub(crate) fn new(orbitals: usize) -> Self {
        Self { satellite: vec![false; orbitals] }
    }

    /// Classifies this cycle's roots and moves every satellite to its scissor
    /// energy. `reference` is the active window's reference spectrum, the
    /// first `occupied` of which are occupied. Returns the number of
    /// satellites; `threshold <= 0` leaves every root alone (QuAcK).
    pub(crate) fn apply(
        &mut self,
        quasiparticle: &mut QuasiparticleEnergies,
        reference: &[f64],
        occupied: usize,
        threshold: f64,
    ) -> usize {
        if threshold <= 0.0 {
            return 0;
        }
        let release = threshold * SATELLITE_RELEASE_FACTOR;
        for (is_satellite, &weight) in self.satellite.iter_mut().zip(&quasiparticle.renormalisation) {
            *is_satellite = if !weight.is_finite() {
                true
            } else if *is_satellite {
                weight < release
            } else {
                weight < threshold
            };
        }

        for orbital in 0..self.satellite.len() {
            if !self.satellite[orbital] {
                continue;
            }
            let occupied_orbital = orbital < occupied;
            let nearest = (0..self.satellite.len())
                .filter(|&other| !self.satellite[other] && (other < occupied) == occupied_orbital)
                .min_by(|&a, &b| {
                    let distance = |other: usize| (reference[orbital] - reference[other]).abs();
                    distance(a).total_cmp(&distance(b))
                });
            // No quasiparticle of the same occupation to borrow a shift from:
            // keep the root rather than invent a value.
            if let Some(quasi) = nearest {
                quasiparticle.energies[orbital] =
                    reference[orbital] + (quasiparticle.energies[quasi] - reference[quasi]);
            }
        }
        self.count()
    }

    pub(crate) fn count(&self) -> usize {
        self.satellite.iter().filter(|&&is_satellite| is_satellite).count()
    }
}
