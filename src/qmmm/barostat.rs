//! Relaxing the box volume at a target pressure, with a Monte Carlo barostat.
//!
//! A box built from tabulated liquid densities is close but not right: the
//! solute perturbs its surroundings, the force field has its own equation of
//! state, and the density a given model produces at 1 bar is not the
//! experimental one. Running production in a box a few percent off puts the
//! system under hundreds of bar, so the volume is relaxed first and only then
//! held fixed. That gives three phases, each checkpointed:
//!
//! 1. **volume relaxation** at constant pressure, which decides the box;
//! 2. **thermal equilibration** at that now-fixed volume;
//! 3. **production** at the same fixed volume.
//!
//! # Why Monte Carlo rather than a virial barostat
//!
//! The method is that of K.-H. Chow and D. M. Ferguson, *Comput. Phys.
//! Commun.* **91**, 283 (1995), as refined for molecular systems by J. Åqvist,
//! P. Wennerström, M. Nervall, S. Bjelic and B. O. Brandsdal, *Chem. Phys.
//! Lett.* **384**, 288 (2004); the implementation follows OpenMM's
//! `MonteCarloBarostatImpl`, which is the same algorithm. A volume change is
//! proposed, the cell and its contents are scaled, and the move is accepted by
//! the isothermal-isobaric Metropolis criterion of Chow and Ferguson eq. 6 and
//! Åqvist eq. 5,
//!
//! ```text
//! w = dU + P dV - N kT ln(V_new / V_old)
//! accept if w <= 0, otherwise with probability exp(-w / kT)
//! ```
//!
//! where `N` counts the *scaled units* -- molecules, since they move rigidly.
//! The `ln` term is the ideal-gas entropy of the volume change and is what
//! makes the distribution correct rather than merely relaxing.
//!
//! Two things recommend it here over a Berendsen or Parrinello-Rahman
//! barostat, and Åqvist gives both. It needs **only energy differences**,
//! never a virial -- their abstract puts it as "computationally efficient
//! since it does not require the virial to be evaluated at each MD step".
//! That matters more here than in a classical code: deriving `dU/dV`
//! analytically would mean a virial expression for every term, and while the
//! Lennard-Jones and real-space parts are easy, the Ewald reciprocal sum is
//! awkward and the embedded quantum energy has no pairwise form at all.
//!
//! And unlike Berendsen weak coupling it samples the isothermal-isobaric
//! ensemble correctly. Chow and Ferguson are blunt about the alternative: for
//! Berendsen "the relevant ensemble average for the trajectory generated has
//! not been defined so the general suitability of this method is
//! questionable". Here the relaxed volume is the model's equilibrium volume,
//! not wherever a relaxation happened to stop.
//!
//! The proposal width tunes itself against the acceptance rate, again
//! following OpenMM: below 25% it shrinks, above 75% it grows, capped at 30%
//! of the volume.
//!
//! Molecules scale by their centres and move rigidly -- Åqvist's eq. 4, where
//! "the contraction or expansion is done here isotropically in terms of
//! molecules". Scaling every atom would compress bond lengths along with the
//! box, which is not what changing the volume of a liquid means, and for a
//! rigid-bond model it would violate the constraints outright. `N` in the
//! criterion counts those same molecular units, not atoms.
//!
//! Åqvist scales about the centre of the box and this code about the origin;
//! the two differ by a rigid translation of everything, which changes no
//! energy under periodic boundaries.
//!
//! # What good looks like
//!
//! Åqvist's Table 1 gives the target for the classic case: 216 SPC waters at
//! 300 K and 1 bar settle at 0.976 g/cm^3, an 18.78 A box, with a Monte Carlo
//! acceptance ratio near 40%. Their Table 2 shows the acceptance ratio is the
//! knob that matters and that the result is insensitive to it over 15-87%,
//! which is why the proposal width here is tuned rather than fixed.

use anyhow::{bail, ensure, Result};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use crate::forcefield::periodic::PeriodicCell;

use super::provider::QmmmSystem;

/// One bar in atomic units of pressure.
///
/// The atomic unit is Hartree per bohr^3, which is
/// `4.3597447e-18 J / 1.4818471e-31 m^3 = 2.9421016e13 Pa`. One bar is `1e5`
/// of those pascals, so `1 bar = 3.398932e-9` atomic units. Converting from
/// pascal instead of bar would be a factor of `1e5` too small and would leave
/// the barostat applying essentially no pressure at all -- it would still run,
/// and the volume would drift to wherever the energy alone preferred.
pub const BAR_TO_ATOMIC: f64 = 3.398_932_e-9;
/// Boltzmann constant, Hartree per Kelvin.
const BOLTZMANN: f64 = 3.166_811_563_4e-6;

#[derive(Clone, Copy, Debug)]
pub struct BarostatOptions {
    /// Target pressure, bar.
    pub pressure_bar: f64,
    /// Temperature of the Metropolis criterion, Kelvin.
    pub temperature: f64,
    /// Dynamics steps between volume moves.
    pub frequency: usize,
    /// How many volume moves to attempt.
    pub moves: usize,
    pub seed: u64,
    pub verbosity: u8,
}

impl Default for BarostatOptions {
    fn default() -> Self {
        Self {
            pressure_bar: 1.0,
            temperature: 300.0,
            frequency: 25,
            moves: 200,
            seed: 20_260_915,
            verbosity: 1,
        }
    }
}

/// What the volume relaxation produced.
#[derive(Clone, Debug)]
pub struct VolumeRelaxation {
    pub cell: PeriodicCell,
    pub positions: Vec<f64>,
    pub accepted: usize,
    pub attempted: usize,
    /// Box length at the start, bohr.
    pub initial_length: f64,
    /// Mean volume over the second half of the run, bohr^3.
    pub mean_volume: f64,
}

impl VolumeRelaxation {
    pub fn acceptance(&self) -> f64 {
        if self.attempted == 0 {
            0.0
        } else {
            self.accepted as f64 / self.attempted as f64
        }
    }
}

/// Scales the cell contents isotropically: each solvent molecule and the
/// solute move rigidly with their own centres, leaving internal geometry
/// untouched.
pub fn scale_system(x: &[f64], groups: &[Vec<usize>], scale: f64) -> Vec<f64> {
    let mut out = x.to_vec();
    for atoms in groups {
        if atoms.is_empty() {
            continue;
        }
        let mut centre = [0.0; 3];
        for &a in atoms {
            for k in 0..3 {
                centre[k] += x[3 * a + k];
            }
        }
        let inverse = 1.0 / atoms.len() as f64;
        centre.iter_mut().for_each(|c| *c *= inverse);
        for &a in atoms {
            for k in 0..3 {
                out[3 * a + k] = x[3 * a + k] + (scale - 1.0) * centre[k];
            }
        }
    }
    out
}

/// The Metropolis weight of a proposed volume change.
///
/// `w = dU + P dV - N kT ln(V_new / V_old)`; a move is accepted outright when
/// this is not positive.
pub fn metropolis_weight(
    energy_change: f64,
    pressure: f64,
    volume_change: f64,
    scaled_units: usize,
    old_volume: f64,
    new_volume: f64,
    kt: f64,
) -> f64 {
    energy_change + pressure * volume_change
        - scaled_units as f64 * kt * (new_volume / old_volume).ln()
}

/// Adapts the proposal width towards a healthy acceptance rate, as OpenMM
/// does: shrink below a quarter, grow above three quarters, never beyond 30%
/// of the volume.
pub fn adapt_volume_scale(volume_scale: f64, accepted: usize, attempted: usize, volume: f64) -> Option<f64> {
    if attempted < 10 {
        return None;
    }
    if (accepted as f64) < 0.25 * attempted as f64 {
        Some(volume_scale / 1.1)
    } else if (accepted as f64) > 0.75 * attempted as f64 {
        Some((volume_scale * 1.1).min(volume * 0.3))
    } else {
        None
    }
}

/// Relaxes the box volume at constant pressure.
///
/// `run_segment` advances the dynamics by `options.frequency` steps in the
/// current cell and returns the new positions; the barostat then proposes a
/// volume move around them. Passing a closure rather than driving the
/// integrator here keeps the barostat independent of which thermostat,
/// constraints or backend the dynamics happens to use.
pub fn relax_volume<F>(
    system: &mut QmmmSystem,
    x0: Vec<f64>,
    options: &BarostatOptions,
    mut run_segment: F,
) -> Result<VolumeRelaxation>
where
    F: FnMut(&mut QmmmSystem, &[f64]) -> Result<Vec<f64>>,
{
    let Some(mut cell) = system.periodic_cell() else {
        bail!("volume relaxation needs a periodic cell; a droplet has no volume to relax");
    };
    ensure!(options.temperature > 0.0, "the barostat needs a positive temperature");
    let initial_length = cell.length();
    let pressure = options.pressure_bar * BAR_TO_ATOMIC;
    let kt = BOLTZMANN * options.temperature;

    // Scaled units: every solvent molecule, plus the solute as one more.
    let mut groups = system.partition().solvent().molecules();
    // The solute moves as one more rigid group -- unless there is none. An
    // empty group would divide by zero computing its centre, and in the
    // barostat it would also add one to the N of `N kT ln(V'/V)`, biasing
    // the pressure by a molecule that does not exist.
    if !system.partition().qm_atoms().is_empty() {
        groups.push(system.partition().qm_atoms().to_vec());
    }
    let scaled_units = groups.len();

    let mut rng = StdRng::seed_from_u64(options.seed);
    let mut x = x0;
    let mut volume_scale = 0.01 * cell.volume();
    let (mut accepted, mut attempted) = (0usize, 0usize);
    let (mut window_accepted, mut window_attempted) = (0usize, 0usize);
    let mut volumes = Vec::with_capacity(options.moves);

    for move_index in 1..=options.moves {
        x = run_segment(system, &x)?;
        let before = system.evaluate(&x)?.energy.total();

        let volume = cell.volume();
        let delta = volume_scale * 2.0 * (rng.gen::<f64>() - 0.5);
        let new_volume = volume + delta;
        if new_volume <= 0.0 {
            continue;
        }
        let length_scale = (new_volume / volume).cbrt();
        let proposed_cell = PeriodicCell::cubic(cell.length() * length_scale)?;
        let proposed_x = scale_system(&x, &groups, length_scale);

        system.set_periodic_cell(proposed_cell)?;
        let after = system.evaluate(&proposed_x)?.energy.total();
        let w = metropolis_weight(after - before, pressure, delta, scaled_units, volume, new_volume, kt);
        let accept = w <= 0.0 || rng.gen::<f64>() <= (-w / kt).exp();
        if accept {
            cell = proposed_cell;
            x = proposed_x;
            accepted += 1;
            window_accepted += 1;
        } else {
            // Put the old cell back; the proposal never happened.
            system.set_periodic_cell(cell)?;
        }
        attempted += 1;
        window_attempted += 1;
        volumes.push(cell.volume());

        if let Some(updated) = adapt_volume_scale(volume_scale, window_accepted, window_attempted, cell.volume()) {
            volume_scale = updated;
            window_accepted = 0;
            window_attempted = 0;
        }
        if options.verbosity > 0 && (move_index % 10 == 0 || move_index == options.moves) {
            const BOHR: f64 = 0.529_177_210_903;
            println!(
                "  barostat {move_index:>4}  L {:>8.4} A  V {:>10.1} A^3  acceptance {:>5.1}%  step {:>8.2} A^3",
                cell.length() * BOHR,
                cell.volume() * BOHR.powi(3),
                100.0 * accepted as f64 / attempted as f64,
                volume_scale * BOHR.powi(3)
            );
        }
    }

    let half = volumes.len() / 2;
    let mean_volume = if volumes.is_empty() {
        cell.volume()
    } else {
        volumes[half..].iter().sum::<f64>() / (volumes.len() - half) as f64
    };
    Ok(VolumeRelaxation {
        cell,
        positions: x,
        accepted,
        attempted,
        initial_length,
        mean_volume,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The acceptance criterion is Chow and Ferguson eq. 6 / Åqvist eq. 5.
    /// The `ln` term is the part that is easy to drop or sign wrongly, and
    /// dropping it turns correct NPT sampling into something with no defined
    /// ensemble, so it is pinned explicitly.
    #[test]
    fn the_metropolis_weight_is_the_published_criterion() {
        let kt = BOLTZMANN * 300.0;
        let pressure = 1.0 * BAR_TO_ATOMIC;
        let (v0, v1) = (1000.0, 1010.0);
        let n = 216;
        let du = 0.002;
        let w = metropolis_weight(du, pressure, v1 - v0, n, v0, v1, kt);
        let expected = du + pressure * (v1 - v0) - n as f64 * kt * (v1 / v0).ln();
        assert!((w - expected).abs() < 1e-18);

        // Expanding a box costs energy but gains entropy: the ln term must
        // favour expansion, so it has to reduce the weight.
        let without_entropy = du + pressure * (v1 - v0);
        assert!(w < without_entropy, "the entropy term must favour expansion");

        // Contracting reverses that.
        let contract = metropolis_weight(du, pressure, v0 - v1, n, v1, v0, kt);
        assert!(contract > du + pressure * (v0 - v1), "contraction is entropically penalised");

        // A move that lowers the energy at constant volume is always accepted.
        assert!(metropolis_weight(-1.0e-4, pressure, 0.0, n, v0, v0, kt) < 0.0);
    }

    /// Scaling must move molecules apart without deforming them: that is the
    /// difference between changing a liquid's volume and compressing its bonds.
    #[test]
    fn scaling_moves_molecules_rigidly() {
        // Two three-site molecules.
        let x: Vec<f64> = vec![
            1.0, 0.0, 0.0, 2.0, 0.0, 0.0, 1.5, 0.9, 0.0,
            8.0, 4.0, 1.0, 9.0, 4.0, 1.0, 8.5, 4.9, 1.0,
        ];
        let groups = vec![vec![0, 1, 2], vec![3, 4, 5]];
        let scale = 1.05;
        let scaled = scale_system(&x, &groups, scale);

        // Internal distances unchanged.
        for g in &groups {
            for &i in g {
                for &j in g {
                    let before = distance(&x, i, j);
                    let after = distance(&scaled, i, j);
                    assert!((before - after).abs() < 1e-12, "scaling deformed a molecule");
                }
            }
        }
        // Centres moved outward by exactly the scale factor.
        let centre = |v: &[f64], g: &[usize], k: usize| {
            g.iter().map(|&a| v[3 * a + k]).sum::<f64>() / g.len() as f64
        };
        for g in &groups {
            for k in 0..3 {
                let before = centre(&x, g, k);
                let after = centre(&scaled, g, k);
                assert!((after - scale * before).abs() < 1e-12, "a centre did not scale");
            }
        }
        // And a unit scale is the identity.
        for (a, b) in scale_system(&x, &groups, 1.0).iter().zip(&x) {
            assert!((a - b).abs() < 1e-15);
        }
    }

    /// The proposal width has to chase the acceptance rate, or the barostat
    /// either never moves or never accepts.
    #[test]
    fn the_proposal_width_tracks_the_acceptance_rate() {
        let volume = 1000.0;
        // Too few accepted: shrink.
        let shrunk = adapt_volume_scale(10.0, 1, 20, volume).unwrap();
        assert!(shrunk < 10.0);
        // Too many accepted: grow.
        let grown = adapt_volume_scale(10.0, 18, 20, volume).unwrap();
        assert!(grown > 10.0);
        // Comfortable: leave it alone.
        assert!(adapt_volume_scale(10.0, 10, 20, volume).is_none());
        // Not enough evidence yet: leave it alone.
        assert!(adapt_volume_scale(10.0, 0, 5, volume).is_none());
        // Never propose more than 30% of the volume.
        assert!(adapt_volume_scale(volume * 0.5, 20, 20, volume).unwrap() <= volume * 0.3);
    }

    /// One bar has to be one bar.
    #[test]
    fn the_pressure_unit_is_right() {
        // 1 Ha/bohr^3 is 2.9421e13 Pa = 2.9421e8 bar, so one bar is its inverse.
        let expected = 1.0 / 2.942_101_57e8;
        assert!(
            (BAR_TO_ATOMIC - expected).abs() / expected < 1e-6,
            "one bar is {BAR_TO_ATOMIC:e} atomic units, expected {expected:e}"
        );
    }

    fn distance(x: &[f64], i: usize, j: usize) -> f64 {
        let d = [x[3 * i] - x[3 * j], x[3 * i + 1] - x[3 * j + 1], x[3 * i + 2] - x[3 * j + 2]];
        (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt()
    }
}
