//! Filling bands across a weighted `k`-point mesh.
//!
//! [`crate::solver::fermi`] fills a single flat list of levels. A `k`-point
//! mesh cannot use it: each level carries its point's weight, and the chemical
//! potential is a property of the *whole* mesh, not of one point. Filling each
//! `k` separately to `nelec / 2` would pin every point to the same band count
//! and so remove the charge transfer between `k` points that makes a band
//! structure a band structure -- and would make a metal impossible to describe
//! no matter how fine the mesh.

use anyhow::{bail, Result};

/// Boltzmann's constant in hartree per kelvin, matching [`crate::solver::fermi`].
pub(super) const KB_HARTREE_PER_K: f64 = 3.166_811_563e-6;

/// One band at one `k` point.
#[derive(Debug, Clone, Copy)]
pub(super) struct Level {
    pub energy: f64,
    /// The weight of the `k` point this band belongs to.
    pub weight: f64,
}

/// The result of filling: per-level occupancies in `0..=1`, and `mu`.
pub(super) struct Filling {
    /// Per-level occupancy of one spin channel, in `0..=1`.
    pub occupancy: Vec<f64>,
    pub fermi_level: f64,
}

/// Electrons implied by a chemical potential.
///
/// Two per level for spin, times the `k`-point weight.
fn electron_count(levels: &[Level], mu: f64, kt: f64) -> f64 {
    levels
        .iter()
        .map(|level| 2.0 * level.weight * fermi_function(level.energy, mu, kt))
        .sum()
}

/// `1 / (1 + exp((e - mu) / kT))`, written to not overflow.
fn fermi_function(energy: f64, mu: f64, kt: f64) -> f64 {
    let x = (energy - mu) / kt;
    if x > 40.0 {
        0.0
    } else if x < -40.0 {
        1.0
    } else {
        1.0 / (1.0 + x.exp())
    }
}

/// Fill `levels` with `nelec` electrons at temperature `temperature_k`.
pub(super) fn fill(levels: &[Level], nelec: f64, temperature_k: f64) -> Result<Filling> {
    if levels.is_empty() {
        bail!("no bands to fill");
    }
    let capacity: f64 = levels.iter().map(|level| 2.0 * level.weight).sum();
    if nelec > capacity + 1.0e-8 {
        bail!(
            "{nelec} electrons per cell do not fit in {capacity:.3} states; \
             the basis is too small for this cell"
        );
    }

    if temperature_k <= 0.0 {
        return Ok(fill_sharp(levels, nelec));
    }

    let kt = KB_HARTREE_PER_K * temperature_k;
    let lowest = levels.iter().map(|l| l.energy).fold(f64::INFINITY, f64::min);
    let highest = levels
        .iter()
        .map(|l| l.energy)
        .fold(f64::NEG_INFINITY, f64::max);
    // The window is wide enough that the count is saturated at both ends, so
    // the bisection below always brackets a root.
    let mut low = lowest - 50.0 * kt - 1.0;
    let mut high = highest + 50.0 * kt + 1.0;
    for _ in 0..200 {
        let mu = 0.5 * (low + high);
        if electron_count(levels, mu, kt) < nelec {
            low = mu;
        } else {
            high = mu;
        }
        if (high - low).abs() < 1.0e-14 {
            break;
        }
    }
    let fermi_level = 0.5 * (low + high);
    Ok(Filling {
        occupancy: levels
            .iter()
            .map(|level| fermi_function(level.energy, fermi_level, kt))
            .collect(),
        fermi_level,
    })
}

/// Zero-temperature filling: occupy in energy order until the electrons run out.
fn fill_sharp(levels: &[Level], nelec: f64) -> Filling {
    let mut order: Vec<usize> = (0..levels.len()).collect();
    order.sort_by(|&a, &b| {
        levels[a]
            .energy
            .partial_cmp(&levels[b].energy)
            .expect("band energies are finite")
    });

    let mut occupancy = vec![0.0; levels.len()];
    let mut remaining = nelec;
    let mut fermi_level = levels[order[0]].energy;
    for (position, &index) in order.iter().enumerate() {
        if remaining <= 1.0e-12 {
            // The gap: the level is only bracketed, so take its midpoint.
            let previous = levels[order[position - 1]].energy;
            fermi_level = 0.5 * (previous + levels[index].energy);
            break;
        }
        let room = 2.0 * levels[index].weight;
        if remaining >= room {
            occupancy[index] = 1.0;
            remaining -= room;
            fermi_level = levels[index].energy;
        } else {
            // Partially filled: this level *is* the Fermi level.
            occupancy[index] = remaining / room;
            fermi_level = levels[index].energy;
            remaining = 0.0;
        }
    }
    Filling {
        occupancy,
        fermi_level,
    }
}

/// `-T S` for the given occupancies, weighted by `k`-point.
///
/// Both spin channels carry the same occupancy in a restricted treatment,
/// hence the factor of two.
pub(super) fn entropy_term(levels: &[Level], occupancy: &[f64], temperature_k: f64) -> f64 {
    if temperature_k <= 0.0 {
        return 0.0;
    }
    let mut dimensionless = 0.0;
    for (level, &f) in levels.iter().zip(occupancy) {
        let f = f.clamp(0.0, 1.0);
        let hole = 1.0 - f;
        let mut term = 0.0;
        if f > 0.0 {
            term -= f * f.ln();
        }
        if hole > 0.0 {
            term -= hole * hole.ln();
        }
        dimensionless += 2.0 * level.weight * term;
    }
    -temperature_k * KB_HARTREE_PER_K * dimensionless
}
