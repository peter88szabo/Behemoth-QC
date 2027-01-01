//! Three-centre nuclear attraction, by atom-centred numerical quadrature.
//!
//! When the attracting nucleus sits on one of the two orbital centres, the
//! `1/r` operator simply lowers a radial power and the integral collapses onto
//! an overlap; that is [`super::nuclear`]. When it sits on a **third** centre,
//! no such reduction exists — the integrand has three distinct exponential
//! centres and one Coulomb singularity, and elliptic coordinates no longer
//! separate it.
//!
//! # Why quadrature rather than a single-centre expansion
//!
//! The classical analytic route re-expands both orbitals about the attracting
//! nucleus using Loewdin alpha functions. That is the machinery this module's
//! neighbours deliberately avoid: it converges slowly (Fernandez Rico 1988
//! reports needing 10 000 terms for ten figures on the simplest nontrivial
//! case) and it is the route whose catastrophic cancellation Jones documented
//! at `10^53 - 10^53`.
//!
//! Atom-centred numerical quadrature is what production Slater-basis codes
//! actually do — it is the method of Baerends, Ellis and Ros (1973) that ADF is
//! built on, and te Velde *et al.* (2001) describe it as still central to the
//! program. Behemoth already carries a validated implementation of exactly that
//! grid in [`crate::integrals::nao_engine::grid`]: Mura-Knowles radial shells,
//! Lebedev angular rules, and a smoothed Stratmann-Scuseria-Frisch partition of
//! unity. This module reuses it rather than adding a second grid.
//!
//! # Why the Coulomb singularity is harmless
//!
//! The grid places a radial shell structure on every centre, including the
//! attracting one. Near that centre the quadrature weight carries the spherical
//! Jacobian `r^2`, so the `1/r` integrand contributes `r^2 * (1/r) = r` — it
//! vanishes rather than diverging. This is the same reason Becke-partitioned
//! grids handle nuclear attraction in molecular DFT, and it is why the
//! attracting centre must be included among the grid centres even when no basis
//! function sits on it.
//!
//! # Accuracy
//!
//! Controlled by the grid, not by a series truncation, and therefore tunable in
//! a single obvious place. Measured against the analytic two-centre reduction
//! (obtained by moving the third centre onto one of the first two, the only
//! configuration where an exact answer exists), the relative error is
//!
//! ```text
//! radial / Lebedev   points     1s|1s      2p|2p      time
//!      70 / 23        24 k     1.9e-6     4.7e-5     0.27 s
//!      90 / 29        49 k     3.2e-7     3.7e-6     0.45 s
//!     120 / 35        93 k     5.6e-8     9.8e-7     1.10 s   <- default
//!     160 / 41       169 k     4.6e-9     1.2e-7     2.06 s
//!     200 / 47       275 k     3.4e-9     3.6e-8     3.09 s
//! ```
//!
//! So the default delivers roughly six to seven figures, and the error falls
//! smoothly with grid size — the mark of a quadrature that has converged rather
//! than one that happens to agree. Distributions with more angular structure
//! (the `2p|2p` column) cost about an order of magnitude in accuracy relative
//! to `s`-type ones at the same grid.

use std::time::Instant;

use anyhow::Result;

use super::harmonics::evaluate_primitive;
use super::primitive::SlaterPrimitive;
use crate::integrals::nao_engine::grid::molecular_grid::{NaoGrid, NaoGridOptions};

/// Distance below which two grid centres are treated as the same centre.
const COINCIDENT_TOLERANCE: f64 = 1.0e-10;

/// Radius below which a point is treated as sitting on the attracting nucleus.
///
/// Such a point contributes `weight * value / r`, which the `r^2` in the weight
/// already sends to zero; skipping it avoids dividing by a denormal.
const COULOMB_SINGULARITY_TOLERANCE: f64 = 1.0e-12;

/// Relative magnitude at which a Slater function is taken to have decayed.
///
/// `exp(-zeta r) r^(n-1)` falls below this of its maximum by
/// `r = DECAY_EXPONENT_RANGE / zeta`, which sets how far the grid must reach.
const DECAY_EXPONENT_RANGE: f64 = 40.0;

/// One three-centre nuclear-attraction evaluation, with its cost.
///
/// The timing is carried on the result rather than logged, so a caller
/// assembling a matrix can report where the time went without re-instrumenting.
#[derive(Debug, Clone)]
pub struct ThreeCentreResult {
    /// The integral in hartree, already carrying the attractive sign.
    pub value: f64,
    /// Number of quadrature points actually used.
    pub grid_points: usize,
    /// Wall time spent building the grid.
    pub grid_build_seconds: f64,
    /// Wall time spent accumulating the integrand.
    pub accumulation_seconds: f64,
}

/// Grid resolution for three-centre integration.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ThreeCentreGrid {
    /// Radial shells per centre.
    pub radial_shells: usize,
    /// Angular rule exactness (a Lebedev degree).
    pub angular_exactness: usize,
}

impl Default for ThreeCentreGrid {
    /// A deliberately generous default.
    ///
    /// Three-centre integrals are the expensive minority in a one-electron
    /// build, so accuracy is worth more here than speed; a caller that needs
    /// the cheaper setting can say so explicitly.
    fn default() -> Self {
        Self {
            radial_shells: 120,
            angular_exactness: 35,
        }
    }
}

/// `<a| -Z_C / |r - C| |b>` with the attracting nucleus on a third centre.
///
/// `a` and `b` are primitives whose centres are `position_a` and `position_b`;
/// `position_c` carries a nucleus of charge `nuclear_charge` (given positive —
/// the attractive sign is applied here). `atomic_numbers` sizes the radial
/// grids and should be the real atomic numbers of the three centres.
///
/// All positions are in bohr and the result is in hartree.
///
/// This routine does not require the third centre to be distinct: if it
/// coincides with A or B the quadrature still converges to the right answer,
/// and the tests exploit exactly that to check it against the analytic
/// reduction. For production use with a coincident centre, prefer the exact
/// [`super::nuclear`] routines.
pub fn nuclear_attraction_three_centre(
    a: &SlaterPrimitive,
    position_a: [f64; 3],
    b: &SlaterPrimitive,
    position_b: [f64; 3],
    position_c: [f64; 3],
    nuclear_charge: f64,
    atomic_numbers: [u32; 3],
    resolution: ThreeCentreGrid,
) -> Result<ThreeCentreResult> {
    let build_start = Instant::now();

    // Distinct grid centres only: a repeated centre would double-count the
    // partition of unity.
    let mut centers: Vec<[f64; 3]> = Vec::with_capacity(3);
    let mut numbers: Vec<u32> = Vec::with_capacity(3);
    for (position, number) in [
        (position_a, atomic_numbers[0]),
        (position_b, atomic_numbers[1]),
        (position_c, atomic_numbers[2]),
    ] {
        let duplicate = centers.iter().any(|existing| {
            let dx = existing[0] - position[0];
            let dy = existing[1] - position[1];
            let dz = existing[2] - position[2];
            (dx * dx + dy * dy + dz * dz).sqrt() < COINCIDENT_TOLERANCE
        });
        if !duplicate {
            centers.push(position);
            numbers.push(number.max(1));
        }
    }

    // The grid must reach out to where both Slater functions have decayed.
    let reach = DECAY_EXPONENT_RANGE / a.zeta.min(b.zeta);
    let options = NaoGridOptions {
        radial_shells: resolution.radial_shells,
        angular_exactness: resolution.angular_exactness,
        ..NaoGridOptions::default()
    }
    .covering([reach]);

    let grid = NaoGrid::build(&centers, &numbers, &options)?;
    let grid_build_seconds = build_start.elapsed().as_secs_f64();

    let accumulate_start = Instant::now();
    let points = grid.points();
    let weights = grid.weights();
    let mut total = 0.0;
    for (point, &weight) in points.iter().zip(weights.iter()) {
        if weight == 0.0 {
            continue;
        }
        let to_c = [
            point[0] - position_c[0],
            point[1] - position_c[1],
            point[2] - position_c[2],
        ];
        let distance_c = (to_c[0] * to_c[0] + to_c[1] * to_c[1] + to_c[2] * to_c[2]).sqrt();
        if distance_c < COULOMB_SINGULARITY_TOLERANCE {
            continue;
        }
        let offset_a = [
            point[0] - position_a[0],
            point[1] - position_a[1],
            point[2] - position_a[2],
        ];
        let offset_b = [
            point[0] - position_b[0],
            point[1] - position_b[1],
            point[2] - position_b[2],
        ];
        let value_a = evaluate_primitive(a, offset_a);
        if value_a == 0.0 {
            continue;
        }
        let value_b = evaluate_primitive(b, offset_b);
        total += weight * value_a * value_b / distance_c;
    }

    Ok(ThreeCentreResult {
        value: -nuclear_charge * total,
        grid_points: points.len(),
        grid_build_seconds,
        accumulation_seconds: accumulate_start.elapsed().as_secs_f64(),
    })
}
