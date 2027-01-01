//! Expansion of compact octahedral symmetry orbits.
//!
//! The six orbit families cover axes, edge centers, cube corners, two-equal
//! coordinates, one zero coordinate, and fully general unit directions.

use super::lebedev::{LebedevGridError, LebedevPoint};

/// Compact description of one full octahedral orbit.
#[derive(Debug, Clone, Copy)]
pub(super) struct OrbitSpec {
    pub kind: u8,
    pub a: f64,
    pub b: f64,
    pub weight: f64,
}

impl OrbitSpec {
    pub const fn new(kind: u8, a: f64, b: f64, weight: f64) -> Self {
        Self { kind, a, b, weight }
    }
}

/// Expands one descriptor into unique signed coordinate permutations.
pub(super) fn expand_orbit(
    orbit: OrbitSpec,
    weight_scale: f64,
    output: &mut Vec<LebedevPoint>,
) -> Result<(), LebedevGridError> {
    let base = orbit_base(orbit)?;
    let permutations = [
        [base[0], base[1], base[2]],
        [base[0], base[2], base[1]],
        [base[1], base[0], base[2]],
        [base[1], base[2], base[0]],
        [base[2], base[0], base[1]],
        [base[2], base[1], base[0]],
    ];

    let orbit_start = output.len();
    for permutation in permutations {
        for signs in 0_u8..8 {
            let mut direction = permutation;
            for axis in 0..3 {
                if direction[axis] == 0.0 {
                    direction[axis] = 0.0;
                } else if signs & (1 << axis) != 0 {
                    direction[axis] = -direction[axis];
                }
            }
            if output[orbit_start..]
                .iter()
                .any(|point| point.direction == direction)
            {
                continue;
            }
            output.push(LebedevPoint {
                direction,
                weight: orbit.weight * weight_scale,
            });
        }
    }
    Ok(())
}

fn orbit_base(orbit: OrbitSpec) -> Result<[f64; 3], LebedevGridError> {
    let base = match orbit.kind {
        1 => [1.0, 0.0, 0.0],
        2 => {
            let a = 1.0 / 2.0_f64.sqrt();
            [0.0, a, a]
        }
        3 => {
            let a = 1.0 / 3.0_f64.sqrt();
            [a, a, a]
        }
        4 => [
            orbit.a,
            orbit.a,
            checked_sqrt(1.0 - 2.0 * orbit.a * orbit.a, orbit)?,
        ],
        5 => [orbit.a, checked_sqrt(1.0 - orbit.a * orbit.a, orbit)?, 0.0],
        6 => [
            orbit.a,
            orbit.b,
            checked_sqrt(1.0 - orbit.a * orbit.a - orbit.b * orbit.b, orbit)?,
        ],
        _ => return Err(invalid_orbit(orbit)),
    };
    Ok(base)
}

#[inline]
fn checked_sqrt(value: f64, orbit: OrbitSpec) -> Result<f64, LebedevGridError> {
    if value < -64.0 * f64::EPSILON || !value.is_finite() {
        return Err(invalid_orbit(orbit));
    }
    Ok(value.max(0.0).sqrt())
}

#[inline]
fn invalid_orbit(orbit: OrbitSpec) -> LebedevGridError {
    LebedevGridError::InvalidOrbitParameters {
        orbit: orbit.kind,
        a: orbit.a,
        b: orbit.b,
    }
}
