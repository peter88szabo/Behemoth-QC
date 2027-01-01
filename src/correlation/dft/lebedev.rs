//! Public angular-grid API for numerical integration on a sphere.
//!
//! The quadrature follows V. I. Lebedev and D. N. Laikov,
//! A quadrature formula for the sphere of the 131st algebraic order of
//! accuracy, Doklady Mathematics 59, 477-481 (1999).
//!
//! Each rule is invariant under the full octahedral group. The stored rule
//! coefficients describe symmetry orbits rather than individual points.

use std::error::Error;
use std::f64::consts::PI;
use std::fmt::{Display, Formatter};

use super::lebedev_orbits::expand_orbit;
use super::lebedev_rules::{rule_for_point_count, RuleSpec};

/// Supported algebraic exactness and point-count pairs.
///
/// Algebraic exactness means that every Cartesian polynomial restricted to
/// the unit sphere is integrated exactly through the listed total degree,
/// subject only to floating-point roundoff.
pub const SUPPORTED_LEBEDEV_RULES: &[(usize, usize)] = &[
    (3, 6),
    (5, 14),
    (7, 26),
    (9, 38),
    (11, 50),
    (13, 74),
    (15, 86),
    (17, 110),
    (19, 146),
    (21, 170),
    (23, 194),
    (25, 230),
    (27, 266),
    (29, 302),
    (31, 350),
    (35, 434),
    (41, 590),
    (47, 770),
    (53, 974),
    (59, 1202),
    (65, 1454),
    (71, 1730),
    (77, 2030),
    (83, 2354),
    (89, 2702),
    (95, 3074),
    (101, 3470),
    (107, 3890),
    (113, 4334),
    (119, 4802),
    (125, 5294),
    (131, 5810),
];

/// Convention used for angular quadrature weights.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LebedevWeightNormalization {
    /// Weights sum to one and therefore represent an angular average.
    Unit,
    /// Weights sum to four pi and directly represent solid-angle integration.
    SolidAngle,
}

impl LebedevWeightNormalization {
    #[inline]
    fn scale(self) -> f64 {
        match self {
            Self::Unit => 1.0,
            Self::SolidAngle => 4.0 * PI,
        }
    }
}

/// One angular quadrature point on the unit sphere.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LebedevPoint {
    /// Cartesian unit vector giving the angular direction.
    pub direction: [f64; 3],
    /// Angular quadrature weight in the selected normalization.
    pub weight: f64,
}

impl LebedevPoint {
    /// Maps this angular direction to a sphere centered at the supplied point.
    #[inline]
    pub fn at_radius(self, center: [f64; 3], radius: f64) -> [f64; 3] {
        [
            center[0] + radius * self.direction[0],
            center[1] + radius * self.direction[1],
            center[2] + radius * self.direction[2],
        ]
    }
}

/// A complete Lebedev angular quadrature rule.
#[derive(Debug, Clone)]
pub struct LebedevGrid {
    algebraic_exactness: usize,
    normalization: LebedevWeightNormalization,
    points: Vec<LebedevPoint>,
}

impl LebedevGrid {
    /// Constructs an exact supported rule by its number of angular points.
    pub fn from_point_count(
        point_count: usize,
        normalization: LebedevWeightNormalization,
    ) -> Result<Self, LebedevGridError> {
        let rule = rule_for_point_count(point_count)
            .ok_or(LebedevGridError::UnsupportedPointCount(point_count))?;
        Self::from_rule(rule, normalization)
    }

    /// Selects the smallest supported rule meeting a requested exactness.
    pub fn for_exactness(
        minimum_exactness: usize,
        normalization: LebedevWeightNormalization,
    ) -> Result<Self, LebedevGridError> {
        let (_, point_count) = SUPPORTED_LEBEDEV_RULES
            .iter()
            .copied()
            .find(|(exactness, _)| *exactness >= minimum_exactness)
            .ok_or(LebedevGridError::ExactnessTooHigh {
                requested: minimum_exactness,
                maximum: SUPPORTED_LEBEDEV_RULES
                    .last()
                    .expect("the supported Lebedev rule table is nonempty")
                    .0,
            })?;
        Self::from_point_count(point_count, normalization)
    }

    fn from_rule(
        rule: &'static RuleSpec,
        normalization: LebedevWeightNormalization,
    ) -> Result<Self, LebedevGridError> {
        let mut points = Vec::with_capacity(rule.point_count);
        let weight_scale = normalization.scale();
        for orbit in rule.orbits {
            expand_orbit(*orbit, weight_scale, &mut points)?;
        }

        if points.len() != rule.point_count {
            return Err(LebedevGridError::InternalPointCountMismatch {
                expected: rule.point_count,
                generated: points.len(),
            });
        }

        Ok(Self {
            algebraic_exactness: rule.algebraic_exactness,
            normalization,
            points,
        })
    }

    /// Algebraic degree through which the angular rule is exact.
    #[inline]
    pub fn algebraic_exactness(&self) -> usize {
        self.algebraic_exactness
    }

    /// Weight convention used by this grid.
    #[inline]
    pub fn normalization(&self) -> LebedevWeightNormalization {
        self.normalization
    }

    /// Number of angular points in this grid.
    #[inline]
    pub fn len(&self) -> usize {
        self.points.len()
    }

    /// True only for an empty grid. Supported rules are never empty.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.points.is_empty()
    }

    /// Read-only access to contiguous point storage.
    #[inline]
    pub fn points(&self) -> &[LebedevPoint] {
        &self.points
    }

    /// Consumes the grid and returns its contiguous point storage.
    #[inline]
    pub fn into_points(self) -> Vec<LebedevPoint> {
        self.points
    }

    /// Sum of all angular weights, useful for diagnostics and tests.
    pub fn weight_sum(&self) -> f64 {
        self.points.iter().map(|point| point.weight).sum()
    }
}

/// Errors detected while selecting or expanding a Lebedev rule.
#[derive(Debug, Clone, PartialEq)]
pub enum LebedevGridError {
    UnsupportedPointCount(usize),
    ExactnessTooHigh { requested: usize, maximum: usize },
    InvalidOrbitParameters { orbit: u8, a: f64, b: f64 },
    InternalPointCountMismatch { expected: usize, generated: usize },
}

impl Display for LebedevGridError {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::UnsupportedPointCount(point_count) => {
                write!(formatter, "unsupported Lebedev point count: {point_count}")
            }
            Self::ExactnessTooHigh { requested, maximum } => write!(
                formatter,
                "requested Lebedev exactness {requested} exceeds supported maximum {maximum}"
            ),
            Self::InvalidOrbitParameters { orbit, a, b } => write!(
                formatter,
                "invalid parameters for Lebedev orbit {orbit}: a={a}, b={b}"
            ),
            Self::InternalPointCountMismatch {
                expected,
                generated,
            } => write!(
                formatter,
                "Lebedev rule expected {expected} points but generated {generated}"
            ),
        }
    }
}

impl Error for LebedevGridError {}
