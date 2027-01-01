//! Named SCF convergence tiers.
//!
//! Setting an energy, density, and orbital-gradient threshold individually is
//! error prone, because the three have to stay consistent with each other: a
//! tight energy threshold combined with a loose stationarity threshold stops
//! the iteration at a point where the energy is converged but the density is
//! not, which silently costs analytic-gradient precision.
//!
//! A tier fixes all three together, plus an iteration budget that is large
//! enough for the requested tightness. Individual thresholds may still be
//! overridden afterwards; the tier only supplies the starting point.
//!
//! [`ScfConvergenceTier::Standard`] reproduces the historical Behemoth
//! defaults exactly, so selecting it changes nothing.

use std::fmt;

use anyhow::{bail, Result};

/// Named set of SCF convergence thresholds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum ScfConvergenceTier {
    /// Crude screening only. Energies are not converged to chemical accuracy
    /// and no gradient, frequency, or property result should be taken from it.
    Reckless,

    /// Fast and loose. Suitable for a geometry pre-optimization far from the
    /// minimum, where each step is going to be discarded anyway.
    Sloppy,

    /// Relaxed but usable. Reasonable for molecular dynamics, where the
    /// trajectory tolerates a small force error and speed matters more.
    Chill,

    /// The default. Reproduces the historical Behemoth thresholds and is the
    /// tightness every validated energy and analytic gradient was measured at.
    #[default]
    Standard,

    /// One decade tighter than [`Self::Standard`] throughout. A sensible
    /// choice for numerical Hessians and finite-difference properties, where
    /// the differencing amplifies SCF noise.
    Fussy,

    /// Two decades tighter than [`Self::Standard`]. For finite-difference
    /// reference data and for cross-program comparisons at the last digit.
    TightAss,

    /// As tight as the double-precision Fock build supports. Expect the
    /// iteration to spend its final cycles at the noise floor.
    Paranoid,
}

/// Thresholds supplied by one tier.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ScfConvergenceThresholds {
    /// Required absolute change in the total energy, in Hartree.
    pub energy_tolerance: f64,
    /// Required root mean square change in the AO density matrix.
    pub density_tolerance: f64,
    /// Required root mean square orbital gradient in the orthonormal basis.
    pub orbital_gradient_tolerance: f64,
    /// Iteration budget matched to the requested tightness.
    pub max_iterations: usize,
}

impl ScfConvergenceTier {
    /// Lowercase name accepted on the command line and in an input file.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Reckless => "recklessscf",
            Self::Sloppy => "sloppyscf",
            Self::Chill => "chillscf",
            Self::Standard => "standardscf",
            Self::Fussy => "fussyscf",
            Self::TightAss => "tightassscf",
            Self::Paranoid => "paranoidscf",
        }
    }

    /// Name as printed in a calculation header.
    pub const fn display_name(self) -> &'static str {
        match self {
            Self::Reckless => "RecklessSCF",
            Self::Sloppy => "SloppySCF",
            Self::Chill => "ChillSCF",
            Self::Standard => "StandardSCF",
            Self::Fussy => "FussySCF",
            Self::TightAss => "TightAssSCF",
            Self::Paranoid => "ParanoidSCF",
        }
    }

    /// One-line statement of what the tier is for.
    pub const fn purpose(self) -> &'static str {
        match self {
            Self::Reckless => "screening only; not converged to chemical accuracy",
            Self::Sloppy => "pre-optimization steps that will be discarded",
            Self::Chill => "molecular dynamics and other force-tolerant work",
            Self::Standard => "default; every validated energy and gradient",
            Self::Fussy => "numerical Hessians and finite-difference properties",
            Self::TightAss => "finite-difference references and last-digit comparisons",
            Self::Paranoid => "the double-precision noise floor",
        }
    }

    /// Thresholds carried by the tier.
    pub const fn thresholds(self) -> ScfConvergenceThresholds {
        match self {
            Self::Reckless => ScfConvergenceThresholds {
                energy_tolerance: 1.0e-5,
                density_tolerance: 1.0e-3,
                orbital_gradient_tolerance: 1.0e-4,
                max_iterations: 50,
            },
            Self::Sloppy => ScfConvergenceThresholds {
                energy_tolerance: 1.0e-6,
                density_tolerance: 1.0e-5,
                orbital_gradient_tolerance: 1.0e-6,
                max_iterations: 75,
            },
            Self::Chill => ScfConvergenceThresholds {
                energy_tolerance: 1.0e-8,
                density_tolerance: 1.0e-6,
                orbital_gradient_tolerance: 1.0e-7,
                max_iterations: 100,
            },
            Self::Standard => ScfConvergenceThresholds {
                energy_tolerance: 1.0e-10,
                density_tolerance: 1.0e-8,
                orbital_gradient_tolerance: 1.0e-9,
                max_iterations: 100,
            },
            Self::Fussy => ScfConvergenceThresholds {
                energy_tolerance: 1.0e-11,
                density_tolerance: 1.0e-9,
                orbital_gradient_tolerance: 1.0e-10,
                max_iterations: 150,
            },
            Self::TightAss => ScfConvergenceThresholds {
                energy_tolerance: 1.0e-12,
                density_tolerance: 1.0e-10,
                orbital_gradient_tolerance: 1.0e-11,
                max_iterations: 200,
            },
            Self::Paranoid => ScfConvergenceThresholds {
                energy_tolerance: 1.0e-13,
                density_tolerance: 1.0e-11,
                orbital_gradient_tolerance: 1.0e-12,
                max_iterations: 300,
            },
        }
    }

    /// Every tier, loosest first, for catalog output and documentation.
    pub const ALL: [Self; 7] = [
        Self::Reckless,
        Self::Sloppy,
        Self::Chill,
        Self::Standard,
        Self::Fussy,
        Self::TightAss,
        Self::Paranoid,
    ];

    /// Parses a tier name, with or without the trailing `scf`.
    pub fn parse(value: &str) -> Result<Self> {
        let normalized = value
            .trim()
            .to_ascii_lowercase()
            .replace(['-', '_', ' '], "");
        let normalized = normalized.strip_suffix("scf").unwrap_or(&normalized);
        match normalized {
            "reckless" => Ok(Self::Reckless),
            "sloppy" => Ok(Self::Sloppy),
            "chill" => Ok(Self::Chill),
            "standard" | "normal" | "default" => Ok(Self::Standard),
            "fussy" => Ok(Self::Fussy),
            "tightass" | "tight" => Ok(Self::TightAss),
            "paranoid" => Ok(Self::Paranoid),
            other => bail!(
                "unknown SCF convergence tier '{other}'; expected one of {}",
                Self::ALL
                    .iter()
                    .map(|tier| tier.display_name())
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
        }
    }
}

impl fmt::Display for ScfConvergenceTier {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.display_name())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn standard_reproduces_the_historical_defaults() {
        let thresholds = ScfConvergenceTier::Standard.thresholds();
        assert_eq!(thresholds.energy_tolerance, 1.0e-10);
        assert_eq!(thresholds.density_tolerance, 1.0e-8);
        assert_eq!(thresholds.orbital_gradient_tolerance, 1.0e-9);
        assert_eq!(thresholds.max_iterations, 100);
    }

    #[test]
    fn standard_is_the_default_tier() {
        assert_eq!(ScfConvergenceTier::default(), ScfConvergenceTier::Standard);
    }

    #[test]
    fn every_tier_is_strictly_tighter_than_the_previous_one() {
        for pair in ScfConvergenceTier::ALL.windows(2) {
            let looser = pair[0].thresholds();
            let tighter = pair[1].thresholds();
            assert!(
                tighter.energy_tolerance < looser.energy_tolerance,
                "{} energy is not tighter than {}",
                pair[1],
                pair[0]
            );
            assert!(tighter.density_tolerance < looser.density_tolerance);
            assert!(tighter.orbital_gradient_tolerance < looser.orbital_gradient_tolerance);
            assert!(tighter.max_iterations >= looser.max_iterations);
        }
    }

    #[test]
    fn names_round_trip_through_the_parser() {
        for tier in ScfConvergenceTier::ALL {
            assert_eq!(ScfConvergenceTier::parse(tier.name()).unwrap(), tier);
            assert_eq!(
                ScfConvergenceTier::parse(tier.display_name()).unwrap(),
                tier
            );
        }
    }

    #[test]
    fn parser_accepts_spelling_variants_and_rejects_nonsense() {
        assert_eq!(
            ScfConvergenceTier::parse("Tight-Ass_SCF").unwrap(),
            ScfConvergenceTier::TightAss
        );
        assert_eq!(
            ScfConvergenceTier::parse("chill").unwrap(),
            ScfConvergenceTier::Chill
        );
        assert!(ScfConvergenceTier::parse("verytight").is_err());
    }
}
