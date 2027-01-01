//! Confinement potentials for generating localized radial functions.
//!
//! Free-atom orbitals decay exponentially but never reach zero. Using them
//! directly would forfeit the exact sparsity that motivates numerical
//! atom-centered orbitals over Gaussians in the first place, and truncating
//! them by hand puts a discontinuity into the derivative, which contaminates
//! kinetic energy and forces.
//!
//! Adding a confining potential to the atomic Hamiltonian instead produces
//! orbitals that are *variationally* adapted to being compact: the radial
//! function goes smoothly to zero at `r_c` because the physics made it do so,
//! not because it was cut.

use anyhow::{bail, Result};

/// A spherically symmetric confining potential.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Confinement {
    /// No confinement; the free atom, bounded only by the solver's box.
    None,

    /// The smooth wall of Junquera and co-workers.
    ///
    /// ```text
    /// v(r) = 0                                        r <= r_i
    ///      = V0 exp[-(r_c - r_i)/(r - r_i)] / (r_c - r)   r_i < r < r_c
    ///      = +infinity                                 r >= r_c
    /// ```
    ///
    /// Every derivative vanishes at `r_i`, so the potential switches on
    /// without introducing a kink, and it diverges at `r_c`, which drives the
    /// orbital smoothly to zero there.
    SmoothWall {
        /// Radius at which confinement begins.
        inner_radius: f64,
        /// Radius at which the potential diverges.
        cutoff_radius: f64,
        /// Overall strength in Hartree.
        strength: f64,
    },

    /// A simple polynomial well, useful for cheap parameter scans.
    ///
    /// ```text
    /// v(r) = strength * ((r - r_i)/(r_c - r_i))^power   for r > r_i
    /// ```
    PowerWall {
        inner_radius: f64,
        cutoff_radius: f64,
        strength: f64,
        power: f64,
    },
}

impl Confinement {
    /// Validates the parameters, which the solver cannot recover from later.
    pub fn validate(&self) -> Result<()> {
        match *self {
            Self::None => Ok(()),
            Self::SmoothWall {
                inner_radius,
                cutoff_radius,
                strength,
            }
            | Self::PowerWall {
                inner_radius,
                cutoff_radius,
                strength,
                ..
            } => {
                if !(inner_radius >= 0.0) || !inner_radius.is_finite() {
                    bail!("confinement inner radius must be finite and nonnegative");
                }
                if !(cutoff_radius > inner_radius) {
                    bail!(
                        "confinement cutoff {cutoff_radius} must exceed the inner radius {inner_radius}"
                    );
                }
                if !(strength > 0.0) || !strength.is_finite() {
                    bail!("confinement strength must be finite and positive");
                }
                Ok(())
            }
        }
    }

    /// The outermost radius at which the orbital can still be nonzero.
    pub fn cutoff_radius(&self) -> Option<f64> {
        match *self {
            Self::None => None,
            Self::SmoothWall { cutoff_radius, .. } | Self::PowerWall { cutoff_radius, .. } => {
                Some(cutoff_radius)
            }
        }
    }

    /// Value of the confining potential at one radius.
    ///
    /// Beyond the cutoff a large finite value is returned rather than an
    /// infinity, because the solver must be able to evaluate `g(r)` there
    /// without producing a `NaN`. It is large enough to hold the orbital to
    /// zero and small enough to keep the recurrence finite.
    pub fn value(&self, r: f64) -> f64 {
        match *self {
            Self::None => 0.0,
            Self::SmoothWall {
                inner_radius,
                cutoff_radius,
                strength,
            } => {
                if r <= inner_radius {
                    0.0
                } else if r >= cutoff_radius {
                    WALL_CEILING
                } else {
                    let numerator = -(cutoff_radius - inner_radius) / (r - inner_radius);
                    let value = strength * numerator.exp() / (cutoff_radius - r);
                    value.min(WALL_CEILING)
                }
            }
            Self::PowerWall {
                inner_radius,
                cutoff_radius,
                strength,
                power,
            } => {
                if r <= inner_radius {
                    0.0
                } else if r >= cutoff_radius {
                    WALL_CEILING
                } else {
                    let scaled = (r - inner_radius) / (cutoff_radius - inner_radius);
                    (strength * scaled.powf(power)).min(WALL_CEILING)
                }
            }
        }
    }

    /// Samples the potential on a radial mesh.
    pub fn sample(&self, radii: &[f64]) -> Vec<f64> {
        radii.iter().map(|&r| self.value(r)).collect()
    }
}

/// Finite stand-in for the infinite wall, in Hartree.
///
/// Large compared with any valence eigenvalue, small enough that
/// `2 r² v` stays far from overflow on a mesh of tens of bohr.
const WALL_CEILING: f64 = 1.0e6;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn no_confinement_is_identically_zero() {
        let confinement = Confinement::None;
        assert!(confinement.validate().is_ok());
        assert_eq!(confinement.cutoff_radius(), None);
        for r in [0.001, 1.0, 50.0] {
            assert_eq!(confinement.value(r), 0.0);
        }
    }

    #[test]
    fn the_smooth_wall_is_flat_inside_and_rises_to_the_cutoff() {
        let confinement = Confinement::SmoothWall {
            inner_radius: 3.0,
            cutoff_radius: 6.0,
            strength: 20.0,
        };
        confinement.validate().unwrap();

        for r in [0.01, 1.0, 2.9, 3.0] {
            assert_eq!(confinement.value(r), 0.0, "not flat at r={r}");
        }
        let mut previous = 0.0;
        for step in 1..200 {
            let r = 3.0 + 3.0 * step as f64 / 200.0;
            let value = confinement.value(r);
            assert!(value >= previous - 1.0e-12, "not monotone at r={r}");
            previous = value;
        }
        assert_eq!(confinement.value(6.0), WALL_CEILING);
        assert_eq!(confinement.value(20.0), WALL_CEILING);
    }

    #[test]
    fn the_smooth_wall_switches_on_without_a_kink() {
        // Every derivative vanishes at the inner radius, so a finite
        // difference just outside it must still be tiny.
        let confinement = Confinement::SmoothWall {
            inner_radius: 2.0,
            cutoff_radius: 8.0,
            strength: 10.0,
        };
        let step = 1.0e-6;
        let slope = (confinement.value(2.0 + step) - confinement.value(2.0)) / step;
        assert!(slope.abs() < 1.0e-6, "kink at the switch-on: slope {slope}");
    }

    #[test]
    fn every_sampled_value_is_finite() {
        let radii: Vec<f64> = (1..=500).map(|i| i as f64 * 0.05).collect();
        for confinement in [
            Confinement::SmoothWall {
                inner_radius: 1.0,
                cutoff_radius: 5.0,
                strength: 50.0,
            },
            Confinement::PowerWall {
                inner_radius: 1.0,
                cutoff_radius: 5.0,
                strength: 50.0,
                power: 2.0,
            },
        ] {
            for value in confinement.sample(&radii) {
                assert!(value.is_finite(), "non-finite confinement value");
                assert!(value >= 0.0);
            }
        }
    }

    #[test]
    fn rejects_inconsistent_parameters() {
        assert!(Confinement::SmoothWall {
            inner_radius: 5.0,
            cutoff_radius: 3.0,
            strength: 1.0
        }
        .validate()
        .is_err());
        assert!(Confinement::SmoothWall {
            inner_radius: 1.0,
            cutoff_radius: 3.0,
            strength: 0.0
        }
        .validate()
        .is_err());
        assert!(Confinement::SmoothWall {
            inner_radius: -1.0,
            cutoff_radius: 3.0,
            strength: 1.0
        }
        .validate()
        .is_err());
    }
}
