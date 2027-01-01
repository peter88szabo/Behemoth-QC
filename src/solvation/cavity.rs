//! The cavity surface: where the apparent surface charges live.
//!
//! Each atom carries a sphere of its (scaled) radius. Every sphere is covered
//! with a Lebedev angular grid, each point standing for a tessera whose area
//! is the sphere's area times the point's normalised quadrature weight. A
//! point lying inside any *other* atom's sphere is buried in the solute and
//! is dropped, which leaves the union surface: the envelope of the spheres.
//!
//! This is the discretisation the original COSMO paper describes -- a
//! "basic grid of points on the unit sphere" projected onto each atom's
//! sphere with "those lying within the sphere of any other atom excluded".
//! [`Cavity::build`] does exactly that, and it is fine for a single-point
//! energy.
//!
//! It is useless for a gradient, though, because a tessera appears or
//! vanishes discontinuously as atoms move and the energy steps with it.
//! [`Cavity::build_smooth`] grades the burial instead: every tessera carries
//! a weight in `[0, 1]` from [`super::switching`], its area is scaled by that
//! weight, and the derivative of the weight with respect to every atom that
//! influences it is recorded alongside. That is what makes a geometry
//! optimisation or a dynamics run in solvent possible.

use anyhow::{ensure, Result};

use crate::correlation::dft::{LebedevGrid, LebedevWeightNormalization};

/// Below this weight a tessera is dropped; see [`Cavity::build_smooth`].
const WEIGHT_FLOOR: f64 = 1.0e-10;

/// One surface element.
#[derive(Clone, Debug, PartialEq)]
pub struct Tessera {
    /// Representative point, bohr.
    pub position: [f64; 3],
    /// Area, bohr^2. Already scaled by [`Self::weight`] when the cavity was
    /// built smoothly, so every consumer sees one area and needs to know
    /// nothing about switching.
    pub area: f64,
    /// Which atom's sphere it lies on, and so which atom it moves with.
    pub atom: usize,
    /// Burial weight in `[0, 1]`; exactly one for a hard-cut cavity.
    pub weight: f64,
    /// `d(weight) / d(R_B)` for each atom `B` that this tessera's weight
    /// depends on, as `(B, [dx, dy, dz])`.
    ///
    /// Sparse because only the handful of spheres whose switching shell the
    /// tessera currently sits in contribute anything; for most tesserae the
    /// list is empty, which is what keeps the gradient cheap.
    pub weight_gradient: Vec<(usize, [f64; 3])>,
}

#[derive(Clone, Debug)]
pub struct Cavity {
    pub tesserae: Vec<Tessera>,
    /// Sphere radii actually used, bohr, one per atom.
    pub radii: Vec<f64>,
    /// Unscaled area of one tessera of each atom's sphere, bohr^2, so a
    /// consumer can recover the weight-free area.
    pub base_area: Vec<f64>,
    /// Switching width used, as a fraction of each radius. Zero for a
    /// hard-cut cavity.
    pub switching_width: f64,
}

impl Cavity {
    /// Builds the union-of-spheres surface. `centres` and `radii` are in bohr;
    /// `points_per_sphere` must be a supported Lebedev point count.
    pub fn build(centres: &[[f64; 3]], radii: &[f64], points_per_sphere: usize) -> Result<Self> {
        ensure!(centres.len() == radii.len(), "one radius per centre is required");
        ensure!(!centres.is_empty(), "a cavity needs at least one sphere");
        let grid = LebedevGrid::from_point_count(points_per_sphere, LebedevWeightNormalization::Unit)
            .map_err(|e| anyhow::anyhow!("cavity angular grid: {e:?}"))?;
        let mut tesserae = Vec::new();
        for (atom, (&centre, &radius)) in centres.iter().zip(radii).enumerate() {
            ensure!(radius > 0.0, "atom {atom} has a non-positive cavity radius");
            let sphere_area = 4.0 * std::f64::consts::PI * radius * radius;
            for point in grid.points() {
                let position = point.at_radius(centre, radius);
                let buried = centres.iter().zip(radii).enumerate().any(|(other, (&c, &r))| {
                    if other == atom {
                        return false;
                    }
                    let d = [position[0] - c[0], position[1] - c[1], position[2] - c[2]];
                    d[0] * d[0] + d[1] * d[1] + d[2] * d[2] < r * r
                });
                if buried {
                    continue;
                }
                tesserae.push(Tessera {
                    position,
                    area: sphere_area * point.weight,
                    atom,
                    weight: 1.0,
                    weight_gradient: Vec::new(),
                });
            }
        }
        ensure!(!tesserae.is_empty(), "every cavity point is buried; the radii are inconsistent");
        Ok(Self {
            tesserae,
            radii: radii.to_vec(),
            base_area: Vec::new(),
            switching_width: 0.0,
        })
    }

    /// The same surface with burial graded rather than cut, which is what a
    /// gradient needs.
    ///
    /// A tessera's weight is the product over every other sphere of the
    /// switching function, so it is one where the point is clear of all of
    /// them and zero where any one buries it. Tesserae whose weight has
    /// fallen below `WEIGHT_FLOOR` are dropped: their area, and so their
    /// charge, is already negligible, and keeping them would drive the
    /// conductor matrix's diagonal to infinity as the area went to zero.
    /// Dropping them is smooth to that tolerance precisely because the weight
    /// *and* its derivative are both vanishing there.
    pub fn build_smooth(
        centres: &[[f64; 3]],
        radii: &[f64],
        points_per_sphere: usize,
        switching_width: f64,
    ) -> Result<Self> {
        ensure!(centres.len() == radii.len(), "one radius per centre is required");
        ensure!(!centres.is_empty(), "a cavity needs at least one sphere");
        ensure!(
            switching_width > 0.0 && switching_width < 1.0,
            "the switching width is a fraction of a radius and must lie in (0, 1), got {switching_width}"
        );
        let grid = LebedevGrid::from_point_count(points_per_sphere, LebedevWeightNormalization::Unit)
            .map_err(|e| anyhow::anyhow!("cavity angular grid: {e:?}"))?;
        let mut tesserae = Vec::new();
        let mut base_area = Vec::with_capacity(centres.len());
        for (atom, (&centre, &radius)) in centres.iter().zip(radii).enumerate() {
            ensure!(radius > 0.0, "atom {atom} has a non-positive cavity radius");
            let sphere_area = 4.0 * std::f64::consts::PI * radius * radius;
            base_area.push(sphere_area);
            for point in grid.points() {
                let position = point.at_radius(centre, radius);
                // The weight is a product over spheres, so its gradient is
                // the product rule: d/dR_B of the product is (product without
                // B's factor) times B's own derivative. Accumulating
                // log-derivatives would divide by a vanishing factor exactly
                // where a tessera is being switched off, so the partial
                // products are carried explicitly instead.
                let mut weight = 1.0;
                let mut factors: Vec<(usize, f64, f64, [f64; 3])> = Vec::new();
                for (other, (&c, &r)) in centres.iter().zip(radii).enumerate() {
                    if other == atom {
                        continue;
                    }
                    let d = [position[0] - c[0], position[1] - c[1], position[2] - c[2]];
                    let distance = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
                    let (s, ds) = super::switching::switch_and_derivative(distance, r, switching_width);
                    if s <= 0.0 {
                        weight = 0.0;
                        factors.clear();
                        break;
                    }
                    weight *= s;
                    if ds != 0.0 && distance > 0.0 {
                        factors.push((other, s, ds, [d[0] / distance, d[1] / distance, d[2] / distance]));
                    }
                }
                if weight <= WEIGHT_FLOOR {
                    continue;
                }
                // d(weight)/d(R_B) = (weight / s_B) * ds_B/dd * d(d)/d(R_B),
                // and d|p - R_B|/dR_B = -(p - R_B)/|p - R_B|.
                //
                // The tessera's *own* atom enters too, and forgetting it is
                // the easy mistake: `p` rides atom `A`, so moving `A` moves
                // the point and changes its distance to every other sphere.
                // Since `d(d)/d(R_A) = -d(d)/d(R_B)` for that distance, the
                // owning atom's derivative is minus the sum of all the
                // others -- which is exactly what makes the total gradient
                // vanish under a rigid translation, as it must.
                let mut weight_gradient = Vec::with_capacity(factors.len() + 1);
                let mut own = [0.0f64; 3];
                for (other, s, ds, unit) in factors {
                    let scale = -(weight / s) * ds;
                    let entry = [scale * unit[0], scale * unit[1], scale * unit[2]];
                    for axis in 0..3 {
                        own[axis] -= entry[axis];
                    }
                    weight_gradient.push((other, entry));
                }
                if !weight_gradient.is_empty() {
                    weight_gradient.push((atom, own));
                }
                tesserae.push(Tessera {
                    position,
                    area: sphere_area * point.weight * weight,
                    atom,
                    weight,
                    weight_gradient,
                });
            }
        }
        ensure!(!tesserae.is_empty(), "every cavity point is buried; the radii are inconsistent");
        Ok(Self { tesserae, radii: radii.to_vec(), base_area, switching_width })
    }

    pub fn len(&self) -> usize {
        self.tesserae.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tesserae.is_empty()
    }

    /// Total exposed area, bohr^2.
    pub fn surface_area(&self) -> f64 {
        self.tesserae.iter().map(|t| t.area).sum()
    }
}

#[cfg(test)]
mod smooth_tests {
    use super::*;

    fn water() -> (Vec<[f64; 3]>, Vec<f64>) {
        // O at the origin, two H at roughly the right geometry, with scaled
        // Bondi radii so the spheres genuinely overlap and burial matters.
        let centres = vec![[0.0, 0.0, 0.0], [1.81, 0.0, 0.0], [-0.45, 1.75, 0.0]];
        let radii = vec![1.52 * 1.2 / 0.529_177, 1.10 * 1.2 / 0.529_177, 1.10 * 1.2 / 0.529_177];
        (centres, radii)
    }

    /// The weight gradient is what every cavity gradient is built from, so it
    /// is checked against finite differences of the weight itself -- on every
    /// tessera, against every atom it depends on.
    #[test]
    fn tessera_weight_gradients_match_finite_differences() {
        let (centres, radii) = water();
        let width = 0.10;
        let h = 1.0e-6;

        let cavity = Cavity::build_smooth(&centres, &radii, 110, width).unwrap();
        // Recomputing a single tessera's weight at a displaced geometry needs
        // the same point, so the tessera is found by its position on its own
        // sphere, which does not move when a *different* atom is displaced.
        let weight_of = |position: [f64; 3], atom: usize, centres: &[[f64; 3]]| -> f64 {
            let mut weight = 1.0;
            for (other, (&c, &r)) in centres.iter().zip(&radii).enumerate() {
                if other == atom {
                    continue;
                }
                let d = [position[0] - c[0], position[1] - c[1], position[2] - c[2]];
                let distance = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
                weight *= super::super::switching::switch_and_derivative(distance, r, width).0;
            }
            weight
        };

        let mut checked = 0;
        for tessera in &cavity.tesserae {
            for &(atom, analytic) in &tessera.weight_gradient {
                // The owning atom's derivative also moves the tessera itself,
                // which this fixture holds fixed; it is checked instead by the
                // translational-invariance test in `gradient`.
                if atom == tessera.atom {
                    continue;
                }
                for axis in 0..3 {
                    let mut plus = centres.clone();
                    plus[atom][axis] += h;
                    let mut minus = centres.clone();
                    minus[atom][axis] -= h;
                    let numeric = (weight_of(tessera.position, tessera.atom, &plus)
                        - weight_of(tessera.position, tessera.atom, &minus))
                        / (2.0 * h);
                    assert!(
                        (analytic[axis] - numeric).abs() < 1e-5 * (1.0 + numeric.abs()),
                        "tessera on atom {} vs atom {atom}, axis {axis}: analytic {}, numeric {numeric}",
                        tessera.atom,
                        analytic[axis]
                    );
                    checked += 1;
                }
            }
        }
        assert!(checked > 50, "only {checked} weight derivatives were exercised; the fixture is not overlapping");
    }

    /// The smooth surface area must be a smooth function of geometry. This is
    /// the property the whole exercise exists for: with the hard cut, pulling
    /// two atoms apart makes the area jump as whole tesserae reappear.
    #[test]
    fn the_smooth_area_is_continuous_where_the_hard_cut_jumps() {
        let (mut centres, radii) = water();
        let mut hard_jump = 0.0f64;
        let mut smooth_jump = 0.0f64;
        let mut previous: Option<(f64, f64)> = None;
        // Walk one hydrogen outwards in small steps across the region where
        // tesserae are switching.
        for step in 0..120 {
            centres[1][0] = 1.70 + step as f64 * 0.005;
            let hard = Cavity::build(&centres, &radii, 110).unwrap().surface_area();
            let smooth = Cavity::build_smooth(&centres, &radii, 110, 0.10).unwrap().surface_area();
            if let Some((ph, ps)) = previous {
                hard_jump = hard_jump.max((hard - ph).abs());
                smooth_jump = smooth_jump.max((smooth - ps).abs());
            }
            previous = Some((hard, smooth));
        }
        assert!(
            smooth_jump < 0.25 * hard_jump,
            "the smooth area should step far less than the hard cut: smooth {smooth_jump:.4}, hard {hard_jump:.4} bohr^2"
        );
    }

    /// Far from every other sphere a tessera must be fully exposed, and deep
    /// inside one it must be gone -- the switching only acts in the shell.
    #[test]
    fn the_switching_only_acts_near_a_sphere_surface() {
        let centres = vec![[0.0, 0.0, 0.0], [40.0, 0.0, 0.0]];
        let radii = vec![3.0, 3.0];
        let cavity = Cavity::build_smooth(&centres, &radii, 110, 0.10).unwrap();
        for tessera in &cavity.tesserae {
            assert_eq!(tessera.weight, 1.0, "isolated spheres must have no switched tesserae");
            assert!(tessera.weight_gradient.is_empty(), "and no weight gradient");
        }
        // Two spheres far apart expose their whole area.
        let expected = 2.0 * 4.0 * std::f64::consts::PI * 9.0;
        assert!((cavity.surface_area() - expected).abs() < 1e-8 * expected);
    }
}
