//! Generating a `k`-point mesh and folding it by time reversal.
//!
//! # Gamma-centred by default
//!
//! Two conventions are in use. The Monkhorst-Pack offset places points at
//! `(2n - N + 1) / 2N`, which avoids `k = 0` for even `N`; the Gamma-centred
//! grid places them at `n / N`, which always contains `k = 0`.
//!
//! Gamma-centred is the default here for two reasons. It makes a `1x1x1` mesh
//! reduce *exactly* to the Gamma-point result, so the `k`-point path is
//! checkable against the simpler one that was validated first. And for the
//! molecular crystals TASI's parameters actually target, the band structure is
//! nearly flat and the states near `k = 0` are the ones that matter, so
//! excluding Gamma to gain symmetry is a poor trade.
//!
//! # Time reversal
//!
//! `S(-k) = S(k)*` and `H(-k) = H(k)*` for real real-space blocks, so `-k` has
//! the same eigenvalues as `k` and need not be diagonalized. Folding pairs them
//! and doubles the weight, halving the work for a general mesh. Points that are
//! their own inverse -- every fractional coordinate at `0` or `1/2` -- keep
//! weight one. [`super::tests`] checks that the folded and unfolded meshes give
//! the same energy rather than assuming it.

use anyhow::{bail, Result};

use crate::numeric::lattice::{reciprocal_lattice, Lattice};

/// Where the mesh is anchored.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MeshOrigin {
    /// Points at `n / N`; always contains `k = 0`.
    #[default]
    GammaCentred,
    /// Points at `(2n - N + 1) / 2N`; the original Monkhorst-Pack offset.
    MonkhorstPack,
}

/// One sampling point of the Brillouin zone.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KPoint {
    /// Coordinates in units of the reciprocal lattice vectors.
    pub fractional: [f64; 3],
    /// Cartesian coordinates, inverse bohr.
    pub cartesian: [f64; 3],
    /// Weight, normalized so the mesh sums to one.
    pub weight: f64,
}

/// A Brillouin-zone sampling mesh.
#[derive(Debug, Clone, PartialEq)]
pub struct KPointMesh {
    pub points: Vec<KPoint>,
    pub divisions: [usize; 3],
    /// Whether `-k` points were folded onto their partners.
    pub time_reversal_folded: bool,
}

impl KPointMesh {
    /// The Gamma point alone.
    pub fn gamma_only() -> Self {
        Self {
            points: vec![KPoint {
                fractional: [0.0; 3],
                cartesian: [0.0; 3],
                weight: 1.0,
            }],
            divisions: [1, 1, 1],
            time_reversal_folded: false,
        }
    }

    /// Whether this mesh is the Gamma point alone.
    pub fn is_gamma_only(&self) -> bool {
        self.points.len() == 1
            && self.points[0]
                .fractional
                .iter()
                .all(|value| value.abs() < 1.0e-12)
    }
}

/// Build a uniform mesh over the Brillouin zone of `lattice`.
pub fn build_mesh(
    lattice: &Lattice,
    divisions: [usize; 3],
    origin: MeshOrigin,
) -> Result<KPointMesh> {
    if divisions.iter().any(|&n| n == 0) {
        bail!("a k-point mesh needs at least one division along each axis, got {divisions:?}");
    }
    let reciprocal = reciprocal_lattice(lattice)?;
    let total = divisions[0] * divisions[1] * divisions[2];
    let weight = 1.0 / total as f64;

    let coordinate = |index: usize, count: usize| -> f64 {
        match origin {
            MeshOrigin::GammaCentred => index as f64 / count as f64,
            MeshOrigin::MonkhorstPack => {
                (2.0 * index as f64 - count as f64 + 1.0) / (2.0 * count as f64)
            }
        }
    };

    let mut points = Vec::with_capacity(total);
    for i in 0..divisions[0] {
        for j in 0..divisions[1] {
            for l in 0..divisions[2] {
                let fractional = [
                    coordinate(i, divisions[0]),
                    coordinate(j, divisions[1]),
                    coordinate(l, divisions[2]),
                ];
                // k = sum_i f_i b_i, with b_i the rows of the reciprocal lattice.
                let mut cartesian = [0.0; 3];
                for (component, fraction) in fractional.iter().enumerate() {
                    for axis in 0..3 {
                        cartesian[axis] += fraction * reciprocal[component][axis];
                    }
                }
                points.push(KPoint {
                    fractional,
                    cartesian,
                    weight,
                });
            }
        }
    }
    Ok(KPointMesh {
        points,
        divisions,
        time_reversal_folded: false,
    })
}

/// Distance from `value` to the nearest integer.
fn distance_to_integer(value: f64) -> f64 {
    (value - value.round()).abs()
}

/// Fold `-k` onto `k`, doubling the weight of every pair.
///
/// Two points are partners when their fractional coordinates sum to a
/// reciprocal lattice vector. A point that is its own partner -- every
/// coordinate at `0` or `1/2` -- keeps its weight, because there is no second
/// point to absorb.
pub fn fold_time_reversal(mesh: &KPointMesh) -> KPointMesh {
    let count = mesh.points.len();
    let mut taken = vec![false; count];
    let mut points: Vec<KPoint> = Vec::new();

    for index in 0..count {
        if taken[index] {
            continue;
        }
        taken[index] = true;
        let mut point = mesh.points[index];
        for partner in (index + 1)..count {
            if taken[partner] {
                continue;
            }
            let sums_to_lattice_vector = (0..3).all(|axis| {
                distance_to_integer(
                    mesh.points[index].fractional[axis] + mesh.points[partner].fractional[axis],
                ) < 1.0e-9
            });
            if sums_to_lattice_vector {
                taken[partner] = true;
                point.weight += mesh.points[partner].weight;
                break;
            }
        }
        points.push(point);
    }

    KPointMesh {
        points,
        divisions: mesh.divisions,
        time_reversal_folded: true,
    }
}
