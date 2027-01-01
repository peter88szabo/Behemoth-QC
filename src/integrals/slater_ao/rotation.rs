//! Rotation of diatomic-frame integrals into an arbitrary molecular orientation.
//!
//! The kernel in [`super::overlap`] only works when the two centres lie on the
//! `z` axis, because that is the only arrangement in which the problem
//! separates in elliptic coordinates. A molecular basis has its shells in one
//! fixed global frame with the two centres anywhere. This module bridges the
//! two.
//!
//! # The construction
//!
//! Let `Q = [e1 e2 e3]` be the orthonormal matrix whose third column is the
//! unit vector from A to B, so that `r_global = Q r_diatomic`. A global-frame
//! harmonic, re-expressed in diatomic-frame coordinates, is a combination of
//! diatomic-frame harmonics of the *same* `l`:
//!
//! ```text
//! Z_l^mu(Q r_hat) = sum_m T^l_{mu m} Z_l^m(r_hat)
//! ```
//!
//! Because the diatomic-frame integral is diagonal in `m` and depends only on
//! `|m|` (sigma, pi, delta, ...), the molecular-frame block is
//!
//! ```text
//! S_mol[mu][nu] = sum_m T^(l_a)_{mu m} T^(l_b)_{nu m} S_diatomic(|m|)
//! ```
//!
//! # Why the perpendicular axes may be chosen freely
//!
//! `e1` and `e2` are not determined by the geometry — only `e3` is. The result
//! is nevertheless independent of that choice, because `S_diatomic` depends
//! only on `|m|`: within each `(+m, -m)` pair it is a multiple of the identity,
//! and a change of `e1`/`e2` acts on that pair as a rotation, which commutes
//! with a multiple of the identity. A test asserts this invariance directly
//! rather than relying on the argument.
//!
//! # How `T` is computed
//!
//! By projection, using the orthonormality of the real harmonics:
//!
//! ```text
//! T^l_{mu m} = integral Z_l^mu(Q r_hat) Z_l^m(r_hat) dOmega
//! ```
//!
//! The integrand is a product of two degree-`l` harmonics, hence a spherical
//! polynomial of degree at most `2l`, so a product rule of Gauss-Legendre in
//! `cos(theta)` with `l + 2` nodes and the uniform trapezoid in `phi` with
//! `2l + 2` nodes evaluates it **exactly**, not approximately:
//!
//! * the uniform `phi` rule integrates `exp(i k phi)` exactly for
//!   `|k| < n_phi`, and only `k = 0` survives;
//! * what remains is a polynomial of degree at most `2l` in `cos(theta)`, and
//!   Gauss-Legendre with `n_theta` nodes is exact through degree
//!   `2 n_theta - 1`.
//!
//! The non-polynomial `sin^|k|(theta)` factors belong to terms with `k != 0`,
//! which the `phi` rule annihilates exactly, so they never reach the
//! `theta` quadrature. Two spare nodes are taken in each direction as margin.
//!
//! The Ivanic-Ruedenberg recursion (*J. Phys. Chem.* **100**, 6342 (1996))
//! would be asymptotically cheaper. It is not used here because this projection
//! is built from one short, obviously-correct definition, and the matrices are
//! formed once per atom pair rather than once per integral, so the cost is
//! irrelevant beside the overlap evaluation itself.

use super::convention::AxisConvention;
use super::harmonics::real_spherical_harmonic;
use super::kinetic::kinetic_two_centre;
use super::nuclear::{nuclear_attraction_on_centre_a, nuclear_attraction_on_centre_b};
use super::overlap::overlap_two_centre;
use super::primitive::SlaterPrimitive;
use super::tables::gauss_legendre_cached;

/// Separation below which two centres count as coincident.
const COINCIDENT_TOLERANCE: f64 = 1.0e-12;

/// Which two-centre operator a block is built for.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum TwoCentreOperator {
    /// Overlap `<a|b>`.
    Overlap,
    /// Kinetic energy `<a| -(1/2) nabla^2 |b>`.
    Kinetic,
    /// Attraction to a nucleus of charge `charge` sitting on centre A.
    NuclearAttractionOnA { charge: f64 },
    /// Attraction to a nucleus of charge `charge` sitting on centre B.
    NuclearAttractionOnB { charge: f64 },
}

impl TwoCentreOperator {
    /// Evaluates this operator for one diatomic-frame `m` channel.
    fn evaluate(self, a: &SlaterPrimitive, b: &SlaterPrimitive, separation: f64) -> f64 {
        // The diatomic frame with parallel axes is exactly what
        // AxisConvention::CommonFrame means: A at the origin, B at +R z, one
        // shared axis system. The lined-up convention must NOT be used here,
        // because its centre-B axis is reversed relative to the frame the
        // rotation matrices are built in.
        let frame = AxisConvention::CommonFrame;
        match self {
            Self::Overlap => overlap_two_centre(a, b, separation, frame),
            Self::Kinetic => kinetic_two_centre(a, b, separation, frame),
            Self::NuclearAttractionOnA { charge } => {
                nuclear_attraction_on_centre_a(a, b, separation, charge, frame)
            }
            Self::NuclearAttractionOnB { charge } => {
                nuclear_attraction_on_centre_b(a, b, separation, charge, frame)
            }
        }
    }
}

/// Orthonormal frame whose third column is the unit vector `direction`.
///
/// The first two columns are an arbitrary but numerically safe completion: the
/// seed is taken along whichever Cartesian axis `direction` is *least* aligned
/// with, so the cross product is never near-degenerate.
pub fn frame_with_third_axis(direction: [f64; 3]) -> [[f64; 3]; 3] {
    let length = (direction[0].powi(2) + direction[1].powi(2) + direction[2].powi(2)).sqrt();
    let e3 = [
        direction[0] / length,
        direction[1] / length,
        direction[2] / length,
    ];

    // Seed along the axis with the smallest component of e3.
    let mut smallest = 0usize;
    for axis in 1..3 {
        if e3[axis].abs() < e3[smallest].abs() {
            smallest = axis;
        }
    }
    let mut seed = [0.0; 3];
    seed[smallest] = 1.0;

    // e1 = normalise(seed - (seed . e3) e3)
    let projection = seed[0] * e3[0] + seed[1] * e3[1] + seed[2] * e3[2];
    let mut e1 = [
        seed[0] - projection * e3[0],
        seed[1] - projection * e3[1],
        seed[2] - projection * e3[2],
    ];
    let norm = (e1[0] * e1[0] + e1[1] * e1[1] + e1[2] * e1[2]).sqrt();
    for value in &mut e1 {
        *value /= norm;
    }

    // e2 = e3 x e1, completing a right-handed set.
    let e2 = [
        e3[1] * e1[2] - e3[2] * e1[1],
        e3[2] * e1[0] - e3[0] * e1[2],
        e3[0] * e1[1] - e3[1] * e1[0],
    ];

    // Columns are e1, e2, e3, so that r_global = Q r_diatomic.
    [
        [e1[0], e2[0], e3[0]],
        [e1[1], e2[1], e3[1]],
        [e1[2], e2[2], e3[2]],
    ]
}

/// Real-spherical-harmonic rotation matrix `T^l` for the frame `q`.
///
/// Row `mu` and column `m` are indexed by `m + l`, so index `0` is `m = -l`.
/// Satisfies `Z_l^mu(q r_hat) = sum_m T[mu][m] Z_l^m(r_hat)`.
pub fn harmonic_rotation_matrix(l: i32, q: [[f64; 3]; 3]) -> Vec<Vec<f64>> {
    let size = (2 * l + 1) as usize;
    let mut matrix = vec![vec![0.0; size]; size];
    if l == 0 {
        matrix[0][0] = 1.0;
        return matrix;
    }

    // Exact product rule: see the module documentation for why these counts
    // make the projection exact rather than approximate.
    let theta_nodes = (l + 2) as usize;
    let phi_nodes = (2 * l + 2) as usize;
    let gauss = gauss_legendre_cached(theta_nodes);
    let phi_weight = 2.0 * std::f64::consts::PI / phi_nodes as f64;

    for (unit_node, unit_weight) in gauss {
        // gauss_legendre_unit_interval maps onto (0,1); send it back to [-1,1].
        let cosine_theta = 2.0 * unit_node - 1.0;
        let weight_theta = 2.0 * unit_weight;
        let sine_theta = (1.0 - cosine_theta * cosine_theta).max(0.0).sqrt();

        for phi_index in 0..phi_nodes {
            let phi = 2.0 * std::f64::consts::PI * phi_index as f64 / phi_nodes as f64;
            let direction = [
                sine_theta * phi.cos(),
                sine_theta * phi.sin(),
                cosine_theta,
            ];
            // Rotated direction q * r_hat.
            let rotated = [
                q[0][0] * direction[0] + q[0][1] * direction[1] + q[0][2] * direction[2],
                q[1][0] * direction[0] + q[1][1] * direction[1] + q[1][2] * direction[2],
                q[2][0] * direction[0] + q[2][1] * direction[1] + q[2][2] * direction[2],
            ];
            let weight = weight_theta * phi_weight;

            for mu_index in 0..size {
                let mu = mu_index as i32 - l;
                let rotated_value = real_spherical_harmonic(l, mu, rotated);
                if rotated_value == 0.0 {
                    continue;
                }
                for m_index in 0..size {
                    let m = m_index as i32 - l;
                    matrix[mu_index][m_index] +=
                        weight * rotated_value * real_spherical_harmonic(l, m, direction);
                }
            }
        }
    }
    matrix
}

/// One shell of Slater primitives: all `2l + 1` components sharing `n`, `l` and
/// `zeta`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SlaterShell {
    /// Principal quantum number.
    pub n: i32,
    /// Angular momentum.
    pub l: i32,
    /// Orbital exponent, inverse bohr.
    pub zeta: f64,
    /// Centre position in bohr.
    pub position: [f64; 3],
}

impl SlaterShell {
    /// Number of real components, `2l + 1`.
    pub fn len(&self) -> usize {
        (2 * self.l + 1) as usize
    }

    /// Always false; a shell has at least one component.
    pub fn is_empty(&self) -> bool {
        false
    }
}

/// Two-centre operator block between two shells at arbitrary positions.
///
/// Returns a row-major `(2 l_a + 1) x (2 l_b + 1)` matrix in the global
/// molecular frame, with components ordered `m = -l ..= l`.
///
/// The two shells may sit on the same centre; that case is handled by the
/// one-centre limit of the kernel and is diagonal by orthonormality of the
/// harmonics.
pub fn two_centre_block(
    a: &SlaterShell,
    b: &SlaterShell,
    operator: TwoCentreOperator,
) -> Vec<Vec<f64>> {
    let displacement = [
        b.position[0] - a.position[0],
        b.position[1] - a.position[1],
        b.position[2] - a.position[2],
    ];
    let separation =
        (displacement[0].powi(2) + displacement[1].powi(2) + displacement[2].powi(2)).sqrt();

    let mut block = vec![vec![0.0; b.len()]; a.len()];

    if separation < COINCIDENT_TOLERANCE {
        // Coincident centres: no bond axis exists, and the harmonics are
        // orthonormal, so the block is diagonal and needs no rotation.
        if a.l != b.l {
            return block;
        }
        for index in 0..a.len() {
            let m = index as i32 - a.l;
            let primitive_a = SlaterPrimitive {
                n: a.n,
                l: a.l,
                m,
                zeta: a.zeta,
            };
            let primitive_b = SlaterPrimitive {
                n: b.n,
                l: b.l,
                m,
                zeta: b.zeta,
            };
            block[index][index] = operator.evaluate(&primitive_a, &primitive_b, 0.0);
        }
        return block;
    }

    let q = frame_with_third_axis(displacement);
    let rotation_a = harmonic_rotation_matrix(a.l, q);
    let rotation_b = harmonic_rotation_matrix(b.l, q);

    // Diatomic-frame values, one per shared magnetic quantum number. The
    // channel is zero unless |m| <= min(l_a, l_b).
    let highest = a.l.min(b.l);
    let mut channel = vec![0.0; (2 * highest + 1) as usize];
    for index in 0..channel.len() {
        let m = index as i32 - highest;
        let primitive_a = SlaterPrimitive {
            n: a.n,
            l: a.l,
            m,
            zeta: a.zeta,
        };
        let primitive_b = SlaterPrimitive {
            n: b.n,
            l: b.l,
            m,
            zeta: b.zeta,
        };
        channel[index] = operator.evaluate(&primitive_a, &primitive_b, separation);
    }

    for mu_index in 0..a.len() {
        for nu_index in 0..b.len() {
            let mut total = 0.0;
            for (channel_index, &value) in channel.iter().enumerate() {
                if value == 0.0 {
                    continue;
                }
                let m = channel_index as i32 - highest;
                let a_component = rotation_a[mu_index][(m + a.l) as usize];
                let b_component = rotation_b[nu_index][(m + b.l) as usize];
                total += a_component * b_component * value;
            }
            block[mu_index][nu_index] = total;
        }
    }
    block
}
