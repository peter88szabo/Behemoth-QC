//! Multipole integrals over Slater orbitals.
//!
//! Like kinetic energy and nuclear attraction, multipoles need **no new
//! integral kernel**: they reduce to overlaps. This is the third and last
//! operator to fall out of the same two-centre machinery.
//!
//! # The reduction
//!
//! Take the operator in solid-harmonic form, about the *bra* centre A:
//!
//! ```text
//! O(p, L, M)(r_A) = r_A^p * Z_L^M(r_A_hat),      p >= L,  p - L even
//! ```
//!
//! Acting on an unnormalised Slater function it raises the radial power and
//! multiplies two harmonics on the same centre:
//!
//! ```text
//! O(p,L,M) chi_A = r_A^(n_a - 1 + p) exp(-zeta_A r_A) Z_{l_a}^{m_a} Z_L^M
//! ```
//!
//! and the real-harmonic product theorem (see [`super::gaunt`]) expands that
//! last factor onto a short sum of single harmonics, so
//!
//! ```text
//! <chi_A| O(p,L,M) |chi_B>
//!   = sum_{l,m} G(l_a m_a; L M; l m) * S_unnorm(n_a + p, l, m ; n_b, l_b, m_b)
//! ```
//!
//! — a handful of overlaps with `n_a` shifted by `p` and the angular momentum
//! Gaunt-coupled. The overlap's own `m == m_b` selection rule then kills all but
//! a few terms, so in practice the sum is one or two contributions.
//!
//! `p` is carried separately from `L` because the Cartesian second moments need
//! both the traceless `p = 2, L = 2` part and the trace `p = 2, L = 0` part,
//! and `r^2` is not `r^L Z_L^M` for any single `L`.
//!
//! # Why no negative radial power can appear
//!
//! The coupled `l` runs up to `l_a + L`, and the elliptic construction needs
//! `n_a + p - l >= 0`. Since `p >= L` and a physical primitive has `n_a > l_a`,
//!
//! ```text
//! n_a + p - l  >=  n_a + L - (l_a + L)  =  n_a - l_a  >  0
//! ```
//!
//! so the reduction is unconditionally safe — unlike the kinetic-energy case,
//! which needed its vanishing-prefactor argument.
//!
//! # Origin
//!
//! The core routines place the operator on centre A, which is the only choice
//! that makes the reduction exact. An arbitrary origin is reached afterwards,
//! in the molecular frame, by the elementary shift
//!
//! ```text
//! <a| (r - O)_alpha |b> = <a| (r - A)_alpha |b> + (A - O)_alpha <a|b>
//! ```
//!
//! which is done in [`dipole_block`] rather than inside the kernel, because the
//! displacement `A - O` is a global-frame vector and mixing it into the
//! diatomic frame would mean rotating it twice.

use super::convention::AxisConvention;
use super::gaunt::product_channels;
use super::overlap::{
    overlap_two_centre_unnormalized, overlap_two_centre_unnormalized_derivative,
};
use super::primitive::{radial_normalisation, SlaterPrimitive};
use super::rotation::{
    frame_with_third_axis, harmonic_rotation_matrix, two_centre_block, SlaterShell,
    TwoCentreOperator,
};

/// Separation below which two centres count as coincident.
const COINCIDENT_TOLERANCE: f64 = 1.0e-12;

// The solid-harmonic-to-Cartesian scale factors.
//
// These are deliberately *computed* rather than written out as decimal
// literals. An earlier revision hardcoded `sqrt(16 pi / 5)` as 3.1698886
// instead of 3.1706618 — a mistyped digit that left every raw multipole channel
// correct while corrupting only the Cartesian second moments, which is exactly
// the kind of defect that survives casual testing. Deriving them from `PI`
// removes the possibility entirely, and they are far too cheap to be worth
// caching.

/// `sqrt(4 pi / 3)`: `x = sqrt(4 pi / 3) r Z_1^(+1)`, and likewise `y` from
/// `m = -1` and `z` from `m = 0`.
#[inline]
fn dipole_cartesian_scale() -> f64 {
    (4.0 * std::f64::consts::PI / 3.0).sqrt()
}

/// `sqrt(4 pi)`: `1 = sqrt(4 pi) Z_0^0`, so `r^2 = sqrt(4 pi) r^2 Z_0^0`.
#[inline]
fn monopole_scale() -> f64 {
    (4.0 * std::f64::consts::PI).sqrt()
}

/// `sqrt(4 pi / 15)`: the `L = 2` off-diagonal Cartesian scale, giving
/// `xz`, `yz` and `xy` from `m = +1, -1, -2`.
#[inline]
fn quadrupole_off_diagonal_scale() -> f64 {
    (4.0 * std::f64::consts::PI / 15.0).sqrt()
}

/// `sqrt(16 pi / 5)`: the scale of `3 z^2 - r^2` against `r^2 Z_2^0`.
#[inline]
fn quadrupole_axial_scale() -> f64 {
    (16.0 * std::f64::consts::PI / 5.0).sqrt()
}

/// `<a| r_A^p Z_L^M(r_A_hat) |b>` between two **normalised** primitives, with
/// the operator centred on A.
///
/// `radial_power` is `p` and must satisfy `p >= L` with `p - L` even, which is
/// what makes `r^p Z_L^M` a polynomial in the Cartesian coordinates.
///
/// `separation` is the internuclear distance in bohr; the result is in bohr^p.
pub fn solid_harmonic_multipole_on_centre_a(
    a: &SlaterPrimitive,
    b: &SlaterPrimitive,
    separation: f64,
    radial_power: i32,
    big_l: i32,
    big_m: i32,
    convention: AxisConvention,
) -> f64 {
    assert!(
        radial_power >= big_l && (radial_power - big_l) % 2 == 0,
        "r^{radial_power} Z_{big_l}^{big_m} is not a Cartesian polynomial"
    );

    let mut total = 0.0;
    for (l, m, coefficient) in product_channels(a.l, a.m, big_l, big_m) {
        // The overlap vanishes unless the coupled m matches the ket's m, so
        // skip the work rather than relying on it returning zero.
        if m != b.m {
            continue;
        }
        let shifted = SlaterPrimitive {
            n: a.n + radial_power,
            l,
            m,
            zeta: a.zeta,
        };
        total +=
            coefficient * overlap_two_centre_unnormalized(&shifted, b, separation, convention);
    }
    // Normalisation uses the ORIGINAL principal quantum numbers: the reduction
    // is an identity between unnormalised functions.
    total * radial_normalisation(a.n, a.zeta) * radial_normalisation(b.n, b.zeta)
}

/// Cartesian dipole `<a| (r - A) |b>` with the operator centred on A, in the
/// diatomic frame.
///
/// Returns `[x, y, z]` in bohr. The real `L = 1` harmonics are
/// `r Z_1^(+1,-1,0) = sqrt(3 / 4 pi) (x, y, z)`, so each Cartesian component is
/// a single solid-harmonic multipole times `sqrt(4 pi / 3)`.
pub fn dipole_on_centre_a(
    a: &SlaterPrimitive,
    b: &SlaterPrimitive,
    separation: f64,
    convention: AxisConvention,
) -> [f64; 3] {
    let component = |big_m: i32| {
        dipole_cartesian_scale()
            * solid_harmonic_multipole_on_centre_a(a, b, separation, 1, 1, big_m, convention)
    };
    // m = +1 -> x, m = -1 -> y, m = 0 -> z.
    [component(1), component(-1), component(0)]
}

/// Cartesian second moments `<a| (r - A)_i (r - A)_j |b>` about centre A, in the
/// diatomic frame.
///
/// Returns `[xx, yy, zz, xy, xz, yz]` in bohr^2.
///
/// The six Cartesian products are not all traceless, so this combines the
/// `p = 2, L = 2` quadrupole with the `p = 2, L = 0` trace:
///
/// ```text
/// xz      = sqrt(4 pi / 15) r^2 Z_2^(+1)
/// yz      = sqrt(4 pi / 15) r^2 Z_2^(-1)
/// xy      = sqrt(4 pi / 15) r^2 Z_2^(-2)
/// x^2-y^2 = 2 sqrt(4 pi / 15) r^2 Z_2^(+2)
/// 3z^2-r^2= sqrt(16 pi / 5)  r^2 Z_2^(0)
/// r^2     = sqrt(4 pi)       r^2 Z_0^(0)
/// ```
pub fn second_moments_on_centre_a(
    a: &SlaterPrimitive,
    b: &SlaterPrimitive,
    separation: f64,
    convention: AxisConvention,
) -> [f64; 6] {
    let harmonic = |big_l: i32, big_m: i32| {
        solid_harmonic_multipole_on_centre_a(a, b, separation, 2, big_l, big_m, convention)
    };

    let radial_square = monopole_scale() * harmonic(0, 0);
    let axial = quadrupole_axial_scale() * harmonic(2, 0); // 3 z^2 - r^2
    let difference = 2.0 * quadrupole_off_diagonal_scale() * harmonic(2, 2); // x^2 - y^2

    let zz = (axial + radial_square) / 3.0;
    let transverse = radial_square - zz; // x^2 + y^2
    let xx = 0.5 * (transverse + difference);
    let yy = 0.5 * (transverse - difference);

    let xy = quadrupole_off_diagonal_scale() * harmonic(2, -2);
    let xz = quadrupole_off_diagonal_scale() * harmonic(2, 1);
    let yz = quadrupole_off_diagonal_scale() * harmonic(2, -1);

    [xx, yy, zz, xy, xz, yz]
}

/// Cartesian dipole block between two shells at arbitrary positions, about an
/// arbitrary origin.
///
/// Returns `block[mu][nu][alpha]`, with `alpha` running over `x, y, z` in the
/// global molecular frame and the orbital components ordered `m = -l ..= l`.
///
/// This is the routine a Hamiltonian wants: it is what
/// `tasi_scaled_dipole_matrices` builds today through an STO-3G Gaussian
/// expansion.
///
/// # How the frames are handled
///
/// The kernel produces the multipole about centre A in the diatomic frame. All
/// three index sets are then rotated into the molecular frame with the same
/// machinery — bra with `T^(l_a)`, ket with `T^(l_b)`, and the operator with
/// `T^1`, since an `L = 1` multipole transforms exactly like an `l = 1`
/// orbital. Only afterwards is the origin shifted, because `A - O` is a
/// global-frame vector.
pub fn dipole_block(
    a: &SlaterShell,
    b: &SlaterShell,
    origin: [f64; 3],
) -> Vec<Vec<[f64; 3]>> {
    let displacement = [
        b.position[0] - a.position[0],
        b.position[1] - a.position[1],
        b.position[2] - a.position[2],
    ];
    let separation =
        (displacement[0].powi(2) + displacement[1].powi(2) + displacement[2].powi(2)).sqrt();

    let overlap = two_centre_block(a, b, TwoCentreOperator::Overlap);
    let mut block = vec![vec![[0.0; 3]; b.len()]; a.len()];

    // Displacement from the multipole origin to centre A, used for the shift.
    let to_centre_a = [
        a.position[0] - origin[0],
        a.position[1] - origin[1],
        a.position[2] - origin[2],
    ];

    if separation < COINCIDENT_TOLERANCE {
        // One centre: the diatomic frame does not exist, so evaluate the
        // Cartesian dipole directly at zero separation. The frame question does
        // not arise because there is no bond axis to align to.
        for mu_index in 0..a.len() {
            for nu_index in 0..b.len() {
                let primitive_a = SlaterPrimitive {
                    n: a.n,
                    l: a.l,
                    m: mu_index as i32 - a.l,
                    zeta: a.zeta,
                };
                let primitive_b = SlaterPrimitive {
                    n: b.n,
                    l: b.l,
                    m: nu_index as i32 - b.l,
                    zeta: b.zeta,
                };
                let local =
                    dipole_on_centre_a(&primitive_a, &primitive_b, 0.0, AxisConvention::CommonFrame);
                for axis in 0..3 {
                    block[mu_index][nu_index][axis] =
                        local[axis] + to_centre_a[axis] * overlap[mu_index][nu_index];
                }
            }
        }
        return block;
    }

    let q = frame_with_third_axis(displacement);
    let rotation_a = harmonic_rotation_matrix(a.l, q);
    let rotation_b = harmonic_rotation_matrix(b.l, q);
    let rotation_operator = harmonic_rotation_matrix(1, q);

    // Diatomic-frame dipole, as solid-harmonic components so the operator index
    // rotates with T^1. Index order is m = -1, 0, +1.
    let mut diatomic = vec![vec![[0.0_f64; 3]; b.len()]; a.len()];
    for m_index in 0..a.len() {
        let m_a = m_index as i32 - a.l;
        for n_index in 0..b.len() {
            let m_b = n_index as i32 - b.l;
            let primitive_a = SlaterPrimitive {
                n: a.n,
                l: a.l,
                m: m_a,
                zeta: a.zeta,
            };
            let primitive_b = SlaterPrimitive {
                n: b.n,
                l: b.l,
                m: m_b,
                zeta: b.zeta,
            };
            for (slot, big_m) in [-1_i32, 0, 1].into_iter().enumerate() {
                diatomic[m_index][n_index][slot] = solid_harmonic_multipole_on_centre_a(
                    &primitive_a,
                    &primitive_b,
                    separation,
                    1,
                    1,
                    big_m,
                    AxisConvention::CommonFrame,
                );
            }
        }
    }

    // Rotate all three index sets, then convert the operator index from solid
    // harmonics to Cartesian and shift the origin.
    for mu_index in 0..a.len() {
        for nu_index in 0..b.len() {
            // Solid-harmonic components in the molecular frame, order m = -1,0,+1.
            let mut rotated = [0.0_f64; 3];
            for (lambda, slot) in rotated.iter_mut().enumerate() {
                let mut total = 0.0;
                for m_index in 0..a.len() {
                    let left = rotation_a[mu_index][m_index];
                    if left == 0.0 {
                        continue;
                    }
                    for n_index in 0..b.len() {
                        let right = rotation_b[nu_index][n_index];
                        if right == 0.0 {
                            continue;
                        }
                        for big_slot in 0..3 {
                            total += left
                                * right
                                * rotation_operator[lambda][big_slot]
                                * diatomic[m_index][n_index][big_slot];
                        }
                    }
                }
                *slot = total;
            }
            // m = +1 -> x, m = -1 -> y, m = 0 -> z, each times sqrt(4 pi / 3).
            let scale = dipole_cartesian_scale();
            let cartesian = [
                scale * rotated[2],
                scale * rotated[0],
                scale * rotated[1],
            ];
            for axis in 0..3 {
                block[mu_index][nu_index][axis] =
                    cartesian[axis] + to_centre_a[axis] * overlap[mu_index][nu_index];
            }
        }
    }
    block
}

/// `d/dR` of [`solid_harmonic_multipole_on_centre_a`], analytic.
///
/// The Gaunt coefficients depend only on angular momenta, never on the
/// separation, so differentiating the reduction means differentiating each
/// shifted overlap and leaving the couplings alone.
pub fn solid_harmonic_multipole_on_centre_a_derivative(
    a: &SlaterPrimitive,
    b: &SlaterPrimitive,
    separation: f64,
    radial_power: i32,
    big_l: i32,
    big_m: i32,
    convention: AxisConvention,
) -> f64 {
    assert!(
        radial_power >= big_l && (radial_power - big_l) % 2 == 0,
        "r^{radial_power} Z_{big_l}^{big_m} is not a Cartesian polynomial"
    );
    let mut total = 0.0;
    for (l, m, coefficient) in product_channels(a.l, a.m, big_l, big_m) {
        if m != b.m {
            continue;
        }
        let shifted = SlaterPrimitive {
            n: a.n + radial_power,
            l,
            m,
            zeta: a.zeta,
        };
        total += coefficient
            * overlap_two_centre_unnormalized_derivative(&shifted, b, separation, convention);
    }
    total * radial_normalisation(a.n, a.zeta) * radial_normalisation(b.n, b.zeta)
}

/// `d/dR` of [`dipole_on_centre_a`], analytic, component by component.
pub fn dipole_on_centre_a_derivative(
    a: &SlaterPrimitive,
    b: &SlaterPrimitive,
    separation: f64,
    convention: AxisConvention,
) -> [f64; 3] {
    let component = |big_m: i32| {
        dipole_cartesian_scale()
            * solid_harmonic_multipole_on_centre_a_derivative(
                a, b, separation, 1, 1, big_m, convention,
            )
    };
    [component(1), component(-1), component(0)]
}
