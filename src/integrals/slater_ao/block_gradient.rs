//! Cartesian gradients of two-centre blocks, analytic.
//!
//! Moving an atom changes two things at once: the separation `R` and the bond
//! direction `n`. The radial part is [`super::overlap::overlap_two_centre_derivative`]
//! and friends. This module supplies the angular part and assembles the two.
//!
//! # Why the rotation matrices cannot simply be differentiated
//!
//! The obvious route is to differentiate
//!
//! ```text
//! S_mol[mu][nu] = sum_m T^(l_a)_{mu m}(n) T^(l_b)_{nu m}(n) S_diatomic_m(R)
//! ```
//!
//! through the chain rule. That fails, and it fails silently. The frame built by
//! [`super::rotation::frame_with_third_axis`] seeds its perpendicular axes from
//! whichever Cartesian axis `n` is *least* aligned with — a discrete choice — so
//! `T` jumps discontinuously as `n` rotates past the point where that argmin
//! changes. The block itself is perfectly smooth there (it does not depend on
//! the perpendicular axes at all), but the intermediate `T` is not, and a
//! derivative taken through `T` would be wrong exactly on those surfaces.
//!
//! # The invariant expansion
//!
//! Instead the block is rewritten in a form where every trace of the arbitrary
//! frame is gone. By rotational invariance the only way two harmonics on
//! different centres can couple through a direction `n` is through the real
//! Gaunt coefficients:
//!
//! ```text
//! S_mol[mu][nu] = sum_L f_L(R) sum_M G(l_a mu; l_b nu; L M) Z_L^M(n)
//! ```
//!
//! with `L` running from `|l_a - l_b|` to `l_a + l_b` in steps of two — exactly
//! `min(l_a, l_b) + 1` channels, matching the number of `sigma, pi, delta, ...`
//! values the diatomic kernel produces. This is the closed-form Slater-Koster
//! construction, so it generalises past the hand-tabulated `s`/`p`/`d` tables to
//! any angular momentum.
//!
//! # Getting the channel coefficients
//!
//! Evaluate the identity in the diatomic frame, where `n = z` and
//! `Z_L^M(z) = delta(M,0) sqrt((2L+1)/(4 pi))`:
//!
//! ```text
//! S_diatomic(k) = sum_L f_L(R) G(l_a k; l_b k; L 0) sqrt((2L+1)/(4 pi))
//! ```
//!
//! one equation per `|m| = k`. The matrix is **independent of `R`**, so it is
//! built and factored once, and both `f_L` and `f_L'` come from the same solve
//! applied to the values and to their radial derivatives respectively.
//!
//! # Differentiating
//!
//! Absorbing the radial power into the coefficient, `g_L = f_L / R^L`, turns the
//! direction factor into the *regular solid harmonic* `C_L^M(d) = R^L Z_L^M(n)`
//! — a homogeneous polynomial in the Cartesian displacement, with an exact
//! analytic gradient already available from
//! [`crate::integrals::nao_engine::solid_harmonics`]. Then
//!
//! ```text
//! S_mol[mu][nu]          = sum_L g_L(R) sum_M G C_L^M(d)
//! d S_mol / d d_alpha    = sum_L [ g_L'(R) (d_alpha / R) sum_M G C_L^M(d)
//!                                + g_L(R)  sum_M G dC_L^M/dd_alpha ]
//! g_L'  = f_L' / R^L - L f_L / R^(L+1)
//! ```
//!
//! Nothing here is piecewise, so the gradient is valid everywhere off the
//! coincident-centre point.
//!
//! # Translational invariance
//!
//! The block depends on the two positions only through `d = B - A`, so
//! `dS/dA = -dS/dB` identically and the forces sum to zero by construction
//! rather than by cancellation. A test asserts it anyway.

use super::convention::AxisConvention;
use super::gaunt::real_gaunt;
use super::kinetic::{kinetic_two_centre, kinetic_two_centre_derivative};
use super::nuclear::{
    nuclear_attraction_on_centre_a, nuclear_attraction_on_centre_a_derivative,
    nuclear_attraction_on_centre_b, nuclear_attraction_on_centre_b_derivative,
};
use super::overlap::{overlap_two_centre, overlap_two_centre_derivative};
use super::primitive::SlaterPrimitive;
use super::rotation::{SlaterShell, TwoCentreOperator};
use crate::integrals::nao_engine::conventions::spherical_component_index;
use crate::integrals::nao_engine::solid_harmonics;

/// Separation below which the gradient is undefined.
const COINCIDENT_TOLERANCE: f64 = 1.0e-10;

/// Channel angular momenta `L` for a shell pair.
///
/// `|l_a - l_b| ..= l_a + l_b` in steps of two; the parity selection rule kills
/// every other value, and the count is `min(l_a, l_b) + 1`.
pub fn channel_angular_momenta(l_a: i32, l_b: i32) -> Vec<i32> {
    let mut channels = Vec::new();
    let mut l = (l_a - l_b).abs();
    while l <= l_a + l_b {
        channels.push(l);
        l += 2;
    }
    channels
}

/// The `R`-independent matrix relating channel coefficients to diatomic values.
///
/// `matrix[k][channel] = G(l_a k; l_b k; L 0) sqrt((2L+1)/(4 pi))`.
fn channel_matrix(l_a: i32, l_b: i32) -> Vec<Vec<f64>> {
    let channels = channel_angular_momenta(l_a, l_b);
    let highest = l_a.min(l_b);
    let mut matrix = vec![vec![0.0; channels.len()]; (highest + 1) as usize];
    for (row, entry) in matrix.iter_mut().enumerate() {
        let k = row as i32;
        for (column, &big_l) in channels.iter().enumerate() {
            let harmonic_at_pole =
                ((2 * big_l + 1) as f64 / (4.0 * std::f64::consts::PI)).sqrt();
            entry[column] = real_gaunt(l_a, k, l_b, k, big_l, 0) * harmonic_at_pole;
        }
    }
    matrix
}

/// Solves a small dense system by Gaussian elimination with partial pivoting.
///
/// Sizes here are at most `min(l_a, l_b) + 1`, so four for an `f`-`f` pair.
fn solve(mut matrix: Vec<Vec<f64>>, mut rhs: Vec<f64>) -> Option<Vec<f64>> {
    let size = rhs.len();
    for column in 0..size {
        let mut pivot = column;
        for row in column + 1..size {
            if matrix[row][column].abs() > matrix[pivot][column].abs() {
                pivot = row;
            }
        }
        if matrix[pivot][column].abs() < 1.0e-14 {
            return None;
        }
        matrix.swap(column, pivot);
        rhs.swap(column, pivot);
        for row in column + 1..size {
            let factor = matrix[row][column] / matrix[column][column];
            if factor == 0.0 {
                continue;
            }
            for inner in column..size {
                matrix[row][inner] -= factor * matrix[column][inner];
            }
            rhs[row] -= factor * rhs[column];
        }
    }
    let mut solution = vec![0.0; size];
    for row in (0..size).rev() {
        let mut total = rhs[row];
        for column in row + 1..size {
            total -= matrix[row][column] * solution[column];
        }
        solution[row] = total / matrix[row][row];
    }
    Some(solution)
}

/// Evaluates one diatomic-frame channel value and its radial derivative.
fn diatomic_value_and_derivative(
    a: &SlaterShell,
    b: &SlaterShell,
    m: i32,
    separation: f64,
    operator: TwoCentreOperator,
) -> (f64, f64) {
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
    // The diatomic frame with parallel axes is AxisConvention::CommonFrame; the
    // invariant expansion is only valid when both harmonics share axes.
    let frame = AxisConvention::CommonFrame;
    match operator {
        TwoCentreOperator::Overlap => (
            overlap_two_centre(&primitive_a, &primitive_b, separation, frame),
            overlap_two_centre_derivative(&primitive_a, &primitive_b, separation, frame),
        ),
        TwoCentreOperator::Kinetic => (
            kinetic_two_centre(&primitive_a, &primitive_b, separation, frame),
            kinetic_two_centre_derivative(&primitive_a, &primitive_b, separation, frame),
        ),
        TwoCentreOperator::NuclearAttractionOnA { charge } => (
            nuclear_attraction_on_centre_a(&primitive_a, &primitive_b, separation, charge, frame),
            nuclear_attraction_on_centre_a_derivative(
                &primitive_a,
                &primitive_b,
                separation,
                charge,
                frame,
            ),
        ),
        TwoCentreOperator::NuclearAttractionOnB { charge } => (
            nuclear_attraction_on_centre_b(&primitive_a, &primitive_b, separation, charge, frame),
            nuclear_attraction_on_centre_b_derivative(
                &primitive_a,
                &primitive_b,
                separation,
                charge,
                frame,
            ),
        ),
    }
}

/// Channel coefficients `f_L` and their radial derivatives `f_L'`.
fn channel_coefficients(
    a: &SlaterShell,
    b: &SlaterShell,
    separation: f64,
    operator: TwoCentreOperator,
) -> Option<(Vec<f64>, Vec<f64>)> {
    let highest = a.l.min(b.l);
    let mut values = Vec::with_capacity((highest + 1) as usize);
    let mut derivatives = Vec::with_capacity((highest + 1) as usize);
    for k in 0..=highest {
        let (value, derivative) = diatomic_value_and_derivative(a, b, k, separation, operator);
        values.push(value);
        derivatives.push(derivative);
    }
    let matrix = channel_matrix(a.l, b.l);
    let coefficients = solve(matrix.clone(), values)?;
    let coefficient_derivatives = solve(matrix, derivatives)?;
    Some((coefficients, coefficient_derivatives))
}

/// Rebuilds the molecular-frame block from the invariant expansion.
///
/// Numerically identical to [`super::rotation::two_centre_block`], and exists so
/// the expansion can be validated on its own before anything is differentiated
/// through it.
pub fn two_centre_block_from_channels(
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
        return block;
    }
    let Some((coefficients, _)) = channel_coefficients(a, b, separation, operator) else {
        return block;
    };
    let channels = channel_angular_momenta(a.l, b.l);

    for (channel_index, &big_l) in channels.iter().enumerate() {
        // g_L = f_L / R^L folds the radial power into the solid harmonic.
        let scale = coefficients[channel_index] / separation.powi(big_l);
        if scale == 0.0 {
            continue;
        }
        for big_m in -big_l..=big_l {
            let harmonic = solid_harmonics::component(
                big_l as usize,
                spherical_component_index(big_l as usize, big_m as isize),
            )
            .value(displacement);
            if harmonic == 0.0 {
                continue;
            }
            for mu_index in 0..a.len() {
                let mu = mu_index as i32 - a.l;
                for nu_index in 0..b.len() {
                    let nu = nu_index as i32 - b.l;
                    let coupling = real_gaunt(a.l, mu, b.l, nu, big_l, big_m);
                    if coupling != 0.0 {
                        block[mu_index][nu_index] += scale * coupling * harmonic;
                    }
                }
            }
        }
    }
    block
}

/// Analytic Cartesian gradient of a two-centre block.
///
/// Returns `gradient[axis][mu][nu]` = `d block[mu][nu] / d B_axis`, the
/// derivative with respect to the position of the **second** centre. Because
/// the block depends only on `B - A`, the derivative with respect to `A` is the
/// exact negative.
///
/// `axis` is `x, y, z` in the global molecular frame.
pub fn two_centre_block_gradient(
    a: &SlaterShell,
    b: &SlaterShell,
    operator: TwoCentreOperator,
) -> [Vec<Vec<f64>>; 3] {
    let displacement = [
        b.position[0] - a.position[0],
        b.position[1] - a.position[1],
        b.position[2] - a.position[2],
    ];
    let separation =
        (displacement[0].powi(2) + displacement[1].powi(2) + displacement[2].powi(2)).sqrt();
    let mut gradient = [
        vec![vec![0.0; b.len()]; a.len()],
        vec![vec![0.0; b.len()]; a.len()],
        vec![vec![0.0; b.len()]; a.len()],
    ];
    assert!(
        separation >= COINCIDENT_TOLERANCE,
        "the block gradient is undefined at coincident centres"
    );
    let Some((coefficients, coefficient_derivatives)) =
        channel_coefficients(a, b, separation, operator)
    else {
        return gradient;
    };
    let channels = channel_angular_momenta(a.l, b.l);

    for (channel_index, &big_l) in channels.iter().enumerate() {
        let f = coefficients[channel_index];
        let f_derivative = coefficient_derivatives[channel_index];
        // g_L = f_L R^-L,  g_L' = f_L' R^-L - L f_L R^-(L+1)
        let radial = separation.powi(big_l);
        let g = f / radial;
        let g_derivative = f_derivative / radial - big_l as f64 * f / (radial * separation);

        for big_m in -big_l..=big_l {
            let (harmonic, harmonic_gradient) = solid_harmonics::component(
                big_l as usize,
                spherical_component_index(big_l as usize, big_m as isize),
            )
            .value_and_gradient(displacement);

            for mu_index in 0..a.len() {
                let mu = mu_index as i32 - a.l;
                for nu_index in 0..b.len() {
                    let nu = nu_index as i32 - b.l;
                    let coupling = real_gaunt(a.l, mu, b.l, nu, big_l, big_m);
                    if coupling == 0.0 {
                        continue;
                    }
                    for axis in 0..3 {
                        // Radial term: g'(R) (d_axis / R) C, plus angular term
                        // g(R) dC/dd_axis.
                        gradient[axis][mu_index][nu_index] += coupling
                            * (g_derivative * (displacement[axis] / separation) * harmonic
                                + g * harmonic_gradient[axis]);
                    }
                }
            }
        }
    }
    gradient
}

/// Analytic Cartesian gradient of the dipole block.
///
/// Returns `gradient[axis][mu][nu][component]` = derivative of
/// `dipole_block[mu][nu][component]` with respect to `B_axis`. As for the
/// scalar operators, the derivative with respect to `A` is the exact negative.
///
/// # Construction
///
/// The dipole needs no separate invariant expansion. The operator about centre
/// A acts on the bra pointwise,
///
/// ```text
/// Z_{l_a}^mu(r_A_hat) * r_A Z_1^Lambda(r_A_hat)
///     = sum_{l,m} G(l_a mu; 1 Lambda; l m) * Z_l^m(r_A_hat)
/// ```
///
/// which is an identity between *functions* and therefore holds in any frame,
/// including the molecular one. So the dipole block about A is a Gaunt-weighted
/// sum of ordinary **overlap blocks** between a shifted shell `(n_a + 1, l)` on
/// A and the unchanged shell on B — and its gradient is the same sum of those
/// blocks' gradients. Both reuse [`two_centre_block_gradient`] unchanged rather
/// than introducing a four-index coupling.
///
/// The origin shift contributes `(A - O)_alpha * dS/dB`, since `A - O` does not
/// move with B.
pub fn dipole_block_gradient(
    a: &SlaterShell,
    b: &SlaterShell,
    origin: [f64; 3],
) -> [Vec<Vec<[f64; 3]>>; 3] {
    use super::primitive::radial_normalisation;

    // Cartesian component <- solid-harmonic M: x <- +1, y <- -1, z <- 0.
    const OPERATOR_M: [i32; 3] = [1, -1, 0];
    let scale = (4.0 * std::f64::consts::PI / 3.0).sqrt();
    // The reduction is an identity between unnormalised functions, so undo the
    // shifted shell's normalisation and apply the original one.
    let normalisation_ratio =
        radial_normalisation(a.n, a.zeta) / radial_normalisation(a.n + 1, a.zeta);

    let overlap_gradient = two_centre_block_gradient(a, b, TwoCentreOperator::Overlap);
    let to_centre_a = [
        a.position[0] - origin[0],
        a.position[1] - origin[1],
        a.position[2] - origin[2],
    ];

    let mut gradient: [Vec<Vec<[f64; 3]>>; 3] = [
        vec![vec![[0.0; 3]; b.len()]; a.len()],
        vec![vec![[0.0; 3]; b.len()]; a.len()],
        vec![vec![[0.0; 3]; b.len()]; a.len()],
    ];

    // Coupled shells on A: l = |l_a - 1| and l_a + 1, the parity-allowed pair.
    for coupled_l in channel_angular_momenta(a.l, 1) {
        let shifted = SlaterShell {
            n: a.n + 1,
            l: coupled_l,
            zeta: a.zeta,
            position: a.position,
        };
        // The overlap block already carries the full rotation, so its gradient
        // does too.
        let shifted_gradient = two_centre_block_gradient(&shifted, b, TwoCentreOperator::Overlap);

        for mu_index in 0..a.len() {
            let mu = mu_index as i32 - a.l;
            for (component, &big_m) in OPERATOR_M.iter().enumerate() {
                for m in -coupled_l..=coupled_l {
                    let coupling = real_gaunt(a.l, mu, 1, big_m, coupled_l, m);
                    if coupling == 0.0 {
                        continue;
                    }
                    let row = (m + coupled_l) as usize;
                    let weight = scale * normalisation_ratio * coupling;
                    for nu_index in 0..b.len() {
                        for axis in 0..3 {
                            gradient[axis][mu_index][nu_index][component] +=
                                weight * shifted_gradient[axis][row][nu_index];
                        }
                    }
                }
            }
        }
    }

    // Origin shift: (A - O)_component * dS/dB.
    for axis in 0..3 {
        for mu_index in 0..a.len() {
            for nu_index in 0..b.len() {
                for component in 0..3 {
                    gradient[axis][mu_index][nu_index][component] +=
                        to_centre_a[component] * overlap_gradient[axis][mu_index][nu_index];
                }
            }
        }
    }
    gradient
}
