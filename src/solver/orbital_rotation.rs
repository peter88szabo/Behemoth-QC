//! Orbital rotation by the exponential of an antisymmetric generator.
//!
//! ```text
//! C(kappa) = C exp(kappa),    kappa^T = -kappa
//! ```
//!
//! The exponential of a real antisymmetric matrix is orthogonal, so the rotated
//! orbitals stay orthonormal to machine precision without a reorthogonalisation
//! step. That is the whole reason orbital optimisation is parameterised this
//! way rather than by the orbital coefficients directly: the constraint is
//! built into the parameterisation instead of being imposed afterwards.
//!
//! Behemoth has a `matrix_exp` already, but it is `pub(super)` inside
//! `moldyn/gle.rs` and written for the Langevin thermostat's propagator, so
//! this is a separate implementation. It lives in `solver` rather than beside
//! any one method because orbital rotation is not specific to one: pCCD's
//! orbital optimisation and direct-minimisation SCF use exactly the same
//! parameterisation.
//!
//! # Scaling and squaring
//!
//! A Taylor series for `exp(A)` converges for every `A`, but loses accuracy
//! when `||A||` is large because of cancellation between terms. Scaling the
//! argument down by `2^s` until its norm is below a half, summing there, and
//! squaring the result `s` times keeps every term well conditioned:
//! `exp(A) = [exp(A / 2^s)]^(2^s)`.

use ndarray::Array2;

/// Norm below which the Taylor series is summed directly.
const SCALING_THRESHOLD: f64 = 0.5;

/// Largest Taylor order used before the remainder is below rounding.
const MAX_TAYLOR_TERMS: usize = 24;

/// Builds an antisymmetric generator from the lower triangle of a gradient-like
/// matrix, so a step is a rotation by construction even if rounding has made
/// the input slightly asymmetric.
pub fn antisymmetrise(matrix: &Array2<f64>) -> Array2<f64> {
    let transposed = matrix.t().to_owned();
    (matrix - &transposed) * 0.5
}

/// Matrix exponential by scaling and squaring with a Taylor series.
pub fn matrix_exponential(generator: &Array2<f64>) -> Array2<f64> {
    let dimension = generator.nrows();
    let norm = generator.iter().fold(0.0f64, |acc, v| acc.max(v.abs()))
        * dimension as f64;

    let mut squarings = 0usize;
    let mut scale = 1.0f64;
    while norm * scale > SCALING_THRESHOLD {
        scale *= 0.5;
        squarings += 1;
        if squarings > 60 {
            break;
        }
    }

    let scaled = generator * scale;
    let mut result = Array2::<f64>::eye(dimension);
    let mut term = Array2::<f64>::eye(dimension);
    for order in 1..=MAX_TAYLOR_TERMS {
        term = term.dot(&scaled) / order as f64;
        let magnitude = term.iter().fold(0.0f64, |acc, v| acc.max(v.abs()));
        result += &term;
        if magnitude < 1.0e-18 {
            break;
        }
    }

    for _ in 0..squarings {
        result = result.dot(&result);
    }
    result
}

/// Applies a rotation to the active columns of a coefficient matrix.
///
/// Frozen orbitals outside `active` are left exactly as they were, which is
/// what keeps a frozen core frozen through an orbital optimisation.
pub fn rotate_active_orbitals(
    coefficients: &Array2<f64>,
    active: std::ops::Range<usize>,
    rotation: &Array2<f64>,
) -> Array2<f64> {
    let mut rotated = coefficients.clone();
    let block = coefficients.slice(ndarray::s![.., active.clone()]).to_owned();
    let updated = block.dot(rotation);
    rotated
        .slice_mut(ndarray::s![.., active])
        .assign(&updated);
    rotated
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn the_exponential_of_an_antisymmetric_generator_is_orthogonal() {
        let generator = antisymmetrise(&array![
            [0.0, 0.7, -0.3],
            [-0.7, 0.0, 1.1],
            [0.3, -1.1, 0.0]
        ]);
        let rotation = matrix_exponential(&generator);
        let product = rotation.t().dot(&rotation);
        for i in 0..3 {
            for j in 0..3 {
                let expected = if i == j { 1.0 } else { 0.0 };
                assert!(
                    (product[(i, j)] - expected).abs() < 1.0e-13,
                    "exp(kappa) must be orthogonal, got {} at ({i},{j})",
                    product[(i, j)]
                );
            }
        }
    }

    #[test]
    fn a_two_by_two_generator_reproduces_the_rotation_matrix() {
        // exp([[0, -theta], [theta, 0]]) is the plane rotation by theta, which
        // is the one case with a closed form to check against.
        let theta = 0.37_f64;
        let generator = array![[0.0, -theta], [theta, 0.0]];
        let rotation = matrix_exponential(&generator);
        assert!((rotation[(0, 0)] - theta.cos()).abs() < 1.0e-14);
        assert!((rotation[(0, 1)] + theta.sin()).abs() < 1.0e-14);
        assert!((rotation[(1, 0)] - theta.sin()).abs() < 1.0e-14);
        assert!((rotation[(1, 1)] - theta.cos()).abs() < 1.0e-14);
    }

    #[test]
    fn a_large_generator_still_exponentiates_orthogonally() {
        // Scaling and squaring earns its place here: the raw Taylor series
        // loses orthogonality badly at this magnitude.
        let generator = antisymmetrise(&Array2::from_shape_fn((6, 6), |(i, j)| {
            ((i * 7 + j * 3) % 11) as f64 - 5.0
        }));
        let rotation = matrix_exponential(&generator);
        let product = rotation.t().dot(&rotation);
        let error = (0..6)
            .flat_map(|i| (0..6).map(move |j| (i, j)))
            .map(|(i, j)| {
                let expected = if i == j { 1.0 } else { 0.0 };
                (product[(i, j)] - expected).abs()
            })
            .fold(0.0f64, f64::max);
        assert!(error < 1.0e-12, "orthogonality error {error:.3e}");
    }
}
