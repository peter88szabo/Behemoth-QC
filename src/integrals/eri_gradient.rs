//! Shared value-and-gradient arithmetic for analytical ERI derivatives.
//!
//! Energy-only integral paths continue to use ordinary floating-point values.
//! The derivative engines use the compact forward-mode type in this file. An
//! ERI and nine independent Cartesian centre derivatives travel through the
//! same Boys evaluation, recurrence, contraction, and horizontal
//! transformation. Translational invariance restores the fourth centre.

use std::ops::{Add, AddAssign, Mul, MulAssign, Neg, Sub};

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx2",
    target_feature = "fma"
))]
use std::arch::x86_64::{
    _mm256_add_pd, _mm256_fmadd_pd, _mm256_loadu_pd, _mm256_mul_pd, _mm256_set1_pd,
    _mm256_storeu_pd, _mm256_sub_pd,
};

use crate::integrals::eri_obara_saika_primitive::{OsPrimitivePair, OsShell, PreparedOsShellPair};

/// Only three centre gradients are independent because a simultaneous
/// translation of all four Gaussian centres leaves an ERI unchanged. Carrying
/// nine components through the recurrence avoids one quarter of the derivative
/// arithmetic and scratch storage. The fourth gradient is restored exactly at
/// the public boundary.
pub(crate) const ERI_DERIVATIVE_COMPONENTS: usize = 9;

/// Adds two derivative vectors. Native AVX2 builds process the first eight
/// components as two vectors and retain the ninth scalar component. Portable
/// builds keep the original scalar loop exactly.
#[inline(always)]
fn derivative_add(
    left: &[f64; ERI_DERIVATIVE_COMPONENTS],
    right: &[f64; ERI_DERIVATIVE_COMPONENTS],
    result: &mut [f64; ERI_DERIVATIVE_COMPONENTS],
) {
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        target_feature = "fma"
    ))]
    // Safety: the compile-time feature guard guarantees AVX2 and FMA support.
    // Unaligned loads are intentional, and offsets zero and four each address
    // four elements wholly inside every nine-element derivative array.
    unsafe {
        for offset in [0, 4] {
            let lhs = _mm256_loadu_pd(left.as_ptr().add(offset));
            let rhs = _mm256_loadu_pd(right.as_ptr().add(offset));
            _mm256_storeu_pd(result.as_mut_ptr().add(offset), _mm256_add_pd(lhs, rhs));
        }
        result[8] = left[8] + right[8];
    }
    #[cfg(not(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        target_feature = "fma"
    )))]
    for component in 0..ERI_DERIVATIVE_COMPONENTS {
        result[component] = left[component] + right[component];
    }
}

#[inline(always)]
fn derivative_subtract(
    left: &[f64; ERI_DERIVATIVE_COMPONENTS],
    right: &[f64; ERI_DERIVATIVE_COMPONENTS],
    result: &mut [f64; ERI_DERIVATIVE_COMPONENTS],
) {
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        target_feature = "fma"
    ))]
    // Safety: the compile-time feature guard guarantees AVX2 and FMA support.
    // Unaligned loads are intentional, and offsets zero and four each address
    // four elements wholly inside every nine-element derivative array.
    unsafe {
        for offset in [0, 4] {
            let lhs = _mm256_loadu_pd(left.as_ptr().add(offset));
            let rhs = _mm256_loadu_pd(right.as_ptr().add(offset));
            _mm256_storeu_pd(result.as_mut_ptr().add(offset), _mm256_sub_pd(lhs, rhs));
        }
        result[8] = left[8] - right[8];
    }
    #[cfg(not(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        target_feature = "fma"
    )))]
    for component in 0..ERI_DERIVATIVE_COMPONENTS {
        result[component] = left[component] - right[component];
    }
}

#[inline(always)]
fn derivative_product(
    left: &[f64; ERI_DERIVATIVE_COMPONENTS],
    left_value: f64,
    right: &[f64; ERI_DERIVATIVE_COMPONENTS],
    right_value: f64,
    result: &mut [f64; ERI_DERIVATIVE_COMPONENTS],
) {
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        target_feature = "fma"
    ))]
    // Safety: the compile-time feature guard guarantees AVX2 and FMA support.
    // Unaligned loads are intentional, and offsets zero and four each address
    // four elements wholly inside every nine-element derivative array.
    unsafe {
        let left_scalar = _mm256_set1_pd(left_value);
        let right_scalar = _mm256_set1_pd(right_value);
        for offset in [0, 4] {
            let lhs = _mm256_loadu_pd(left.as_ptr().add(offset));
            let rhs = _mm256_loadu_pd(right.as_ptr().add(offset));
            let right_term = _mm256_mul_pd(rhs, left_scalar);
            let product = _mm256_fmadd_pd(lhs, right_scalar, right_term);
            _mm256_storeu_pd(result.as_mut_ptr().add(offset), product);
        }
        result[8] = left[8] * right_value + left_value * right[8];
    }
    #[cfg(not(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        target_feature = "fma"
    )))]
    for component in 0..ERI_DERIVATIVE_COMPONENTS {
        result[component] = left[component] * right_value + left_value * right[component];
    }
}

#[inline(always)]
fn derivative_scale(
    source: &[f64; ERI_DERIVATIVE_COMPONENTS],
    scale: f64,
    result: &mut [f64; ERI_DERIVATIVE_COMPONENTS],
) {
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        target_feature = "fma"
    ))]
    // Safety: the compile-time feature guard guarantees AVX2 and FMA support.
    // Unaligned loads are intentional, and offsets zero and four each address
    // four elements wholly inside every nine-element derivative array.
    unsafe {
        let factor = _mm256_set1_pd(scale);
        for offset in [0, 4] {
            let value = _mm256_loadu_pd(source.as_ptr().add(offset));
            _mm256_storeu_pd(
                result.as_mut_ptr().add(offset),
                _mm256_mul_pd(value, factor),
            );
        }
        result[8] = source[8] * scale;
    }
    #[cfg(not(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        target_feature = "fma"
    )))]
    for component in 0..ERI_DERIVATIVE_COMPONENTS {
        result[component] = source[component] * scale;
    }
}

/// One ERI together with derivatives for centres A, B, C, and D.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct EriValueAndGradient {
    /// Contracted Cartesian ERI value in Hartree.
    pub value: f64,
    /// Cartesian derivatives for Gaussian centres A, B, C, and D.
    pub center_derivatives: [[f64; 3]; 4],
}

/// Internal forward-mode value used only when derivatives are requested.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct EriJet {
    pub(crate) value: f64,
    pub(crate) derivative: [f64; ERI_DERIVATIVE_COMPONENTS],
}

impl EriJet {
    pub(crate) const ZERO: Self = Self {
        value: 0.0,
        derivative: [0.0; ERI_DERIVATIVE_COMPONENTS],
    };

    #[inline(always)]
    pub(crate) const fn constant(value: f64) -> Self {
        Self {
            value,
            derivative: [0.0; ERI_DERIVATIVE_COMPONENTS],
        }
    }

    #[inline(always)]
    pub(crate) fn coordinate(value: f64, center: usize, axis: usize) -> Self {
        let mut result = Self::constant(value);
        if center < 3 {
            result.derivative[3 * center + axis] = 1.0;
        }
        result
    }

    /// Applies the derivative identity dF_m(T)/dT = -F_(m+1)(T).
    #[inline(always)]
    pub(crate) fn boys(value: f64, next_order: f64, argument: Self) -> Self {
        let mut result = Self::constant(value);
        derivative_scale(&argument.derivative, -next_order, &mut result.derivative);
        result
    }

    #[inline]
    pub(crate) fn into_public(self) -> EriValueAndGradient {
        let mut center_derivatives = [[0.0; 3]; 4];
        for center in 0..3 {
            for axis in 0..3 {
                center_derivatives[center][axis] = self.derivative[3 * center + axis];
            }
        }
        for axis in 0..3 {
            center_derivatives[3][axis] = -center_derivatives[0][axis]
                - center_derivatives[1][axis]
                - center_derivatives[2][axis];
        }
        EriValueAndGradient {
            value: self.value,
            center_derivatives,
        }
    }

    #[inline(always)]
    pub(crate) fn powi(self, exponent: usize) -> Self {
        if exponent == 0 {
            return Self::constant(1.0);
        }
        let value = self.value.powi(exponent as i32);
        let derivative_factor = exponent as f64 * self.value.powi(exponent as i32 - 1);
        let mut result = Self::constant(value);
        derivative_scale(&self.derivative, derivative_factor, &mut result.derivative);
        result
    }
}

impl Add for EriJet {
    type Output = Self;

    #[inline(always)]
    fn add(self, rhs: Self) -> Self::Output {
        let mut result = Self::constant(self.value + rhs.value);
        derivative_add(&self.derivative, &rhs.derivative, &mut result.derivative);
        result
    }
}

impl AddAssign for EriJet {
    #[inline(always)]
    fn add_assign(&mut self, rhs: Self) {
        self.value += rhs.value;
        let original = self.derivative;
        derivative_add(&original, &rhs.derivative, &mut self.derivative);
    }
}

impl Sub for EriJet {
    type Output = Self;

    #[inline(always)]
    fn sub(self, rhs: Self) -> Self::Output {
        let mut result = Self::constant(self.value - rhs.value);
        derivative_subtract(&self.derivative, &rhs.derivative, &mut result.derivative);
        result
    }
}

impl Neg for EriJet {
    type Output = Self;

    #[inline(always)]
    fn neg(self) -> Self::Output {
        self * -1.0
    }
}

impl Mul for EriJet {
    type Output = Self;

    #[inline(always)]
    fn mul(self, rhs: Self) -> Self::Output {
        let mut result = Self::constant(self.value * rhs.value);
        derivative_product(
            &self.derivative,
            self.value,
            &rhs.derivative,
            rhs.value,
            &mut result.derivative,
        );
        result
    }
}

impl Mul<f64> for EriJet {
    type Output = Self;

    #[inline(always)]
    fn mul(self, rhs: f64) -> Self::Output {
        let mut result = Self::constant(self.value * rhs);
        derivative_scale(&self.derivative, rhs, &mut result.derivative);
        result
    }
}

impl Mul<EriJet> for f64 {
    type Output = EriJet;

    #[inline(always)]
    fn mul(self, rhs: EriJet) -> Self::Output {
        rhs * self
    }
}

impl MulAssign<f64> for EriJet {
    #[inline(always)]
    fn mul_assign(&mut self, rhs: f64) {
        self.value *= rhs;
        let original = self.derivative;
        derivative_scale(&original, rhs, &mut self.derivative);
    }
}

/// Coordinate-dependent data for one prepared primitive shell pair.
///
/// Exponents and screening ranks remain ordinary scalars. Only quantities that
/// vary with nuclear coordinates carry derivative components.
#[derive(Clone, Copy, Debug)]
pub(crate) struct GradientPrimitivePair {
    pub(crate) exponent_sum: f64,
    pub(crate) inverse_exponent_sum: f64,
    pub(crate) coefficient_times_inverse_exponent_sum: EriJet,
    pub(crate) screening_rank: f64,
    pub(crate) second_exponent: f64,
    pub(crate) product_center: [EriJet; 3],
    pub(crate) product_minus_first_center: [EriJet; 3],
}

/// Gradient-decorated primitive pairs for one ordered contracted shell pair.
///
/// This object is created lazily only for analytical-gradient jobs. Its values
/// are immutable and can therefore be shared by all Rayon workers.
#[derive(Clone, Debug)]
pub(crate) struct PreparedGradientShellPair {
    pub(crate) primitive_pairs: Vec<GradientPrimitivePair>,
}

impl PreparedGradientShellPair {
    pub(crate) fn from_energy_pair(
        pair: &PreparedOsShellPair,
        first_center: usize,
        second_center: usize,
    ) -> Self {
        Self {
            primitive_pairs: pair
                .primitive_pairs
                .iter()
                .map(|primitive| gradient_primitive_pair(primitive, first_center, second_center))
                .collect(),
        }
    }
}

/// Adds centre derivatives to an already prepared primitive pair.
///
/// Pair preparation remains shared with the energy path. The inexpensive work
/// here differentiates the Gaussian product coefficient and product centre,
/// retaining the sorted primitive order and screening data from that path.
pub(crate) fn gradient_primitive_pair(
    pair: &OsPrimitivePair,
    first_center: usize,
    second_center: usize,
) -> GradientPrimitivePair {
    let first_exponent = pair.exponent_sum - pair.second_exponent;
    let first_exponent_fraction = first_exponent * pair.inverse_exponent_sum;
    let second_exponent_fraction = pair.second_exponent * pair.inverse_exponent_sum;
    let mut coefficient = EriJet::constant(pair.coefficient_times_inverse_exponent_sum);
    let mut product_center = [EriJet::ZERO; 3];
    let mut product_minus_first_center = [EriJet::ZERO; 3];

    for axis in 0..3 {
        let coefficient_first_center_derivative = 2.0
            * first_exponent
            * pair.product_minus_first_center[axis]
            * pair.coefficient_times_inverse_exponent_sum;
        if first_center < 3 {
            coefficient.derivative[3 * first_center + axis] = coefficient_first_center_derivative;
        }
        if second_center < 3 {
            coefficient.derivative[3 * second_center + axis] = -coefficient_first_center_derivative;
        }

        let mut product = EriJet::constant(pair.product_center[axis]);
        if first_center < 3 {
            product.derivative[3 * first_center + axis] = first_exponent_fraction;
        }
        if second_center < 3 {
            product.derivative[3 * second_center + axis] = second_exponent_fraction;
        }
        product_center[axis] = product;

        let mut product_minus_first = EriJet::constant(pair.product_minus_first_center[axis]);
        if first_center < 3 {
            product_minus_first.derivative[3 * first_center + axis] = -second_exponent_fraction;
        }
        if second_center < 3 {
            product_minus_first.derivative[3 * second_center + axis] = second_exponent_fraction;
        }
        product_minus_first_center[axis] = product_minus_first;
    }

    GradientPrimitivePair {
        exponent_sum: pair.exponent_sum,
        inverse_exponent_sum: pair.inverse_exponent_sum,
        coefficient_times_inverse_exponent_sum: coefficient,
        screening_rank: pair.screening_rank,
        second_exponent: pair.second_exponent,
        product_center,
        product_minus_first_center,
    }
}

#[inline(always)]
pub(crate) fn center_displacement(
    first: &OsShell,
    second: &OsShell,
    first_center: usize,
    second_center: usize,
) -> [EriJet; 3] {
    [
        EriJet::coordinate(first.cent[0], first_center, 0)
            - EriJet::coordinate(second.cent[0], second_center, 0),
        EriJet::coordinate(first.cent[1], first_center, 1)
            - EriJet::coordinate(second.cent[1], second_center, 1),
        EriJet::coordinate(first.cent[2], first_center, 2)
            - EriJet::coordinate(second.cent[2], second_center, 2),
    ]
}

#[cfg(test)]
mod tests {
    use super::EriJet;

    #[test]
    fn product_rule_propagates_seeded_coordinates() {
        let x = EriJet::coordinate(2.0, 0, 0);
        let y = EriJet::coordinate(3.0, 1, 2);
        let product = x * y;
        assert_eq!(product.value, 6.0);
        assert_eq!(product.derivative[0], 3.0);
        assert_eq!(product.derivative[5], 2.0);
    }

    #[test]
    fn boys_chain_rule_uses_the_next_order() {
        let argument = EriJet::coordinate(0.4, 2, 1);
        let boys = EriJet::boys(0.8, 0.3, argument);
        assert_eq!(boys.value, 0.8);
        assert_eq!(boys.derivative[7], -0.3);
    }
}
