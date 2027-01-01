//! Cartesian-to-real-spherical transformations for normalized Gaussian shells.
//!
//! The coefficients follow Schlegel and Frisch, International Journal of
//! Quantum Chemistry 54, 83-87 (1995). Behemoth normalizes every Cartesian
//! component separately, so this module evaluates the paper's normalized
//! Cartesian-to-normalized-spherical coefficients. A common raw reference table uses
//! a different Cartesian normalization for d and higher functions and cannot
//! be copied directly.
//!
//! One transform has spherical rows and Cartesian columns. For d and higher
//! shells, rows follow the real-harmonic order m = -l through m = +l.
//! The p shell is the conventional special case px, py, pz and is
//! therefore the identity in Behemoth's Cartesian order.

use std::sync::OnceLock;

use crate::integrals::eri_gradient::{EriJet, EriValueAndGradient};
use crate::integrals::eri_obara_saika::n_cart;
use crate::numeric::factorials::{n_over_k, nfac};
use crate::numeric::tensor_contractions::{
    row_major_matrix_product, row_major_matrix_product_right_transposed,
};

/// Largest angular momentum supported by the molecular and auxiliary basis readers.
/// Def2 QZ correlation-fitting bases require i functions (l = 6).
pub const MAX_SPHERICAL_ANGULAR_MOMENTUM: usize = 6;

/// Number of pure real spherical functions in an angular-momentum shell.
#[inline]
pub const fn n_spherical(angular_momentum: usize) -> usize {
    2 * angular_momentum + 1
}

/// One nonzero Cartesian contribution to a real spherical function.
#[derive(Clone, Copy, Debug, PartialEq)]
struct TransformTerm {
    cartesian: usize,
    coefficient: f64,
}

/// Transformation from individually normalized Cartesian functions to
/// normalized real spherical functions for one shell.
#[derive(Clone, Debug)]
pub struct CartesianToSphericalTransform {
    angular_momentum: usize,
    matrix: Vec<f64>,
    rows: Vec<Vec<TransformTerm>>,
}

impl CartesianToSphericalTransform {
    fn new(angular_momentum: usize) -> Self {
        assert!(
            angular_momentum <= MAX_SPHERICAL_ANGULAR_MOMENTUM,
            "real spherical transformations currently support angular momentum through i"
        );

        let cartesian_count = n_cart(angular_momentum);
        let spherical_count = n_spherical(angular_momentum);
        let mut matrix = vec![0.0; spherical_count * cartesian_count];

        // In this convention, s and p retain Cartesian order. Starting at d,
        // real components are ordered by m.
        if angular_momentum <= 1 {
            for component in 0..cartesian_count {
                matrix[component * cartesian_count + component] = 1.0;
            }
        } else {
            for spherical in 0..spherical_count {
                let m = spherical as isize - angular_momentum as isize;
                let mut cartesian = 0usize;
                for lx in (0..=angular_momentum).rev() {
                    for ly in (0..=angular_momentum - lx).rev() {
                        let lz = angular_momentum - lx - ly;
                        let coefficient = normalized_real_coefficient(lx, ly, lz, m);
                        matrix[spherical * cartesian_count + cartesian] =
                            if coefficient.abs() < 1.0e-15 {
                                0.0
                            } else {
                                coefficient
                            };
                        cartesian += 1;
                    }
                }
            }
        }

        let rows = (0..spherical_count)
            .map(|spherical| {
                let row = &matrix[spherical * cartesian_count..(spherical + 1) * cartesian_count];
                row.iter()
                    .enumerate()
                    .filter_map(|(cartesian, &coefficient)| {
                        (coefficient != 0.0).then_some(TransformTerm {
                            cartesian,
                            coefficient,
                        })
                    })
                    .collect()
            })
            .collect();

        Self {
            angular_momentum,
            matrix,
            rows,
        }
    }

    /// Angular momentum represented by this transform.
    pub const fn angular_momentum(&self) -> usize {
        self.angular_momentum
    }

    /// Number of Cartesian columns.
    pub fn cartesian_count(&self) -> usize {
        n_cart(self.angular_momentum)
    }

    /// Number of pure spherical rows.
    pub const fn spherical_count(&self) -> usize {
        n_spherical(self.angular_momentum)
    }

    /// Row-major coefficient matrix with spherical rows and Cartesian columns.
    pub fn matrix(&self) -> &[f64] {
        &self.matrix
    }

    /// Returns one coefficient from the spherical-row, Cartesian-column matrix.
    pub fn coefficient(&self, spherical: usize, cartesian: usize) -> f64 {
        assert!(spherical < self.spherical_count());
        assert!(cartesian < self.cartesian_count());
        self.matrix[spherical * self.cartesian_count() + cartesian]
    }
}

/// Returns the cached normalized transform for one shell.
pub fn cartesian_to_spherical_transform(
    angular_momentum: usize,
) -> &'static CartesianToSphericalTransform {
    static TRANSFORMS: OnceLock<Vec<CartesianToSphericalTransform>> = OnceLock::new();
    assert!(
        angular_momentum <= MAX_SPHERICAL_ANGULAR_MOMENTUM,
        "real spherical transformations currently support angular momentum through i"
    );
    &TRANSFORMS.get_or_init(|| {
        (0..=MAX_SPHERICAL_ANGULAR_MOMENTUM)
            .map(CartesianToSphericalTransform::new)
            .collect()
    })[angular_momentum]
}

/// Small complex number used only while evaluating the Schlegel formula.
///
/// Keeping this private pair avoids adding a complex-number dependency to a
/// real-valued integral transformation.
#[derive(Clone, Copy, Debug, Default)]
struct ComplexCoefficient {
    real: f64,
    imaginary: f64,
}

impl ComplexCoefficient {
    fn scale(self, factor: f64) -> Self {
        Self {
            real: factor * self.real,
            imaginary: factor * self.imaginary,
        }
    }

    fn add(self, rhs: Self) -> Self {
        Self {
            real: self.real + rhs.real,
            imaginary: self.imaginary + rhs.imaginary,
        }
    }

    fn sub(self, rhs: Self) -> Self {
        Self {
            real: self.real - rhs.real,
            imaginary: self.imaginary - rhs.imaginary,
        }
    }
}

/// Coefficient of one normalized Cartesian Gaussian in a normalized complex
/// pure spherical Gaussian.
///
/// This is equation 15 of Schlegel and Frisch with the Condon-Shortley phase.
/// The real transformation below combines the positive and negative m members
/// without changing their normalization.
fn normalized_complex_coefficient(lx: usize, ly: usize, lz: usize, m: isize) -> ComplexCoefficient {
    let angular_momentum = lx + ly + lz;
    let absolute_m = m.unsigned_abs();
    if (lx + ly + absolute_m) % 2 != 0 {
        return ComplexCoefficient::default();
    }

    let j = ((lx + ly) as isize - absolute_m as isize) / 2;

    let numerator = factorial(2 * lx)
        * factorial(2 * ly)
        * factorial(2 * lz)
        * factorial(angular_momentum)
        * factorial(angular_momentum - absolute_m);
    let denominator = factorial(2 * angular_momentum)
        * factorial(angular_momentum + absolute_m)
        * factorial(lx)
        * factorial(ly)
        * factorial(lz);
    let mut leading = (numerator / denominator).sqrt() * 0.5_f64.powi(angular_momentum as i32)
        / factorial(angular_momentum);

    let maximum_i = (angular_momentum - absolute_m) / 2;
    let mut angular_sum = 0.0;
    for i in 0..=maximum_i {
        if (i as isize) < j {
            continue;
        }
        let term = binomial(angular_momentum as isize, i as isize)
            * binomial(i as isize, j)
            * factorial(2 * angular_momentum - 2 * i)
            / factorial(angular_momentum - absolute_m - 2 * i);
        if i % 2 == 0 {
            angular_sum += term;
        } else {
            angular_sum -= term;
        }
    }
    leading *= angular_sum;

    let mut azimuthal = ComplexCoefficient::default();
    for k in 0..=angular_momentum {
        let cartesian_power = lx as isize - 2 * k as isize;
        let term = binomial(j, k as isize) * binomial(absolute_m as isize, cartesian_power);
        if term == 0.0 {
            continue;
        }
        let phase = (absolute_m as isize - lx as isize + 2 * k as isize).rem_euclid(4);
        match phase {
            0 => azimuthal.real += term,
            1 => azimuthal.imaginary += term,
            2 => azimuthal.real -= term,
            3 => azimuthal.imaginary -= term,
            _ => unreachable!(),
        }
    }

    let mut result = azimuthal.scale(leading);
    if m >= 0 {
        if m % 2 != 0 {
            result = result.scale(-1.0);
        }
    } else {
        result.imaginary = -result.imaginary;
    }
    result
}

/// Coefficient for a normalized real spherical Gaussian in the local order.
fn normalized_real_coefficient(lx: usize, ly: usize, lz: usize, m: isize) -> f64 {
    if m == 0 {
        return normalized_complex_coefficient(lx, ly, lz, 0).real;
    }

    let absolute_m = m.unsigned_abs() as isize;
    let negative = normalized_complex_coefficient(lx, ly, lz, -absolute_m);
    let positive = normalized_complex_coefficient(lx, ly, lz, absolute_m);
    let condon_phase = if absolute_m % 2 == 0 { 1.0 } else { -1.0 };
    let inverse_sqrt_two = std::f64::consts::FRAC_1_SQRT_2;

    if m > 0 {
        // Cosine-like member: Y(-m) plus (-1)^m Y(+m), divided by sqrt(2).
        negative
            .add(positive.scale(condon_phase))
            .scale(inverse_sqrt_two)
            .real
    } else {
        // Sine-like member: i times Y(-m) minus (-1)^m Y(+m), divided by sqrt(2).
        // Multiplication by i changes the real part to minus the imaginary part.
        -negative
            .sub(positive.scale(condon_phase))
            .scale(inverse_sqrt_two)
            .imaginary
    }
}

#[inline]
fn factorial(value: usize) -> f64 {
    nfac(value as isize) as f64
}

#[inline]
fn binomial(n: isize, k: isize) -> f64 {
    if n < 0 || k < 0 || k > n {
        0.0
    } else {
        n_over_k(n, k) as f64
    }
}

/// Arithmetic required by a geometry-independent linear transformation.
///
/// Both energy scalars and fused value-and-gradient objects satisfy this small
/// interface. The four-index traversal is therefore shared without computing
/// derivative components during an energy-only calculation.
pub(crate) trait SphericalLinearValue: Copy + Default {
    const COMPONENTS: usize;

    fn add_scaled(accumulator: &mut Self, value: Self, coefficient: f64);
    fn component(self, component: usize) -> f64;
    fn set_component(&mut self, component: usize, value: f64);
}

impl SphericalLinearValue for f64 {
    const COMPONENTS: usize = 1;

    #[inline(always)]
    fn add_scaled(accumulator: &mut Self, value: Self, coefficient: f64) {
        *accumulator += coefficient * value;
    }

    #[inline(always)]
    fn component(self, component: usize) -> f64 {
        debug_assert_eq!(component, 0);
        self
    }

    #[inline(always)]
    fn set_component(&mut self, component: usize, value: f64) {
        debug_assert_eq!(component, 0);
        *self = value;
    }
}

impl SphericalLinearValue for EriValueAndGradient {
    const COMPONENTS: usize = 13;

    #[inline(always)]
    fn add_scaled(accumulator: &mut Self, value: Self, coefficient: f64) {
        accumulator.value += coefficient * value.value;
        for center in 0..4 {
            for axis in 0..3 {
                accumulator.center_derivatives[center][axis] +=
                    coefficient * value.center_derivatives[center][axis];
            }
        }
    }

    #[inline(always)]
    fn component(self, component: usize) -> f64 {
        if component == 0 {
            self.value
        } else {
            let derivative = component - 1;
            self.center_derivatives[derivative / 3][derivative % 3]
        }
    }

    #[inline(always)]
    fn set_component(&mut self, component: usize, value: f64) {
        if component == 0 {
            self.value = value;
        } else {
            let derivative = component - 1;
            self.center_derivatives[derivative / 3][derivative % 3] = value;
        }
    }
}

impl SphericalLinearValue for EriJet {
    const COMPONENTS: usize = 10;

    #[inline(always)]
    fn add_scaled(accumulator: &mut Self, value: Self, coefficient: f64) {
        accumulator.value += coefficient * value.value;
        for component in 0..crate::integrals::eri_gradient::ERI_DERIVATIVE_COMPONENTS {
            accumulator.derivative[component] += coefficient * value.derivative[component];
        }
    }

    #[inline(always)]
    fn component(self, component: usize) -> f64 {
        if component == 0 {
            self.value
        } else {
            self.derivative[component - 1]
        }
    }

    #[inline(always)]
    fn set_component(&mut self, component: usize, value: f64) {
        if component == 0 {
            self.value = value;
        } else {
            self.derivative[component - 1] = value;
        }
    }
}

/// Kronecker transform for one pair of shells.
///
/// Rows enumerate spherical function pairs and columns enumerate Cartesian
/// function pairs. The matrix is cached because only angular momenta determine
/// it, and every molecular shell quartet reuses one of the same few matrices.
#[derive(Clone, Debug)]
struct PairSphericalTransform {
    cartesian_count: usize,
    spherical_count: usize,
    identity: bool,
    matrix: Vec<f64>,
}

impl PairSphericalTransform {
    fn new(first_angular: usize, second_angular: usize) -> Self {
        let first = cartesian_to_spherical_transform(first_angular);
        let second = cartesian_to_spherical_transform(second_angular);
        let first_cartesian = first.cartesian_count();
        let second_cartesian = second.cartesian_count();
        let first_spherical = first.spherical_count();
        let second_spherical = second.spherical_count();
        let cartesian_count = first_cartesian * second_cartesian;
        let spherical_count = first_spherical * second_spherical;
        let identity = first_angular <= 1 && second_angular <= 1;
        let mut matrix = vec![0.0; spherical_count * cartesian_count];

        for first_sph in 0..first_spherical {
            for second_sph in 0..second_spherical {
                let row = first_sph * second_spherical + second_sph;
                for first_cart in 0..first_cartesian {
                    let first_coefficient = first.coefficient(first_sph, first_cart);
                    if first_coefficient == 0.0 {
                        continue;
                    }
                    for second_cart in 0..second_cartesian {
                        let coefficient =
                            first_coefficient * second.coefficient(second_sph, second_cart);
                        if coefficient != 0.0 {
                            let column = first_cart * second_cartesian + second_cart;
                            matrix[row * cartesian_count + column] = coefficient;
                        }
                    }
                }
            }
        }

        Self {
            cartesian_count,
            spherical_count,
            identity,
            matrix,
        }
    }
}

fn pair_spherical_transform(
    first_angular: usize,
    second_angular: usize,
) -> &'static PairSphericalTransform {
    static PAIR_TRANSFORMS: OnceLock<Vec<PairSphericalTransform>> = OnceLock::new();
    let angular_count = MAX_SPHERICAL_ANGULAR_MOMENTUM + 1;
    assert!(first_angular < angular_count && second_angular < angular_count);
    &PAIR_TRANSFORMS.get_or_init(|| {
        let mut transforms = Vec::with_capacity(angular_count * angular_count);
        for first in 0..angular_count {
            for second in 0..angular_count {
                transforms.push(PairSphericalTransform::new(first, second));
            }
        }
        transforms
    })[first_angular * angular_count + second_angular]
}

/// Reusable floating-point buffers for pairwise rank-four transformations.
#[derive(Clone, Debug, Default)]
pub(crate) struct PairwiseSphericalScratch {
    packed_cartesian: Vec<f64>,
    left_transformed: Vec<f64>,
    component_rows: Vec<f64>,
    transformed_components: Vec<f64>,
}

/// Applies a rank-four Cartesian-to-spherical transformation as two matrix products.
///
/// The Cartesian and spherical shell indices are grouped into AB and CD pairs.
/// This evaluates K_AB times G times transpose of K_CD. Identity s and p pairs
/// bypass their corresponding product entirely.
pub(crate) fn transform_four_index_pairwise<T>(
    angular: [usize; 4],
    cartesian: &[T],
    scratch: &mut PairwiseSphericalScratch,
    spherical: &mut [T],
) where
    T: SphericalLinearValue,
{
    let left = pair_spherical_transform(angular[0], angular[1]);
    let right = pair_spherical_transform(angular[2], angular[3]);
    let cartesian_length = left.cartesian_count * right.cartesian_count;
    let spherical_length = left.spherical_count * right.spherical_count;
    assert_eq!(cartesian.len(), cartesian_length);
    assert_eq!(spherical.len(), spherical_length);

    if left.identity && right.identity {
        spherical.copy_from_slice(cartesian);
        return;
    }

    // Scalars already have the matrix layout required by both products. This
    // avoids component packing in the energy-only hot path.
    if T::COMPONENTS == 1 {
        scratch.packed_cartesian.resize(cartesian_length, 0.0);
        for (destination, &source) in scratch.packed_cartesian.iter_mut().zip(cartesian) {
            *destination = source.component(0);
        }

        let final_values = if left.identity {
            &scratch.packed_cartesian[..cartesian_length]
        } else {
            let length = left.spherical_count * right.cartesian_count;
            scratch.left_transformed.resize(length, 0.0);
            row_major_matrix_product(
                left.spherical_count,
                left.cartesian_count,
                right.cartesian_count,
                &left.matrix,
                &scratch.packed_cartesian[..cartesian_length],
                &mut scratch.left_transformed[..length],
            );
            &scratch.left_transformed[..length]
        };

        if right.identity {
            for (destination, &value) in spherical.iter_mut().zip(final_values) {
                destination.set_component(0, value);
            }
        } else {
            scratch.transformed_components.resize(spherical_length, 0.0);
            row_major_matrix_product_right_transposed(
                left.spherical_count,
                right.cartesian_count,
                right.spherical_count,
                final_values,
                &right.matrix,
                &mut scratch.transformed_components[..spherical_length],
            );
            for (destination, &value) in spherical
                .iter_mut()
                .zip(&scratch.transformed_components[..spherical_length])
            {
                destination.set_component(0, value);
            }
        }
        return;
    }

    // Pack all value and derivative planes next to one another. The first
    // product then transforms every plane in one operation instead of issuing
    // one small matrix call for each derivative component.
    let components = T::COMPONENTS;
    let packed_columns = components * right.cartesian_count;
    let packed_length = left.cartesian_count * packed_columns;
    scratch.packed_cartesian.resize(packed_length, 0.0);
    for left_cartesian in 0..left.cartesian_count {
        for component in 0..components {
            let destination = left_cartesian * packed_columns + component * right.cartesian_count;
            let source = left_cartesian * right.cartesian_count;
            for right_cartesian in 0..right.cartesian_count {
                scratch.packed_cartesian[destination + right_cartesian] =
                    cartesian[source + right_cartesian].component(component);
            }
        }
    }

    let first_rows = left.spherical_count;
    let first_length = first_rows * packed_columns;
    if left.identity {
        scratch.left_transformed.resize(first_length, 0.0);
        scratch.left_transformed[..first_length]
            .copy_from_slice(&scratch.packed_cartesian[..first_length]);
    } else {
        scratch.left_transformed.resize(first_length, 0.0);
        row_major_matrix_product(
            first_rows,
            left.cartesian_count,
            packed_columns,
            &left.matrix,
            &scratch.packed_cartesian[..packed_length],
            &mut scratch.left_transformed[..first_length],
        );
    }

    // Reorder from spherical-AB by component-CD to component-AB by CD. The
    // second product can then transform all components as a single tall matrix.
    let component_row_count = components * first_rows;
    let component_rows_length = component_row_count * right.cartesian_count;
    scratch.component_rows.resize(component_rows_length, 0.0);
    for left_spherical in 0..first_rows {
        for component in 0..components {
            let source = left_spherical * packed_columns + component * right.cartesian_count;
            let destination = (component * first_rows + left_spherical) * right.cartesian_count;
            scratch.component_rows[destination..destination + right.cartesian_count]
                .copy_from_slice(&scratch.left_transformed[source..source + right.cartesian_count]);
        }
    }

    let transformed_length = component_row_count * right.spherical_count;
    scratch
        .transformed_components
        .resize(transformed_length, 0.0);
    if right.identity {
        scratch.transformed_components[..transformed_length]
            .copy_from_slice(&scratch.component_rows[..transformed_length]);
    } else {
        row_major_matrix_product_right_transposed(
            component_row_count,
            right.cartesian_count,
            right.spherical_count,
            &scratch.component_rows[..component_rows_length],
            &right.matrix,
            &mut scratch.transformed_components[..transformed_length],
        );
    }

    for left_spherical in 0..first_rows {
        for right_spherical in 0..right.spherical_count {
            let destination =
                &mut spherical[left_spherical * right.spherical_count + right_spherical];
            for component in 0..components {
                let source = (component * first_rows + left_spherical) * right.spherical_count
                    + right_spherical;
                destination.set_component(component, scratch.transformed_components[source]);
            }
        }
    }
}

/// Reusable storage for a four-index Cartesian-to-spherical transformation.
#[derive(Clone, Debug, Default)]
pub(crate) struct FourIndexSphericalScratch<T> {
    first: Vec<T>,
    second: Vec<T>,
}

/// Reusable storage for the sparse and pair-matrix transformation routes.
///
/// Low angular momenta have very sparse transformation rows, while larger
/// shell blocks can provide enough arithmetic for a pair GEMM to be useful.
/// Keeping both workspaces avoids allocation when the route changes between
/// shell quartets in a mixed basis.
#[derive(Clone, Debug, Default)]
pub(crate) struct AdaptiveSphericalScratch<T> {
    sparse: FourIndexSphericalScratch<T>,
    pair_matrix: PairwiseSphericalScratch,
}

/// Applies normalized transforms to all four indices of one Cartesian shell
/// block. Input and output both use a, b, c, d order with d contiguous.
pub(crate) fn transform_four_index<T>(
    angular: [usize; 4],
    cartesian: &[T],
    scratch: &mut FourIndexSphericalScratch<T>,
    spherical: &mut [T],
) where
    T: SphericalLinearValue,
{
    let transforms = angular.map(cartesian_to_spherical_transform);
    let [ca, cb, cc, cd] = angular.map(n_cart);
    let [sa, sb, sc, sd] = angular.map(n_spherical);
    assert_eq!(cartesian.len(), ca * cb * cc * cd);
    assert_eq!(spherical.len(), sa * sb * sc * sd);

    // The normalized s and p transforms are identities in Behemoth's ordering.
    // This is the dominant shell class in split-valence and cc-pVDZ workloads,
    // so copying the completed jet block avoids four redundant sparse passes.
    if angular.iter().all(|&value| value <= 1) {
        spherical.copy_from_slice(cartesian);
        return;
    }

    let first_length = ca * cb * cc * sd;
    let second_length = ca * cb * sc * sd;
    let third_length = ca * sb * sc * sd;
    let required_first = first_length.max(third_length);
    if scratch.first.len() < required_first {
        scratch.first.resize(required_first, T::default());
    }
    if scratch.second.len() < second_length {
        scratch.second.resize(second_length, T::default());
    }

    // Transform d first because it is contiguous in the shell-block layout.
    {
        let first = &mut scratch.first[..first_length];
        for ia in 0..ca {
            for ib in 0..cb {
                for ic in 0..cc {
                    let source_start = ((ia * cb + ib) * cc + ic) * cd;
                    let destination_start = ((ia * cb + ib) * cc + ic) * sd;
                    for id in 0..sd {
                        let mut value = T::default();
                        for term in &transforms[3].rows[id] {
                            T::add_scaled(
                                &mut value,
                                cartesian[source_start + term.cartesian],
                                term.coefficient,
                            );
                        }
                        first[destination_start + id] = value;
                    }
                }
            }
        }
    }

    // Transform c while preserving d as the contiguous dimension.
    {
        let first = &scratch.first[..first_length];
        let second = &mut scratch.second[..second_length];
        for ia in 0..ca {
            for ib in 0..cb {
                for ic in 0..sc {
                    for id in 0..sd {
                        let mut value = T::default();
                        for term in &transforms[2].rows[ic] {
                            let source = ((ia * cb + ib) * cc + term.cartesian) * sd + id;
                            T::add_scaled(&mut value, first[source], term.coefficient);
                        }
                        second[((ia * cb + ib) * sc + ic) * sd + id] = value;
                    }
                }
            }
        }
    }

    // The first buffer is no longer needed by the c transformation and can be
    // reused for the b-transformed intermediate.
    {
        let second = &scratch.second[..second_length];
        let first = &mut scratch.first[..third_length];
        for ia in 0..ca {
            for ib in 0..sb {
                for ic in 0..sc {
                    for id in 0..sd {
                        let mut value = T::default();
                        for term in &transforms[1].rows[ib] {
                            let source = ((ia * cb + term.cartesian) * sc + ic) * sd + id;
                            T::add_scaled(&mut value, second[source], term.coefficient);
                        }
                        first[((ia * sb + ib) * sc + ic) * sd + id] = value;
                    }
                }
            }
        }
    }

    // Transform a directly into caller storage.
    let first = &scratch.first[..third_length];
    for ia in 0..sa {
        for ib in 0..sb {
            for ic in 0..sc {
                for id in 0..sd {
                    let mut value = T::default();
                    for term in &transforms[0].rows[ia] {
                        let source = ((term.cartesian * sb + ib) * sc + ic) * sd + id;
                        T::add_scaled(&mut value, first[source], term.coefficient);
                    }
                    spherical[((ia * sb + ib) * sc + ic) * sd + id] = value;
                }
            }
        }
    }
}

/// Applies the adjoint of the normalized four-index Cartesian-to-spherical
/// transformation to a scalar coefficient block.
///
/// If the forward transformation is written as spherical = T cartesian, this
/// routine evaluates cartesian coefficients = transpose(T) spherical
/// coefficients. Moving the transformation from a multi-component integral
/// tensor to a scalar density tensor avoids repeating identical linear algebra
/// for every integral derivative component.
pub(crate) fn transform_four_index_adjoint_scalar(
    angular: [usize; 4],
    spherical: &[f64],
    scratch: &mut FourIndexSphericalScratch<f64>,
    cartesian: &mut [f64],
) {
    let transforms = angular.map(cartesian_to_spherical_transform);
    let [ca, cb, cc, cd] = angular.map(n_cart);
    let [sa, sb, sc, sd] = angular.map(n_spherical);
    assert_eq!(spherical.len(), sa * sb * sc * sd);
    assert_eq!(cartesian.len(), ca * cb * cc * cd);

    // The normalized s and p transformations are exact identities in
    // Behemoth's component order. Most cc-pVDZ quartets contain only these
    // shells, so bypass all four work buffers and sparse traversals at once.
    if angular.iter().all(|&value| value <= 1) {
        cartesian.copy_from_slice(spherical);
        return;
    }

    // When exactly one shell is nontrivial, the other three transforms are
    // identities. Apply only that axis, without Kronecker identity traversals
    // or the general path's intermediate copies (common for RI auxiliaries).
    let mut nontrivial = angular.iter().enumerate().filter(|(_, l)| **l > 1);
    if let Some((axis, _)) = nontrivial.next() {
        if nontrivial.next().is_none() {
            let spherical_shape = [sa, sb, sc, sd];
            let cartesian_shape = [ca, cb, cc, cd];
            let outer: usize = spherical_shape[..axis].iter().product();
            let inner: usize = spherical_shape[axis + 1..].iter().product();
            let spherical_width = spherical_shape[axis];
            let cartesian_width = cartesian_shape[axis];
            cartesian.fill(0.0);
            for prefix in 0..outer {
                for component in 0..spherical_width {
                    let source = (prefix * spherical_width + component) * inner;
                    for term in &transforms[axis].rows[component] {
                        let destination = (prefix * cartesian_width + term.cartesian) * inner;
                        for suffix in 0..inner {
                            let coefficient = spherical[source + suffix];
                            if coefficient != 0.0 {
                                cartesian[destination + suffix] += term.coefficient * coefficient;
                            }
                        }
                    }
                }
            }
            return;
        }
    }

    // For the s, p, and d shell classes used by cc-pVDZ, expand only the
    // nonzero spherical coefficients. Canonical quartet symmetry leaves much
    // of this block zero, so a direct sparse Kronecker scatter avoids touching
    // dense intermediates that cannot contribute to the molecular gradient.
    if angular.iter().all(|&value| value <= 2) {
        cartesian.fill(0.0);
        for ia in 0..sa {
            for ib in 0..sb {
                for ic in 0..sc {
                    let source_start = ((ia * sb + ib) * sc + ic) * sd;
                    for id in 0..sd {
                        let coefficient = spherical[source_start + id];
                        if coefficient == 0.0 {
                            continue;
                        }
                        for term_a in &transforms[0].rows[ia] {
                            let coefficient_a = coefficient * term_a.coefficient;
                            for term_b in &transforms[1].rows[ib] {
                                let coefficient_ab = coefficient_a * term_b.coefficient;
                                for term_c in &transforms[2].rows[ic] {
                                    let coefficient_abc = coefficient_ab * term_c.coefficient;
                                    let destination_start =
                                        ((term_a.cartesian * cb + term_b.cartesian) * cc
                                            + term_c.cartesian)
                                            * cd;
                                    for term_d in &transforms[3].rows[id] {
                                        cartesian[destination_start + term_d.cartesian] +=
                                            coefficient_abc * term_d.coefficient;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        return;
    }

    let first_length = sa * sb * sc * cd;
    let second_length = sa * sb * cc * cd;
    let third_length = sa * cb * cc * cd;
    let required_first = first_length.max(third_length);
    if scratch.first.len() < required_first {
        scratch.first.resize(required_first, 0.0);
    }
    if scratch.second.len() < second_length {
        scratch.second.resize(second_length, 0.0);
    }

    // Apply transpose(T_d). Cartesian d remains contiguous in the shell block.
    {
        let first = &mut scratch.first[..first_length];
        if angular[3] <= 1 {
            first.copy_from_slice(spherical);
        } else {
            first.fill(0.0);
            for ia in 0..sa {
                for ib in 0..sb {
                    for ic in 0..sc {
                        let source_start = ((ia * sb + ib) * sc + ic) * sd;
                        let destination_start = ((ia * sb + ib) * sc + ic) * cd;
                        for id in 0..sd {
                            let coefficient = spherical[source_start + id];
                            if coefficient == 0.0 {
                                continue;
                            }
                            for term in &transforms[3].rows[id] {
                                first[destination_start + term.cartesian] +=
                                    coefficient * term.coefficient;
                            }
                        }
                    }
                }
            }
        }
    }

    // Apply transpose(T_c), preserving Cartesian d as the contiguous index.
    {
        let first = &scratch.first[..first_length];
        let second = &mut scratch.second[..second_length];
        if angular[2] <= 1 {
            second.copy_from_slice(first);
        } else {
            second.fill(0.0);
            for ia in 0..sa {
                for ib in 0..sb {
                    for ic in 0..sc {
                        let source = ((ia * sb + ib) * sc + ic) * cd;
                        for term in &transforms[2].rows[ic] {
                            let destination = ((ia * sb + ib) * cc + term.cartesian) * cd;
                            for id in 0..cd {
                                second[destination + id] += term.coefficient * first[source + id];
                            }
                        }
                    }
                }
            }
        }
    }

    // Reuse the first buffer for transpose(T_b).
    {
        let second = &scratch.second[..second_length];
        let first = &mut scratch.first[..third_length];
        if angular[1] <= 1 {
            first.copy_from_slice(second);
        } else {
            first.fill(0.0);
            for ia in 0..sa {
                for ib in 0..sb {
                    for term in &transforms[1].rows[ib] {
                        for ic in 0..cc {
                            let source = ((ia * sb + ib) * cc + ic) * cd;
                            let destination = ((ia * cb + term.cartesian) * cc + ic) * cd;
                            for id in 0..cd {
                                first[destination + id] += term.coefficient * second[source + id];
                            }
                        }
                    }
                }
            }
        }
    }

    // Apply transpose(T_a) directly into caller-owned Cartesian storage.
    let first = &scratch.first[..third_length];
    if angular[0] <= 1 {
        cartesian.copy_from_slice(first);
    } else {
        cartesian.fill(0.0);
        for ia in 0..sa {
            for term in &transforms[0].rows[ia] {
                for ib in 0..cb {
                    for ic in 0..cc {
                        let source = ((ia * cb + ib) * cc + ic) * cd;
                        let destination = ((term.cartesian * cb + ib) * cc + ic) * cd;
                        for id in 0..cd {
                            cartesian[destination + id] += term.coefficient * first[source + id];
                        }
                    }
                }
            }
        }
    }
}

/// Applies one nonidentity scalar mode contraction. Processing contiguous
/// trailing components together preserves coefficient order and permits SIMD.
fn transform_energy_axis(
    angular: usize,
    dimensions: [usize; 4],
    axis: usize,
    source: &[f64],
    destination: &mut [f64],
) {
    let outer = dimensions[..axis].iter().product::<usize>();
    let inner = dimensions[axis + 1..].iter().product::<usize>();
    let cartesian_count = dimensions[axis];
    let spherical_count = n_spherical(angular);
    let transform = cartesian_to_spherical_transform(angular);
    assert_eq!(source.len(), outer * cartesian_count * inner);
    assert_eq!(destination.len(), outer * spherical_count * inner);
    for block in 0..outer {
        for (component, row) in transform.rows.iter().enumerate() {
            let start = (block * spherical_count + component) * inner;
            let output = &mut destination[start..start + inner];
            output.fill(0.0);
            for term in row {
                let start = (block * cartesian_count + term.cartesian) * inner;
                let input = &source[start..start + inner];
                for (output, &input) in output.iter_mut().zip(input) {
                    *output += term.coefficient * input;
                }
            }
        }
    }
}

/// Energy-only sparse transformation: skip every identity s/p axis and write
/// the last active contraction directly to caller storage. The contraction
/// order remains d, c, b, a, as in the general four-mode sparse routine.
pub(crate) fn transform_four_index_energy(
    angular: [usize; 4],
    cartesian: &[f64],
    scratch: &mut AdaptiveSphericalScratch<f64>,
    spherical: &mut [f64],
) {
    let active_count = angular.iter().filter(|&&l| l > 1).count();
    let mut dimensions = angular.map(n_cart);
    let mut source_length = dimensions.iter().product::<usize>();
    assert_eq!(cartesian.len(), source_length);
    assert_eq!(
        spherical.len(),
        angular.map(n_spherical).iter().product::<usize>()
    );
    if active_count == 0 {
        spherical.copy_from_slice(cartesian);
        return;
    }
    for (stage, axis) in (0..4).rev().filter(|&axis| angular[axis] > 1).enumerate() {
        let destination_length = source_length / dimensions[axis] * n_spherical(angular[axis]);
        if stage + 1 == active_count {
            let source = if stage == 0 {
                cartesian
            } else if stage % 2 == 1 {
                &scratch.sparse.first[..source_length]
            } else {
                &scratch.sparse.second[..source_length]
            };
            transform_energy_axis(angular[axis], dimensions, axis, source, spherical);
        } else if stage % 2 == 0 {
            if scratch.sparse.first.len() < destination_length {
                scratch.sparse.first.resize(destination_length, 0.0);
            }
            let source = if stage == 0 {
                cartesian
            } else {
                &scratch.sparse.second[..source_length]
            };
            transform_energy_axis(
                angular[axis],
                dimensions,
                axis,
                source,
                &mut scratch.sparse.first[..destination_length],
            );
        } else {
            if scratch.sparse.second.len() < destination_length {
                scratch.sparse.second.resize(destination_length, 0.0);
            }
            transform_energy_axis(
                angular[axis],
                dimensions,
                axis,
                &scratch.sparse.first[..source_length],
                &mut scratch.sparse.second[..destination_length],
            );
        }
        dimensions[axis] = n_spherical(angular[axis]);
        source_length = destination_length;
    }
}

/// Selects the appropriate rank-four transformation for one shell quartet.
///
/// Scalar s, p, and d blocks contain so few nonzero coefficients that sparse
/// mode contractions require less arithmetic than dense pair matrices. Fused
/// derivative jets carry ten planes, however, and the pair route transforms all
/// planes in two packed matrix products. It is therefore selected from d shells
/// upward for derivative jets in a single-worker calculation. Parallel builds
/// retain shell-local sparse work and avoid nested BLAS calls inside workers.
pub(crate) fn transform_four_index_adaptive<T>(
    angular: [usize; 4],
    cartesian: &[T],
    scratch: &mut AdaptiveSphericalScratch<T>,
    spherical: &mut [T],
) where
    T: SphericalLinearValue,
{
    let pair_matrix_threshold = if T::COMPONENTS > 1 { 2 } else { 3 };
    let has_large_shell = angular.iter().any(|&value| value >= pair_matrix_threshold);
    let single_worker = rayon::current_num_threads() == 1;
    if has_large_shell && single_worker {
        transform_four_index_pairwise(angular, cartesian, &mut scratch.pair_matrix, spherical);
    } else {
        transform_four_index(angular, cartesian, &mut scratch.sparse, spherical);
    }
}

/// Convenience conversion for an already evaluated Cartesian ERI shell block.
///
/// Repeated calculations should use SphericalEriEngine, which retains the two
/// intermediate buffers instead of allocating them for every shell quartet.
pub fn cartesian_eri_block_to_spherical(
    angular: [usize; 4],
    cartesian: &[f64],
    spherical: &mut [f64],
) {
    let mut scratch = FourIndexSphericalScratch::default();
    transform_four_index(angular, cartesian, &mut scratch, spherical);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::integrals::eri_gradient::ERI_DERIVATIVE_COMPONENTS;

    #[test]
    fn energy_transform_matches_sparse_reference_for_all_spdfg_classes() {
        let mut scratch = AdaptiveSphericalScratch::default();
        let mut reference_scratch = FourIndexSphericalScratch::default();
        for a in 0..=4 {
            for b in 0..=4 {
                for c in 0..=4 {
                    for d in 0..=4 {
                        let angular = [a, b, c, d];
                        let cartesian_length = angular.map(n_cart).iter().product::<usize>();
                        let spherical_length = angular.map(n_spherical).iter().product::<usize>();
                        let cartesian = (0..cartesian_length)
                            .map(|i| ((i * 37 + 11) % 101) as f64 / 31.0 - 1.5)
                            .collect::<Vec<_>>();
                        let mut actual = vec![f64::NAN; spherical_length];
                        let mut expected = vec![0.0; spherical_length];
                        transform_four_index_energy(angular, &cartesian, &mut scratch, &mut actual);
                        transform_four_index(
                            angular,
                            &cartesian,
                            &mut reference_scratch,
                            &mut expected,
                        );
                        for (&left, &right) in actual.iter().zip(&expected) {
                            assert!(
                                (left - right).abs() < 2e-13,
                                "{angular:?}: {left} != {right}"
                            );
                        }
                    }
                }
            }
        }
    }
    use crate::integrals::overlap::overlap_ao_pair;

    fn assert_close(value: f64, expected: f64) {
        assert!(
            (value - expected).abs() < 2.0e-14,
            "value {value:.16e} differs from expected {expected:.16e}"
        );
    }

    #[test]
    fn rijk_one_axis_adjoint_obeys_forward_dot_identity() {
        for axis in 0..4 {
            for l in 2..=6 {
                let mut angular = [1; 4];
                angular[axis] = l;
                let nc = angular.map(n_cart).iter().product();
                let ns = angular.map(n_spherical).iter().product();
                let cart: Vec<f64> = (0..nc).map(|i| ((i * 7 + 1) as f64).sin()).collect();
                for sparse in [false, true] {
                    let coeff: Vec<f64> = (0..ns).map(|i| {
                        if sparse && i % 3 != 0 { 0.0 } else { ((i * 11 + 2) as f64).cos() }
                    }).collect();
                    let mut spherical = vec![0.0; ns];
                    transform_four_index(angular, &cart, &mut FourIndexSphericalScratch::default(),
                        &mut spherical);
                    let mut adjoint = vec![f64::NAN; nc];
                    transform_four_index_adjoint_scalar(angular, &coeff,
                        &mut FourIndexSphericalScratch::default(), &mut adjoint);
                    let left: f64 = spherical.iter().zip(&coeff).map(|(a, b)| a * b).sum();
                    let right: f64 = cart.iter().zip(&adjoint).map(|(a, b)| a * b).sum();
                    assert!((left - right).abs() < 3e-12 * left.abs().max(right.abs()).max(1.0),
                        "axis {axis}, l={l}, sparse={sparse}: {left} versus {right}");
                }
            }
        }
    }

    #[test]
    fn adjoint_scalar_transform_obeys_the_four_index_dot_product_identity() {
        for angular in [[0, 0, 0, 0], [2, 1, 2, 0], [2, 2, 2, 2], [3, 2, 1, 0]] {
            let cartesian_length = angular.map(n_cart).iter().product();
            let spherical_length = angular.map(n_spherical).iter().product();
            let cartesian = (0..cartesian_length)
                .map(|index| ((index + 3) as f64 * 0.173).sin())
                .collect::<Vec<_>>();
            let spherical_coefficients = (0..spherical_length)
                .map(|index| ((index + 7) as f64 * 0.119).cos())
                .collect::<Vec<_>>();

            let mut spherical_integrals = vec![0.0; spherical_length];
            transform_four_index(
                angular,
                &cartesian,
                &mut FourIndexSphericalScratch::default(),
                &mut spherical_integrals,
            );
            let mut cartesian_coefficients = vec![0.0; cartesian_length];
            transform_four_index_adjoint_scalar(
                angular,
                &spherical_coefficients,
                &mut FourIndexSphericalScratch::default(),
                &mut cartesian_coefficients,
            );

            let spherical_dot = spherical_coefficients
                .iter()
                .zip(&spherical_integrals)
                .map(|(left, right)| left * right)
                .sum::<f64>();
            let cartesian_dot = cartesian_coefficients
                .iter()
                .zip(&cartesian)
                .map(|(left, right)| left * right)
                .sum::<f64>();
            let tolerance = 2.0e-13 * spherical_dot.abs().max(cartesian_dot.abs()).max(1.0);
            assert!(
                (spherical_dot - cartesian_dot).abs() <= tolerance,
                "adjoint identity failed for {angular:?}: {spherical_dot:.16e} versus {cartesian_dot:.16e}"
            );
        }
    }

    #[test]
    fn s_and_p_are_identity_transforms() {
        for angular_momentum in 0..=1 {
            let transform = cartesian_to_spherical_transform(angular_momentum);
            let count = n_cart(angular_momentum);
            for row in 0..count {
                for column in 0..count {
                    let expected = if row == column { 1.0 } else { 0.0 };
                    assert_eq!(transform.coefficient(row, column), expected);
                }
            }
        }
    }

    #[test]
    fn normalized_d_transform_matches_documented_order() {
        // Cartesian columns are xx, xy, xz, yy, yz, zz.
        // Spherical rows are dxy, dyz, dz2, dxz, dx2-y2.
        let transform = cartesian_to_spherical_transform(2);
        let root_three_over_two = 3.0_f64.sqrt() * 0.5;
        let expected = [
            [0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            [-0.5, 0.0, 0.0, -0.5, 0.0, 1.0],
            [0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            [
                root_three_over_two,
                0.0,
                0.0,
                -root_three_over_two,
                0.0,
                0.0,
            ],
        ];
        for (row, expected_row) in expected.iter().enumerate() {
            for (column, &expected_value) in expected_row.iter().enumerate() {
                assert_close(transform.coefficient(row, column), expected_value);
            }
        }
    }

    #[test]
    fn normalized_f_transform_matches_pyfock_table() {
        // The selected coefficients cover every real f row and distinguish
        // ordering, normalization, and phase conventions.
        let transform = cartesian_to_spherical_transform(3);
        let checks = [
            (0, 1, 1.060_660_171_779_821_2),
            (0, 6, -0.790_569_415_042_094_9),
            (1, 4, 1.0),
            (2, 1, -0.273_861_278_752_583_04),
            (2, 8, 1.095_445_115_010_332_1),
            (3, 2, -0.670_820_393_249_936_9),
            (3, 9, 1.0),
            (4, 0, -0.612_372_435_695_794_5),
            (4, 5, 1.095_445_115_010_332_1),
            (5, 2, 0.866_025_403_784_438_6),
            (5, 7, -0.866_025_403_784_438_6),
            (6, 0, 0.790_569_415_042_094_9),
            (6, 3, -1.060_660_171_779_821_2),
        ];
        for (row, column, expected) in checks {
            assert_close(transform.coefficient(row, column), expected);
        }
    }

    #[test]
    fn pair_matrix_transform_matches_sparse_four_mode_transform() {
        let angular = [3, 2, 1, 0];
        let cartesian_length: usize = angular.map(n_cart).iter().product();
        let spherical_length: usize = angular.map(n_spherical).iter().product();
        let cartesian: Vec<f64> = (0..cartesian_length)
            .map(|index| ((index + 3) as f64 * 0.173).sin())
            .collect();
        let mut sparse = vec![0.0; spherical_length];
        let mut pair_matrix = vec![0.0; spherical_length];

        transform_four_index(
            angular,
            &cartesian,
            &mut FourIndexSphericalScratch::default(),
            &mut sparse,
        );
        transform_four_index_pairwise(
            angular,
            &cartesian,
            &mut PairwiseSphericalScratch::default(),
            &mut pair_matrix,
        );

        for (index, (&left, &right)) in sparse.iter().zip(&pair_matrix).enumerate() {
            assert!(
                (left - right).abs() < 2.0e-13,
                "pair-matrix component {index} differs: {left:.16e} versus {right:.16e}"
            );
        }
    }

    #[test]
    fn pair_matrix_transform_matches_sparse_fused_derivatives() {
        let angular = [2, 1, 2, 0];
        let cartesian_length: usize = angular.map(n_cart).iter().product();
        let spherical_length: usize = angular.map(n_spherical).iter().product();
        let cartesian: Vec<EriJet> = (0..cartesian_length)
            .map(|index| {
                let mut value = EriJet::constant(((index + 5) as f64 * 0.117).cos());
                for component in 0..ERI_DERIVATIVE_COMPONENTS {
                    value.derivative[component] =
                        ((index + 2 * component + 1) as f64 * 0.071).sin();
                }
                value
            })
            .collect();
        let mut sparse = vec![EriJet::ZERO; spherical_length];
        let mut pair_matrix = vec![EriJet::ZERO; spherical_length];

        transform_four_index(
            angular,
            &cartesian,
            &mut FourIndexSphericalScratch::default(),
            &mut sparse,
        );
        transform_four_index_pairwise(
            angular,
            &cartesian,
            &mut PairwiseSphericalScratch::default(),
            &mut pair_matrix,
        );

        for (index, (&left, &right)) in sparse.iter().zip(&pair_matrix).enumerate() {
            assert!((left.value - right.value).abs() < 2.0e-13, "value {index}");
            for component in 0..ERI_DERIVATIVE_COMPONENTS {
                assert!(
                    (left.derivative[component] - right.derivative[component]).abs() < 2.0e-13,
                    "derivative {component} of value {index}"
                );
            }
        }
    }

    #[test]
    fn transformed_shells_are_orthonormal_through_i() {
        let center = [0.0, 0.0, 0.0];
        let exponent = [0.73];
        let coefficient = [1.0];

        for angular_momentum in 0..=MAX_SPHERICAL_ANGULAR_MOMENTUM {
            let mut components = Vec::with_capacity(n_cart(angular_momentum));
            for lx in (0..=angular_momentum).rev() {
                for ly in (0..=angular_momentum - lx).rev() {
                    let lz = angular_momentum - lx - ly;
                    components.push([lx as isize, ly as isize, lz as isize]);
                }
            }

            let transform = cartesian_to_spherical_transform(angular_momentum);
            for left in 0..transform.spherical_count() {
                for right in 0..transform.spherical_count() {
                    let mut overlap = 0.0;
                    for (cartesian_left, angular_left) in components.iter().enumerate() {
                        let left_coefficient = transform.coefficient(left, cartesian_left);
                        if left_coefficient == 0.0 {
                            continue;
                        }
                        for (cartesian_right, angular_right) in components.iter().enumerate() {
                            let right_coefficient = transform.coefficient(right, cartesian_right);
                            if right_coefficient == 0.0 {
                                continue;
                            }
                            overlap += left_coefficient
                                * right_coefficient
                                * overlap_ao_pair(
                                    angular_left,
                                    angular_right,
                                    &exponent,
                                    &exponent,
                                    &coefficient,
                                    &coefficient,
                                    &center,
                                    &center,
                                );
                        }
                    }
                    let expected = if left == right { 1.0 } else { 0.0 };
                    assert!(
                        (overlap - expected).abs() < 2.0e-13,
                        "l={angular_momentum}, rows {left} and {right}: overlap {overlap:.16e}"
                    );
                }
            }
        }
    }
}
