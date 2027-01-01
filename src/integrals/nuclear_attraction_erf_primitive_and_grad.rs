//! Primitive erf-softened nuclear attraction integrals with analytical gradients.
//!
//! A primitive Gaussian pair is prepared once and can then be evaluated against
//! several operator centres. Hermite coefficients therefore do not get rebuilt
//! for every nucleus. The auxiliary Coulomb recurrence stores only R values;
//! its Cartesian derivatives are adjacent R entries in the same table.

use crate::integrals::nuclear_attraction_gradient_explicit::fill_sp_hermite_axis;
use crate::numeric::boys::boys_sequence;

const PI: f64 = std::f64::consts::PI;

/// Reusable storage for primitive attraction values and gradients.
///
/// The workspace owns every dynamically sized array used by the recurrence.
/// Repeated evaluations resize only when a larger angular momentum is first
/// encountered, so the molecular gradient path performs no heap allocation per
/// primitive pair or per nuclear centre.
#[derive(Default)]
pub(crate) struct NuclearAttractionGradientWorkspace {
    x: HermiteAxisWorkspace,
    y: HermiteAxisWorkspace,
    z: HermiteAxisWorkspace,
    auxiliary: AuxiliaryRTable,
}

/// Evaluates one primitive pair for the erf-softened Coulomb operator.
#[inline]
pub fn nuclear_attraction_erf_ao_pair(
    l1: &[isize; 3],
    l2: &[isize; 3],
    alpha: f64,
    beta: f64,
    cent1: &[f64; 3],
    cent2: &[f64; 3],
    cent_c: &[f64; 3],
    beta_c: f64,
) -> f64 {
    nuclear_attraction_erf_ao_pair_value_and_grad(l1, l2, alpha, beta, cent1, cent2, cent_c, beta_c)
        .0
}

/// Evaluates one primitive pair and all three centre derivatives.
#[inline]
pub fn nuclear_attraction_erf_ao_pair_value_and_grad(
    l1: &[isize; 3],
    l2: &[isize; 3],
    alpha: f64,
    beta: f64,
    cent1: &[f64; 3],
    cent2: &[f64; 3],
    cent_c: &[f64; 3],
    beta_c: f64,
) -> (f64, [f64; 3], [f64; 3], [f64; 3]) {
    let mut workspace = NuclearAttractionGradientWorkspace::default();
    let prepared =
        prepare_primitive_pair(l1, l2, alpha, beta, cent1, cent2, beta_c, &mut workspace);
    evaluate_prepared_pair(&prepared, cent_c, &mut workspace)
}

/// Evaluates a prepared primitive pair against several operator centres.
///
/// The callback receives the centre index followed by the value and derivatives
/// for Gaussian centres A and B and operator centre C. Hermite work is shared by
/// every centre, while the centre-dependent Boys and auxiliary-R work is rebuilt
/// in reusable storage.
pub(crate) fn nuclear_attraction_erf_primitive_pair_for_centers<F>(
    l1: &[isize; 3],
    l2: &[isize; 3],
    alpha: f64,
    beta: f64,
    cent1: &[f64; 3],
    cent2: &[f64; 3],
    centers: &[[f64; 3]],
    beta_c: f64,
    workspace: &mut NuclearAttractionGradientWorkspace,
    mut consume: F,
) where
    F: FnMut(usize, (f64, [f64; 3], [f64; 3], [f64; 3])),
{
    let prepared = prepare_primitive_pair(l1, l2, alpha, beta, cent1, cent2, beta_c, workspace);
    for (index, center) in centers.iter().enumerate() {
        consume(index, evaluate_prepared_pair(&prepared, center, workspace));
    }
}

/// Scalar data shared by all operator centres for one primitive pair.
#[derive(Clone, Copy)]
struct PreparedPrimitivePair {
    alpha_over_p: f64,
    beta_over_p: f64,
    rho: f64,
    prefactor: f64,
    product_center: [f64; 3],
    maximum_hermite: [usize; 3],
    total_hermite: usize,
}

fn prepare_primitive_pair(
    l1: &[isize; 3],
    l2: &[isize; 3],
    alpha: f64,
    beta: f64,
    cent1: &[f64; 3],
    cent2: &[f64; 3],
    beta_c: f64,
    workspace: &mut NuclearAttractionGradientWorkspace,
) -> PreparedPrimitivePair {
    debug_assert!(alpha > 0.0 && beta > 0.0);
    debug_assert!(beta_c >= 0.0);
    debug_assert!(l1.iter().all(|&value| value >= 0));
    debug_assert!(l2.iter().all(|&value| value >= 0));

    let p = alpha + beta;
    let product_center = [
        (alpha * cent1[0] + beta * cent2[0]) / p,
        (alpha * cent1[1] + beta * cent2[1]) / p,
        (alpha * cent1[2] + beta * cent2[2]) / p,
    ];

    workspace
        .x
        .prepare(l1[0], l2[0], cent1[0] - cent2[0], alpha, beta);
    workspace
        .y
        .prepare(l1[1], l2[1], cent1[1] - cent2[1], alpha, beta);
    workspace
        .z
        .prepare(l1[2], l2[2], cent1[2] - cent2[2], alpha, beta);

    let maximum_hermite = [
        (l1[0] + l2[0]) as usize,
        (l1[1] + l2[1]) as usize,
        (l1[2] + l2[2]) as usize,
    ];
    let total_hermite = maximum_hermite.iter().sum();

    // Infinite beta_c is the ordinary Coulomb operator. Treating this limit
    // explicitly avoids the indeterminate infinity divided by infinity form.
    let (rho, range_factor) = if beta_c.is_infinite() {
        (p, 1.0)
    } else {
        let eta = beta_c * beta_c;
        if eta == 0.0 {
            (0.0, 0.0)
        } else {
            (p * eta / (p + eta), (eta / (p + eta)).sqrt())
        }
    };

    PreparedPrimitivePair {
        alpha_over_p: alpha / p,
        beta_over_p: beta / p,
        rho,
        prefactor: (2.0 * PI / p) * range_factor,
        product_center,
        maximum_hermite,
        total_hermite,
    }
}

#[inline]
fn evaluate_prepared_pair(
    pair: &PreparedPrimitivePair,
    center: &[f64; 3],
    workspace: &mut NuclearAttractionGradientWorkspace,
) -> (f64, [f64; 3], [f64; 3], [f64; 3]) {
    if pair.prefactor == 0.0 {
        return (0.0, [0.0; 3], [0.0; 3], [0.0; 3]);
    }

    let pc = [
        pair.product_center[0] - center[0],
        pair.product_center[1] - center[1],
        pair.product_center[2] - center[2],
    ];
    workspace
        .auxiliary
        .prepare(pair.maximum_hermite, pair.total_hermite + 1, pair.rho, pc);

    // Borrow the three Hermite blocks and the R table independently. This keeps
    // all inner-loop data in compact contiguous slices without copying it.
    let ex = &workspace.x.values;
    let dex = &workspace.x.derivatives;
    let ey = &workspace.y.values;
    let dey = &workspace.y.derivatives;
    let ez = &workspace.z.values;
    let dez = &workspace.z.derivatives;
    let r = &workspace.auxiliary;

    let mut value = 0.0;
    let mut derivative_a = [0.0; 3];
    let mut derivative_b = [0.0; 3];
    let mut derivative_c = [0.0; 3];

    for tx in 0..=pair.maximum_hermite[0] {
        let ex_value = ex[tx];
        let ex_derivative = dex[tx];
        for ty in 0..=pair.maximum_hermite[1] {
            let ey_value = ey[ty];
            let ey_derivative = dey[ty];
            for tz in 0..=pair.maximum_hermite[2] {
                let ez_value = ez[tz];
                let ez_derivative = dez[tz];
                let yz = ey_value * ez_value;
                let xz = ex_value * ez_value;
                let xy = ex_value * ey_value;
                let hermite_product = ex_value * yz;
                let auxiliary_value = r.value(tx, ty, tz, 0);
                let auxiliary_derivative = [
                    r.value(tx + 1, ty, tz, 0),
                    r.value(tx, ty + 1, tz, 0),
                    r.value(tx, ty, tz + 1, 0),
                ];

                value += hermite_product * auxiliary_value;

                derivative_a[0] += ex_derivative * yz * auxiliary_value
                    + hermite_product * auxiliary_derivative[0] * pair.alpha_over_p;
                derivative_a[1] += xz * ey_derivative * auxiliary_value
                    + hermite_product * auxiliary_derivative[1] * pair.alpha_over_p;
                derivative_a[2] += xy * ez_derivative * auxiliary_value
                    + hermite_product * auxiliary_derivative[2] * pair.alpha_over_p;

                derivative_b[0] += -ex_derivative * yz * auxiliary_value
                    + hermite_product * auxiliary_derivative[0] * pair.beta_over_p;
                derivative_b[1] += -xz * ey_derivative * auxiliary_value
                    + hermite_product * auxiliary_derivative[1] * pair.beta_over_p;
                derivative_b[2] += -xy * ez_derivative * auxiliary_value
                    + hermite_product * auxiliary_derivative[2] * pair.beta_over_p;

                derivative_c[0] -= hermite_product * auxiliary_derivative[0];
                derivative_c[1] -= hermite_product * auxiliary_derivative[1];
                derivative_c[2] -= hermite_product * auxiliary_derivative[2];
            }
        }
    }

    let scale = pair.prefactor;
    (
        scale * value,
        [
            scale * derivative_a[0],
            scale * derivative_a[1],
            scale * derivative_a[2],
        ],
        [
            scale * derivative_b[0],
            scale * derivative_b[1],
            scale * derivative_b[2],
        ],
        [
            scale * derivative_c[0],
            scale * derivative_c[1],
            scale * derivative_c[2],
        ],
    )
}

/// Reusable Hermite coefficient and displacement-derivative storage.
#[derive(Default)]
struct HermiteAxisWorkspace {
    l1: usize,
    l2: usize,
    total: usize,
    displacement: f64,
    alpha: f64,
    beta: f64,
    p: f64,
    reduced_exponent: f64,
    cache_values: Vec<f64>,
    cache_derivatives: Vec<f64>,
    cache_filled: Vec<bool>,
    values: Vec<f64>,
    derivatives: Vec<f64>,
}

impl HermiteAxisWorkspace {
    fn prepare(&mut self, l1: isize, l2: isize, displacement: f64, alpha: f64, beta: f64) {
        let l1 = l1 as usize;
        let l2 = l2 as usize;

        // The direct formulas are both faster and allocation-free after the
        // first call. The general recurrence remains the fallback for d and
        // higher Cartesian exponents.
        if fill_sp_hermite_axis(
            l1,
            l2,
            displacement,
            alpha,
            beta,
            &mut self.values,
            &mut self.derivatives,
        ) {
            return;
        }

        self.l1 = l1;
        self.l2 = l2;
        self.total = l1 + l2;
        self.displacement = displacement;
        self.alpha = alpha;
        self.beta = beta;
        self.p = alpha + beta;
        self.reduced_exponent = alpha * beta / self.p;

        let cache_size = (l1 + 1) * (l2 + 1) * (self.total + 1);
        self.cache_values.resize(cache_size, 0.0);
        self.cache_derivatives.resize(cache_size, 0.0);
        self.cache_filled.resize(cache_size, false);
        self.cache_filled.fill(false);
        self.values.resize(self.total + 1, 0.0);
        self.derivatives.resize(self.total + 1, 0.0);

        for term in 0..=self.total {
            let (value, derivative) = self.get(l1 as isize, l2 as isize, term as isize);
            self.values[term] = value;
            self.derivatives[term] = derivative;
        }
    }

    #[inline(always)]
    fn index(&self, i: usize, j: usize, term: usize) -> usize {
        ((i * (self.l2 + 1) + j) * (self.total + 1)) + term
    }

    fn get(&mut self, i: isize, j: isize, term: isize) -> (f64, f64) {
        if i < 0 || j < 0 || term < 0 || term > i + j {
            return (0.0, 0.0);
        }
        let i_usize = i as usize;
        let j_usize = j as usize;
        let term_usize = term as usize;
        if i_usize > self.l1 || j_usize > self.l2 || term_usize > self.total {
            return (0.0, 0.0);
        }

        let index = self.index(i_usize, j_usize, term_usize);
        if self.cache_filled[index] {
            return (self.cache_values[index], self.cache_derivatives[index]);
        }

        let (value, derivative) = if i == 0 && j == 0 && term == 0 {
            let value = (-self.reduced_exponent * self.displacement * self.displacement).exp();
            (
                value,
                -2.0 * self.reduced_exponent * self.displacement * value,
            )
        } else if j == 0 {
            let (lower_term, lower_term_derivative) = self.get(i - 1, j, term - 1);
            let (same_term, same_term_derivative) = self.get(i - 1, j, term);
            let (upper_term, upper_term_derivative) = self.get(i - 1, j, term + 1);
            let first = 0.5 / self.p;
            let second = self.reduced_exponent / self.alpha;
            (
                first * lower_term - second * self.displacement * same_term
                    + (term + 1) as f64 * upper_term,
                first * lower_term_derivative
                    - second * (same_term + self.displacement * same_term_derivative)
                    + (term + 1) as f64 * upper_term_derivative,
            )
        } else {
            let (lower_term, lower_term_derivative) = self.get(i, j - 1, term - 1);
            let (same_term, same_term_derivative) = self.get(i, j - 1, term);
            let (upper_term, upper_term_derivative) = self.get(i, j - 1, term + 1);
            let first = 0.5 / self.p;
            let second = self.reduced_exponent / self.beta;
            (
                first * lower_term
                    + second * self.displacement * same_term
                    + (term + 1) as f64 * upper_term,
                first * lower_term_derivative
                    + second * (same_term + self.displacement * same_term_derivative)
                    + (term + 1) as f64 * upper_term_derivative,
            )
        };

        self.cache_values[index] = value;
        self.cache_derivatives[index] = derivative;
        self.cache_filled[index] = true;
        (value, derivative)
    }
}

/// Iterative auxiliary Coulomb table.
///
/// The derivative with respect to the Gaussian product centre is obtained by
/// increasing the corresponding Cartesian R index by one. The operator-centre
/// derivative has the opposite sign. This identity removes six derivative
/// arrays and the recursive cache traversal used by the previous implementation.
#[derive(Default)]
pub(super) struct AuxiliaryRTable {
    maximum: [usize; 3],
    n_count: usize,
    values: Vec<f64>,
    boys: Vec<f64>,
}

impl AuxiliaryRTable {
    /// Two extra Cartesian and Boys orders give both derivatives of R
    /// with respect to P-C by index shifts. The first-derivative builder
    /// below already reserves one extra Cartesian order on every axis.
    pub(super) fn prepare_hessian(&mut self, angular: [usize; 3], rho: f64, pc: [f64; 3]) {
        self.prepare(angular.map(|l| l + 1), angular.iter().sum::<usize>() + 2, rho, pc);
    }

    fn prepare(
        &mut self,
        requested_maximum: [usize; 3],
        total_order: usize,
        rho: f64,
        pc: [f64; 3],
    ) {
        self.maximum = [
            requested_maximum[0] + 1,
            requested_maximum[1] + 1,
            requested_maximum[2] + 1,
        ];
        self.n_count = total_order + 1;

        let table_size =
            (self.maximum[0] + 1) * (self.maximum[1] + 1) * (self.maximum[2] + 1) * self.n_count;
        self.values.resize(table_size, 0.0);
        self.values.fill(0.0);
        self.boys.resize(total_order + 1, 0.0);

        let argument = rho
            * pc.iter()
                .map(|component| component * component)
                .sum::<f64>();
        boys_sequence(total_order, argument, &mut self.boys);

        let mut scale = 1.0;
        let scale_step = -2.0 * rho;
        for n in 0..=total_order {
            let index = self.index(0, 0, 0, n);
            self.values[index] = scale * self.boys[n];
            scale *= scale_step;
        }

        // Every angular recurrence at order n reads only order n plus one.
        // Descending n therefore permits a compact iterative construction with
        // no filled flags, recursion, or unpredictable cache branches.
        for n in (0..total_order).rev() {
            let allowed_angular_order = total_order - n;
            for tx in 0..=self.maximum[0].min(allowed_angular_order) {
                for ty in 0..=self.maximum[1].min(allowed_angular_order - tx) {
                    let remaining = allowed_angular_order - tx - ty;
                    for tz in 0..=self.maximum[2].min(remaining) {
                        if tx + ty + tz == 0 {
                            continue;
                        }

                        let value = if tx > 0 {
                            let mut value = pc[0] * self.value(tx - 1, ty, tz, n + 1);
                            if tx > 1 {
                                value += (tx - 1) as f64 * self.value(tx - 2, ty, tz, n + 1);
                            }
                            value
                        } else if ty > 0 {
                            let mut value = pc[1] * self.value(tx, ty - 1, tz, n + 1);
                            if ty > 1 {
                                value += (ty - 1) as f64 * self.value(tx, ty - 2, tz, n + 1);
                            }
                            value
                        } else {
                            let mut value = pc[2] * self.value(tx, ty, tz - 1, n + 1);
                            if tz > 1 {
                                value += (tz - 1) as f64 * self.value(tx, ty, tz - 2, n + 1);
                            }
                            value
                        };
                        let index = self.index(tx, ty, tz, n);
                        self.values[index] = value;
                    }
                }
            }
        }
    }

    #[inline(always)]
    fn index(&self, tx: usize, ty: usize, tz: usize, n: usize) -> usize {
        (((tx * (self.maximum[1] + 1) + ty) * (self.maximum[2] + 1) + tz) * self.n_count) + n
    }

    #[inline(always)]
    pub(super) fn value(&self, tx: usize, ty: usize, tz: usize, n: usize) -> f64 {
        self.values[self.index(tx, ty, tz, n)]
    }
}
