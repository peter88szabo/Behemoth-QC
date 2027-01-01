//! Screened evaluation of orbital values and gradients on a batch of points.
//!
//! Orbitals are evaluated in the regular form
//!
//! ```text
//! phi = f(r) * curly_R_lm(r_A),      f = u / r^(l+1),
//! ```
//!
//! which is finite at the origin and free of polar-axis special cases. The
//! gradient follows from the product rule,
//!
//! ```text
//! grad phi = f'(r) r_hat curly_R_lm + f(r) grad curly_R_lm,
//! ```
//!
//! with the `r_hat` factor written as `r_A / r` so the expression stays regular
//! wherever `f'` vanishes at the origin.
//!
//! Screening is by certified bound, never by sampling: a shell is skipped only
//! when the product of its radial interval bound and the harmonic bound
//! `|Y_lm| <= sqrt((2l+1)/(4 pi))` is below the tolerance over the whole batch.
//! A skipped shell is therefore provably negligible.

use std::f64::consts::PI;

use super::basis::{NaoBasis, PlacedShell};
use super::grid::molecular_grid::GridBatch;
use super::solid_harmonics;

/// Orbital values and optional gradients for the active shells of one batch.
///
/// Values are stored orbital-major: entry `[column * point_count + point]`
/// holds orbital `active_orbitals[column]` at the batch's `point`-th point.
/// That layout puts a whole orbital contiguously in memory, which is what the
/// dense accumulation kernels want.
#[derive(Clone, Debug, Default)]
pub struct BatchValues {
    pub point_count: usize,
    /// Global orbital indices present in this batch, ascending.
    pub active_orbitals: Vec<usize>,
    pub values: Vec<f64>,
    /// Cartesian gradients, present only when requested.
    pub gradient_x: Vec<f64>,
    pub gradient_y: Vec<f64>,
    pub gradient_z: Vec<f64>,
    /// Second derivatives packed `[xx, yy, zz, xy, xz, yz]`, one vector each,
    /// present only when requested. Needed by any force that differentiates a
    /// gradient-form matrix, the kinetic energy above all.
    pub hessian: [Vec<f64>; 6],
}

impl BatchValues {
    /// Drop rows that contribute exactly zero to every stored derivative.
    /// Bounding-sphere screening may conservatively retain these rows even
    /// though all actual batch points lie outside the compact AO support.
    /// No amplitude cutoff is introduced and global AO order is preserved.
    fn remove_exact_zero_rows(&mut self) -> usize {
        let points = self.point_count;
        let rows = self.orbital_count();
        if points == 0 || rows == 0 {
            return 0;
        }
        let keep: Vec<_> = (0..rows)
            .filter(|&row| {
                let range = row * points..(row + 1) * points;
                [
                    &self.values,
                    &self.gradient_x,
                    &self.gradient_y,
                    &self.gradient_z,
                ]
                .into_iter()
                .chain(self.hessian.iter())
                .any(|field| !field.is_empty() && field[range.clone()].iter().any(|&v| v != 0.0))
            })
            .collect();
        if keep.len() == rows {
            return 0;
        }
        for field in [
            &mut self.values,
            &mut self.gradient_x,
            &mut self.gradient_y,
            &mut self.gradient_z,
        ]
        .into_iter()
        .chain(self.hessian.iter_mut())
        {
            if field.is_empty() {
                continue;
            }
            for (dst, &src) in keep.iter().enumerate() {
                if dst != src {
                    field.copy_within(src * points..(src + 1) * points, dst * points);
                }
            }
            field.truncate(keep.len() * points);
        }
        for (dst, &src) in keep.iter().enumerate() {
            self.active_orbitals[dst] = self.active_orbitals[src];
        }
        self.active_orbitals.truncate(keep.len());
        rows - keep.len()
    }

    #[inline]
    pub fn orbital_count(&self) -> usize {
        self.active_orbitals.len()
    }

    /// Values of the `column`-th active orbital across the batch.
    #[inline]
    pub fn column(&self, column: usize) -> &[f64] {
        let start = column * self.point_count;
        &self.values[start..start + self.point_count]
    }

    /// Gradient component of the `column`-th active orbital.
    #[inline]
    pub fn gradient_column(&self, axis: usize, column: usize) -> &[f64] {
        let start = column * self.point_count;
        let source = match axis {
            0 => &self.gradient_x,
            1 => &self.gradient_y,
            _ => &self.gradient_z,
        };
        &source[start..start + self.point_count]
    }

    /// Packed Hessian component of the `column`-th active orbital.
    ///
    /// `slot` indexes `[xx, yy, zz, xy, xz, yz]`.
    #[inline]
    pub fn hessian_column(&self, slot: usize, column: usize) -> &[f64] {
        let start = column * self.point_count;
        &self.hessian[slot][start..start + self.point_count]
    }

    #[inline]
    pub fn has_gradients(&self) -> bool {
        !self.gradient_x.is_empty()
    }

    #[inline]
    pub fn has_hessians(&self) -> bool {
        !self.hessian[0].is_empty()
    }
}

/// Upper bound of `|Y_lm|` for any direction, from the addition theorem.
#[inline]
pub fn harmonic_bound(angular_momentum: usize) -> f64 {
    ((2 * angular_momentum + 1) as f64 / (4.0 * PI)).sqrt()
}

/// Orbital values on every grid batch, evaluated once and reused.
///
/// Basis-function values on the grid depend only on the geometry, never on the
/// density, so recomputing them inside each SCF iteration is pure waste.
/// Production numeric-atom-centered-orbital codes evaluate them once before
/// the iteration loop begins and keep them; measured here, the
/// exchange-correlation assembly alone was spending roughly two thirds of each
/// iteration re-deriving values it had already had.
///
/// Memory is the trade: values plus gradients for one batch cost
/// `4 * active * points` doubles. Screening keeps `active` well below the full
/// basis, but for a large enough system a caller may still prefer to
/// recompute, which is why every consumer takes this as an option rather than
/// a requirement.
///
/// # References
///
/// * T. Ozaki and co-workers' OpenMX, whose `Set_Orbitals_Grid` runs once per
///   geometry ahead of the self-consistency loop.
/// * V. Havu, V. Blum, P. Havu, M. Scheffler, J. Comput. Phys. **228**, 8367
///   (2009), where the per-batch basis list is likewise built once and stored
///   on the batch rather than rebuilt per iteration.
#[derive(Debug)]
pub struct GridAoCache {
    order: DerivativeOrder,
    batches: Vec<BatchValues>,
}

#[cfg(all(feature = "nao-fftw", target_os = "linux"))]
#[path = "eval_memory.rs"]
mod memory;
#[cfg(all(feature = "nao-fftw", target_os = "linux"))]
pub(crate) use memory::AoCacheLayout;

impl GridAoCache {
    /// Exact-support packing, currently enabled only for the FFT energy path.
    /// Capacity is retained; savings are in later contractions, not promised RSS.
    pub(crate) fn remove_exact_zero_rows(&mut self) -> usize {
        use rayon::prelude::*;
        self.batches
            .par_iter_mut()
            .map(BatchValues::remove_exact_zero_rows)
            .sum()
    }

    /// Evaluates every batch of `grid` to `order` and keeps the result.
    pub fn build(
        basis: &NaoBasis,
        grid: &crate::integrals::nao_engine::grid::molecular_grid::NaoGrid,
        orbital_tolerance: f64,
        order: DerivativeOrder,
    ) -> Self {
        let batches = grid
            .batches()
            .iter()
            .map(|batch| {
                let points = &grid.points()[batch.start..batch.end];
                evaluate_batch_to_order(basis, points, batch, orbital_tolerance, order)
            })
            .collect();
        Self { order, batches }
    }

    /// FFT-only setup entry point. Indexed collection preserves batch order;
    /// every worker owns its AO buffers. Existing RI callers keep `build`.
    pub(crate) fn build_parallel(
        basis: &NaoBasis,
        grid: &crate::integrals::nao_engine::grid::molecular_grid::NaoGrid,
        orbital_tolerance: f64,
        order: DerivativeOrder,
    ) -> Self {
        use rayon::prelude::*;
        if rayon::current_num_threads() == 1 {
            return Self::build(basis, grid, orbital_tolerance, order);
        }
        let batches = grid
            .batches()
            .par_iter()
            .map(|batch| {
                evaluate_batch_to_order(
                    basis,
                    &grid.points()[batch.start..batch.end],
                    batch,
                    orbital_tolerance,
                    order,
                )
            })
            .collect();
        Self { order, batches }
    }

    /// Values for the `index`-th batch of the grid it was built from.
    #[inline]
    pub fn batch(&self, index: usize) -> &BatchValues {
        &self.batches[index]
    }

    #[inline]
    pub fn order(&self) -> DerivativeOrder {
        self.order
    }

    #[inline]
    pub fn batch_count(&self) -> usize {
        self.batches.len()
    }

    /// Doubles held, for reporting the memory trade honestly.
    pub fn stored_values(&self) -> usize {
        self.batches
            .iter()
            .map(|batch| {
                let base = batch.values.len();
                let gradients = batch.gradient_x.len() * 3;
                let hessians: usize = batch.hessian.iter().map(|slot| slot.len()).sum();
                base + gradients + hessians
            })
            .sum()
    }
}

/// How many derivative orders an evaluation should produce.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum DerivativeOrder {
    Value,
    Gradient,
    Hessian,
}

/// Evaluates every orbital that can contribute to a batch.
pub fn evaluate_batch(
    basis: &NaoBasis,
    points: &[[f64; 3]],
    batch: &GridBatch,
    orbital_tolerance: f64,
    need_gradients: bool,
) -> BatchValues {
    evaluate_batch_to_order(
        basis,
        points,
        batch,
        orbital_tolerance,
        if need_gradients {
            DerivativeOrder::Gradient
        } else {
            DerivativeOrder::Value
        },
    )
}

/// Stream the active shells using one certified bound for both the
/// allocation preflight and the evaluator. Only the evaluator collects them.
fn shells_for_batch<'a>(
    basis: &'a NaoBasis,
    batch: &'a GridBatch,
    orbital_tolerance: f64,
) -> impl Iterator<Item = &'a PlacedShell> + 'a {
    basis
        .shells()
        .iter()
        .filter(move |shell| {
            let center_distance = shell.distance_squared_to(batch.center).sqrt();
            let radius_low = (center_distance - batch.radius).max(0.0);
            let radius_high = center_distance + batch.radius;
            if radius_low >= shell.r_cut() {
                return false;
            }
            let bound = shell.shell.radial.max_abs_shape_on(radius_low, radius_high)
                * radius_high.powi(shell.angular_momentum() as i32)
                * harmonic_bound(shell.angular_momentum());
            !(bound <= orbital_tolerance)
        })
}

/// Evaluates orbitals and derivatives up to `order`.
pub fn evaluate_batch_to_order(
    basis: &NaoBasis,
    points: &[[f64; 3]],
    batch: &GridBatch,
    orbital_tolerance: f64,
    order: DerivativeOrder,
) -> BatchValues {
    let need_gradients = order >= DerivativeOrder::Gradient;
    let need_hessians = order >= DerivativeOrder::Hessian;
    let point_count = points.len();
    let mut result = BatchValues {
        point_count,
        ..BatchValues::default()
    };
    if point_count == 0 {
        return result;
    }

    // Screen once, then reserve exact final capacities. Growing each of ten
    // derivative vectors shell by shell otherwise repeatedly copies AO data.
    let shells: Vec<_> = shells_for_batch(basis, batch, orbital_tolerance).collect();
    let active: usize = shells.iter().map(|shell| shell.component_count()).sum();
    let entries = active
        .checked_mul(point_count)
        .expect("NAO batch size overflow");
    result.active_orbitals.reserve_exact(active);
    result.values.reserve_exact(entries);
    if need_gradients {
        result.gradient_x.reserve_exact(entries);
        result.gradient_y.reserve_exact(entries);
        result.gradient_z.reserve_exact(entries);
    }
    if need_hessians {
        for field in &mut result.hessian {
            field.reserve_exact(entries);
        }
    }

    for shell in shells {
        let angular_momentum = shell.angular_momentum();
        let harmonics = solid_harmonics::shell(angular_momentum);
        let base = result.active_orbitals.len();
        for component in 0..shell.component_count() {
            result.active_orbitals.push(shell.first_orbital + component);
        }
        let new_len = result.active_orbitals.len() * point_count;
        result.values.resize(new_len, 0.0);
        if need_gradients {
            result.gradient_x.resize(new_len, 0.0);
            result.gradient_y.resize(new_len, 0.0);
            result.gradient_z.resize(new_len, 0.0);
        }
        if need_hessians {
            for slot in 0..6 {
                result.hessian[slot].resize(new_len, 0.0);
            }
        }

        for (point_index, point) in points.iter().enumerate() {
            let displacement = [
                point[0] - shell.center[0],
                point[1] - shell.center[1],
                point[2] - shell.center[2],
            ];
            let r = (displacement[0] * displacement[0]
                + displacement[1] * displacement[1]
                + displacement[2] * displacement[2])
                .sqrt();
            if r >= shell.r_cut() {
                continue;
            }
            let shape = shell.shell.radial.eval_shape(r);
            if shape.f == 0.0 && shape.df == 0.0 {
                continue;
            }
            // r_hat components; at r = 0 the harmonic gradient term carries the
            // whole derivative for l = 1 and everything vanishes for l > 1.
            let inverse_r = if r > 0.0 { 1.0 / r } else { 0.0 };

            for (component, harmonic) in harmonics.iter().enumerate() {
                let slot = (base + component) * point_count + point_index;
                if need_hessians {
                    let (value, gradient, harmonic_hessian) =
                        harmonic.value_gradient_and_hessian(displacement);
                    result.values[slot] = shape.f * value;
                    let unit = [
                        displacement[0] * inverse_r,
                        displacement[1] * inverse_r,
                        displacement[2] * inverse_r,
                    ];
                    let radial_factor = shape.df * inverse_r * value;
                    result.gradient_x[slot] =
                        radial_factor * displacement[0] + shape.f * gradient[0];
                    result.gradient_y[slot] =
                        radial_factor * displacement[1] + shape.f * gradient[1];
                    result.gradient_z[slot] =
                        radial_factor * displacement[2] + shape.f * gradient[2];

                    // d_i d_j phi = f'' u_i u_j R
                    //             + (f'/r)(delta_ij - u_i u_j) R
                    //             + f'(u_i d_j R + u_j d_i R)
                    //             + f d_i d_j R
                    let df_over_r = shape.df * inverse_r;
                    const PAIRS: [(usize, usize); 6] =
                        [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)];
                    for (pack, &(i, j)) in PAIRS.iter().enumerate() {
                        let delta = if i == j { 1.0 } else { 0.0 };
                        let uiuj = unit[i] * unit[j];
                        result.hessian[pack][slot] = shape.d2f * uiuj * value
                            + df_over_r * (delta - uiuj) * value
                            + shape.df * (unit[i] * gradient[j] + unit[j] * gradient[i])
                            + shape.f * harmonic_hessian[pack];
                    }
                } else if need_gradients {
                    let (value, gradient) = harmonic.value_and_gradient(displacement);
                    result.values[slot] = shape.f * value;
                    let radial_factor = shape.df * inverse_r * value;
                    result.gradient_x[slot] =
                        radial_factor * displacement[0] + shape.f * gradient[0];
                    result.gradient_y[slot] =
                        radial_factor * displacement[1] + shape.f * gradient[1];
                    result.gradient_z[slot] =
                        radial_factor * displacement[2] + shape.f * gradient[2];
                } else {
                    result.values[slot] = shape.f * harmonic.value(displacement);
                }
            }
        }
    }

    result
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;

    #[test]
    fn exact_zero_packing_preserves_values_and_all_derivatives() {
        for order in [
            DerivativeOrder::Value,
            DerivativeOrder::Gradient,
            DerivativeOrder::Hessian,
        ] {
            let mut batch = BatchValues {
                point_count: 3,
                active_orbitals: vec![0, 2, 5, 7],
                values: vec![0.0; 12],
                ..Default::default()
            };
            batch.values[7] = 0.4;
            if order >= DerivativeOrder::Gradient {
                batch.gradient_x = vec![0.0; 12];
                batch.gradient_y = vec![0.0; 12];
                batch.gradient_z = vec![0.0; 12];
                batch.gradient_y[3] = 0.2; // Keep a zero-value, nonzero-gradient row.
            }
            if order >= DerivativeOrder::Hessian {
                batch.hessian = std::array::from_fn(|_| vec![0.0; 12]);
                batch.hessian[4][11] = 0.3; // Keep a Hessian-only row too.
            }
            let original = batch.clone();
            let expected = match order {
                DerivativeOrder::Value => vec![5],
                DerivativeOrder::Gradient => vec![2, 5],
                DerivativeOrder::Hessian => vec![2, 5, 7],
            };
            assert_eq!(batch.remove_exact_zero_rows(), 4 - expected.len());
            assert_eq!(batch.active_orbitals, expected);
            let fields = |v: &BatchValues| {
                [&v.values, &v.gradient_x, &v.gradient_y, &v.gradient_z]
                    .into_iter()
                    .chain(v.hessian.iter())
                    .cloned()
                    .collect::<Vec<_>>()
            };
            for (packed, old) in fields(&batch).iter().zip(fields(&original).iter()) {
                if old.is_empty() {
                    assert!(packed.is_empty());
                    continue;
                }
                assert_eq!(packed.len(), 3 * expected.len());
                for (dst, global) in expected.iter().enumerate() {
                    let src = original
                        .active_orbitals
                        .iter()
                        .position(|v| v == global)
                        .unwrap();
                    assert_eq!(&packed[3 * dst..3 * dst + 3], &old[3 * src..3 * src + 3]);
                }
            }
            assert_eq!(batch.remove_exact_zero_rows(), 0);
        }
        let mut all_zero = BatchValues {
            point_count: 2,
            active_orbitals: vec![1, 4],
            values: vec![0.0; 4],
            ..Default::default()
        };
        assert_eq!(all_zero.remove_exact_zero_rows(), 2);
        assert!(all_zero.values.is_empty() && all_zero.active_orbitals.is_empty());
        assert_eq!(BatchValues::default().remove_exact_zero_rows(), 0);
    }
    use crate::integrals::nao_engine::basis::NaoBasis;
    use crate::integrals::nao_engine::numerical_gaussian::{
        species_from_gaussian_shells, spherical_primitive_normalization, GaussianShellSpec,
        TabulationOptions,
    };

    fn single_primitive_basis(angular_momentum: usize, alpha: f64) -> NaoBasis {
        let species = species_from_gaussian_shells(
            1,
            "test",
            &[GaussianShellSpec {
                angular_momentum,
                exponents: vec![alpha],
                coefficients: vec![1.0],
            }],
            &TabulationOptions::default(),
        )
        .unwrap();
        NaoBasis::new(&[[0.0, 0.0, 0.0]], &[Arc::clone(&species)]).unwrap()
    }

    fn whole_batch(points: &[[f64; 3]]) -> GridBatch {
        let mut center = [0.0; 3];
        for point in points {
            for axis in 0..3 {
                center[axis] += point[axis] / points.len() as f64;
            }
        }
        let radius = points
            .iter()
            .map(|point| {
                let dx = point[0] - center[0];
                let dy = point[1] - center[1];
                let dz = point[2] - center[2];
                (dx * dx + dy * dy + dz * dz).sqrt()
            })
            .fold(0.0_f64, f64::max);
        GridBatch {
            start: 0,
            end: points.len(),
            center,
            radius,
        }
    }

    #[test]
    fn s_orbital_matches_the_analytic_gaussian() {
        let alpha = 0.7;
        let basis = single_primitive_basis(0, alpha);
        let points = [[0.0, 0.0, 0.3], [0.4, -0.2, 0.1], [1.0, 1.0, 1.0]];
        let batch = whole_batch(&points);
        let values = evaluate_batch(&basis, &points, &batch, 0.0, false);
        assert_eq!(values.orbital_count(), 1);

        let normalization = spherical_primitive_normalization(alpha, 0);
        let harmonic = (4.0 * PI).sqrt().recip();
        for (index, point) in points.iter().enumerate() {
            let r2 = point[0] * point[0] + point[1] * point[1] + point[2] * point[2];
            let expected = normalization * (-alpha * r2).exp() * harmonic;
            let actual = values.column(0)[index];
            // Tabulation (radial spline) plus solid-harmonic evaluation
            // accuracy, not exactness: measured at ~1e-7 relative here.
            assert!(
                (actual - expected).abs() < 1.0e-6 * expected.abs().max(1.0),
                "{actual} vs {expected}"
            );
        }
    }

    #[test]
    fn gradients_match_finite_differences_for_s_p_and_d() {
        let step = 1.0e-5;
        for angular_momentum in 0..=2usize {
            let basis = single_primitive_basis(angular_momentum, 0.6);
            let probes = [[0.35, -0.21, 0.44], [0.0, 0.0, 0.5], [0.8, 0.0, 0.0]];
            for probe in probes {
                let batch = whole_batch(&[probe]);
                let analytic = evaluate_batch(&basis, &[probe], &batch, 0.0, true);
                for column in 0..analytic.orbital_count() {
                    for axis in 0..3 {
                        let mut plus = probe;
                        let mut minus = probe;
                        plus[axis] += step;
                        minus[axis] -= step;
                        let value_plus =
                            evaluate_batch(&basis, &[plus], &whole_batch(&[plus]), 0.0, false);
                        let value_minus =
                            evaluate_batch(&basis, &[minus], &whole_batch(&[minus]), 0.0, false);
                        let numeric = (value_plus.column(column)[0]
                            - value_minus.column(column)[0])
                            / (2.0 * step);
                        let exact = analytic.gradient_column(axis, column)[0];
                        assert!(
                            (exact - numeric).abs() < 1.0e-5 * numeric.abs().max(1.0),
                            "l={angular_momentum} column={column} axis={axis}: {exact} vs {numeric}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn orbitals_far_outside_their_cutoff_are_screened_away() {
        let basis = single_primitive_basis(0, 4.0);
        let far = [[60.0, 0.0, 0.0]];
        let values = evaluate_batch(&basis, &far, &whole_batch(&far), 1.0e-12, false);
        assert_eq!(values.orbital_count(), 0);
    }

    #[test]
    fn screening_does_not_change_values_it_keeps() {
        let basis = single_primitive_basis(1, 0.5);
        let points = [[0.3, 0.2, -0.4], [0.9, -0.1, 0.6]];
        let batch = whole_batch(&points);
        let screened = evaluate_batch(&basis, &points, &batch, 1.0e-12, false);
        let unscreened = evaluate_batch(&basis, &points, &batch, 0.0, false);
        assert_eq!(screened.active_orbitals, unscreened.active_orbitals);
        for (a, b) in screened.values.iter().zip(&unscreened.values) {
            assert_eq!(a, b);
        }
    }

    #[test]
    fn evaluation_is_finite_at_the_nucleus_for_every_shell() {
        for angular_momentum in 0..=3usize {
            let basis = single_primitive_basis(angular_momentum, 1.1);
            let origin = [[0.0, 0.0, 0.0]];
            let values = evaluate_batch(&basis, &origin, &whole_batch(&origin), 0.0, true);
            assert!(values.values.iter().all(|value| value.is_finite()));
            assert!(values.gradient_x.iter().all(|value| value.is_finite()));
            assert!(values.gradient_y.iter().all(|value| value.is_finite()));
            assert!(values.gradient_z.iter().all(|value| value.is_finite()));
        }
    }

    #[test]
    fn ao_hessians_match_finite_differences_of_the_gradient() {
        // Differentiates the AO gradient the engine actually uses, so radial
        // curvature, harmonic Hessian, and the r_hat bookkeeping are all
        // exercised together rather than in isolation. Probes stay away from
        // r = 0, where the unit vector is undefined and the packed curvature
        // is carried entirely by the harmonic term.
        let probes: Vec<[f64; 3]> = vec![
            [0.31, 0.22, 0.47],
            [-0.53, 0.17, 0.93],
            [0.11, -0.62, 1.05],
            [0.84, 0.39, -0.28],
        ];
        let batch = whole_batch(&probes);
        let pairs = [(0usize, 0usize), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)];
        let step = 1.0e-5;

        let mut worst: f64 = 0.0;
        for angular_momentum in 0..=3usize {
            let basis = single_primitive_basis(angular_momentum, 0.8);
            let analytic =
                evaluate_batch_to_order(&basis, &probes, &batch, 0.0, DerivativeOrder::Hessian);
            assert!(analytic.has_hessians());

            for (pack, &(i, j)) in pairs.iter().enumerate() {
                let mut plus = probes.clone();
                let mut minus = probes.clone();
                for point in 0..probes.len() {
                    plus[point][j] += step;
                    minus[point][j] -= step;
                }
                let up =
                    evaluate_batch_to_order(&basis, &plus, &batch, 0.0, DerivativeOrder::Gradient);
                let down =
                    evaluate_batch_to_order(&basis, &minus, &batch, 0.0, DerivativeOrder::Gradient);
                for column in 0..analytic.orbital_count() {
                    for point in 0..probes.len() {
                        let numeric = (up.gradient_column(i, column)[point]
                            - down.gradient_column(i, column)[point])
                            / (2.0 * step);
                        let difference =
                            (numeric - analytic.hessian_column(pack, column)[point]).abs();
                        worst = worst.max(difference);
                    }
                }
            }
        }
        assert!(worst < 5.0e-3, "worst AO Hessian error {worst:.3e}");
    }

    #[test]
    fn the_ao_hessian_trace_reproduces_the_laplacian() {
        // For a single spherical Gaussian r^l Y_lm exp(-a r^2) the Laplacian
        // is known in closed form:
        //   lap phi = (4 a^2 r^2 - 2a(2l + 3)) phi.
        // Checking the trace against it tests the radial curvature and the
        // harmonic Hessian together, independently of finite differences.
        let alpha = 0.8_f64;
        let probes: Vec<[f64; 3]> = vec![[0.31, 0.22, 0.47], [-0.53, 0.17, 0.93]];
        let batch = whole_batch(&probes);
        let mut worst: f64 = 0.0;
        for angular_momentum in 0..=3usize {
            let basis = single_primitive_basis(angular_momentum, alpha);
            let values =
                evaluate_batch_to_order(&basis, &probes, &batch, 0.0, DerivativeOrder::Hessian);
            for column in 0..values.orbital_count() {
                for (point, probe) in probes.iter().enumerate() {
                    let r2 = probe[0] * probe[0] + probe[1] * probe[1] + probe[2] * probe[2];
                    let trace = values.hessian_column(0, column)[point]
                        + values.hessian_column(1, column)[point]
                        + values.hessian_column(2, column)[point];
                    let expected = (4.0 * alpha * alpha * r2
                        - 2.0 * alpha * (2.0 * angular_momentum as f64 + 3.0))
                        * values.column(column)[point];
                    worst = worst.max((trace - expected).abs());
                }
            }
        }
        assert!(worst < 1.0e-3, "worst Laplacian mismatch {worst:.3e}");
    }
}
