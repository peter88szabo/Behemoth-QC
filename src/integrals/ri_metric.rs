//! Coulomb-metric factorization shared by all RI methods.
//!
//! The inverse metric is never materialized. Cholesky and triangular solves
//! are routed through the project's numerical interface, so BLAS and pure-Rust
//! builds follow the same algebra.

use anyhow::{bail, Context, Result};
use ndarray::{Array1, Array2, ArrayView2, ArrayViewMut2};

use crate::numeric::linalg::{Backend, LinAlg};

mod spatial;
pub(crate) use spatial::{MetricMotion, SpatialInverse, SpectralRows};

const DEFAULT_RELATIVE_RANK_THRESHOLD: f64 = 1.0e-10;

#[derive(Clone, Debug)]
enum MetricFactorization {
    Cholesky {
        lower: Array2<f64>,
    },
    Spectral {
        vectors: Array2<f64>,
        inverse_eigenvalues: Array1<f64>,
        inverse_square_roots: Array1<f64>,
        diagonal_scale: Array1<f64>,
        derivative: SpectralDerivativeData,
    },
}

/// The discarded eigenvectors are needed for projector response. Merely
/// retaining the rank does not freeze the geometry-dependent subspace.
#[derive(Clone, Debug)]
struct SpectralDerivativeData {
    eigenvalues: Array1<f64>,
    eigenvectors: Array2<f64>,
    scaled_metric: Array2<f64>,
    cutoff: f64,
}

/// Reusable factorization or rank-revealing pseudoinverse of a Coulomb metric.
#[derive(Clone, Debug)]
pub(crate) struct CoulombMetricFactor {
    dimension: usize,
    numerical_rank: usize,
    near_rank_boundary: bool,
    factorization: MetricFactorization,
}

/// Record closeness to the hard rank boundary on *both* sides, before
/// discarding the eigenvalues on the Cholesky path. All arguments refer
/// to the diagonally scaled matrix. A derivative can resolve neither a
/// gap within floating-point uncertainty nor a near-threshold change of
/// numerical rank. Preserve the existing spectral guard for both cases.
fn near_rank_boundary(values: &Array1<f64>, largest: f64, cutoff: f64) -> bool {
    let margin = (64.0 * f64::EPSILON * largest).max(1.0e-4 * cutoff);
    values.iter().any(|&v| (v - cutoff).abs() <= margin)
}

impl CoulombMetricFactor {
    /// Factors a nonempty auxiliary Coulomb metric.
    pub(crate) fn factor(metric: &Array2<f64>) -> Result<Self> {
        Self::factor_with_relative_threshold(metric, DEFAULT_RELATIVE_RANK_THRESHOLD)
    }

    /// Factors a metric after diagonal scaling and removes dependent modes.
    pub(crate) fn factor_with_relative_threshold(
        metric: &Array2<f64>,
        relative_threshold: f64,
    ) -> Result<Self> {
        if metric.nrows() == 0 || metric.nrows() != metric.ncols() {
            bail!("RI Coulomb metric must be a nonempty square matrix");
        }
        if metric.iter().any(|value| !value.is_finite()) {
            bail!("RI Coulomb metric contains a non-finite value");
        }
        if !relative_threshold.is_finite() || relative_threshold <= 0.0 || relative_threshold >= 1.0
        {
            bail!("RI Coulomb-metric relative rank threshold must lie between zero and one");
        }
        let dimension = metric.nrows();
        let mut diagonal_scale = Array1::<f64>::zeros(dimension);
        for index in 0..dimension {
            let diagonal = metric[(index, index)];
            if !diagonal.is_finite() || diagonal <= 0.0 {
                bail!("RI Coulomb metric must have a finite positive diagonal");
            }
            diagonal_scale[index] = diagonal.sqrt().recip();
        }

        let linalg = LinAlg::new(Backend::Auto)
            .context("could not initialize linear algebra for the RI Coulomb metric")?;
        let scaled = Array2::from_shape_fn((dimension, dimension), |(row, column)| {
            diagonal_scale[row] * metric[(row, column)] * diagonal_scale[column]
        });
        // Full rank does not use any eigenvectors. A values-only probe can
        // certify that case without changing the relative rank criterion.
        // Near the boundary, or whenever a mode may be removed, run the
        // original full eigensystem below for rank/projector derivatives.
        #[cfg(any(feature = "openblas", feature = "intel-mkl"))]
        {
            let values = linalg
                .symmetric_eigenvalues(&scaled)
                .context("could not check the scaled RI Coulomb metric rank")?;
            let largest = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let margin = 64.0 * f64::EPSILON * dimension as f64 * largest.abs();
            let boundary = relative_threshold * largest + margin;
            if largest.is_finite()
                && largest > 0.0
                && values.iter().all(|&v| v.is_finite() && v > boundary)
            {
                let lower = linalg
                    .cholesky_lower(metric)
                    .context("full-rank RI Coulomb metric could not be Cholesky factored")?;
                return Ok(Self {
                    dimension,
                    numerical_rank: dimension,
                    near_rank_boundary: near_rank_boundary(
                        &values,
                        largest,
                        relative_threshold * largest,
                    ),
                    factorization: MetricFactorization::Cholesky { lower },
                });
            }
        }
        let (eigenvalues, eigenvectors) = linalg
            .eigh_divide_conquer(&scaled)
            .context("could not diagonalize the scaled RI Coulomb metric")?;
        let largest = eigenvalues
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        if !largest.is_finite() || largest <= 0.0 {
            bail!("RI Coulomb metric has no positive numerical subspace");
        }
        let cutoff = relative_threshold * largest;
        if eigenvalues.iter().any(|&eigenvalue| eigenvalue < -cutoff) {
            bail!("RI Coulomb metric has a significantly negative eigenvalue");
        }
        let retained = eigenvalues
            .iter()
            .enumerate()
            .filter_map(|(index, &value)| (value > cutoff).then_some(index))
            .collect::<Vec<_>>();
        let numerical_rank = retained.len();
        if numerical_rank == 0 {
            bail!("RI Coulomb metric is numerically rank zero");
        }

        let near_rank_boundary = near_rank_boundary(&eigenvalues, largest, cutoff);
        let factorization = if numerical_rank == dimension {
            let lower = linalg
                .cholesky_lower(metric)
                .with_context(|| "full-rank RI Coulomb metric could not be Cholesky factored")?;
            MetricFactorization::Cholesky { lower }
        } else {
            let vectors = Array2::from_shape_fn((dimension, numerical_rank), |(row, column)| {
                eigenvectors[(row, retained[column])]
            });
            let inverse_eigenvalues =
                Array1::from_iter(retained.iter().map(|&index| eigenvalues[index].recip()));
            let inverse_square_roots = Array1::from_iter(
                retained
                    .iter()
                    .map(|&index| eigenvalues[index].sqrt().recip()),
            );
            MetricFactorization::Spectral {
                vectors,
                inverse_eigenvalues,
                inverse_square_roots,
                diagonal_scale,
                derivative: SpectralDerivativeData {
                    eigenvalues,
                    eigenvectors,
                    scaled_metric: scaled,
                    cutoff,
                },
            }
        };
        Ok(Self {
            dimension,
            numerical_rank,
            near_rank_boundary,
            factorization,
        })
    }

    /// Return the adjoint of the full-rank Coulomb metric in a stationary
    /// fit. U = A V^-1 and B = W U for a fixed symmetric (possibly signed)
    /// row weight W, so dE/dV = -U^t B / 2. A row is one unordered AO
    /// pair or one MO transition. This matrix multiplies dV in atomic
    /// units. A rank-reduced inverse must use its projector derivatives.
    ///
    /// For tall, non-square factors ndarray 0.15 can fall back to a
    /// serial product for U^t B. Give each worker a disjoint interval of
    /// output rows, using the transpose flag to read the original U. The
    /// shared index spans all input rows in every task, with no copy of
    /// the pair-by-auxiliary factors or parallel reduction of partials.
    pub(crate) fn full_rank_adjoint(&self, u: &Array2<f64>, b: &Array2<f64>) -> Array2<f64> {
        use crate::numeric::{
            blas_threads::SingleThreadedBlas, tensor_contractions::row_major_gemm,
        };
        use rayon::prelude::*;
        let (pairs, width) = u.dim();
        assert_eq!(u.dim(), b.dim());
        assert_eq!(width, self.dimension());
        assert_eq!(width, self.rank());
        let (Some(left), Some(right)) = (u.as_slice(), b.as_slice()) else {
            return u.t().dot(b) * (-0.5);
        };
        let mut out = Array2::zeros((width, width));
        if pairs == 0 || width == 0 {
            return out;
        }
        let workers = rayon::current_num_threads();
        let tile = if pairs.saturating_mul(width).saturating_mul(width) < 1_000_000 {
            width
        } else {
            width.div_ceil(workers).max(32)
        };
        let _guard = SingleThreadedBlas::acquire();
        out.as_slice_mut()
            .unwrap()
            .par_chunks_mut(tile * width)
            .enumerate()
            .for_each(|(i, rows)| {
                row_major_gemm(
                    true,
                    false,
                    rows.len() / width,
                    width,
                    pairs,
                    -0.5,
                    &left[i * tile..],
                    width,
                    right,
                    width,
                    0.,
                    rows,
                    width,
                );
            });
        out
    }

    pub(crate) fn rank(&self) -> usize {
        self.numerical_rank
    }

    pub(crate) fn dimension(&self) -> usize {
        self.dimension
    }

    /// Reject eigenvalues too close to the discontinuous hard rank cutoff.
    pub(crate) fn validate_derivative_domain(&self) -> Result<()> {
        if self.near_rank_boundary {
            bail!("RI-JK metric eigenvalue is too close to the rank cutoff for a smooth analytical gradient or Hessian");
        }
        Ok(())
    }

    /// Reverse derivative of B(V)=S f(S V S) S, S_ii=V_ii^-1/2,
    /// f(lambda)=1/lambda above the fixed local rank boundary and zero below.
    /// Includes retained/discarded projector response AND diagonal scaling.
    /// Divided differences are the symmetric matrix-function Frechet derivative;
    /// see Higham's Functions of Matrices, chapter 3. No eigenvector differences
    /// or nuclear finite differences are used.
    pub(crate) fn spectral_inverse_adjoint(
        &self,
        inverse_bar: &Array2<f64>,
    ) -> Result<Array2<f64>> {
        self.validate_derivative_domain()?;
        let MetricFactorization::Spectral {
            diagonal_scale: scale,
            derivative,
            ..
        } = &self.factorization
        else {
            bail!("spectral inverse adjoint requires a rank-truncated metric");
        };
        let n = self.dimension;
        if inverse_bar.dim() != (n, n) || inverse_bar.iter().any(|v| !v.is_finite()) {
            bail!("invalid RI inverse-metric adjoint");
        }
        let algebra = LinAlg::new(Backend::Auto)?;
        let u = &derivative.eigenvectors;
        let eigenvalues = &derivative.eigenvalues;
        let retained: Vec<bool> = eigenvalues.iter().map(|&v| v > derivative.cutoff).collect();
        let inverse: Vec<f64> = eigenvalues
            .iter()
            .zip(&retained)
            .map(|(&v, &keep)| if keep { v.recip() } else { 0.0 })
            .collect();
        let r = Array2::from_shape_fn((n, n), |(i, j)| scale[i] * inverse_bar[(i, j)] * scale[j]);
        let ru = algebra.matmul_views(r.view(), u.view());
        let mut loewner_bar = algebra.matmul_views(u.t(), ru.view());
        for i in 0..n {
            for j in 0..n {
                let divided = match (retained[i], retained[j]) {
                    (true, true) => -inverse[i] * inverse[j],
                    (false, false) => 0.0,
                    _ => (inverse[i] - inverse[j]) / (eigenvalues[i] - eigenvalues[j]),
                };
                loewner_bar[(i, j)] *= divided;
            }
        }
        let uq = algebra.matmul_views(u.view(), loewner_bar.view());
        let q = algebra.matmul_views(uq.view(), u.t());
        let mut result = Array2::from_shape_fn((n, n), |(i, j)| scale[i] * q[(i, j)] * scale[j]);
        // diag(R f(M)) = sum_j (R U)_ij f_j U_ij.
        // diag(Q M) contracts symmetric rows. Multiplication by -S_ii^2
        // accounts for BOTH outer S factors and both inner ones in M=S V S.
        for i in 0..n {
            let rf = (0..n)
                .map(|j| ru[(i, j)] * inverse[j] * u[(i, j)])
                .sum::<f64>();
            let qm = (0..n)
                .map(|j| q[(i, j)] * derivative.scaled_metric[(j, i)])
                .sum::<f64>();
            result[(i, i)] -= scale[i] * scale[i] * (rf + qm);
        }
        Ok(result)
    }

    /// Whiten directly into caller storage. Full rank needs one input copy
    /// and an in-place right-side solve, without a factor/RHS transpose.
    /// Keep the established spectral path for rank-truncated metrics.
    pub(crate) fn whiten_rows_into(
        &self,
        rows: ArrayView2<'_, f64>,
        mut output: ArrayViewMut2<'_, f64>,
    ) -> Result<()> {
        if rows.ncols() != self.dimension || output.dim() != (rows.nrows(), self.rank()) {
            bail!("RI whitening input/output dimensions do not match the metric");
        }
        match &self.factorization {
            MetricFactorization::Cholesky { lower } => {
                output.assign(&rows);
                LinAlg::new(Backend::Auto)?
                    .solve_lower_right_transpose_in_place(lower.view(), output)?;
            }
            MetricFactorization::Spectral { .. } => {
                output.assign(&self.whiten_rows_owned(rows.to_owned())?);
            }
        }
        Ok(())
    }

    /// Computes `B = J L^-T` by triangular solution.
    pub(crate) fn whiten_rows(&self, rows: &Array2<f64>) -> Result<Array2<f64>> {
        self.whiten_rows_owned(rows.as_standard_layout().into_owned())
    }

    /// Whiten a disposable three-centre panel. Full-rank row-major
    /// inputs reuse their storage. Spectral truncation changes the
    /// auxiliary dimension, so only the diagonal scaling is in place.
    pub(crate) fn whiten_rows_owned(&self, mut rows: Array2<f64>) -> Result<Array2<f64>> {
        if rows.ncols() != self.dimension() {
            bail!("RI row block and Coulomb metric have inconsistent dimensions");
        }
        let linalg = LinAlg::new(Backend::Auto)?;
        match &self.factorization {
            MetricFactorization::Cholesky { lower } => {
                // Row-major rows are solved in place, without two serial
                // transpositions of the whole block.
                if !rows.is_standard_layout() {
                    rows = rows.as_standard_layout().into_owned();
                }
                linalg.solve_lower_right_transpose_in_place(lower.view(), rows.view_mut())?;
                Ok(rows)
            }
            MetricFactorization::Spectral {
                vectors,
                inverse_square_roots,
                diagonal_scale,
                ..
            } => {
                scale_columns_in_place(&mut rows, diagonal_scale);
                let mut whitened = linalg.matmul(&rows, vectors);
                scale_columns_in_place(&mut whitened, inverse_square_roots);
                Ok(whitened)
            }
        }
    }

    /// Computes `J V^-1` without constructing `V^-1`.
    pub(crate) fn apply_inverse_right(&self, rows: &Array2<f64>) -> Result<Array2<f64>> {
        self.apply_inverse_right_owned(rows.as_standard_layout().into_owned())
    }

    /// Consume an owned right-hand side, e.g. T_X - U V_X. A Cholesky
    /// solve overwrites that storage with U_X. The truncated metric uses
    /// its existing spectral projection, with no triangular assumption.
    pub(crate) fn apply_inverse_right_owned(&self, mut rows: Array2<f64>) -> Result<Array2<f64>> {
        if rows.ncols() != self.dimension() {
            bail!("RI row block and Coulomb metric have inconsistent dimensions");
        }
        let linalg = LinAlg::new(Backend::Auto)?;
        match &self.factorization {
            MetricFactorization::Cholesky { lower } => {
                linalg.solve_lower_right_transpose_in_place(lower.view(), rows.view_mut())?;
                linalg.solve_lower_right_in_place(lower.view(), rows.view_mut())?;
                Ok(rows)
            }
            MetricFactorization::Spectral {
                vectors,
                inverse_eigenvalues,
                diagonal_scale,
                ..
            } => {
                scale_columns_in_place(&mut rows, diagonal_scale);
                let mut projected = linalg.matmul(&rows, vectors);
                scale_columns_in_place(&mut projected, inverse_eigenvalues);
                let mut result = linalg.matmul_views(projected.view(), vectors.t());
                scale_columns_in_place(&mut result, diagonal_scale);
                Ok(result)
            }
        }
    }

    /// Finish a right solve given B = T L^-T as row-major pair rows.
    /// Reuse B itself for the solution X = B L^-1.
    pub(crate) fn solve_from_whitened_rows(&self, mut rows: Array2<f64>) -> Result<Array2<f64>> {
        let MetricFactorization::Cholesky { lower } = &self.factorization else {
            bail!("RI whitened rows require a full-rank Cholesky metric");
        };
        LinAlg::new(Backend::Auto)?.solve_lower_right_in_place(lower.view(), rows.view_mut())?;
        Ok(rows)
    }

    /// Full-rank gradient shortcut: the SCF cache already supplies L^-1 T,
    /// so only L^T X = (L^-1 T) remains. Spectral derivatives retain their
    /// original raw-tensor path, including projector response.
    pub(crate) fn solve_from_whitened_rhs(&self, mut rhs: Array2<f64>) -> Result<Array2<f64>> {
        if rhs.nrows() != self.dimension {
            bail!("RI whitened right-hand side has inconsistent auxiliary dimensions");
        }
        let MetricFactorization::Cholesky { lower } = &self.factorization else {
            bail!("RI whitened gradient shortcut requires a full-rank Cholesky metric");
        };
        if !rhs.is_standard_layout() { rhs = rhs.as_standard_layout().into_owned(); }
        LinAlg::new(Backend::Auto)?
            .solve_lower_transpose_left_in_place(lower.view(), rhs.view_mut())?;
        Ok(rhs)
    }

    /// Solves `V x = right` without constructing an inverse metric.
    pub(crate) fn solve(&self, right: &Array1<f64>) -> Result<Array1<f64>> {
        if right.len() != self.dimension() {
            bail!("RI vector and Coulomb metric have inconsistent dimensions");
        }
        if right.iter().any(|value| !value.is_finite()) {
            bail!("RI metric right-hand side contains a non-finite value");
        }
        let linalg = LinAlg::new(Backend::Auto)?;
        match &self.factorization {
            MetricFactorization::Cholesky { lower } => {
                linalg.solve_cholesky_vector(lower, right)
            }
            MetricFactorization::Spectral {
                vectors,
                inverse_eigenvalues,
                diagonal_scale,
                ..
            } => {
                let scaled_right = right * diagonal_scale;
                let mut projected = vectors.t().dot(&scaled_right);
                projected *= inverse_eigenvalues;
                Ok(diagonal_scale * &vectors.dot(&projected))
            }
        }
    }
}

fn scale_columns_in_place(matrix: &mut Array2<f64>, scales: &Array1<f64>) {
    debug_assert_eq!(matrix.ncols(), scales.len());
    for (column, &scale) in scales.iter().enumerate() {
        matrix
            .column_mut(column)
            .mapv_inplace(|value| value * scale);
    }
}

#[cfg(test)]
mod tests {
    use ndarray::array;

    use super::*;

    /// Force a short last block. Compare all metric entries to the
    /// direct contraction for rectangular factors and a signed weight,
    /// also exercising the fallback for column-major storage.
    #[test]
    fn metric_adjoint_preserves_the_signed_contraction() -> Result<()> {
        let n = 67;
        let f = CoulombMetricFactor::factor(&Array2::eye(n))?;
        let u = Array2::from_shape_fn((239, n), |(i, j)| ((37 * i + 17 * j) % 139) as f64 / 500.);
        let b = Array2::from_shape_fn(u.dim(), |(i, j)| {
            u[(i, j)] * (if i % 3 == 0 { -0.21 } else { 1.03 })
        });
        let expected = u.t().dot(&b) * (-0.5);
        let bcol = b.t().as_standard_layout().into_owned().reversed_axes();
        for other in [&b, &bcol] {
            let got = f.full_rank_adjoint(&u, other);
            assert!((&got - &expected).iter().all(|v| v.abs() < 3e-13));
        }
        let empty = Array2::zeros((0, n));
        assert_eq!(f.full_rank_adjoint(&empty, &empty).sum(), 0.);
        Ok(())
    }

    #[test]
    fn rijk_whitened_rhs_shortcut_matches_full_inverse_and_rejects_truncation() {
        let full = CoulombMetricFactor::factor(&array![[2.0, 0.3], [0.3, 1.5]]).unwrap();
        let rows = array![[0.4, -0.2], [0.1, 0.5], [-0.3, 0.7]];
        let owned = rows.clone();
        let storage = owned.as_ptr();
        let white = full.whiten_rows_owned(owned).unwrap();
        assert_eq!(storage, white.as_ptr());
        assert_eq!(white, full.whiten_rows(&rows).unwrap());
        let whitened = full.whiten_rows(&rows).unwrap().t().to_owned();
        let whitened = whitened.as_standard_layout().into_owned();
        let original_storage = whitened.as_ptr();
        let actual = full.solve_from_whitened_rhs(whitened).unwrap();
        assert_eq!(actual.as_ptr(), original_storage);
        let expected = full.apply_inverse_right(&rows).unwrap();
        let owned = rows.clone();
        let storage = owned.as_ptr();
        let solved = full.apply_inverse_right_owned(owned).unwrap();
        assert_eq!(storage, solved.as_ptr());
        let white = full.whiten_rows(&rows).unwrap();
        let storage = white.as_ptr();
        let solved = full.solve_from_whitened_rows(white).unwrap();
        assert_eq!(storage, solved.as_ptr());
        let metric = array![[2.0, 0.3], [0.3, 1.5]];
        assert!((solved.dot(&metric) - &rows)
            .iter()
            .all(|x| x.abs() < 1e-12));
        assert!(full
            .solve_from_whitened_rows(Array2::zeros((2, 3)))
            .is_err());
        assert!(actual
            .iter()
            .zip(expected.t().iter())
            .all(|(a, b)| (a - b).abs() < 1e-12));
        assert!(full.solve_from_whitened_rhs(Array2::zeros((3, 2))).is_err());
        let truncated = CoulombMetricFactor::factor(&array![[1.0, 1.0], [1.0, 1.0]]).unwrap();
        assert!(truncated.solve_from_whitened_rows(rows.clone()).is_err());
        let spectral = truncated.apply_inverse_right_owned(rows.clone()).unwrap();
        let exact = rows.dot(&array![[0.25, 0.25], [0.25, 0.25]]);
        assert!((spectral - &exact).iter().all(|x| x.abs() < 1e-12));
        assert!(truncated.solve_from_whitened_rhs(Array2::zeros((2, 3))).is_err());
    }

    #[test]
    fn rijk_rank_probe_keeps_scaled_cutoff_and_fallback() {
        for (small, expected_rank) in [(1e-5, 2), (1e-11, 1)] {
            // The diagonally scaled metric has eigenvalues small and 2-small.
            let off = 1.0 - small;
            let metric = array![[4.0, off * 6.0], [off * 6.0, 9.0]];
            let factor = CoulombMetricFactor::factor(&metric).unwrap();
            assert_eq!(factor.rank(), expected_rank);
            match factor.factorization {
                MetricFactorization::Cholesky { .. } => assert_eq!(expected_rank, 2),
                MetricFactorization::Spectral { .. } => assert_eq!(expected_rank, 1),
            }
        }
        assert!(CoulombMetricFactor::factor(&array![[1.0, 1.1], [1.1, 1.0]]).is_err());
    }

    #[test]
    fn rijk_derivatives_guard_both_sides_of_the_rank_boundary() {
        // The two unit diagonal eigenvalues split into 1 +/- x. Choose
        // x so lambda_min / lambda_max is just above or below the cutoff.
        // The SCF energy is still defined, including at full rank.
        for threshold in [DEFAULT_RELATIVE_RANK_THRESHOLD, 0.1] {
            for gap in [-2.0e-3, -2.0e-5, 2.0e-5, 2.0e-3] {
                let ratio = threshold * (1.0 + gap);
                let x = (1.0 - ratio) / (1.0 + ratio);
                let factor = CoulombMetricFactor::factor_with_relative_threshold(
                    &array![[1., x], [x, 1.]],
                    threshold,
                )
                .unwrap();
                assert_eq!(factor.rank(), if gap > 0. { 2 } else { 1 });
                assert_eq!(factor.validate_derivative_domain().is_ok(), gap.abs() > 1e-4);
            }
        }
    }

    #[test]
    fn rijk_truncated_inverse_adjoint_includes_projector_and_scale_response() {
        // Unequal diagonal elements are essential: an unscaled test would
        // not catch a missing derivative of S=diag(V)^-1/2.
        let v = array![[4.0, 1.5, 0.2], [1.5, 1.0, 0.1], [0.2, 0.1, 2.0]];
        let bar = array![[0.8, -0.1, 0.3], [-0.1, 0.6, 0.2], [0.3, 0.2, -0.4]];
        let factor = CoulombMetricFactor::factor_with_relative_threshold(&v, 0.2).unwrap();
        assert_eq!(factor.rank(), 2);
        let analytic = factor.spectral_inverse_adjoint(&bar).unwrap();
        let energy = |matrix: &Array2<f64>| {
            let f = CoulombMetricFactor::factor_with_relative_threshold(matrix, 0.2).unwrap();
            assert_eq!(f.rank(), 2);
            (f.apply_inverse_right(&Array2::eye(3)).unwrap() * &bar).sum()
        };
        for i in 0..3 {
            for j in 0..=i {
                let step = 1.0e-5;
                let mut plus = v.clone();
                let mut minus = v.clone();
                plus[(i, j)] += step;
                minus[(i, j)] -= step;
                if i != j {
                    plus[(j, i)] += step;
                    minus[(j, i)] -= step;
                }
                let fd = (energy(&plus) - energy(&minus)) / (2.0 * step);
                let expected = if i == j {
                    analytic[(i, j)]
                } else {
                    analytic[(i, j)] + analytic[(j, i)]
                };
                assert!(
                    (fd - expected).abs() < 1.0e-8,
                    "spectral {i}/{j}: FD={fd:e} derivative={expected:e}"
                );
            }
        }
    }

    #[test]
    fn cholesky_whitening_reproduces_inverse_metric_contraction() {
        let metric = array![[4.0, 1.0], [1.0, 3.0]];
        let rows = array![[0.8, -0.2], [0.3, 1.1], [-0.4, 0.7]];
        let factor = CoulombMetricFactor::factor(&metric).unwrap();
        let whitened = factor.whiten_rows(&rows).unwrap();
        let mut prepared_rows = Array2::zeros(whitened.dim());
        factor
            .whiten_rows_into(rows.view(), prepared_rows.view_mut())
            .unwrap();
        assert!((&prepared_rows - &whitened).iter().all(|x| x.abs() < 2e-14));
        let fitted = whitened.dot(&whitened.t());
        let inverse_rows = factor.apply_inverse_right(&rows).unwrap();
        let direct = inverse_rows.dot(&rows.t());
        for (left, right) in fitted.iter().zip(direct.iter()) {
            assert!((left - right).abs() < 2.0e-14);
        }
        let recovered = inverse_rows.dot(&metric);
        for (left, right) in recovered.iter().zip(rows.iter()) {
            assert!((left - right).abs() < 2.0e-14);
        }
    }

    #[test]
    fn vector_solve_reproduces_right_hand_side() {
        let metric = array![[4.0, 1.0], [1.0, 3.0]];
        let right = array![0.8, -0.2];
        let factor = CoulombMetricFactor::factor(&metric).unwrap();
        let solution = factor.solve(&right).unwrap();
        let recovered = metric.dot(&solution);
        for (left, right) in recovered.iter().zip(right.iter()) {
            assert!((left - right).abs() < 2.0e-14);
        }
    }

    #[test]
    fn dependent_metric_uses_a_rank_revealing_pseudoinverse() {
        let metric = array![[1.0, 1.0], [1.0, 1.0]];
        let factor = CoulombMetricFactor::factor(&metric).unwrap();
        assert_eq!(factor.dimension(), 2);
        assert_eq!(factor.rank(), 1);

        let right = array![2.0, 2.0];
        let solution = factor.solve(&right).unwrap();
        let recovered = metric.dot(&solution);
        for (left, right) in recovered.iter().zip(right.iter()) {
            assert!((left - right).abs() < 2.0e-12);
        }

        let rows = array![[1.0, 0.0], [0.0, 1.0]];
        let whitened = factor.whiten_rows(&rows).unwrap();
        assert_eq!(whitened.dim(), (2, 1));
        let mut direct_output = Array2::zeros((2, 1));
        factor
            .whiten_rows_into(rows.view(), direct_output.view_mut())
            .unwrap();
        assert!((&direct_output - &whitened).iter().all(|x| x.abs() < 2e-14));
        let pseudoinverse = factor.apply_inverse_right(&rows).unwrap();
        for (left, right) in whitened.dot(&whitened.t()).iter().zip(pseudoinverse.iter()) {
            assert!((left - right).abs() < 2.0e-12);
        }
    }
}
