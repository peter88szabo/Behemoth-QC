//! The molecular Coulomb metric and its whitening transform.
//!
//! ```text
//! V_PQ = (P|Q) = integral P_P(r) Q_Q(r) d^3r  ~=  sum_g W_g P_P(g) Q_Q(g)
//! ```
//!
//! # Never form the inverse
//!
//! The fit needs `V^+`, but forming `V^-1` amplifies near-dependencies and
//! hides the rank. Instead diagonalize, truncate explicitly, and whiten:
//!
//! ```text
//! V = U Lambda U^T,     X = U_r Lambda_r^(-1/2),     B_bar = B X,
//! (mu nu|lambda sigma)_RI-V = sum_Q B_bar_(mu nu)^Q B_bar_(lambda sigma)^Q.
//! ```
//!
//! `X^T V X = I` on the retained space, so the whitened tensor is the native
//! two-electron object; `V^-1` never appears.
//!
//! # Negative eigenvalues are a diagnostic, not something to repair
//!
//! `V` is a Gram matrix in the Coulomb inner product and is therefore
//! positive semidefinite in exact arithmetic. Eigenvalues significantly below
//! zero mean a bad grid, an inconsistent harmonic convention, or a defective
//! auxiliary build. Taking absolute values would mask that, so this module
//! reports the negative-eigenvalue norm and discards those directions.

use anyhow::{bail, Context, Result};
use ndarray::{Array2, ArrayView2};
use rayon::prelude::*;

use crate::integrals::nao_engine::auxiliary_basis::{
    evaluate_auxiliary_grid_batch, AuxiliaryQuantity, MolecularAuxiliary,
};
use crate::integrals::nao_engine::grid::molecular_grid::NaoGrid;
use crate::numeric::linalg::{Backend, LinAlg};

/// Grid batches accumulated per parallel chunk.
///
/// Fixed rather than derived from the thread count so that the summation
/// order, and hence the exact floating-point result, does not depend on how
/// many threads happen to be available.
const BATCHES_PER_CHUNK: usize = 16;

/// Rank-truncation policy for the metric.
#[derive(Clone, Copy, Debug)]
pub struct MetricOptions {
    /// Absolute eigenvalue floor.
    pub absolute_cut: f64,
    /// Eigenvalue floor relative to the largest eigenvalue.
    pub relative_cut: f64,
    /// Screening tolerance for auxiliary evaluation on a batch.
    pub screening: f64,
}

impl Default for MetricOptions {
    fn default() -> Self {
        Self {
            absolute_cut: 1.0e-12,
            relative_cut: 1.0e-9,
            screening: 1.0e-12,
        }
    }
}

/// The Coulomb metric together with its whitening transform and diagnostics.
#[derive(Clone, Debug)]
pub struct CoulombMetric {
    dimension: usize,
    /// Dense symmetric `V`.
    values: Array2<f64>,
    /// `X = U_r Lambda_r^(-1/2)`, shape `dimension x retained_rank`.
    whitening: Array2<f64>,
    eigenvalues: Vec<f64>,
    retained_rank: usize,
    negative_norm: f64,
    max_asymmetry: f64,
}

impl CoulombMetric {
    /// Builds `V` on the molecular grid and forms its whitening transform.
    pub fn build(
        auxiliary: &MolecularAuxiliary,
        grid: &NaoGrid,
        options: &MetricOptions,
    ) -> Result<Self> {
        Self::build_with_partial_limit(auxiliary, grid, options, None)
    }

    /// Opt-in bound on dense accumulators; a fixed partition at every thread count.
    pub(crate) fn build_with_partial_limit(
        auxiliary: &MolecularAuxiliary,
        grid: &NaoGrid,
        options: &MetricOptions,
        max_partials: Option<usize>,
    ) -> Result<Self> {
        if max_partials == Some(0) {
            bail!("RI metric partial limit must be positive");
        }
        let dimension = auxiliary.function_count();
        if dimension == 0 {
            bail!("the auxiliary basis is empty");
        }

        // A function whose support runs past the last radial shell is simply
        // not integrated, and the resulting matrix is no longer a Gram matrix:
        // measured on H2/cc-pVDZ with auxiliaries reaching 43.7 bohr on a
        // 12.5-bohr grid, the smallest eigenvalue was -0.56 and the RI error
        // got *worse* as auxiliary functions were added. That is a silent
        // correctness failure, so it is refused rather than reported.
        for placed in auxiliary.placed() {
            let reach = grid
                .points()
                .iter()
                .map(|point| {
                    let dx = point[0] - placed.center[0];
                    let dy = point[1] - placed.center[1];
                    let dz = point[2] - placed.center[2];
                    (dx * dx + dy * dy + dz * dz).sqrt()
                })
                .fold(0.0_f64, f64::max);
            if reach < placed.channel.r_cut() * (1.0 - 1.0e-9) {
                bail!(
                    "auxiliary support {:.3} bohr on atom {} exceeds the grid's {:.3} bohr reach; \
                     build the grid with NaoGridOptions::covering(...) over every orbital and \
                     auxiliary cutoff, otherwise the Coulomb metric is not positive semidefinite",
                    placed.channel.r_cut(),
                    placed.atom_index + 1,
                    reach
                );
            }
        }

        let mut values = Array2::<f64>::zeros((dimension, dimension));

        // Batches are split into contiguous chunks of a *fixed* size, not one
        // chunk per worker. Sizing chunks by the thread count would change the
        // summation grouping, and therefore the last bits of the result, when
        // the thread count changes; a fixed size makes the partition and the
        // final in-order sum identical on any number of threads. Measured:
        // `sum V_PQ^2` is bit-identical on 1, 4 and 8 threads.
        //
        // Note this makes the *accumulation* deterministic, not the whole
        // build: the eigendecomposition below calls a threaded LAPACK, whose
        // result still varies at round-off level with the thread count. That
        // shows up as a ~1e-9 spread in `X^T V X - I`, well under the metric's
        // own quadrature error, and would need BLAS pinned to one thread to
        // remove entirely.
        let mixed_gemm = std::env::var_os("BEHEMOTH_NAO_MIXED_GEMM").is_some();
        let batches = grid.batches();
        let chunk_size = if let Some(limit) = max_partials {
            batches.len().div_ceil(limit).max(1)
        } else if rayon::current_num_threads() == 1 {
            batches.len().max(1)
        } else {
            BATCHES_PER_CHUNK
        };

        let partials: Vec<Array2<f64>> = batches
            .par_chunks(chunk_size)
            .map(|chunk| {
                let mut local = Array2::<f64>::zeros((dimension, dimension));
                for batch in chunk {
                    let points = &grid.points()[batch.start..batch.end];
                    let weights = &grid.weights()[batch.start..batch.end];
                    let functions = evaluate_auxiliary_grid_batch(
                        auxiliary,
                        points,
                        batch,
                        AuxiliaryQuantity::Function,
                        options.screening,
                    );
                    if functions.function_count() == 0 {
                        continue;
                    }
                    let potentials = evaluate_auxiliary_grid_batch(
                        auxiliary,
                        points,
                        batch,
                        AuxiliaryQuantity::Potential,
                        options.screening,
                    );
                    if potentials.function_count() == 0 {
                        continue;
                    }

                    let point_count = functions.point_count;
                    let left_count = functions.function_count();
                    let right_count = potentials.function_count();

                    // V_block = P^T (W Q); the weight is folded into P so the
                    // dense product needs no diagonal scaling of its own.
                    let mut left = Array2::<f64>::zeros((left_count, point_count));
                    for function in 0..left_count {
                        let values = functions.column(function);
                        for point in 0..point_count {
                            left[(function, point)] = weights[point] * values[point];
                        }
                    }
                    let right = ArrayView2::from_shape(
                        (right_count, point_count),
                        potentials.values.as_slice(),
                    )
                    .expect("auxiliary batch storage must be rectangular");
                    let block = if mixed_gemm {
                        let left_single = left.mapv(|value| value as f32);
                        let right_single = right.mapv(|value| value as f32);
                        left_single.dot(&right_single.t()).mapv(f64::from)
                    } else {
                        left.dot(&right.t())
                    };
                    for (row_local, &row) in functions.active_functions.iter().enumerate() {
                        let block_row = block.row(row_local);
                        let block_values = block_row
                            .as_slice()
                            .expect("metric block row must be contiguous");
                        let mut output_row = local.row_mut(row);
                        let output = output_row
                            .as_slice_mut()
                            .expect("metric row must be contiguous");
                        for (column_local, &column) in
                            potentials.active_functions.iter().enumerate()
                        {
                            output[column] += block_values[column_local];
                        }
                    }
                }
                local
            })
            .collect();

        for partial in &partials {
            values += partial;
        }
        drop(partials);

        // Quadrature makes (P|Q) and (Q|P) differ slightly; the design calls
        // for the symmetric combination followed by explicit symmetrization.
        let mut max_asymmetry: f64 = 0.0;
        for row in 0..dimension {
            for column in 0..row {
                let forward = values[(row, column)];
                let reverse = values[(column, row)];
                max_asymmetry = max_asymmetry.max((forward - reverse).abs());
                let mean = 0.5 * (forward + reverse);
                values[(row, column)] = mean;
                values[(column, row)] = mean;
            }
        }

        let linalg =
            LinAlg::new(Backend::Auto).context("initializing linear algebra for the metric")?;
        let (eigenvalues, eigenvectors) = linalg
            .eigh(&values)
            .context("diagonalizing the molecular Coulomb metric")?;

        let largest = eigenvalues.iter().cloned().fold(0.0_f64, f64::max);
        if largest <= 0.0 {
            bail!("the Coulomb metric has no positive eigenvalue");
        }
        let negative_norm = eigenvalues
            .iter()
            .filter(|value| **value < 0.0)
            .map(|value| value * value)
            .sum::<f64>()
            .sqrt();

        let floor = options.absolute_cut.max(options.relative_cut * largest);
        let retained: Vec<usize> = (0..dimension)
            .filter(|&index| eigenvalues[index] > floor)
            .collect();
        if retained.is_empty() {
            bail!("the metric rank cut retained no auxiliary directions");
        }

        let mut whitening = Array2::<f64>::zeros((dimension, retained.len()));
        for (target, &source) in retained.iter().enumerate() {
            let scale = eigenvalues[source].sqrt().recip();
            for row in 0..dimension {
                whitening[(row, target)] = eigenvectors[(row, source)] * scale;
            }
        }

        Ok(Self {
            dimension,
            values,
            whitening,
            eigenvalues: eigenvalues.to_vec(),
            retained_rank: retained.len(),
            negative_norm,
            max_asymmetry,
        })
    }

    /// Factors an independently assembled symmetric Coulomb metric.
    ///
    /// The RI-LVL backend supplies values from two-centre SBT integrals; the
    /// rank policy and whitening remain exactly the same as for grid RI-V.
    pub(crate) fn from_symmetric_values(
        values: Array2<f64>,
        options: &MetricOptions,
    ) -> Result<Self> {
        let (dimension, columns) = values.dim();
        if dimension == 0 || columns != dimension {
            bail!("a Coulomb metric must be a non-empty square matrix");
        }
        let linalg =
            LinAlg::new(Backend::Auto).context("initializing linear algebra for the metric")?;
        let (eigenvalues, eigenvectors) = linalg
            .eigh(&values)
            .context("diagonalizing the two-centre Coulomb metric")?;
        let largest = eigenvalues.iter().copied().fold(0.0_f64, f64::max);
        if largest <= 0.0 {
            bail!("the Coulomb metric has no positive eigenvalue");
        }
        let negative_norm = eigenvalues
            .iter()
            .filter(|value| **value < 0.0)
            .map(|value| value * value)
            .sum::<f64>()
            .sqrt();
        let floor = options.absolute_cut.max(options.relative_cut * largest);
        let retained: Vec<usize> = (0..dimension)
            .filter(|&index| eigenvalues[index] > floor)
            .collect();
        if retained.is_empty() {
            bail!("the metric rank cut retained no auxiliary directions");
        }
        let mut whitening = Array2::<f64>::zeros((dimension, retained.len()));
        for (target, &source) in retained.iter().enumerate() {
            let scale = eigenvalues[source].sqrt().recip();
            for row in 0..dimension {
                whitening[(row, target)] = eigenvectors[(row, source)] * scale;
            }
        }
        Ok(Self {
            dimension,
            values,
            whitening,
            eigenvalues: eigenvalues.to_vec(),
            retained_rank: retained.len(),
            negative_norm,
            max_asymmetry: 0.0,
        })
    }

    #[inline]
    pub fn dimension(&self) -> usize {
        self.dimension
    }

    #[inline]
    pub fn retained_rank(&self) -> usize {
        self.retained_rank
    }

    /// `X`, shape `dimension x retained_rank`.
    #[inline]
    pub fn whitening(&self) -> &Array2<f64> {
        &self.whitening
    }

    #[inline]
    pub fn values(&self) -> &Array2<f64> {
        &self.values
    }

    #[inline]
    pub fn eigenvalues(&self) -> &[f64] {
        &self.eigenvalues
    }

    /// Frobenius norm of the negative part of the spectrum.
    ///
    /// Should be at quadrature-noise level. A large value means the metric
    /// build is wrong, not that the eigenvalues need clamping.
    #[inline]
    pub fn negative_eigenvalue_norm(&self) -> f64 {
        self.negative_norm
    }

    /// Largest `|V_PQ - V_QP|` observed before symmetrization.
    #[inline]
    pub fn max_asymmetry_before_symmetrizing(&self) -> f64 {
        self.max_asymmetry
    }

    /// `X^T V X`, which must be the identity on the retained space.
    pub fn whitened_metric(&self) -> Array2<f64> {
        let rank = self.retained_rank;
        let mut result = Array2::<f64>::zeros((rank, rank));
        for a in 0..rank {
            for b in 0..rank {
                let mut sum = 0.0;
                for row in 0..self.dimension {
                    let mut inner = 0.0;
                    for column in 0..self.dimension {
                        inner += self.values[(row, column)] * self.whitening[(column, b)];
                    }
                    sum += self.whitening[(row, a)] * inner;
                }
                result[(a, b)] = sum;
            }
        }
        result
    }
}
