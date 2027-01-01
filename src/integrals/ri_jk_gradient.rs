//! Analytical derivatives of restricted and unrestricted Coulomb-metric RI-JK.
//!
//! For D=2CC^T, q_P=D:A_P, d=V^-1 q, T_P=C^T A_P C and X=V^-1 T,
//! E_JK=q.d/2-a_x sum_Pij T_Pij X_Pij. The integral adjoints are
//! Abar_P=D d_P-2 a_x C X_P C^T and Vbar=-dd^T/2+a_x X X^T.
//! Symmetric occupied pairs use sqrt(2) off-diagonal weights, independently
//! of the packed AO-pair multiplicities. Rank-truncated metrics retain the
//! ordered occupied pairs for their spectral response.
//! Rank-truncated metrics include the retained/discarded projector
//! response. Spatial gradients use the fact that V_pp is constant.

use std::ops::Range;
use std::time::Instant;

use anyhow::{anyhow, bail, Result};
use ndarray::{s, Array1, Array2, ArrayView2, Axis};
use rayon::prelude::*;

use super::ri_j::{packed_density, validate_density};
use super::ri_jk::{GaussianBasisIdentity, InCoreRiJk};
use super::ri_three_center_gradient::{
    contract_pure_j_metric, contract_pure_j_three_center, contract_ri_metric_derivatives,
    contract_ri_three_center_derivative_panel,
};
use crate::molecule::Molecule;
use crate::numeric::blas_threads::SingleThreadedBlas;
use crate::numeric::linalg::{Backend, LinAlg};
use crate::numeric::memory::MemoryBudget;

/// Diagnostics for the fitted two-electron derivative, separate from SCF.
#[derive(Clone, Debug, Default)]
pub struct RiJkGradientTimings {
    /// Zero when the combined energy+gradient driver reuses the SCF domain.
    pub setup_seconds: f64,
    pub projection_seconds: f64,
    pub occupied_transform_seconds: f64,
    pub metric_solve_seconds: f64,
    pub metric_adjoint_seconds: f64,
    pub three_center_adjoint_seconds: f64,
    pub three_center_derivative_seconds: f64,
    pub metric_derivative_seconds: f64,
    pub auxiliary_functions: usize,
    pub metric_rank: usize,
    pub auxiliary_panels: usize,
    pub three_center_shell_triples: usize,
    pub metric_shell_pairs: usize,
}

/// Fixed-coefficient two-electron gradient; no one-electron or Pulay terms.
#[derive(Clone, Debug)]
pub struct RiJkGradient {
    pub three_center: Vec<[f64; 3]>,
    pub metric: Vec<[f64; 3]>,
    pub total: Vec<[f64; 3]>,
    pub timings: RiJkGradientTimings,
}

/// One exchange channel: the AO density `left * right^T`, weighted.
///
/// `right` is `None` for the symmetric density `left * left^T`, which is the
/// ground-state case and keeps the cheaper packed-pair and SYRK paths.
pub struct ExchangeChannel {
    pub left: Array2<f64>,
    pub right: Option<Array2<f64>>,
    pub weight: f64,
}

impl ExchangeChannel {
    /// The symmetric density `factor * factor^T`.
    pub fn symmetric(factor: Array2<f64>, weight: f64) -> Self {
        Self {
            left: factor,
            right: None,
            weight,
        }
    }

    /// The general density `left * right^T`, symmetric or not.
    pub fn bilinear(left: Array2<f64>, right: Array2<f64>, weight: f64) -> Self {
        Self {
            left,
            right: Some(right),
            weight,
        }
    }

    /// The antisymmetric density `left * right^T - right * left^T`.
    ///
    /// This is what Furche Eq. (27)'s `(X-Y)` term needs, and it is the reason
    /// a bilinear channel exists at all: an antisymmetric matrix has no real
    /// decomposition `F F^T`, and the symmetric and antisymmetric subspaces
    /// are orthogonal under the exchange contraction, so no combination of
    /// symmetric channels can reach it.
    ///
    /// Stacking the factors keeps it to one channel:
    ///
    /// ```text
    /// L R^T - R L^T = [L | -R] [R | L]^T
    /// ```
    ///
    /// For a transition density `C_occ Y C_vir^T` the natural factors are
    /// `L = C_occ` and `R = C_vir Y^T`, so the stacked rank is `2 n_occ`, not
    /// anything that scales with the virtual count.
    pub fn antisymmetric(left: &Array2<f64>, right: &Array2<f64>, weight: f64) -> Result<Self> {
        if left.nrows() != right.nrows() || left.ncols() != right.ncols() {
            bail!("an antisymmetric exchange channel needs factors of the same shape");
        }
        let (nao, k) = left.dim();
        let mut stacked_left = Array2::<f64>::zeros((nao, 2 * k));
        let mut stacked_right = Array2::<f64>::zeros((nao, 2 * k));
        stacked_left.slice_mut(s![.., ..k]).assign(left);
        stacked_left.slice_mut(s![.., k..]).assign(&(-right));
        stacked_right.slice_mut(s![.., ..k]).assign(right);
        stacked_right.slice_mut(s![.., k..]).assign(left);
        Ok(Self::bilinear(stacked_left, stacked_right, weight))
    }
}

/// One exchange channel of the gradient.
///
/// A channel stands for the AO density `left * right^T` and contributes that
/// density's exchange contraction **with itself**; channels never contract
/// against one another. `right` is `None` for the symmetric case
/// `left * left^T`, which is the ground state and which keeps the cheaper
/// packed-pair path.
///
/// A restricted occupied space has multiplicity two; each UKS spin has one.
struct GradientChannel {
    left: Array2<f64>,
    right: Option<Array2<f64>>,
    x: Array2<f64>,
    raw_t: Option<Array2<f64>>,
    multiplicity: f64,
}

impl GradientChannel {
    /// The right factor, which is the left one when the density is symmetric.
    fn right_factor(&self) -> &Array2<f64> {
        self.right.as_ref().unwrap_or(&self.left)
    }

    /// True when `T_P = left^T A_P right` is symmetric, so the packed-pair and
    /// SYRK paths apply.
    fn is_symmetric(&self) -> bool {
        self.right.is_none()
    }
}

pub(crate) fn checked_storage_bytes(arrays: &[&[usize]]) -> Result<usize> {
    arrays.iter().try_fold(0usize, |total, shape| {
        let bytes = shape.iter().try_fold(8usize, |product, &length| {
            product
                .checked_mul(length)
                .ok_or_else(|| anyhow!("RI-JK storage size overflow"))
        })?;
        total
            .checked_add(bytes)
            .ok_or_else(|| anyhow!("RI-JK storage size overflow"))
    })
}

impl InCoreRiJk {
    /// Analytical derivative at fixed AO coefficients (not a complete force).
    /// `density` must equal twice the occupied-orbital projector; no orbital
    /// reorthogonalization is performed inside this derivative.
    pub fn restricted_gradient(
        &self,
        molecule: &Molecule,
        density: &Array2<f64>,
        orbitals: &Array2<f64>,
        occupied_columns: &[usize],
        exact_exchange_fraction: f64,
    ) -> Result<RiJkGradient> {
        let c = self.gradient_occupied_coefficients(
            density,
            orbitals,
            occupied_columns,
            exact_exchange_fraction,
            2.0,
        )?;
        self.occupied_channels_gradient(molecule, density, vec![(c, None, 2.0)], exact_exchange_fraction)
    }

    /// Fixed-coefficient derivative with unit-occupation alpha/beta projectors.
    /// Coulomb uses their sum; exchange never couples different spin channels.
    #[allow(clippy::too_many_arguments)]
    pub fn unrestricted_gradient(
        &self,
        molecule: &Molecule,
        alpha_density: &Array2<f64>,
        beta_density: &Array2<f64>,
        alpha_orbitals: &Array2<f64>,
        beta_orbitals: &Array2<f64>,
        alpha_occupied: &[usize],
        beta_occupied: &[usize],
        fraction: f64,
    ) -> Result<RiJkGradient> {
        let ca = self.gradient_occupied_coefficients(
            alpha_density,
            alpha_orbitals,
            alpha_occupied,
            fraction,
            1.0,
        )?;
        let cb = self.gradient_occupied_coefficients(
            beta_density,
            beta_orbitals,
            beta_occupied,
            fraction,
            1.0,
        )?;
        self.occupied_channels_gradient(
            molecule,
            &(alpha_density + beta_density),
            vec![(ca, None, 1.0), (cb, None, 1.0)],
            fraction,
        )
    }

    /// Gradient for an arbitrary set of exchange channels.
    ///
    /// The ground-state entry points are the special case of a single channel
    /// whose factor is the occupied block. Excited-state gradients need more:
    /// the effective two-particle density of Furche Eq. (27) contracts the
    /// relaxed difference density against the ground-state density, and the
    /// two transition densities against themselves.
    ///
    /// A channel stands for the AO density `left * right^T` and contributes
    /// that density's exchange contraction **with itself**. The evaluator is
    /// diagonal in the channel index: channels never contract against one
    /// another, so a cross term `E[A, B]` between two different matrices
    /// still needs polarisation at the density level,
    ///
    /// ```text
    /// E[A, B] + E[B, A] = 1/2 { E[A+B, A+B] - E[A-B, A-B] }
    /// ```
    ///
    /// with `A+B` and `A-B` each supplied as one channel.
    ///
    /// `coulomb_density` is what the Coulomb half contracts against, which
    /// for an excited state is not the same matrix as any exchange channel.
    pub fn channel_gradient(
        &self,
        molecule: &Molecule,
        coulomb_density: &Array2<f64>,
        exchange_channels: Vec<ExchangeChannel>,
        exact_exchange_fraction: f64,
    ) -> Result<RiJkGradient> {
        validate_density(coulomb_density, self.number_of_aos())?;
        let nao = self.number_of_aos();
        for channel in &exchange_channels {
            let right = channel.right.as_ref().unwrap_or(&channel.left);
            if channel.left.nrows() != nao || right.nrows() != nao {
                bail!("an exchange channel factor does not match the AO basis");
            }
            if channel.left.ncols() != right.ncols() {
                bail!(
                    "an exchange channel has {} left and {} right factor columns; \
                     `left * right^T` needs one column per factor on both sides",
                    channel.left.ncols(),
                    right.ncols()
                );
            }
            if !channel.weight.is_finite() {
                bail!("invalid exchange channel weight for the RI-JK gradient");
            }
        }
        let occupied = exchange_channels
            .into_iter()
            .map(|c| (c.left, c.right, c.weight))
            .collect();
        self.occupied_channels_gradient(
            molecule,
            coulomb_density,
            occupied,
            exact_exchange_fraction,
        )
    }

    /// Channels whose *quadratic form* reproduces `weight * M (x) M`.
    ///
    /// # Why the obvious split is wrong
    ///
    /// A channel `(F, w)` contributes `w (F F^T) (x) (F F^T)` and nothing
    /// else: the evaluator is **diagonal** in the channel index, so channels
    /// never contract against one another. Splitting an indefinite `M` into
    /// `V+` and `V-` with weights `+w` and `-w` therefore produces
    ///
    /// ```text
    /// w [ M+ (x) M+  -  M- (x) M- ]
    /// ```
    ///
    /// which rebuilds `M` correctly *as a matrix* and yet is not `M (x) M`.
    /// The error is quiet because the shape is right; it shows up as a parity
    /// violation, since that difference has the opposite symmetry to `M (x) M`
    /// whenever `M` is odd under some point-group operation.
    ///
    /// # The decomposition that is right
    ///
    /// With `M = M+ - M-` and `|M| = M+ + M-`, all three positive
    /// semidefinite, polarisation gives
    ///
    /// ```text
    /// M+ (x) M-  +  M- (x) M+ = 1/2 [ |M| (x) |M|  -  M (x) M ]
    /// ```
    ///
    /// and substituting that into the expansion of `M (x) M` leaves
    ///
    /// ```text
    /// M (x) M = 2 M+ (x) M+  +  2 M- (x) M-  -  |M| (x) |M|
    /// ```
    ///
    /// so an indefinite matrix needs **three** channels, not two, and all
    /// three weights carry the sign of `weight`. A definite matrix collapses
    /// to the familiar single channel: with `M- = 0` the identity reads
    /// `2 M+ (x) M+ - M+ (x) M+`.
    ///
    /// Directions whose eigenvalue is negligible are dropped: they contribute
    /// nothing and would only carry noise scaled by a vanishing square root.
    pub fn symmetric_channels(density: &Array2<f64>, weight: f64) -> Result<Vec<ExchangeChannel>> {
        let linalg = LinAlg::new(Backend::Auto)?;
        let symmetric = (density + &density.t()) * 0.5;
        // An antisymmetric matrix vanishes under that symmetrisation, so it
        // would pass through here and contribute nothing at all -- silently.
        // That is not a hypothetical: the antisymmetric transition density
        // (X-Y) of an excited-state gradient was dropped exactly this way,
        // and the only visible symptom was a gradient of the wrong size.
        //
        // An antisymmetric contribution is not expressible as channels in any
        // case: a channel stands for `F F^T`, which is symmetric by
        // construction, and Furche Eq. (27) gives (X-Y) opposite signs in its
        // two index patterns rather than the matching signs a channel
        // produces. Refusing here says so instead of returning nothing.
        let scale = density.iter().fold(0.0f64, |a, v| a.max(v.abs()));
        let symmetric_part = symmetric.iter().fold(0.0f64, |a, v| a.max(v.abs()));
        if scale > 0.0 && symmetric_part <= 1.0e-12 * scale {
            bail!(
                "an antisymmetric matrix cannot be expressed as exchange channels: a channel \
                 stands for F F^T, which is symmetric. The antisymmetric pattern of Furche \
                 Eq. (27) needs a kernel that contracts the two index orderings with opposite \
                 signs"
            );
        }
        let (eigenvalues, vectors) = linalg.eigh(&symmetric)?;
        let nao = symmetric.nrows();
        let floor = 1.0e-12 * eigenvalues.iter().fold(0.0f64, |a, v| a.max(v.abs()));

        // `Positive` and `Negative` build M+ and M-; `Absolute` builds |M|,
        // the third channel the identity above requires.
        enum Part {
            Positive,
            Negative,
            Absolute,
        }
        // A definite matrix needs only one channel: with `M- = 0` the identity
        // collapses to `2 M+ (x) M+ - M+ (x) M+`. Emitting all three anyway
        // would be correct but would pay two metric solves and two
        // occupied-pair transforms where one suffices, on the path the
        // ground-state density takes every time.
        let positive = eigenvalues.iter().any(|&e| e > floor);
        let negative = eigenvalues.iter().any(|&e| e < -floor);
        let parts: Vec<(Part, f64)> = match (positive, negative) {
            (true, false) => vec![(Part::Positive, weight)],
            (false, true) => vec![(Part::Negative, weight)],
            _ => vec![
                (Part::Positive, 2.0 * weight),
                (Part::Negative, 2.0 * weight),
                (Part::Absolute, -weight),
            ],
        };
        let mut channels = Vec::new();
        for (part, scale) in parts {
            let mut values: Vec<f64> = Vec::new();
            let mut columns = 0usize;
            for (column, &eigenvalue) in eigenvalues.iter().enumerate() {
                let keep = match part {
                    Part::Positive => eigenvalue > floor,
                    Part::Negative => eigenvalue < -floor,
                    Part::Absolute => eigenvalue.abs() > floor,
                };
                if keep {
                    let root = eigenvalue.abs().sqrt();
                    values.extend(vectors.column(column).iter().map(|v| v * root));
                    columns += 1;
                }
            }
            if columns > 0 {
                let factor = Array2::from_shape_vec((columns, nao), values)?
                    .reversed_axes()
                    .as_standard_layout()
                    .into_owned();
                channels.push(ExchangeChannel::symmetric(factor, scale));
            }
        }
        Ok(channels)
    }

    fn occupied_channels_gradient(
        &self,
        molecule: &Molecule,
        density: &Array2<f64>,
        occupied: Vec<(Array2<f64>, Option<Array2<f64>>, f64)>,
        exact_exchange_fraction: f64,
    ) -> Result<RiJkGradient> {
        if self.identity != GaussianBasisIdentity::new(molecule) {
            bail!("RI-JK gradient domain has a different geometry or orbital basis");
        }
        self.validate_gradient_metric()?;
        let nao = self.number_of_aos();
        let naux = self.number_of_auxiliaries();
        let nocc = occupied.iter().map(|(l, _, _)| l.ncols()).max().unwrap_or(0);
        let occupied_pairs: usize = if exact_exchange_fraction == 0.0 {
            0
        } else {
            occupied.iter().map(|(l, _, _)| l.ncols() * l.ncols()).sum()
        };
        let pair_count = nao * (nao + 1) / 2;
        let budget = MemoryBudget::from_megabytes(self.max_memory_mb)?;
        // Simultaneous domain, solver copies, X, adjoints, SCF matrices and
        // worker-private transforms. This is a conservative planning estimate,
        // not an allocator-enforced process RSS cap.
        let workers = rayon::current_num_threads();
        let shared = checked_storage_bytes(&[
            &[pair_count, naux],
            &[self.exchange_cache_elements()],
            &[8, naux, occupied_pairs],
            &[if self.metric_rank() == naux { 6 } else { 16 }, naux, naux],
            &[16, nao, nao],
            &[workers, 3, nao, nao],
            &[
                workers,
                4,
                nao,
                if exact_exchange_fraction == 0.0 {
                    0
                } else {
                    nocc
                },
            ],
            &[workers, 262144], // 2 MiB integral/BLAS work reserve per worker
        ])?;
        let panel_function_bytes = checked_storage_bytes(&[&[2, pair_count]])?;
        // Larger bounded panels amortize orbital-pair preparation and worker
        // scratch initialization over more auxiliary shells. The same memory
        // estimate still caps both simultaneously live adjoint layouts.
        let panel_functions = (budget.remaining_after(shared) / panel_function_bytes).min(128);
        let largest_shell = self
            .auxiliary_basis
            .shells()
            .iter()
            .map(|shell| match self.representation {
                crate::hamiltonian::hartree_fock::RhfBasisRepresentation::Spherical => {
                    2 * shell.shell.l + 1
                }
                crate::hamiltonian::hartree_fock::RhfBasisRepresentation::Cartesian => {
                    super::eri_obara_saika::n_cart(shell.shell.l)
                }
            })
            .max()
            .unwrap_or(1);
        if shared >= budget.max_bytes() || panel_functions < largest_shell {
            bail!(
                "RI-JK gradient workspace exceeds max_memory_mb={}; increase the memory budget",
                self.max_memory_mb
            );
        }
        let mut timings = RiJkGradientTimings {
            auxiliary_functions: naux,
            metric_rank: self.metric_rank(),
            ..RiJkGradientTimings::default()
        };
        let start = Instant::now();
        let q = self.project_density(&packed_density(density));
        // A truncated symmetric fit projects J and K together below.
        // Reuse the same coefficients for the three-centre and metric
        // adjoints to preserve cancellation in nearly dependent modes.
        let project_together = self.metric_rank() < naux
            && occupied.iter().all(|(_, right, _)| right.is_none());
        let mut d = if project_together {
            Array1::zeros(naux)
        } else {
            self.metric.solve(&q)?
        };
        timings.projection_seconds = start.elapsed().as_secs_f64();

        // For a pure semilocal functional the adjoints are separable products.
        // Keep the spectral-response path below for a rank-truncated metric.
        if exact_exchange_fraction == 0.0 && self.metric_rank() == naux {
            let mut pair_density = packed_density(density);
            if let Some(mask) = &self.pair_mask {
                for (p, &active) in pair_density.iter_mut().zip(&mask.pair_active) {
                    if !active {
                        *p = 0.0;
                    }
                }
            }
            let start = Instant::now();
            let three_center = contract_pure_j_three_center(
                molecule,
                &self.auxiliary_basis,
                self.representation,
                &pair_density,
                &d,
            )?;
            timings.three_center_derivative_seconds = start.elapsed().as_secs_f64();
            let start = Instant::now();
            let metric =
                contract_pure_j_metric(molecule, &self.auxiliary_basis, self.representation, &d)?;
            timings.metric_derivative_seconds = start.elapsed().as_secs_f64();
            timings.auxiliary_panels = 1;
            let nshell = molecule
                .atom
                .iter()
                .map(|a| a.basis.shells.len())
                .sum::<usize>();
            let nauxshell = self.auxiliary_basis.shells().len();
            timings.three_center_shell_triples = nshell * (nshell + 1) / 2 * nauxshell;
            timings.metric_shell_pairs = nauxshell * (nauxshell + 1) / 2;
            let mut total = three_center.clone();
            add_gradient(&mut total, &metric);
            if total.iter().flatten().any(|v| !v.is_finite()) {
                bail!("non-finite RI-J gradient");
            }
            return Ok(RiJkGradient {
                three_center,
                metric,
                total,
                timings,
            });
        }

        let mut channels = Vec::with_capacity(occupied.len());
        for (left, right, multiplicity) in occupied {
            let nocc = left.ncols();
            let symmetric = right.is_none();
            let (x, raw_t) = if exact_exchange_fraction > 0.0 && nocc > 0 {
                let start = Instant::now();
                // The whitened cache is keyed on one factor and only valid for
                // the symmetric case; a bilinear channel takes the direct
                // transform.
                let cached = if symmetric && self.metric_rank() == naux {
                    self.cached_whitened_occupied_pairs(&left, budget.remaining_after(shared))?
                } else {
                    None
                };
                let is_whitened = cached.is_some();
                let t = match cached {
                    Some(t) => t,
                    None => self.occupied_pair_tensor(&left, right.as_ref())?,
                };
                // C^T A_P C (and its auxiliary whitening) is symmetric in the
                // occupied indices. Carry each independent pair through the
                // full-rank solve once, with weights preserving X X^T exactly.
                // The spectral projector-response branch keeps its original T.
                // `left^T A_P right` is not symmetric, so a bilinear channel
                // keeps the full pair index.
                let t = if symmetric && self.metric_rank() == naux {
                    pack_symmetric_occupied_pairs(t, nocc)
                } else {
                    t
                };
                timings.occupied_transform_seconds += start.elapsed().as_secs_f64();
                let start = Instant::now();
                let (x, raw) = if is_whitened {
                    (self.metric.solve_from_whitened_rhs(t)?, None)
                } else if project_together {
                    // Filled from the joint projection after all raw
                    // occupied blocks have been transformed.
                    (Array2::zeros((naux, 0)), Some(t))
                } else {
                    let rows = t.t().to_owned();
                    let solved = self.metric.apply_inverse_right(&rows)?;
                    let x = solved.t().as_standard_layout().into_owned();
                    (x, (self.metric_rank() != naux).then_some(t))
                };
                timings.metric_solve_seconds += start.elapsed().as_secs_f64();
                (x, raw)
            } else {
                (Array2::zeros((naux, 0)), None)
            };
            channels.push(GradientChannel {
                left,
                right,
                x,
                raw_t,
                multiplicity,
            });
        }
        let start = Instant::now();
        let metric_bar = if self.metric_rank() == naux {
            spin_metric_adjoint(&d, &channels, exact_exchange_fraction, false)?
        } else if project_together {
            // Project the uncontracted rows **before** their outer
            // product. The converse loses digits for weak Cartesian
            // modes since O(1) AO entries must cancel to O(lambda²).
            // All metric diagonals are translation invariant. The graph
            // derivative and the spectral adjoint have identical
            // off-diagonal entries in exact arithmetic.
            let mut rows = Array2::zeros((1 + occupied_pairs, naux));
            rows.row_mut(0).assign(&q);
            let mut weights = vec![1.];
            for c in &channels {
                if let Some(t) = &c.raw_t {
                    let start = weights.len();
                    weights.resize(start + t.ncols(), -exact_exchange_fraction * c.multiplicity);
                    rows.slice_mut(s![start..weights.len(), ..]).assign(&t.t());
                }
            }
            let sp = self.metric.spatial_inverse(&rows, &weights, 0)?;
            let solution = sp.solution();
            d.assign(&solution.row(0));
            let mut first = 1;
            for c in &mut channels {
                if let Some(t) = &c.raw_t {
                    let end = first + t.ncols();
                    c.x = solution.slice(s![first..end, ..]).t().as_standard_layout().into_owned();
                    first = end;
                }
            }
            sp.adjoint()
        } else {
            let inverse_bar = -spin_metric_adjoint(&q, &channels, exact_exchange_fraction, true)?;
            self.metric.spectral_inverse_adjoint(&inverse_bar)?
        };
        for channel in &mut channels {
            channel.raw_t = None;
        }
        timings.metric_adjoint_seconds = start.elapsed().as_secs_f64();

        let mut three_center = vec![[0.0; 3]; molecule.atom.len()];
        for (shell_range, functions) in self.gradient_panels(panel_functions) {
            let start = Instant::now();
            let mut bar = spin_three_center_adjoint_panel(
                density,
                &d,
                &channels,
                exact_exchange_fraction,
                functions,
            )?;
            if let Some(mask) = &self.pair_mask {
                for (mut row, &active) in bar.outer_iter_mut().zip(&mask.pair_active) {
                    if !active {
                        row.fill(0.0);
                    }
                }
            }
            timings.three_center_adjoint_seconds += start.elapsed().as_secs_f64();
            let start = Instant::now();
            let partial = contract_ri_three_center_derivative_panel(
                molecule,
                &self.auxiliary_basis,
                self.representation,
                shell_range,
                &bar,
            )?;
            add_gradient(&mut three_center, &partial);
            timings.three_center_derivative_seconds += start.elapsed().as_secs_f64();
            timings.auxiliary_panels += 1;
        }
        let start = Instant::now();
        let metric = contract_ri_metric_derivatives(
            molecule,
            &self.auxiliary_basis,
            self.representation,
            &metric_bar,
        )?;
        timings.metric_derivative_seconds = start.elapsed().as_secs_f64();
        let nshell = molecule
            .atom
            .iter()
            .map(|atom| atom.basis.shells.len())
            .sum::<usize>();
        let nauxshell = self.auxiliary_basis.shells().len();
        timings.three_center_shell_triples = nshell * (nshell + 1) / 2 * nauxshell;
        timings.metric_shell_pairs = nauxshell * (nauxshell + 1) / 2;
        let mut total = three_center.clone();
        add_gradient(&mut total, &metric);
        if total.iter().flatten().any(|value| !value.is_finite()) {
            bail!("non-finite RI-JK gradient");
        }
        Ok(RiJkGradient {
            three_center,
            metric,
            total,
            timings,
        })
    }

    pub(crate) fn validate_gradient_metric(&self) -> Result<()> {
        self.metric.validate_derivative_domain()
    }

    fn gradient_occupied_coefficients(
        &self,
        density: &Array2<f64>,
        orbitals: &Array2<f64>,
        columns: &[usize],
        fraction: f64,
        occupation: f64,
    ) -> Result<Array2<f64>> {
        validate_density(density, self.number_of_aos())?;
        if !fraction.is_finite() || !(0.0..=1.0).contains(&fraction) {
            bail!("RI-JK gradient exchange fraction must lie between zero and one");
        }
        if orbitals.nrows() != self.number_of_aos()
            || orbitals.iter().any(|x| !x.is_finite())
            || columns
                .iter()
                .enumerate()
                .any(|(i, &j)| j >= orbitals.ncols() || columns[..i].contains(&j))
        {
            bail!("invalid occupied orbitals for RI-JK gradient");
        }
        let c = orbitals.select(Axis(1), columns);
        let linalg = LinAlg::new(Backend::Auto)?;
        let projected = if c.ncols() == 0 {
            Array2::zeros(density.dim())
        } else {
            linalg.matmul_views(c.view(), c.t()) * occupation
        };
        if projected.iter().zip(density).any(|(&expected, &actual)| {
            (expected - actual).abs() > 1.0e-9 * expected.abs().max(actual.abs()).max(1.0)
        }) {
            bail!("RI-JK gradient requires D={occupation} C_occ C_occ^T; the density and occupied orbitals differ");
        }
        Ok(c)
    }

    /// Auxiliary-major `T[P, kl] = (left^T A_P right)_{kl}`. Two GEMMs per
    /// auxiliary function, with only O(n_AO^2) scratch per worker, not a
    /// permanent (i,mu,P) half-transform.
    ///
    /// `right` is `None` for the symmetric case, where it is the left factor
    /// and `T_P` comes out symmetric.
    fn occupied_pair_tensor(
        &self,
        left: &Array2<f64>,
        right: Option<&Array2<f64>>,
    ) -> Result<Array2<f64>> {
        let _blas = SingleThreadedBlas::acquire();
        let linalg = LinAlg::new(Backend::Auto)?;
        let nao = self.number_of_aos();
        let right = right.unwrap_or(left);
        let pairs = left.ncols() * right.ncols();
        let mut t = Array2::zeros((self.number_of_auxiliaries(), pairs));
        t.as_slice_mut()
            .unwrap()
            .par_chunks_mut(pairs)
            .enumerate()
            .for_each(|(p, row)| {
                let a =
                    Array2::from_shape_fn((nao, nao), |(mu, nu)| self.three_center.get(mu, nu, p));
                let ar = linalg.matmul_views(a.view(), right.view());
                let transformed = linalg.matmul_views(left.t(), ar.view());
                for (out, &value) in row.iter_mut().zip(transformed.iter()) {
                    *out = value;
                }
            });
        Ok(t)
    }

    fn gradient_panels(&self, preferred_functions: usize) -> Vec<(Range<usize>, Range<usize>)> {
        let shells = self.auxiliary_basis.shells();
        let mut panels = Vec::new();
        let mut first = 0;
        while first < shells.len() {
            let begin = shells[first].first_function;
            let mut end = first + 1;
            while end < shells.len() {
                let following = shells
                    .get(end + 1)
                    .map(|s| s.first_function)
                    .unwrap_or(self.number_of_auxiliaries());
                if following - begin > preferred_functions {
                    break;
                }
                end += 1;
            }
            let finish = shells
                .get(end)
                .map(|s| s.first_function)
                .unwrap_or(self.number_of_auxiliaries());
            panels.push((first..end, begin..finish));
            first = end;
        }
        panels
    }
}

#[cfg(test)]
fn metric_adjoint(d: &Array1<f64>, x: &Array2<f64>, fraction: f64) -> Result<Array2<f64>> {
    let m = d.len();
    let mut bar = Array2::from_shape_fn((m, m), |(p, q)| -0.5 * d[p] * d[q]);
    add_metric_exchange(&mut bar, x, fraction)?;
    Ok(bar)
}

fn spin_metric_adjoint(
    d: &Array1<f64>,
    channels: &[GradientChannel],
    fraction: f64,
    raw: bool,
) -> Result<Array2<f64>> {
    let mut bar = Array2::from_shape_fn((d.len(), d.len()), |(p, q)| -0.5 * d[p] * d[q]);
    for channel in channels {
        let x = if raw {
            channel.raw_t.as_ref()
        } else {
            Some(&channel.x)
        };
        if let Some(x) = x {
            let weight = 0.5 * channel.multiplicity * fraction;
            if channel.is_symmetric() {
                add_metric_exchange(&mut bar, x, weight)?;
            } else {
                // `V_PQ = sum_kl T^P_kl T^Q_lk` -- the pair index of the second
                // factor is TRANSPOSED. For a symmetric channel `T^P` is
                // symmetric and the transpose is invisible, which is why the
                // SYRK above is correct there and only there.
                add_metric_exchange_bilinear(
                    &mut bar,
                    x,
                    channel.left.ncols(),
                    weight,
                )?;
            }
        }
    }
    Ok(bar)
}

#[cfg(any(feature = "openblas", feature = "intel-mkl"))]
fn add_metric_exchange(bar: &mut Array2<f64>, x: &Array2<f64>, fraction: f64) -> Result<()> {
    if x.ncols() > 0 && fraction != 0.0 {
        // One threaded SYRK computes only the lower triangle of X X^T;
        // the established helper mirrors it into the full metric adjoint.
        // Production X is row-major; retain correct nonstandard-layout use.
        let standard;
        let input = if x.is_standard_layout() {
            x
        } else {
            standard = x.as_standard_layout().into_owned();
            &standard
        };
        crate::numeric::tensor_contractions::symmetric_rank_k_update(input, fraction, bar)?;
    }
    Ok(())
}

// Keep the established outer-Rayon contraction for builds without BLAS.
#[cfg(not(any(feature = "openblas", feature = "intel-mkl")))]
fn add_metric_exchange(bar: &mut Array2<f64>, x: &Array2<f64>, fraction: f64) -> Result<()> {
    if x.ncols() == 0 || fraction == 0.0 {
        return Ok(());
    }
    let _blas = SingleThreadedBlas::acquire();
    let linalg = LinAlg::new(Backend::Auto)?;
    let m = bar.nrows();
    bar.as_slice_mut()
        .unwrap()
        .par_chunks_mut(32 * m)
        .enumerate()
        .for_each(|(tile, output)| {
            let begin = 32 * tile;
            let rows = output.len() / m;
            let product = if x.ncols() > 0 {
                linalg.matmul_views(x.slice(s![begin..begin + rows, ..]), x.t())
            } else {
                Array2::zeros((rows, m))
            };
            for row in 0..rows {
                for q in 0..m {
                    output[row * m + q] += fraction * product[(row, q)];
                }
            }
        });
    Ok(())
}

/// `bar += fraction * X P(X)^T`, with `P` transposing each row's `k`-by-`k`
/// pair block.
///
/// This is the general form of [`add_metric_exchange`]. That routine computes
/// `X X^T` with one SYRK, which equals this only when each `T^P` block is
/// symmetric. The result is symmetric in `P, Q` either way: swapping the two
/// auxiliary indices and relabelling `k <-> l` maps the sum onto itself.
fn add_metric_exchange_bilinear(
    bar: &mut Array2<f64>,
    x: &Array2<f64>,
    k: usize,
    fraction: f64,
) -> Result<()> {
    if x.ncols() == 0 || fraction == 0.0 {
        return Ok(());
    }
    if x.ncols() != k * k {
        bail!("bilinear exchange channel has {} pair columns, expected {k}^2", x.ncols());
    }
    let _blas = SingleThreadedBlas::acquire();
    let linalg = LinAlg::new(Backend::Auto)?;
    let mut transposed = Array2::<f64>::zeros(x.dim());
    transposed
        .outer_iter_mut()
        .zip(x.outer_iter())
        .for_each(|(mut out, row)| {
            for a in 0..k {
                for b in 0..k {
                    out[a * k + b] = row[b * k + a];
                }
            }
        });
    let product = linalg.matmul_views(x.view(), transposed.t());
    bar.scaled_add(fraction, &product);
    Ok(())
}

/// Isometric packing of a physical symmetric occupied-pair tensor. Averaging
/// the two entries removes only roundoff antisymmetry from the two GEMMs.
/// Consuming the input keeps the existing conservative workspace bound valid.
fn pack_symmetric_occupied_pairs(t: Array2<f64>, nocc: usize) -> Array2<f64> {
    debug_assert_eq!(t.ncols(), nocc * nocc);
    if nocc < 2 {
        return t;
    }
    let pairs = nocc * (nocc + 1) / 2;
    let mut packed = Array2::zeros((t.nrows(), pairs));
    packed
        .as_slice_mut()
        .unwrap()
        .par_chunks_mut(pairs)
        .enumerate()
        .for_each(|(p, row)| {
            for i in 0..nocc {
                for j in 0..=i {
                    row[i * (i + 1) / 2 + j] = if i == j {
                        t[(p, i * nocc + j)]
                    } else {
                        std::f64::consts::FRAC_1_SQRT_2
                            * (t[(p, i * nocc + j)] + t[(p, j * nocc + i)])
                    };
                }
            }
        });
    packed
}

fn unpack_symmetric_occupied_pair(row: &[f64], nocc: usize) -> Array2<f64> {
    debug_assert_eq!(row.len(), nocc * (nocc + 1) / 2);
    let mut full = Array2::zeros((nocc, nocc));
    for i in 0..nocc {
        for j in 0..=i {
            let value = row[i * (i + 1) / 2 + j]
                * if i == j {
                    1.0
                } else {
                    std::f64::consts::FRAC_1_SQRT_2
                };
            full[(i, j)] = value;
            full[(j, i)] = value;
        }
    }
    full
}

#[cfg(test)]
fn three_center_adjoint_panel(
    density: &Array2<f64>,
    c: &Array2<f64>,
    d: &Array1<f64>,
    x: &Array2<f64>,
    fraction: f64,
    functions: Range<usize>,
) -> Result<Array2<f64>> {
    spin_three_center_adjoint_panel(
        density,
        d,
        &[GradientChannel {
            left: c.clone(),
            right: None,
            x: x.clone(),
            raw_t: None,
            multiplicity: 2.0,
        }],
        fraction,
        functions,
    )
}

fn spin_three_center_adjoint_panel(
    density: &Array2<f64>,
    d: &Array1<f64>,
    channels: &[GradientChannel],
    fraction: f64,
    functions: Range<usize>,
) -> Result<Array2<f64>> {
    let _blas = SingleThreadedBlas::acquire();
    let linalg = LinAlg::new(Backend::Auto)?;
    let nao = density.nrows();
    let pairs = nao * (nao + 1) / 2;
    let mut aux_major = Array2::zeros((functions.len(), pairs));
    aux_major
        .as_slice_mut()
        .unwrap()
        .par_chunks_mut(pairs)
        .enumerate()
        .for_each(|(local, row)| {
            let p = functions.start + local;
            for mu in 0..nao {
                for nu in 0..=mu {
                    row[mu * (mu + 1) / 2 + nu] =
                        (if mu == nu { 1.0 } else { 2.0 }) * density[(mu, nu)] * d[p];
                }
            }
            for channel in channels {
                let (c, x) = (&channel.left, &channel.x);
                let right = channel.right_factor();
                if fraction == 0.0 || x.ncols() == 0 {
                    continue;
                }
                let nocc = c.ncols();
                let symmetric_pairs =
                    channel.is_symmetric() && nocc > 1 && x.ncols() == nocc * (nocc + 1) / 2;
                debug_assert!(x.ncols() == nocc * nocc || symmetric_pairs);
                if symmetric_pairs {
                    let xrow = x.row(p);
                    let xp = unpack_symmetric_occupied_pair(xrow.as_slice().unwrap(), nocc);
                    let cx = linalg.matmul_views(c.view(), xp.view());
                    // C X_P C^T is symmetric. Evaluate only tiles intersecting
                    // its lower triangle, then write the packed AO adjoint;
                    // no complete AO-by-AO product or mirror is needed.
                    for begin in (0..nao).step_by(32) {
                        let end = (begin + 32).min(nao);
                        let g = linalg
                            .matmul_views(cx.slice(s![begin..end, ..]), c.slice(s![..end, ..]).t());
                        for mu in begin..end {
                            for nu in 0..=mu {
                                let multiplicity = if mu == nu { 1.0 } else { 2.0 };
                                row[mu * (mu + 1) / 2 + nu] -= multiplicity
                                    * channel.multiplicity
                                    * fraction
                                    * g[(mu - begin, nu)];
                            }
                        }
                    }
                    continue;
                }
                // `dE/dA_P = -2 L (X_P)^T R^T`. For a symmetric channel `X_P`
                // is symmetric and `L = R`, so the transpose is invisible and
                // this reduces to the familiar `C X_P C^T`.
                let g = if x.ncols() > 0 {
                    let xrow = x.row(p);
                    let xp =
                        ArrayView2::from_shape((nocc, nocc), xrow.as_slice().unwrap()).unwrap();
                    let cx = linalg.matmul_views(c.view(), xp.t());
                    linalg.matmul_views(cx.view(), right.t())
                } else {
                    Array2::zeros((nao, nao))
                };
                for mu in 0..nao {
                    for nu in 0..=mu {
                        let multiplicity = if mu == nu { 1.0 } else { 2.0 };
                        row[mu * (mu + 1) / 2 + nu] -= multiplicity
                            * 0.5
                            * channel.multiplicity
                            * fraction
                            * (g[(mu, nu)] + g[(nu, mu)]);
                    }
                }
            }
        });
    Ok(auxiliary_adjoint_to_pair_major(&aux_major))
}

/// Cache-local transpose with disjoint destination rows. A plain strided
/// copy revisits one distant auxiliary row per scalar, which is costly once
/// a gradient panel exceeds cache. Small AO-pair tiles read contiguous source
/// segments and keep their destination rows hot; no extra matrix is retained.
fn auxiliary_adjoint_to_pair_major(auxiliary: &Array2<f64>) -> Array2<f64> {
    let (width, pairs) = auxiliary.dim();
    let mut result = Array2::zeros((pairs, width));
    if width == 0 || pairs == 0 {
        return result;
    }
    result
        .as_slice_mut()
        .unwrap()
        .par_chunks_mut(32 * width)
        .enumerate()
        .for_each(|(tile, output)| {
            let begin = tile * 32;
            let count = output.len() / width;
            for p in 0..width {
                let source = auxiliary.row(p);
                for pair in 0..count {
                    output[pair * width + p] = source[begin + pair];
                }
            }
        });
    result
}

fn add_gradient(total: &mut [[f64; 3]], partial: &[[f64; 3]]) {
    for (left, right) in total.iter_mut().zip(partial) {
        for axis in 0..3 {
            left[axis] += right[axis];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::correlation::ri_mp2::factors::transform_three_center_block;
    use crate::hamiltonian::hartree_fock::RhfBasisRepresentation;
    use crate::integrals::ri_metric::CoulombMetricFactor;
    use crate::integrals::ri_three_center_gradient::contract_ri_coulomb_derivatives;
    use ndarray::array;

    #[test]
    fn rijk_symmetric_occupied_packing_preserves_adjoints() {
        for nocc in [0, 1, 2, 7] {
            let nao = nocc + 3;
            let c = Array2::from_shape_fn((nao, nocc), |(mu, i)| {
                ((mu * 7 + i * 3 + 1) as f64).sin() * 0.1
            });
            let density = c.dot(&c.t()) * 2.0;
            let d = array![0.2, -0.3, 0.7];
            let x = Array2::from_shape_fn((3, nocc * nocc), |(p, ij)| {
                let (i, j) = (ij / nocc, ij % nocc);
                ((p * 11 + i.max(j) * 7 + i.min(j) * 3 + 1) as f64).sin()
            });
            let column_major = x.t().as_standard_layout().into_owned().reversed_axes();
            for input in [&x, &column_major] {
                let packed = pack_symmetric_occupied_pairs(input.clone(), nocc);
                assert_eq!(packed.ncols(), nocc * (nocc + 1) / 2);
                for p in 0..3 {
                    let row = packed.row(p);
                    let unpacked = unpack_symmetric_occupied_pair(row.as_slice().unwrap(), nocc);
                    for i in 0..nocc {
                        for j in 0..nocc {
                            assert!((unpacked[(i, j)] - x[(p, i * nocc + j)]).abs() < 1e-14);
                        }
                    }
                }
                for fraction in [0.0, 0.20, 0.25, 1.0] {
                    let dense_metric = metric_adjoint(&d, &x, fraction).unwrap();
                    let packed_metric = metric_adjoint(&d, &packed, fraction).unwrap();
                    assert!(dense_metric
                        .iter()
                        .zip(&packed_metric)
                        .all(|(a, b)| (a - b).abs() < 1e-12));
                    for functions in [0..3, 1..2] {
                        let dense = three_center_adjoint_panel(
                            &density,
                            &c,
                            &d,
                            &x,
                            fraction,
                            functions.clone(),
                        )
                        .unwrap();
                        let compact = three_center_adjoint_panel(
                            &density, &c, &d, &packed, fraction, functions,
                        )
                        .unwrap();
                        assert!(dense
                            .iter()
                            .zip(&compact)
                            .all(|(a, b)| (a - b).abs() < 1e-12));
                    }
                }
            }
        }
    }

    #[test]
    fn rijk_triangular_ao_adjoint_matches_dense_at_tile_boundaries() {
        let nocc = 7;
        let d = array![0.2, -0.3, 0.7];
        let x = Array2::from_shape_fn((3, nocc * nocc), |(p, ij)| {
            let (i, j) = (ij / nocc, ij % nocc);
            ((p * 11 + i.max(j) * 7 + i.min(j) * 3 + 1) as f64).sin()
        });
        let packed = pack_symmetric_occupied_pairs(x.clone(), nocc);
        for threads in [1, 4] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            for nao in [1, 31, 32, 33, 65] {
                let c = Array2::from_shape_fn((nao, nocc), |(mu, i)| {
                    ((mu * 7 + i * 3 + 1) as f64).sin() * 0.1
                });
                let density = c.dot(&c.t()) * 2.0;
                for fraction in [0.0, 0.20, 0.25, 1.0] {
                    let (dense, triangular) = pool.install(|| {
                        (
                            three_center_adjoint_panel(&density, &c, &d, &x, fraction, 0..3)
                                .unwrap(),
                            three_center_adjoint_panel(&density, &c, &d, &packed, fraction, 0..3)
                                .unwrap(),
                        )
                    });
                    assert!(
                        dense
                            .iter()
                            .zip(&triangular)
                            .all(|(a, b)| (a - b).abs() < 1e-12),
                        "{threads} threads, {nao} AOs, fraction {fraction}"
                    );
                }
            }
        }
    }

    #[test]
    fn rijk_adjoint_transpose_matches_ndarray_at_partial_tiles() {
        for threads in [1, 4] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            for width in [0, 1, 7, 32, 127, 128, 131] {
                for pairs in [0, 1, 31, 32, 33, 257] {
                    let input = Array2::from_shape_fn((width, pairs), |(p, pair)| {
                        (p * 103 + pair * 7 + 1) as f64
                    });
                    let actual = pool.install(|| auxiliary_adjoint_to_pair_major(&input));
                    assert_eq!(actual, input.t(), "{threads} threads, {width} by {pairs}");
                    assert!(actual.is_standard_layout());
                }
            }
        }
    }

    #[test]
    fn rijk_gradient_panel_width_preserves_dense_contraction() {
        let molecule = Molecule::new(
            "2
HCl panel widths
Cl .13 -.17 .09
H .27 .11 1.36
",
        )
        .basis("def2-svp");
        for representation in [
            RhfBasisRepresentation::Cartesian,
            RhfBasisRepresentation::Spherical,
        ] {
            let ri = InCoreRiJk::new(&molecule, "def2-universal-jkfit", representation).unwrap();
            let n = ri.number_of_aos();
            let m = ri.number_of_auxiliaries();
            let bar = Array2::from_shape_fn((n * (n + 1) / 2, m), |(pair, p)| {
                ((pair * 7 + p * 3 + 1) as f64).sin() * 0.03
            });
            let expected = contract_ri_coulomb_derivatives(
                &molecule,
                &ri.auxiliary_basis,
                representation,
                &bar,
                &Array2::zeros((m, m)),
            )
            .unwrap()
            .three_center;
            for width in [16, 32, 128] {
                let mut actual = vec![[0.0; 3]; molecule.atom.len()];
                let mut next_shell = 0;
                let mut next_function = 0;
                for (shells, functions) in ri.gradient_panels(width) {
                    assert_eq!(shells.start, next_shell);
                    assert_eq!(functions.start, next_function);
                    assert!(functions.len() <= width);
                    next_shell = shells.end;
                    next_function = functions.end;
                    let panel = bar.slice(ndarray::s![.., functions]).to_owned();
                    let partial = contract_ri_three_center_derivative_panel(
                        &molecule,
                        &ri.auxiliary_basis,
                        representation,
                        shells,
                        &panel,
                    )
                    .unwrap();
                    add_gradient(&mut actual, &partial);
                }
                assert_eq!(next_shell, ri.auxiliary_basis.shells().len());
                assert_eq!(next_function, m);
                assert!(
                    actual
                        .iter()
                        .flatten()
                        .zip(expected.iter().flatten())
                        .all(|(a, b)| (a - b).abs() < 1e-10),
                    "{representation:?} width {width}"
                );
            }
        }
    }

    #[test]
    fn rijk_metric_adjoint_matches_scalar_for_both_layouts() {
        let d = Array1::from_shape_fn(5, |i| (i + 1) as f64 * 0.2);
        let x = Array2::from_shape_fn((5, 7), |(i, j)| ((i * 7 + j + 1) as f64).sin());
        let column_major = x.t().as_standard_layout().into_owned().reversed_axes();
        for fraction in [0.0, 0.20, 0.25, 1.0] {
            for input in [&x, &column_major] {
                let actual = metric_adjoint(&d, input, fraction).unwrap();
                for p in 0..5 {
                    for q in 0..5 {
                        let product: f64 = (0..7).map(|i| x[(p, i)] * x[(q, i)]).sum();
                        let expected = fraction * product - 0.5 * d[p] * d[q];
                        assert!((actual[(p, q)] - expected).abs() < 1e-12);
                    }
                }
            }
        }
        let empty = metric_adjoint(&d, &Array2::zeros((5, 0)), 1.0).unwrap();
        assert!(empty
            .indexed_iter()
            .all(|((p, q), &v)| v == -0.5 * d[p] * d[q]));
    }

    fn synthetic_energy(
        a: &[Array2<f64>],
        v: &Array2<f64>,
        c: &Array2<f64>,
        fraction: f64,
    ) -> (f64, Array1<f64>, Array2<f64>) {
        let m = a.len();
        let n = c.nrows();
        let o = c.ncols();
        let mut t = Array2::zeros((o * o, m));
        let mut q = Array1::zeros(m);
        for p in 0..m {
            for i in 0..o {
                for j in 0..o {
                    for mu in 0..n {
                        for nu in 0..n {
                            t[(i * o + j, p)] += c[(mu, i)] * c[(nu, j)] * a[p][(mu, nu)];
                        }
                    }
                    if i == j {
                        q[p] += 2.0 * t[(i * o + j, p)];
                    }
                }
            }
        }
        let factor = CoulombMetricFactor::factor(v).unwrap();
        let d = factor.solve(&q).unwrap();
        let x = factor.apply_inverse_right(&t).unwrap();
        let energy = 0.5 * q.dot(&d) - fraction * (&t * &x).sum();
        (energy, d, x.t().as_standard_layout().into_owned())
    }

    #[test]
    fn rijk_integral_adjoints_match_symmetric_finite_differences() {
        let c = array![[0.8, -0.2], [0.1, 0.7], [-0.3, 0.2]];
        let density = c.dot(&c.t()) * 2.0;
        let v = array![[2.0, 0.3], [0.3, 1.1]];
        let a = vec![
            array![[0.3, -0.1, 0.2], [-0.1, 0.7, 0.0], [0.2, 0.0, -0.2]],
            array![[0.8, 0.4, 0.0], [0.4, -0.3, 0.1], [0.0, 0.1, 0.5]],
        ];
        let step = 1.0e-5;
        for fraction in [0.0, 0.20, 0.25, 1.0] {
            let (_, d, x) = synthetic_energy(&a, &v, &c, fraction);
            let abar = three_center_adjoint_panel(&density, &c, &d, &x, fraction, 0..2).unwrap();
            let vbar = metric_adjoint(&d, &x, fraction).unwrap();
            for p in 0..2 {
                for mu in 0..3 {
                    for nu in 0..=mu {
                        let mut plus = a.clone();
                        let mut minus = a.clone();
                        plus[p][(mu, nu)] += step;
                        minus[p][(mu, nu)] -= step;
                        if mu != nu {
                            plus[p][(nu, mu)] += step;
                            minus[p][(nu, mu)] -= step;
                        }
                        let fd = (synthetic_energy(&plus, &v, &c, fraction).0
                            - synthetic_energy(&minus, &v, &c, fraction).0)
                            / (2.0 * step);
                        assert!(
                            (fd - abar[(mu * (mu + 1) / 2 + nu, p)]).abs() < 1.0e-9,
                            "A adjoint {p} {mu} {nu}"
                        );
                    }
                }
            }
            for p in 0..2 {
                for q in 0..=p {
                    let mut plus = v.clone();
                    let mut minus = v.clone();
                    plus[(p, q)] += step;
                    minus[(p, q)] -= step;
                    if p != q {
                        plus[(q, p)] += step;
                        minus[(q, p)] -= step;
                    }
                    let fd = (synthetic_energy(&a, &plus, &c, fraction).0
                        - synthetic_energy(&a, &minus, &c, fraction).0)
                        / (2.0 * step);
                    let expected = if p == q {
                        vbar[(p, q)]
                    } else {
                        vbar[(p, q)] + vbar[(q, p)]
                    };
                    assert!(
                        (fd - expected).abs() < 1.0e-9,
                        "metric adjoint {p} {q}: {fd} vs {expected}"
                    );
                }
            }
        }
    }

    const H2: &str = "2
RI-JK fixed coefficients
H 0.0 0.0 0.0
H 0.16 -0.11 0.79
";

    /// Exchange contraction `E[A, B] = sum A_{mu lambda} B_{kappa nu} (mu nu|kappa lambda)`
    /// over a synthetic integral array with the real permutational symmetries.
    fn synthetic_exchange_form(nao: usize) -> impl Fn(&Array2<f64>, &Array2<f64>) -> f64 {
        let idx = move |a: usize, b: usize, c: usize, d: usize| ((a * nao + b) * nao + c) * nao + d;
        let mut eri = vec![0.0; nao * nao * nao * nao];
        for mu in 0..nao {
            for nu in 0..nao {
                for ka in 0..nao {
                    for la in 0..nao {
                        let (p, q) = (mu.min(nu), mu.max(nu));
                        let (r, t) = (ka.min(la), ka.max(la));
                        let (x, y) = ((p * nao + q).min(r * nao + t), (p * nao + q).max(r * nao + t));
                        eri[idx(mu, nu, ka, la)] = (((x * nao * nao + y) as f64) * 0.017).cos();
                    }
                }
            }
        }
        move |a: &Array2<f64>, b: &Array2<f64>| {
            let mut total = 0.0;
            for mu in 0..nao {
                for nu in 0..nao {
                    for ka in 0..nao {
                        for la in 0..nao {
                            total += a[(mu, la)] * b[(ka, nu)] * eri[idx(mu, nu, ka, la)];
                        }
                    }
                }
            }
            total
        }
    }

    /// An indefinite symmetric matrix must be split into channels whose
    /// **quadratic form** reproduces `E[M, M]`.
    ///
    /// The relaxed difference density has eigenvalues of both signs -- an
    /// excitation removes density from occupied orbitals and adds it to
    /// virtuals -- so the negative branch is not an edge case, it is half the
    /// matrix. The decomposition deliberately does not rebuild `M` itself:
    /// it rebuilds `|M|`, because a channel evaluator is diagonal in the
    /// channel index and `M+ (x) M+ - M- (x) M-` is not `M (x) M`.
    #[test]
    fn symmetric_channels_reproduce_the_quadratic_form_of_an_indefinite_density() {
        let nao = 5;
        let raw = Array2::from_shape_fn((nao, nao), |(mu, nu)| {
            (((mu * 7 + nu * 3 + 1) as f64) * 0.29).sin()
        });
        let density = (&raw + &raw.t()) * 0.5;
        let exchange = synthetic_exchange_form(nao);

        let channels = InCoreRiJk::symmetric_channels(&density, 1.0).unwrap();
        assert_eq!(channels.len(), 3, "an indefinite matrix needs M+, M- and |M|");
        assert!(
            channels.iter().any(|c| c.weight < 0.0),
            "the |M| channel must carry the opposite sign"
        );
        let want = exchange(&density, &density);
        let mut got = 0.0;
        for channel in &channels {
            let m = channel.left.dot(&channel.left.t());
            got += channel.weight * exchange(&m, &m);
        }
        assert!(
            (got - want).abs() < 1.0e-10 * want.abs().max(1.0),
            "the three-channel split did not reproduce E[M,M]: {got} vs {want}"
        );

        // A definite matrix must collapse to the familiar single channel.
        let definite = raw.dot(&raw.t());
        let channels = InCoreRiJk::symmetric_channels(&definite, 1.0).unwrap();
        assert_eq!(channels.len(), 1, "a definite matrix is one channel");
        assert!((channels[0].weight - 1.0).abs() < 1.0e-14);
        let want = exchange(&definite, &definite);
        let m = channels[0].left.dot(&channels[0].left.t());
        assert!(
            (channels[0].weight * exchange(&m, &m) - want).abs() < 1.0e-10 * want.abs().max(1.0)
        );
    }

    /// The fitted four-index tensor `(mu nu|kappa lambda)_RI`, built densely.
    ///
    /// Only usable on a tiny system, which is the point: it is an oracle that
    /// shares no code with the channel kernel.
    fn dense_fitted_eri(ri: &InCoreRiJk) -> ndarray::Array4<f64> {
        let nao = ri.number_of_aos();
        let naux = ri.number_of_auxiliaries();
        let w = ri
            .metric
            .apply_inverse_right(&Array2::eye(naux))
            .unwrap();
        let a = Array2::from_shape_fn((naux, nao * nao), |(p, mn)| {
            ri.three_center.get(mn / nao, mn % nao, p)
        });
        let aw = w.dot(&a);
        let flat = a.t().dot(&aw);
        ndarray::Array4::from_shape_vec(
            (nao, nao, nao, nao),
            flat.iter().copied().collect::<Vec<_>>(),
        )
        .unwrap()
    }

    /// `E[M, M] = sum M_{mu lambda} M_{kappa nu} (mu nu|kappa lambda)`.
    fn fitted_exchange_form(eri: &ndarray::Array4<f64>, m: &Array2<f64>) -> f64 {
        let nao = m.nrows();
        let mut total = 0.0;
        for mu in 0..nao {
            for nu in 0..nao {
                for ka in 0..nao {
                    for la in 0..nao {
                        total += m[(mu, la)] * m[(ka, nu)] * eri[(mu, nu, ka, la)];
                    }
                }
            }
        }
        total
    }

    /// A bilinear channel `left * right^T` must reproduce that density's own
    /// exchange gradient, and an antisymmetric one must reproduce a term no
    /// symmetric channel can express.
    ///
    /// The oracle is a dense fitted four-index contraction differentiated by
    /// finite differences with the density held fixed, which is exactly what
    /// the analytic channel kernel claims to compute. It shares no code with
    /// that kernel.
    ///
    /// Calibration: a channel `(F, w)` at exchange fraction `alpha`
    /// contributes `-(w/2) alpha E[M, M]` with `M = F F^T`. That is fixed by
    /// the ground state, where `restricted_gradient` passes `w = 2` and must
    /// produce `-1/4 E[D, D]` with `D = 2 F F^T`.
    fn bilinear_channel_oracle(representation: RhfBasisRepresentation) {
        let molecule = Molecule::new(H2).basis("def2-svp");
        let ri = InCoreRiJk::new(&molecule, "def2-universal-jkfit", representation).unwrap();
        let nao = ri.number_of_aos();
        let zero = Array2::<f64>::zeros((nao, nao));
        let left = Array2::from_shape_fn((nao, 2), |(mu, i)| ((3 * mu + 5 * i + 1) as f64).sin() * 0.3);
        let right = Array2::from_shape_fn((nao, 2), |(mu, i)| ((7 * mu + 2 * i + 3) as f64).cos() * 0.2);

        let general = left.dot(&right.t());
        let antisymmetric = &general - &general.t();
        let cases: Vec<(&str, Array2<f64>, ExchangeChannel)> = vec![
            (
                "bilinear",
                general.clone(),
                ExchangeChannel::bilinear(left.clone(), right.clone(), 2.0),
            ),
            (
                "antisymmetric",
                antisymmetric.clone(),
                ExchangeChannel::antisymmetric(&left, &right, 2.0).unwrap(),
            ),
        ];

        for (label, density, channel) in cases {
            let gradient = ri
                .channel_gradient(&molecule, &zero, vec![channel], 1.0)
                .unwrap();
            let step = 2.0e-4;
            for atom in 0..2 {
                for axis in 0..3 {
                    let energy = |offset: f64| {
                        let mut displaced = molecule.clone();
                        displaced.atom[atom].coord[axis] += offset;
                        let provider =
                            InCoreRiJk::new(&displaced, "def2-universal-jkfit", representation)
                                .unwrap();
                        let eri = dense_fitted_eri(&provider);
                        -fitted_exchange_form(&eri, &density)
                    };
                    let fd = (energy(step) - energy(-step)) / (2.0 * step);
                    assert!(
                        (fd - gradient.total[atom][axis]).abs() < 2.0e-7,
                        "{label} channel {atom}/{axis}: analytic={} FD={fd}",
                        gradient.total[atom][axis]
                    );
                }
            }
            for axis in 0..3 {
                assert!((gradient.total[0][axis] + gradient.total[1][axis]).abs() < 1.0e-9);
            }
        }
    }

    #[test]
    fn rijk_bilinear_and_antisymmetric_channels_match_a_dense_oracle_cartesian() {
        bilinear_channel_oracle(RhfBasisRepresentation::Cartesian);
    }

    #[test]
    fn rijk_bilinear_and_antisymmetric_channels_match_a_dense_oracle_spherical() {
        bilinear_channel_oracle(RhfBasisRepresentation::Spherical);
    }

    /// A symmetric density supplied as a bilinear channel must agree with the
    /// same density supplied through the packed symmetric path.
    ///
    /// The two take different code: packed pairs plus SYRK on one side, the
    /// full pair index and a transposed GEMM on the other. Agreement means the
    /// pair transpose in the metric adjoint and the `L (X_P)^T R^T` in the
    /// three-centre adjoint are both right.
    #[test]
    fn rijk_bilinear_channel_reproduces_the_symmetric_path() {
        let molecule = Molecule::new(H2).basis("def2-svp");
        let representation = RhfBasisRepresentation::Spherical;
        let ri = InCoreRiJk::new(&molecule, "def2-universal-jkfit", representation).unwrap();
        let nao = ri.number_of_aos();
        let zero = Array2::<f64>::zeros((nao, nao));
        let c = Array2::from_shape_fn((nao, 2), |(mu, i)| ((3 * mu + i + 1) as f64).sin() * 0.2);

        let packed = ri
            .channel_gradient(
                &molecule,
                &zero,
                vec![ExchangeChannel::symmetric(c.clone(), 2.0)],
                1.0,
            )
            .unwrap();
        let bilinear = ri
            .channel_gradient(
                &molecule,
                &zero,
                vec![ExchangeChannel::bilinear(c.clone(), c.clone(), 2.0)],
                1.0,
            )
            .unwrap();
        for (a, b) in packed
            .total
            .iter()
            .flatten()
            .zip(bilinear.total.iter().flatten())
        {
            assert!(
                (a - b).abs() < 1.0e-10,
                "the bilinear path disagrees with the packed symmetric one: {a} vs {b}"
            );
        }
    }

    #[test]
    fn rijk_screened_energy_gradient_uses_the_same_fixed_pair_mask() {
        let molecule = Molecule::new(
            "2
screened gradient
H 0 0 0
H 0.16 -0.11 4.79
",
        )
        .basis("def2-svp");
        for representation in [
            RhfBasisRepresentation::Spherical,
            RhfBasisRepresentation::Cartesian,
        ] {
            let provider = |geometry: &Molecule, cutoff| {
                InCoreRiJk::with_memory_budget_and_pair_cutoff(
                    geometry,
                    "def2-universal-jkfit",
                    representation,
                    1024,
                    cutoff,
                )
                .unwrap()
            };
            let ri = provider(&molecule, 1e-5); // deliberately visible screening, validation only
            let mask = ri
                .pair_mask
                .as_ref()
                .expect("test must exercise a nonempty mask");
            let n = ri.number_of_aos();
            let c = Array2::from_shape_fn((n, 2), |(mu, i)| ((3 * mu + i + 1) as f64).sin() * 0.2);
            let d = c.dot(&c.t()) * 2.0;
            let gradient = ri
                .restricted_gradient(&molecule, &d, &c, &[0, 1], 1.0)
                .unwrap();
            let step = 2e-4;
            for atom in 0..2 {
                for axis in 0..3 {
                    let energy = |offset| {
                        let mut displaced = molecule.clone();
                        displaced.atom[atom].coord[axis] += offset;
                        let shifted = provider(&displaced, 1e-5);
                        assert_eq!(
                            shifted.pair_mask.as_ref().unwrap().pair_active,
                            mask.pair_active
                        );
                        let build = shifted.build(&d, &c, &[0, 1]).unwrap();
                        build.coulomb_energy - 0.5 * (&d * &build.exchange).sum()
                    };
                    let fd = (energy(step) - energy(-step)) / (2.0 * step);
                    assert!(
                        (fd - gradient.total[atom][axis]).abs() < 1e-8,
                        "screened {representation:?} {atom}/{axis}: FD={fd:e}, analytic={:e}",
                        gradient.total[atom][axis]
                    );
                }
            }
            // The production cutoff must stay close to the unscreened model.
            let reference = provider(&molecule, 0.0);
            let screened = provider(&molecule, 1e-12);
            let exact_build = reference.build(&d, &c, &[0, 1]).unwrap();
            let screened_build = screened.build(&d, &c, &[0, 1]).unwrap();
            assert!((&exact_build.coulomb - &screened_build.coulomb)
                .iter()
                .all(|v| v.abs() < 1e-10));
            assert!((&exact_build.exchange - &screened_build.exchange)
                .iter()
                .all(|v| v.abs() < 1e-10));
            let exact_g = reference
                .restricted_gradient(&molecule, &d, &c, &[0, 1], 1.0)
                .unwrap();
            let screened_g = screened
                .restricted_gradient(&molecule, &d, &c, &[0, 1], 1.0)
                .unwrap();
            assert!(exact_g
                .total
                .iter()
                .flatten()
                .zip(screened_g.total.iter().flatten())
                .all(|(a, b)| (a - b).abs() < 1e-9));
        }
    }

    fn fixed_density_test(representation: RhfBasisRepresentation) {
        let molecule = Molecule::new(H2).basis("def2-svp");
        let ri = InCoreRiJk::new(&molecule, "def2-universal-jkfit", representation).unwrap();
        let n = ri.number_of_aos();
        let c = Array2::from_shape_fn((n, 2), |(mu, i)| ((3 * mu + i + 1) as f64).sin() * 0.2);
        let d = c.dot(&c.t()) * 2.0;
        let gradient = ri
            .restricted_gradient(&molecule, &d, &c, &[0, 1], 1.0)
            .unwrap();
        // Independent existing AO/MO transform plus dense adjoint oracle.
        let t = transform_three_center_block(&ri.three_center, &c, &[0, 1], &[0, 1], 1024).unwrap();
        let direct_t = ri.occupied_pair_tensor(&c, None).unwrap();
        assert!(t
            .t()
            .iter()
            .zip(direct_t.iter())
            .all(|(a, b)| (a - b).abs() < 1.0e-11));
        let fitted = ri
            .metric
            .solve(&ri.project_density(&packed_density(&d)))
            .unwrap();
        let x = ri
            .metric
            .apply_inverse_right(&t)
            .unwrap()
            .t()
            .as_standard_layout()
            .into_owned();
        let abar =
            three_center_adjoint_panel(&d, &c, &fitted, &x, 1.0, 0..ri.number_of_auxiliaries())
                .unwrap();
        let vbar = metric_adjoint(&fitted, &x, 1.0).unwrap();
        let dense = contract_ri_coulomb_derivatives(
            &molecule,
            &ri.auxiliary_basis,
            representation,
            &abar,
            &vbar,
        )
        .unwrap();
        let mut dense_total = dense.three_center;
        add_gradient(&mut dense_total, &dense.metric);
        assert!(dense_total
            .iter()
            .flatten()
            .zip(gradient.total.iter().flatten())
            .all(|(a, b)| (a - b).abs() < 1.0e-10));
        let step = 2.0e-4;
        for atom in 0..2 {
            for axis in 0..3 {
                let energy = |offset: f64| {
                    let mut displaced = molecule.clone();
                    displaced.atom[atom].coord[axis] += offset;
                    let provider =
                        InCoreRiJk::new(&displaced, "def2-universal-jkfit", representation)
                            .unwrap();
                    let build = provider.build(&d, &c, &[0, 1]).unwrap();
                    build.coulomb_energy - 0.5 * (&d * &build.exchange).sum()
                };
                let fd = (energy(step) - energy(-step)) / (2.0 * step);
                assert!(
                    (fd - gradient.total[atom][axis]).abs() < 2.0e-7,
                    "fixed RI-JK {atom}/{axis}: analytical={} FD={fd}",
                    gradient.total[atom][axis]
                );
            }
        }
        for axis in 0..3 {
            assert!((gradient.total[0][axis] + gradient.total[1][axis]).abs() < 1.0e-10);
        }
    }

    #[test]
    fn rijk_fixed_coefficients_cartesian_and_dense_oracle() {
        fixed_density_test(RhfBasisRepresentation::Cartesian);
    }
    #[test]
    fn rijk_fixed_coefficients_spherical_and_dense_oracle() {
        fixed_density_test(RhfBasisRepresentation::Spherical);
    }

    #[test]
    fn rijk_gradient_rejects_stale_geometry_basis_density_rank_and_memory() {
        let molecule = Molecule::new(H2).basis("def2-svp");
        let mut ri = InCoreRiJk::new(
            &molecule,
            "def2-universal-jkfit",
            RhfBasisRepresentation::Spherical,
        )
        .unwrap();
        let c = Array2::from_elem((ri.number_of_aos(), 1), 0.1);
        let d = c.dot(&c.t()) * 2.0;
        let mut moved = molecule.clone();
        moved.atom[0].coord[0] += 0.001;
        assert!(ri
            .restricted_gradient(&moved, &d, &c, &[0], 1.0)
            .unwrap_err()
            .to_string()
            .contains("geometry"));
        let mut changed = molecule.clone();
        changed.atom[0].basis.shells[0].exponents[0] *= 1.001;
        assert!(ri.restricted_gradient(&changed, &d, &c, &[0], 1.0).is_err());
        assert!(ri
            .restricted_gradient(&molecule, &(&d * 0.5), &c, &[0], 1.0)
            .unwrap_err()
            .to_string()
            .contains("D=2"));
        ri.max_memory_mb = 1;
        assert!(ri
            .restricted_gradient(&molecule, &d, &c, &[0], 1.0)
            .unwrap_err()
            .to_string()
            .contains("memory"));
        ri.metric = CoulombMetricFactor::factor_with_relative_threshold(
            &array![[1.0, 0.8], [0.8, 1.0]],
            1.0 / 9.0,
        )
        .unwrap();
        assert!(ri
            .validate_gradient_metric()
            .unwrap_err()
            .to_string()
            .contains("cutoff"));
        assert!(checked_storage_bytes(&[&[usize::MAX, 2]]).is_err());
    }
}

#[cfg(test)]
#[path = "ri_jk_gradient_spin_tests.rs"]
mod spin_tests;
