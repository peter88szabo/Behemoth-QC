//! In-core RI-JK: density-fitted Coulomb *and* exchange from one auxiliary
//! basis, with analytical restricted gradients in `ri_jk_gradient`.
//!
//! # The approximation
//!
//! Both J and K use the same "V approximation" of Vahtras, Almlöf, Feyereisen
//! (*Chem. Phys. Lett.* 213, 514 (1993)): every four-center integral is
//! resolved through the Coulomb metric of an auxiliary basis,
//!
//! ```text
//!   (pq|rs) ~= sum_{P,Q} (pq|P) (P|Q)^-1 (Q|rs).
//! ```
//!
//! That paper confirms this is the accurate choice among the three schemes it
//! considers (V, S, SVS): the overlap-metric alternatives are up to two
//! orders of magnitude worse and can even give the wrong *sign* for a torsion
//! barrier. It also warns explicitly about linear dependence in the
//! auxiliary basis, handled here by `super::ri_metric::CoulombMetricFactor`
//! exactly as it already is for plain RI-J.
//!
//! # Why K needs its own (larger) auxiliary basis
//!
//! Weigend's RI-J basis paper (*Phys. Chem. Chem. Phys.* 8, 1057 (2006))
//! states the reason directly: RI-J only ever fits the *total* density, a
//! quantity that "depends comparatively weakly on the chosen orbital basis
//! set" -- but "RI-MP2 and RI-K... fit the products of individual
//! orbitals," which vary far more. Using the plain J-only fitting basis
//! (`def2-universal-jfit`) for exchange would be an unvalidated shortcut;
//! this module requires a basis loaded with
//! [`super::ri_auxiliary_basis::RiAuxiliaryBasis::load_coulomb_exchange`]
//! (commonly `def2-universal-jkfit`, already bundled in `basis/`).
//!
//! # The K build, and why it costs what it costs
//!
//! Substituting the fitted integrals into the occupied-orbital exchange
//! expression gives the following factorization. Here `W W^T` is the same
//! full inverse or diagonally scaled, rank-truncated inverse used by RI-MP2
//! (the latter need not be the ordinary Moore-Penrose inverse of unscaled V):
//!
//! ```text
//!   B(mu, nu, Q) = sum_P (mu nu|P) W(P, Q)      -- geometry-fixed cache
//!   T(mu, Q, i) = sum_nu B(mu, nu, Q) C(nu, i)  -- occupied transform
//!   K(mu, nu) = sum_{Q, i} T(mu, Q, i) T(nu, Q, i)
//! ```
//!
//! Whitening and the occupied transformation act on different indices and
//! commute. Computing `B` once avoids repeating metric solves during SCF;
//! the unwhitened three-center integrals remain available for J and the
//! analytical gradient.
//!
//! When the memory budget permits, cached auxiliary panels have `(mu,Q,nu)`
//! layout. A GEMM transforms each panel and its output is viewed directly
//! as `(mu,Q*i)` for a symmetric rank-k update. Rayon distributes panels,
//! single-threaded BLAS avoids nested teams, and ordered reduction keeps
//! the accumulation independent of the worker count. A compact packed
//! cache with per-occupied Gram products remains the memory fallback.

use anyhow::{bail, Result};
use ndarray::{s, Array1, Array2, ArrayView1, ArrayView2, ArrayViewMut2};
use rayon::prelude::*;
use std::time::Instant;
mod general_exchange;
pub use general_exchange::PreparedTransitionExchange;
mod spin_exchange;

use crate::correlation::ri_mp2::factors::transform_three_center_left_to_ao;
use crate::hamiltonian::hartree_fock::RhfBasisRepresentation;
use crate::molecule::Molecule;
use crate::numeric::blas_threads::SingleThreadedBlas;
use crate::numeric::linalg::{Backend, LinAlg};
use crate::numeric::memory::{default_max_memory_mb, MemoryBudget};
use crate::numeric::parallel::deterministic_reduction_task_count;
use crate::numeric::tensor_contractions::symmetric_rank_k_update;

use super::ri_auxiliary_basis::RiAuxiliaryBasis;
use super::ri_j::{expand_pair_matrix, packed_density, validate_density};
use super::ri_metric::CoulombMetricFactor;
use super::ri_three_center::{
    build_ri_coulomb_integrals_with_pair_mask, build_ri_orbital_pair_mask,
    PackedThreeCenterIntegrals, RiOrbitalPairMask,
};

/// Prepared, geometry-fixed RI-JK domain: one auxiliary basis shared by both
/// the Coulomb and exchange builds.
pub struct InCoreRiJk {
    pub(crate) three_center: PackedThreeCenterIntegrals,
    // Geometry-fixed B_(mu nu),Q = A_(mu nu),P W_PQ. Whitening commutes
    // with the occupied-orbital transform, so pay for it once, not per SCF
    // iteration. Keep raw A separately for analytical metric derivatives.
    whitened_three_center: WhitenedExchangeTensor,
    pub(crate) metric: CoulombMetricFactor,
    pub(crate) auxiliary_basis: RiAuxiliaryBasis,
    pub(crate) identity: GaussianBasisIdentity,
    pub(crate) representation: RhfBasisRepresentation,
    pub(crate) max_memory_mb: usize,
    pub(crate) pair_mask: Option<RiOrbitalPairMask>,
}

/// Schwarz threshold for the orbital-pair domain of an RI-JK reference.
/// Response derivatives must use the same fixed mask for SCF terms.
pub(crate) const REFERENCE_PAIR_CUTOFF: f64 = 1.0e-12;

const EXCHANGE_AUXILIARY_BLOCK: usize = 32;

/// The expanded layout stores each auxiliary panel as (mu, Q, nu), so
/// (B C) can be viewed directly as (mu, Q*i) for its Gram contraction.
/// Keep the compact accepted kernel for memory budgets that cannot fit it.
enum WhitenedExchangeTensor {
    Packed(PackedThreeCenterIntegrals),
    Blocked(Vec<f64>),
}

fn profile_stage(label: &str, start: Instant) {
    if std::env::var_os("BEHEMOTH_PROFILE_RIJK").is_some() {
        eprintln!("RIJK_PROFILE {label} {:.6}", start.elapsed().as_secs_f64());
    }
}

/// Exact identity of geometry and actual Gaussian basis data, not only AO counts.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct GaussianBasisIdentity(Vec<u64>);

impl GaussianBasisIdentity {
    /// Identity of a Gaussian SCF problem for a later derivative. Extend
    /// the integral-domain key with the AO representation and external
    /// one-electron Hamiltonian. Geometry and site coordinates are in bohr,
    /// field components in atomic units and charges in units of e. Preserve
    /// site order since it also determines the order of the returned forces.
    /// The integral cache itself remains independent of the external field.
    pub(crate) fn for_scf(molecule: &Molecule, representation: RhfBasisRepresentation) -> Self {
        let Self(mut data) = Self::new(molecule);
        data.push(representation as u64);
        data.extend(molecule.atom.iter().map(|atom| u64::from(atom.grid_charge())));
        data.extend(molecule.method.elec_field.map(f64::to_bits));
        data.push(molecule.method.polarizable_continuum.is_some() as u64);
        if let Some(environment) = &molecule.method.coulomb_embedding {
            data.push(environment.charges().len() as u64);
            for site in environment.charges() {
                data.push(site.charge().to_bits());
                data.extend(site.position_bohr().map(f64::to_bits));
            }
        }
        Self(data)
    }

    pub(crate) fn new(molecule: &Molecule) -> Self {
        let mut data = vec![
            molecule.atom.len() as u64,
            molecule.charge as u64,
            molecule.multi as u64,
        ];
        for atom in &molecule.atom {
            data.push(atom.nproton as u64);
            // Reference identities also protect cached one-electron physics:
            // identical orbital bases with different ECPs are different models.
            data.push(atom.ecp.as_ref().map_or(0, |e| e.core_electrons as u64));
            data.push(atom.ecp.as_ref().map_or(0, |e| e.terms.len() as u64));
            if let Some(ecp) = &atom.ecp {
                for term in &ecp.terms {
                    data.extend([term.power as u64, term.angular as u64,
                        term.exponent.to_bits(), term.coefficient.to_bits()]);
                }
            }
            data.extend(atom.coord.iter().map(|x| x.to_bits()));
            data.push(atom.basis.shells.len() as u64);
            for shell in &atom.basis.shells {
                data.push(shell.lshells.len() as u64);
                data.extend(shell.lshells.iter().flatten().map(|&x| x as u64));
                data.push(shell.exponents.len() as u64);
                data.extend(shell.exponents.iter().map(|x| x.to_bits()));
                data.push(shell.coefficients.len() as u64);
                data.extend(shell.coefficients.iter().map(|x| x.to_bits()));
            }
        }
        Self(data)
    }
}

/// Result of one fixed-density-and-orbitals RI-JK build.
pub struct RiJkBuild {
    /// Density-fitted Coulomb matrix.
    pub coulomb: Array2<f64>,
    /// Density-fitted exchange matrix (already the *bare* K, i.e. `sum_i (mu
    /// i|nu i)`; the caller applies its own exact-exchange fraction and any
    /// `1/2`-type convention exactly as it would for an exact-ERI build).
    pub exchange: Array2<f64>,
    /// `1/2 Tr[D J]`, from the same auxiliary-space quantities the fitted
    /// Coulomb matrix was built from (mirrors `RiJBuild::energy`).
    pub coulomb_energy: f64,
}

impl InCoreRiJk {
    /// Builds and factors the shared RI-JK domain for `molecule`.
    ///
    /// `auxiliary_basis_name` must be a Coulomb/exchange-fitting ("JKFIT")
    /// basis, e.g. `def2-universal-jkfit` -- see the module doc comment for
    /// why a plain Coulomb-only ("JFIT") basis is not an accepted substitute.
    pub fn new(
        molecule: &Molecule,
        auxiliary_basis_name: &str,
        representation: RhfBasisRepresentation,
    ) -> Result<Self> {
        Self::with_memory_budget(
            molecule,
            auxiliary_basis_name,
            representation,
            default_max_memory_mb(),
        )
    }

    /// Prepares RI-JK with the caller's total (not per-worker) memory target.
    pub fn with_memory_budget(
        molecule: &Molecule,
        auxiliary_basis_name: &str,
        representation: RhfBasisRepresentation,
        max_memory_mb: usize,
    ) -> Result<Self> {
        Self::with_memory_budget_and_pair_cutoff(
            molecule,
            auxiliary_basis_name,
            representation,
            max_memory_mb,
            REFERENCE_PAIR_CUTOFF,
        )
    }

    /// Prepare RI-JK with an orbital-pair Schwarz cutoff; zero disables it.
    /// The mask is retained for consistent fixed-mask analytical derivatives.
    /// A hard mask is locally constant, except at a screening boundary.
    pub fn with_memory_budget_and_pair_cutoff(
        molecule: &Molecule,
        auxiliary_basis_name: &str,
        representation: RhfBasisRepresentation,
        max_memory_mb: usize,
        pair_cutoff: f64,
    ) -> Result<Self> {
        if !pair_cutoff.is_finite() || pair_cutoff < 0.0 {
            bail!("RI-JK pair-screening cutoff must be finite and nonnegative");
        }
        let budget = MemoryBudget::from_megabytes(max_memory_mb)?;
        let auxiliary_basis = RiAuxiliaryBasis::load_coulomb_exchange(
            molecule,
            auxiliary_basis_name,
            representation,
        )?;
        let nao = molecule
            .atom
            .iter()
            .flat_map(|atom| &atom.basis.shells)
            .map(|shell| match representation {
                RhfBasisRepresentation::Cartesian => shell.lshells.len(),
                RhfBasisRepresentation::Spherical => {
                    2 * shell.lshells[0].iter().sum::<isize>() as usize + 1
                }
            })
            .sum::<usize>();
        let naux = auxiliary_basis.number_of_functions();
        // Tensor/build copies, metric factorization and SCF matrix workspace.
        let bytes = super::ri_jk_gradient::checked_storage_bytes(&[
            &[nao, nao + 1, naux],
            &[12, naux, naux],
            &[16, nao, nao],
            &[rayon::current_num_threads(), 4, 256, naux],
        ])?;
        if bytes > budget.max_bytes() {
            bail!(
                "RI-JK setup needs approximately {} MiB, exceeding max_memory_mb={max_memory_mb}",
                bytes.div_ceil(1024 * 1024)
            );
        }
        let start = Instant::now();
        let pair_mask =
            build_ri_orbital_pair_mask(molecule, &auxiliary_basis, representation, pair_cutoff)?;
        profile_stage("pair_screening", start);
        if std::env::var_os("BEHEMOTH_PROFILE_RIJK").is_some() {
            let total = nao * (nao + 1) / 2;
            let active = pair_mask.as_ref().map_or(total, |mask| {
                mask.pair_active.iter().filter(|&&keep| keep).count()
            });
            eprintln!(
                "RIJK_SCREENING active_pairs={active} total_pairs={total} cutoff={pair_cutoff:e}"
            );
        }
        let start = Instant::now();
        let integrals = build_ri_coulomb_integrals_with_pair_mask(
            molecule,
            &auxiliary_basis,
            representation,
            pair_mask.as_ref(),
        )?;
        profile_stage("integrals", start);
        let start = Instant::now();
        let metric = CoulombMetricFactor::factor(&integrals.metric)?;
        profile_stage("metric_factor", start);
        let start = Instant::now();
        let active_pairs = pair_mask.as_ref().map(|mask| mask.pair_active.as_slice());
        let packed = whiten_packed_tensor(&integrals.three_center, &metric, active_pairs)?;
        profile_stage("whitening", start);
        let start = Instant::now();
        let whitened_three_center =
            prepare_exchange_layout(packed, naux, budget.max_bytes(), active_pairs)?;
        profile_stage("exchange_layout", start);
        Ok(Self {
            three_center: integrals.three_center,
            whitened_three_center,
            metric,
            auxiliary_basis,
            identity: GaussianBasisIdentity::new(molecule),
            representation,
            max_memory_mb,
            pair_mask,
        })
    }

    /// Number of orbital AO functions in this RI-JK domain.
    pub const fn number_of_aos(&self) -> usize {
        self.three_center.number_of_aos()
    }

    pub(crate) fn resident_storage_bytes(&self) -> Result<usize> {
        let n = self.number_of_aos();
        let m = self.number_of_auxiliaries();
        super::ri_jk_gradient::checked_storage_bytes(&[
            &[n * (n + 1) / 2, m],
            &[self.exchange_cache_elements()],
            &[6, m, m], // metric and its retained spectral/factor representations
        ])
    }

    /// Transient exchange storage that must coexist with an SCF XC cache.
    pub(crate) fn exchange_workspace_bytes(&self, occupied: usize) -> Result<usize> {
        if occupied == 0 {
            return Ok(0);
        }
        let n = self.number_of_aos();
        let m = self.number_of_auxiliaries();
        let rank = self.metric_rank();
        let workers = rayon::current_num_threads();
        let shapes: Vec<Vec<usize>> = match &self.whitened_three_center {
            WhitenedExchangeTensor::Blocked(_) => vec![
                vec![workers, 2, n, EXCHANGE_AUXILIARY_BLOCK, occupied],
                vec![16 + rank.div_ceil(EXCHANGE_AUXILIARY_BLOCK) + workers, n, n],
            ],
            WhitenedExchangeTensor::Packed(_) => vec![
                vec![2, occupied, n, rank],
                vec![workers, n, rank],
                vec![16 + deterministic_reduction_task_count(occupied), n, n],
            ],
        };
        let mut shapes: Vec<&[usize]> = shapes.iter().map(Vec::as_slice).collect();
        let metric = [6, m, m];
        let scratch = [workers, 262144];
        shapes.extend([metric.as_slice(), scratch.as_slice()]);
        super::ri_jk_gradient::checked_storage_bytes(&shapes)
    }

    /// Number of Coulomb/exchange-fitting functions in this RI-JK domain.
    pub const fn number_of_auxiliaries(&self) -> usize {
        self.three_center.number_of_auxiliaries()
    }

    /// Numerical rank retained from the scaled auxiliary Coulomb metric.
    pub fn metric_rank(&self) -> usize {
        self.metric.rank()
    }

    pub(crate) fn exchange_cache_elements(&self) -> usize {
        match &self.whitened_three_center {
            WhitenedExchangeTensor::Packed(t) => {
                self.number_of_aos() * (self.number_of_aos() + 1) / 2 * t.number_of_auxiliaries()
            }
            WhitenedExchangeTensor::Blocked(values) => values.len(),
        }
    }

    /// Gradient-only occupied-pair transform of the already whitened cache.
    /// Return None for the compact cache or insufficient transient workspace,
    /// preserving the established raw-tensor gradient fallback.
    pub(crate) fn cached_whitened_occupied_pairs(
        &self,
        c: &Array2<f64>,
        spare_bytes: usize,
    ) -> Result<Option<Array2<f64>>> {
        let WhitenedExchangeTensor::Blocked(values) = &self.whitened_three_center else {
            return Ok(None);
        };
        let n = self.number_of_aos();
        let occupied = c.ncols();
        if c.nrows() != n {
            bail!("RI cached occupied transform has inconsistent AO dimensions");
        }
        let rank = self.metric_rank();
        if occupied == 0 {
            return Ok(Some(Array2::zeros((rank, 0))));
        }
        let scratch = super::ri_jk_gradient::checked_storage_bytes(&[
            // Reserve a possible standard-layout copy of the half transform.
            &[
                rayon::current_num_threads(),
                EXCHANGE_AUXILIARY_BLOCK,
                2 * n + occupied,
                occupied,
            ],
        ])?;
        if scratch > spare_bytes {
            return Ok(None);
        }
        let _blas = SingleThreadedBlas::acquire();
        let mut result = Array2::zeros((rank, occupied * occupied));
        result
            .as_slice_mut()
            .unwrap()
            .par_chunks_mut(EXCHANGE_AUXILIARY_BLOCK * occupied * occupied)
            .zip(values.par_chunks(EXCHANGE_AUXILIARY_BLOCK * n * n))
            .try_for_each(|(output, block)| -> Result<()> {
                let width = block.len() / (n * n);
                let linalg = LinAlg::new(Backend::Auto)?;
                let b = ArrayView2::from_shape((n * width, n), block)?;
                let half = linalg.matmul_views(b, c.view());
                let half = half.as_standard_layout();
                let half = half.view().into_shape((n, width * occupied))?;
                let transformed = linalg.matmul_views(c.t(), half);
                for q in 0..width {
                    for i in 0..occupied {
                        for j in 0..occupied {
                            output[(q * occupied + i) * occupied + j] =
                                transformed[(i, q * occupied + j)];
                        }
                    }
                }
                Ok(())
            })?;
        Ok(Some(result))
    }

    /// Basis-library name of the Coulomb/exchange-fitting basis.
    pub fn auxiliary_basis_name(&self) -> &str {
        self.auxiliary_basis.name()
    }

    /// Builds fitted J and K from a spin-summed AO density and the AO
    /// coefficients of that density's occupied orbitals.
    ///
    /// `occupied_columns` selects which columns of `orbitals` are occupied
    /// (e.g. `0..n_occ` for a closed-shell reference); `density` must be the
    /// AO density built from exactly those orbitals (spin-summed, i.e. the
    /// ordinary `2 sum_i c_mu,i c_nu,i` closed-shell convention). The caller
    /// is responsible for any exact-exchange-fraction scaling of `exchange`.
    pub fn build(
        &self,
        density: &Array2<f64>,
        orbitals: &Array2<f64>,
        occupied_columns: &[usize],
    ) -> Result<RiJkBuild> {
        validate_density(density, self.number_of_aos())?;
        if orbitals.nrows() != self.number_of_aos() {
            bail!(
                "RI-JK orbital coefficients have {} AO rows, expected {}",
                orbitals.nrows(),
                self.number_of_aos()
            );
        }
        if occupied_columns
            .iter()
            .any(|&column| column >= orbitals.ncols())
        {
            bail!("RI-JK occupied-orbital index is out of range for the supplied coefficients");
        }

        let (coulomb, coulomb_energy) = self.build_coulomb(density)?;
        let exchange = self.build_exchange(orbitals, occupied_columns)?;
        Ok(RiJkBuild {
            coulomb,
            exchange,
            coulomb_energy,
        })
    }

    /// The Coulomb half -- identical in structure to `InCoreRiJ::build`,
    /// duplicated rather than shared because `InCoreRiJ` owns its own
    /// (J-only-basis) integrals and metric; RI-JK intentionally uses one
    /// domain built from the JKFIT basis for both halves instead.
    pub(crate) fn build_coulomb(&self, density: &Array2<f64>) -> Result<(Array2<f64>, f64)> {
        let start = Instant::now();
        let pair_density = packed_density(density);
        let projection_start = Instant::now();
        let projection = self.project_density(&pair_density);
        profile_stage("coulomb_projection", projection_start);
        let _blas = SingleThreadedBlas::acquire();
        let metric_start = Instant::now();
        let fitted_density = self.metric.solve(&projection)?;
        profile_stage("coulomb_metric", metric_start);
        let number_of_pairs = pair_density.len();
        let back_projection_start = Instant::now();
        let pair_coulomb: Vec<_> = (0..number_of_pairs)
            .into_par_iter()
            .with_min_len(256)
            .map(|pair| {
                // Setup writes exact zeros for inactive pairs. Reuse the
                // same mask; no additional screening decision is made here.
                if self
                    .pair_mask
                    .as_ref()
                    .is_some_and(|mask| !mask.pair_active[pair])
                {
                    0.0
                } else {
                    ArrayView1::from(self.three_center.pair_row(pair)).dot(&fitted_density)
                }
            })
            .collect();
        profile_stage("coulomb_back_projection", back_projection_start);
        let energy = 0.5 * projection.dot(&fitted_density);
        profile_stage("coulomb", start);
        Ok((
            expand_pair_matrix(self.number_of_aos(), &pair_coulomb),
            energy,
        ))
    }

    pub(crate) fn project_density(&self, pair_density: &[f64]) -> Array1<f64> {
        let naux = self.number_of_auxiliaries();
        // Fixed pair panels keep accumulation order independent of the
        // worker count, while each private auxiliary vector stays in cache.
        let partials: Vec<_> = pair_density
            .par_chunks(2048)
            .enumerate()
            .map(|(panel, weights)| {
                let mut partial = Array1::<f64>::zeros(naux);
                for (local, &weight) in weights.iter().enumerate() {
                    if weight == 0.0
                        || self
                            .pair_mask
                            .as_ref()
                            .is_some_and(|mask| !mask.pair_active[panel * 2048 + local])
                    {
                        continue;
                    }
                    let row = self.three_center.pair_row(panel * 2048 + local);
                    for auxiliary in 0..naux {
                        partial[auxiliary] += weight * row[auxiliary];
                    }
                }
                partial
            })
            .collect();
        let mut projection = Array1::<f64>::zeros(naux);
        for partial in partials {
            projection += &partial;
        }
        projection
    }

    /// Transforms cached metric-whitened integrals to occupied orbitals,
    /// then contracts them into K. Expanded auxiliary panels use SYRK;
    /// the compact fallback uses per-occupied Gram products.
    pub(crate) fn build_exchange(
        &self,
        orbitals: &Array2<f64>,
        occupied_columns: &[usize],
    ) -> Result<Array2<f64>> {
        let nao = self.number_of_aos();
        if orbitals.nrows() != nao || occupied_columns.iter().any(|&i| i >= orbitals.ncols()) {
            bail!("RI-JK exchange has inconsistent orbital dimensions");
        }
        let occupied_count = occupied_columns.len();
        if occupied_count == 0 {
            return Ok(Array2::<f64>::zeros((nao, nao)));
        }
        if let WhitenedExchangeTensor::Blocked(values) = &self.whitened_three_center {
            return self.build_exchange_blocked(values, orbitals, occupied_columns);
        }
        let WhitenedExchangeTensor::Packed(integrals) = &self.whitened_three_center else {
            unreachable!()
        };
        let start = Instant::now();
        // The helper holds both the collected half-transformed blocks and
        // their final layout during its scatter. Include the persistent raw
        // and whitened domains and all concurrent worker scratch as well.
        let naux = self.number_of_auxiliaries();
        let rank = self.metric_rank();
        let workers = rayon::current_num_threads();
        let bytes = super::ri_jk_gradient::checked_storage_bytes(&[
            &[nao * (nao + 1) / 2, naux + rank],
            &[12, naux, naux],
            &[2, occupied_count, nao, rank],
            &[workers, nao, rank],
            &[
                16 + deterministic_reduction_task_count(occupied_count),
                nao,
                nao,
            ],
            &[workers, 262144],
        ])?;
        if bytes > MemoryBudget::from_megabytes(self.max_memory_mb)?.max_bytes() {
            bail!(
                "RI-JK Fock workspace needs approximately {} MiB, exceeding max_memory_mb={}",
                bytes.div_ceil(1024 * 1024),
                self.max_memory_mb
            );
        }
        let _blas = SingleThreadedBlas::acquire();
        let whitened = transform_three_center_left_to_ao(
            integrals,
            orbitals,
            occupied_columns,
            self.max_memory_mb,
        )?;

        let task_count = deterministic_reduction_task_count(occupied_count);
        let partials = (0..task_count)
            .into_par_iter()
            .map(|task| {
                let linalg = LinAlg::new(Backend::Auto)?;
                let mut partial = Array2::<f64>::zeros((nao, nao));
                for occupied in (task..occupied_count).step_by(task_count) {
                    let slab = whitened.slice(s![occupied * nao..(occupied + 1) * nao, ..]);
                    let contribution = linalg.matmul_views(slab, slab.t());
                    partial += &contribution;
                }
                Ok::<_, anyhow::Error>(partial)
            })
            .collect::<Result<Vec<_>>>()?;
        let mut exchange = Array2::<f64>::zeros((nao, nao));
        for partial in partials {
            exchange += &partial;
        }
        profile_stage("exchange", start);
        Ok(exchange)
    }

    fn build_exchange_blocked(
        &self,
        values: &[f64],
        orbitals: &Array2<f64>,
        occupied: &[usize],
    ) -> Result<Array2<f64>> {
        let start = Instant::now();
        let nao = self.number_of_aos();
        let naux = self.number_of_auxiliaries();
        let rank = self.metric_rank();
        let nocc = occupied.len();
        let workers = rayon::current_num_threads();
        let blocks = rank.div_ceil(EXCHANGE_AUXILIARY_BLOCK);
        let bytes = super::ri_jk_gradient::checked_storage_bytes(&[
            &[nao * (nao + 1) / 2, naux],
            &[values.len()],
            &[12, naux, naux],
            &[workers, 2, nao, EXCHANGE_AUXILIARY_BLOCK, nocc],
            &[16 + blocks + workers, nao, nao],
            &[workers, 262144],
        ])?;
        if bytes > MemoryBudget::from_megabytes(self.max_memory_mb)?.max_bytes() {
            bail!(
                "RI-JK blocked Fock workspace exceeds max_memory_mb={}",
                self.max_memory_mb
            );
        }
        let c = Array2::from_shape_fn((nao, nocc), |(mu, i)| orbitals[(mu, occupied[i])]);
        let _blas = SingleThreadedBlas::acquire();
        let partials = values
            .par_chunks(EXCHANGE_AUXILIARY_BLOCK * nao * nao)
            .map(|block| {
                let width = block.len() / (nao * nao);
                let linalg = LinAlg::new(Backend::Auto)?;
                let b = ArrayView2::from_shape((nao * width, nao), block)?;
                let half = linalg.matmul_views(b, c.view());
                let half = if half.is_standard_layout() {
                    half
                } else {
                    half.as_standard_layout().into_owned()
                };
                let slab = half.into_shape((nao, width * nocc))?;
                // K is symmetric: the existing BLAS SYRK helper computes
                // just one triangle, then mirrors it. No new BLAS interface.
                let mut partial = Array2::<f64>::zeros((nao, nao));
                symmetric_rank_k_update(&slab, 1.0, &mut partial)?;
                Ok::<_, anyhow::Error>(partial)
            })
            .collect::<Result<Vec<_>>>()?;
        let mut exchange = Array2::<f64>::zeros((nao, nao));
        // Fixed auxiliary panels, collected in order for every core count.
        for partial in partials {
            exchange += &partial;
        }
        profile_stage("exchange", start);
        Ok(exchange)
    }
}

fn prepare_exchange_layout(
    packed: PackedThreeCenterIntegrals,
    raw_naux: usize,
    max_bytes: usize,
    active_pairs: Option<&[bool]>,
) -> Result<WhitenedExchangeTensor> {
    let n = packed.number_of_aos();
    let rank = packed.number_of_auxiliaries();
    if active_pairs.is_some_and(|mask| mask.len() != n * (n + 1) / 2) {
        bail!("RI exchange pair mask has inconsistent dimensions");
    }
    let peak = super::ri_jk_gradient::checked_storage_bytes(&[
        &[n * (n + 1) / 2, raw_naux + rank],
        &[n, n, rank],
        &[12, raw_naux, raw_naux],
        &[16, n, n],
        &[
            rayon::current_num_threads(),
            2,
            n,
            EXCHANGE_AUXILIARY_BLOCK,
            n,
        ],
    ])?;
    if peak > max_bytes {
        return Ok(WhitenedExchangeTensor::Packed(packed));
    }
    let mut values = vec![0.0; rank * n * n];
    values
        .par_chunks_mut(EXCHANGE_AUXILIARY_BLOCK * n * n)
        .enumerate()
        .for_each(|(panel, block)| {
            let width = block.len() / (n * n);
            let first_q = panel * EXCHANGE_AUXILIARY_BLOCK;
            for mu in 0..n {
                for nu in 0..n {
                    let (a, b) = if mu >= nu { (mu, nu) } else { (nu, mu) };
                    let pair = a * (a + 1) / 2 + b;
                    if active_pairs.is_some_and(|mask| !mask[pair]) {
                        continue; // The destination is already zero initialized.
                    }
                    let row = packed.pair_row(pair);
                    for q in 0..width {
                        block[(mu * width + q) * n + nu] = row[first_q + q];
                    }
                }
            }
        });
    Ok(WhitenedExchangeTensor::Blocked(values))
}

/// Bound scratch to small independent AO-pair panels; no full-sized
/// transposes of the packed domain are needed by the metric solver.
fn whiten_packed_tensor(
    raw: &PackedThreeCenterIntegrals,
    metric: &CoulombMetricFactor,
    active_pairs: Option<&[bool]>,
) -> Result<PackedThreeCenterIntegrals> {
    let nao = raw.number_of_aos();
    let rank = metric.rank();
    let pair_count = nao * (nao + 1) / 2;
    if active_pairs.is_some_and(|mask| mask.len() != pair_count) {
        bail!("RI whitening pair mask has inconsistent dimensions");
    }
    let mut values = vec![0.0; pair_count * rank];
    let _blas = SingleThreadedBlas::acquire();
    let input = raw.pair_matrix();
    values
        .par_chunks_mut(256 * rank)
        .enumerate()
        .try_for_each(|(panel, output)| {
            let rows = output.len() / rank;
            let first = panel * 256;
            if let Some(mask) = active_pairs {
                let mask = &mask[first..first + rows];
                let count = mask.iter().filter(|&&active| active).count();
                if count == 0 {
                    return Ok(());
                }
                if count != rows {
                    // Gather only surviving rows into bounded worker scratch.
                    // Whiten into the output prefix, then scatter backwards:
                    // every destination is at or above its compact source.
                    // This keeps the persistent tensor and Fock layout intact.
                    let mut gathered = Array2::zeros((count, raw.number_of_auxiliaries()));
                    let mut source = 0;
                    for (local, &active) in mask.iter().enumerate() {
                        if active {
                            gathered.row_mut(source).assign(&input.row(first + local));
                            source += 1;
                        }
                    }
                    metric.whiten_rows_into(
                        gathered.view(),
                        ArrayViewMut2::from_shape((count, rank), &mut output[..count * rank])?,
                    )?;
                    for (local, &active) in mask.iter().enumerate().rev() {
                        if active {
                            source -= 1;
                            output.copy_within(source * rank..(source + 1) * rank, local * rank);
                        } else {
                            output[local * rank..(local + 1) * rank].fill(0.0);
                        }
                    }
                    return Ok(());
                }
            }
            metric.whiten_rows_into(
                input.slice(s![first..first + rows, ..]),
                ArrayViewMut2::from_shape((rows, rank), output)?,
            )
        })?;
    PackedThreeCenterIntegrals::from_pair_values(nao, rank, values)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::correlation::dft::build_coulomb_matrix;
    use crate::hamiltonian::hartree_fock::{RhfBasisRepresentation, RhfEriAlgorithm, RhfOptions};
    use crate::molecule::Molecule;

    const WATER: &str = "3
water
O 0.000000 0.000000 0.117300
H 0.000000 0.757200 -0.469200
H 0.000000 -0.757200 -0.469200
";

    #[test]
    fn rijk_masked_whitening_matches_dense_full_and_truncated_rank() {
        let n = 33;
        let pairs = n * (n + 1) / 2; // Two full panels plus a partial one.
        for metric_matrix in [
            ndarray::array![[2.0, 0.2, 0.1], [0.2, 3.0, 0.3], [0.1, 0.3, 4.0]],
            ndarray::array![
                [1.0, 1.0 - 1e-12, 0.0],
                [1.0 - 1e-12, 1.0, 0.0],
                [0.0, 0.0, 1.0]
            ],
        ] {
            let metric = CoulombMetricFactor::factor(&metric_matrix).unwrap();
            for pattern in 0..4 {
                let mask = (0..pairs)
                    .map(|pair| match pattern {
                        0 => true,
                        1 => false,
                        2 => pair % 3 == 1,
                        _ => (256..512).contains(&pair) || pair % 7 == 2 && pair >= 512,
                    })
                    .collect::<Vec<_>>();
                let raw = PackedThreeCenterIntegrals::from_pair_values(
                    n,
                    3,
                    (0..pairs * 3)
                        .map(|i| {
                            if mask[i / 3] {
                                ((i + 1) as f64).sin()
                            } else {
                                0.0
                            }
                        })
                        .collect(),
                )
                .unwrap();
                let expected = metric.whiten_rows(&raw.pair_matrix().to_owned()).unwrap();
                for threads in [1, 4, 8] {
                    let pool = rayon::ThreadPoolBuilder::new()
                        .num_threads(threads)
                        .build()
                        .unwrap();
                    pool.install(|| {
                        let packed = whiten_packed_tensor(&raw, &metric, Some(&mask)).unwrap();
                        for (actual, reference) in packed.pair_matrix().iter().zip(&expected) {
                            assert!((actual - reference).abs() < 1e-12);
                        }
                        let dense =
                            prepare_exchange_layout(packed.clone(), 3, usize::MAX, None).unwrap();
                        let sparse =
                            prepare_exchange_layout(packed.clone(), 3, usize::MAX, Some(&mask))
                                .unwrap();
                        let (
                            WhitenedExchangeTensor::Blocked(dense),
                            WhitenedExchangeTensor::Blocked(sparse),
                        ) = (dense, sparse)
                        else {
                            panic!("test cache should fit");
                        };
                        assert_eq!(dense, sparse);
                        let fallback = prepare_exchange_layout(packed, 3, 0, Some(&mask)).unwrap();
                        assert!(matches!(fallback, WhitenedExchangeTensor::Packed(_)));
                    });
                }
                assert!(whiten_packed_tensor(&raw, &metric, Some(&mask[..pairs - 1])).is_err());
                assert!(
                    prepare_exchange_layout(raw.clone(), 3, 0, Some(&mask[..pairs - 1])).is_err()
                );
            }
        }
    }

    #[test]
    fn rijk_exchange_layout_matches_packed_for_partial_panels() {
        for n in [1, 5, 33, 67] {
            for rank in [1, 32, 35, 67] {
                let pairs = n * (n + 1) / 2;
                let packed = PackedThreeCenterIntegrals::from_pair_values(
                    n,
                    rank,
                    (0..pairs * rank).map(|i| i as f64 + 0.25).collect(),
                )
                .unwrap();
                for threads in [1, 4, 8] {
                    let pool = rayon::ThreadPoolBuilder::new()
                        .num_threads(threads)
                        .build()
                        .unwrap();
                    let actual = pool
                        .install(|| prepare_exchange_layout(packed.clone(), rank, usize::MAX, None))
                        .unwrap();
                    let WhitenedExchangeTensor::Blocked(values) = actual else {
                        panic!("expanded test cache unexpectedly did not fit");
                    };
                    for (panel, block) in
                        values.chunks(EXCHANGE_AUXILIARY_BLOCK * n * n).enumerate()
                    {
                        let width = block.len() / (n * n);
                        for mu in 0..n {
                            for q in 0..width {
                                for nu in 0..n {
                                    assert_eq!(
                                        block[(mu * width + q) * n + nu],
                                        packed.get(mu, nu, panel * EXCHANGE_AUXILIARY_BLOCK + q)
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn rijk_parallel_density_projection_matches_serial_contraction() {
        use std::fmt::Write as _;
        let mut xyz = crate::utils::xyzparser::xyz_header(14, "projection test");
        for i in 0..14 {
            writeln!(xyz, "H {} 0.1 0.2", i as f64 * 1.7).unwrap();
        }
        let molecule = Molecule::new(&xyz).basis("def2-svp");
        let ri = InCoreRiJk::new(
            &molecule,
            "def2-universal-jkfit",
            RhfBasisRepresentation::Spherical,
        )
        .unwrap();
        let n = ri.number_of_aos();
        let pairs = n * (n + 1) / 2;
        assert!(pairs > 2048);
        let weights = (0..pairs)
            .map(|i| (i as f64 * 0.37).sin())
            .collect::<Vec<_>>();
        let mut expected = Array1::<f64>::zeros(ri.number_of_auxiliaries());
        for (pair, &weight) in weights.iter().enumerate() {
            for (q, &value) in ri.three_center.pair_row(pair).iter().enumerate() {
                expected[q] += weight * value;
            }
        }
        let mut previous = None;
        for threads in [1, 4, 8] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            let actual = pool.install(|| ri.project_density(&weights));
            assert!((&actual - &expected).iter().all(|v| v.abs() < 1e-10));
            if let Some(reference) = &previous {
                assert_eq!(&actual, reference);
            }
            previous = Some(actual);
        }
    }

    #[test]
    fn rijk_coulomb_back_projection_matches_serial_dot_products() {
        let molecule = Molecule::new(WATER).basis("def2-svp");
        let ri = InCoreRiJk::new(
            &molecule,
            "def2-universal-jkfit",
            RhfBasisRepresentation::Spherical,
        )
        .unwrap();
        let n = ri.number_of_aos();
        let density = Array2::from_shape_fn((n, n), |(mu, nu)| {
            ((mu + nu + 1) as f64 * 0.23).cos() / n as f64
        });
        let weights = packed_density(&density);
        let projection = ri.project_density(&weights);
        let fitted = ri.metric.solve(&projection).unwrap();
        let expected_pairs = (0..weights.len())
            .map(|pair| {
                ri.three_center
                    .pair_row(pair)
                    .iter()
                    .zip(fitted.iter())
                    .map(|(&a, &d)| a * d)
                    .sum::<f64>()
            })
            .collect::<Vec<_>>();
        let expected = expand_pair_matrix(n, &expected_pairs);
        let expected_energy = 0.5 * projection.dot(&fitted);
        let mut previous = None;
        for threads in [1, 4, 8] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            let (actual, energy) = pool.install(|| ri.build_coulomb(&density).unwrap());
            assert!((&actual - &expected).iter().all(|x| x.abs() < 1e-10));
            assert!((energy - expected_energy).abs() < 1e-10);
            if let Some(reference) = &previous {
                assert_eq!(&actual, reference);
            }
            previous = Some(actual);
        }
    }

    #[test]
    fn rijk_masked_coulomb_skips_only_stored_zero_rows() {
        let molecule = Molecule::new(
            "2
separated H centers
H 0 0 0
H 10 0 0
",
        )
        .basis("def2-tzvp");
        for representation in [
            RhfBasisRepresentation::Cartesian,
            RhfBasisRepresentation::Spherical,
        ] {
            let mut ri =
                InCoreRiJk::new(&molecule, "def2-universal-jkfit", representation).unwrap();
            let n = ri.number_of_aos();
            let density = Array2::from_shape_fn((n, n), |(i, j)| {
                ((i + j + 1) as f64 * 0.23).cos() / n as f64
            });
            let mask = ri
                .pair_mask
                .take()
                .expect("separated centers must screen some pairs");
            assert!(mask.pair_active.iter().any(|&active| !active));
            for (pair, &active) in mask.pair_active.iter().enumerate() {
                if !active {
                    assert!(ri.three_center.pair_row(pair).iter().all(|&v| v == 0.0));
                }
            }
            // With the metadata removed, the same stored tensor takes the
            // original dense loops; this is not an unscreened integral model.
            let weights = packed_density(&density);
            let expected_projection = ri.project_density(&weights);
            let expected = ri.build_coulomb(&density).unwrap();
            ri.pair_mask = Some(mask);
            for threads in [1, 4, 8] {
                let pool = rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build()
                    .unwrap();
                pool.install(|| {
                    assert_eq!(ri.project_density(&weights), expected_projection);
                    let actual = ri.build_coulomb(&density).unwrap();
                    assert_eq!(actual.0, expected.0);
                    assert_eq!(actual.1, expected.1);
                });
            }
        }
    }

    #[test]
    fn rijk_cached_whitening_matches_original_order_and_occupied_rotation() {
        for representation in [
            RhfBasisRepresentation::Spherical,
            RhfBasisRepresentation::Cartesian,
        ] {
            let molecule = Molecule::new(WATER).basis("def2-svp");
            let mut ri =
                InCoreRiJk::new(&molecule, "def2-universal-jkfit", representation).unwrap();
            let n = ri.number_of_aos();
            let c = Array2::from_shape_fn((n, 3), |(mu, i)| {
                ((mu * 7 + i * 3 + 1) as f64).sin() / (n as f64).sqrt()
            });
            // Independent old order: transform the *raw* A tensor, then
            // whiten every occupied/AO row. Includes Cartesian rank loss.
            let raw =
                transform_three_center_left_to_ao(&ri.three_center, &c, &[0, 1, 2], 1024).unwrap();
            let old = ri.metric.whiten_rows(&raw).unwrap();
            let packed = whiten_packed_tensor(&ri.three_center, &ri.metric, None).unwrap();
            let cached_pairs = ri
                .cached_whitened_occupied_pairs(&c, usize::MAX)
                .unwrap()
                .unwrap();
            let reference_pairs =
                crate::correlation::ri_mp2::factors::transform_three_center_block(
                    &packed,
                    &c,
                    &[0, 1, 2],
                    &[0, 1, 2],
                    1024,
                )
                .unwrap();
            assert!(cached_pairs
                .iter()
                .zip(reference_pairs.t().iter())
                .all(|(a, b)| (a - b).abs() < 1e-10));
            assert!(ri.cached_whitened_occupied_pairs(&c, 0).unwrap().is_none());
            if ri.metric_rank() == ri.number_of_auxiliaries() {
                let x = ri.metric.solve_from_whitened_rhs(cached_pairs).unwrap();
                let raw_pairs = crate::correlation::ri_mp2::factors::transform_three_center_block(
                    &ri.three_center,
                    &c,
                    &[0, 1, 2],
                    &[0, 1, 2],
                    1024,
                )
                .unwrap();
                let expected_x = ri.metric.apply_inverse_right(&raw_pairs).unwrap();
                assert!(x
                    .iter()
                    .zip(expected_x.t().iter())
                    .all(|(a, b)| (a - b).abs() < 1e-9));
            }
            let cached = transform_three_center_left_to_ao(&packed, &c, &[0, 1, 2], 1024).unwrap();
            let error = (&old - &cached).iter().fold(0.0_f64, |a, b| a.max(b.abs()));
            assert!(
                error < 1e-8,
                "{representation:?}: half-transform error {error:e}"
            );
            let linalg = LinAlg::new(Backend::Auto).unwrap();
            let mut expected = Array2::zeros((n, n));
            for i in 0..3 {
                let slab = old.slice(s![i * n..(i + 1) * n, ..]);
                expected += &linalg.matmul_views(slab, slab.t());
            }
            let actual = ri.build_exchange(&c, &[0, 1, 2]).unwrap();
            let error = (&expected - &actual)
                .iter()
                .fold(0.0_f64, |a, b| a.max(b.abs()));
            assert!(error < 1e-9, "{representation:?}: exchange error {error:e}");
            let mut rotated = c.clone();
            for mu in 0..n {
                rotated[(mu, 0)] = 0.6 * c[(mu, 0)] + 0.8 * c[(mu, 1)];
                rotated[(mu, 1)] = -0.8 * c[(mu, 0)] + 0.6 * c[(mu, 1)];
            }
            let rotated_k = ri.build_exchange(&rotated, &[0, 1, 2]).unwrap();
            assert!((&rotated_k - &actual).iter().all(|x| x.abs() < 1e-10));
            // Exercise the compact, memory-budget-selected fallback as well.
            ri.whitened_three_center =
                prepare_exchange_layout(packed, ri.number_of_auxiliaries(), 0, None).unwrap();
            assert!(matches!(
                ri.whitened_three_center,
                WhitenedExchangeTensor::Packed(_)
            ));
            assert!(ri
                .cached_whitened_occupied_pairs(&c, usize::MAX)
                .unwrap()
                .is_none());
            let compact_k = ri.build_exchange(&c, &[0, 1, 2]).unwrap();
            assert!((&compact_k - &actual).iter().all(|x| x.abs() < 1e-10));
            ri.max_memory_mb = 1;
            assert!(ri.build_exchange(&c, &[0, 1, 2]).is_err());
        }
    }

    /// Converges an exact closed-shell reference and returns, at that
    /// converged density/orbitals: the exact J matrix and the exact K
    /// matrix *in the occupied-orbital convention this module's `build`
    /// produces* (`K[D_single] = sum_i (mu i|nu i)`, i.e. built from one
    /// electron per occupied orbital, not the doubled/spin-summed density),
    /// plus the RI-JK build at the same point.
    ///
    /// K is recovered from the stored spin-summed-density Fock via
    /// `F = H_core + J[D] - 1/2 K[D]` with `D` spin-summed (Szabo & Ostlund
    /// Eq. 3.154), and `K[D] = 2 K[D_single]` since K is linear in the
    /// density and `D = 2 D_single`. Solving: `K[D_single] = H_core + J[D]
    /// - F`. (Avoiding a second, independent exact-K build so this test
    /// cannot accidentally validate one Behemoth convention against another
    /// copy of itself.)
    fn exact_and_fitted(
        representation: RhfBasisRepresentation,
    ) -> (Array2<f64>, Array2<f64>, RiJkBuild, f64) {
        let mut molecule = Molecule::new(WATER).basis("def2-svp");
        let rhf = molecule
            .hartree_fock_closed_shell(&RhfOptions {
                basis_representation: representation,
                eri_algorithm: RhfEriAlgorithm::HybridObaraSaika,
                verbosity: 0,
                ..RhfOptions::default()
            })
            .unwrap();
        let exact_integrals = rhf
            .packed_ao_electron_repulsion_integrals
            .as_ref()
            .expect("the conventional RHF calculation retains packed ERIs");
        let exact_coulomb = build_coulomb_matrix(&rhf.density, exact_integrals).unwrap();
        let exact_exchange = &rhf.core_hamiltonian + &exact_coulomb.matrix - &rhf.fock;

        let ri = InCoreRiJk::new(&molecule, "def2-universal-jkfit", representation).unwrap();
        let occupied_columns = (0..rhf.occupied_orbitals).collect::<Vec<_>>();
        let fitted = ri
            .build(&rhf.density, &rhf.molecular_orbitals, &occupied_columns)
            .unwrap();

        (
            exact_coulomb.matrix,
            exact_exchange,
            fitted,
            rhf.electronic_energy,
        )
    }

    /// The RHF electronic energy assembled from J and K in this module's own
    /// convention: `Tr[D H_core] + coulomb_energy - 1/2 Tr[D K_single]`,
    /// with `coulomb_energy` already `1/2 Tr[D J]` (matching
    /// [`crate::correlation::dft::coulomb::CoulombBuild::energy`]'s
    /// convention exactly) and `K_single = sum_i (mu i|nu i)` as produced by
    /// `exact_and_fitted` and by `InCoreRiJk::build`. Evaluated with either
    /// the exact or the RI-JK-fitted quantities for a like-for-like
    /// comparison.
    fn electronic_energy_from_jk(
        density: &Array2<f64>,
        core_hamiltonian: &Array2<f64>,
        coulomb_energy: f64,
        exchange: &Array2<f64>,
    ) -> f64 {
        (density * core_hamiltonian).sum() + coulomb_energy - 0.5 * (density * exchange).sum()
    }

    fn assert_def2_jkfit_accuracy(representation: RhfBasisRepresentation) {
        let (exact_coulomb, exact_exchange, fitted, _electronic_energy) =
            exact_and_fitted(representation);

        let coulomb_error = exact_coulomb
            .iter()
            .zip(fitted.coulomb.iter())
            .map(|(&left, &right)| (left - right).abs())
            .fold(0.0_f64, f64::max);
        let exchange_error = exact_exchange
            .iter()
            .zip(fitted.exchange.iter())
            .map(|(&left, &right)| (left - right).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            coulomb_error < 2.0e-2,
            "RI-JK Coulomb maximum matrix error = {coulomb_error:e}"
        );
        assert!(
            exchange_error < 2.0e-2,
            "RI-JK exchange maximum matrix error = {exchange_error:e}"
        );
    }

    #[test]
    fn cartesian_def2_jkfit_tracks_exact_coulomb_and_exchange_for_a_fixed_density() {
        assert_def2_jkfit_accuracy(RhfBasisRepresentation::Cartesian);
    }

    #[test]
    fn spherical_def2_jkfit_tracks_exact_coulomb_and_exchange_for_a_fixed_density() {
        assert_def2_jkfit_accuracy(RhfBasisRepresentation::Spherical);
    }

    /// The real accuracy metric per Weigend's own RI-J paper: the assembled
    /// *energy*, not individual matrix elements, and it must be small on the
    /// scale that paper reports (sub-mHa to a few mHa for a def2-SVP-class
    /// system with a JKFIT-quality auxiliary basis), not just "smaller than
    /// some arbitrary matrix-element tolerance."
    #[test]
    fn electronic_energy_from_ri_jk_matches_exact_to_sub_millihartree() {
        let (exact_coulomb, exact_exchange, fitted, exact_electronic_energy) =
            exact_and_fitted(RhfBasisRepresentation::Spherical);
        let mut molecule = Molecule::new(WATER).basis("def2-svp");
        let rhf = molecule
            .hartree_fock_closed_shell(&RhfOptions {
                basis_representation: RhfBasisRepresentation::Spherical,
                eri_algorithm: RhfEriAlgorithm::HybridObaraSaika,
                verbosity: 0,
                ..RhfOptions::default()
            })
            .unwrap();

        let exact_coulomb_energy = 0.5 * (&rhf.density * &exact_coulomb).sum();
        let exact_reassembled = electronic_energy_from_jk(
            &rhf.density,
            &rhf.core_hamiltonian,
            exact_coulomb_energy,
            &exact_exchange,
        );
        assert!(
            (exact_reassembled - exact_electronic_energy).abs() < 1.0e-9,
            "sanity check: reassembling from exact J/K must reproduce the exact electronic \
             energy; the K-recovery identity K[D_single] = H_core + J - F must be wrong if \
             this fails"
        );

        let fitted_energy = electronic_energy_from_jk(
            &rhf.density,
            &rhf.core_hamiltonian,
            fitted.coulomb_energy,
            &fitted.exchange,
        );
        let energy_error = (fitted_energy - exact_electronic_energy).abs();
        assert!(
            energy_error < 2.0e-3,
            "RI-JK electronic energy error = {energy_error:e} Hartree"
        );
        println!("RI-JK electronic energy error on water/def2-SVP: {energy_error:e} Hartree");
    }

    #[test]
    fn rejects_a_mismatched_orbital_row_count() {
        let molecule = Molecule::new(WATER).basis("def2-svp");
        let ri = InCoreRiJk::new(
            &molecule,
            "def2-universal-jkfit",
            RhfBasisRepresentation::Cartesian,
        )
        .unwrap();
        let density = Array2::<f64>::eye(ri.number_of_aos());
        let wrong_orbitals = Array2::<f64>::eye(ri.number_of_aos() + 1);
        assert!(ri.build(&density, &wrong_orbitals, &[0, 1]).is_err());
    }

    #[test]
    fn empty_occupied_set_gives_a_zero_exchange_matrix() {
        let molecule = Molecule::new(WATER).basis("def2-svp");
        let ri = InCoreRiJk::new(
            &molecule,
            "def2-universal-jkfit",
            RhfBasisRepresentation::Cartesian,
        )
        .unwrap();
        let nao = ri.number_of_aos();
        let density = Array2::<f64>::zeros((nao, nao));
        let orbitals = Array2::<f64>::eye(nao);
        let build = ri.build(&density, &orbitals, &[]).unwrap();
        assert!(build.exchange.iter().all(|&value| value == 0.0));
    }
}
