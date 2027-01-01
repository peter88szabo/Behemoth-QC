use crate::integrals::eri_gradient::PreparedGradientShellPair;
use crate::integrals::eri_mcmurchie::{ContractedGaussian, EriEngine, PreparedEriPair};
use crate::integrals::eri_obara_saika::{
    eri_ao_quartet_obara_saika, hybrid, n_cart, os_shell_from_normalized_ao, OsEngine, OsShell,
    PreparedOsShellPair,
};
use crate::integrals::eri_obara_saika_and_grad::EriGradientEngine;
use crate::integrals::eri_obara_saika_hybrid_gradient::{
    gradient_kernel_coverage_enabled, print_gradient_kernel_coverage,
    record_gradient_kernel_coverage, reset_gradient_kernel_coverage,
};
use crate::integrals::gaussian_operator::{
    gaussian_operator_ao_pair_recursion, gaussian_operator_ao_pair_sp,
};
use crate::integrals::kinetic::kinetic_ao_pair;
use crate::integrals::kinetic::kinetic_ao_pair_sym;
use crate::integrals::multipole::multipole_ao_pair_mcmurchie;
use crate::integrals::nuclear::nuclear_ao_pair;
use crate::integrals::nuclear_attraction_erf::{
    nuclear_attraction_erf_ao_pair, nuclear_attraction_erf_ao_pair_contracted_recursion,
    nuclear_attraction_erf_ao_pair_contracted_sp,
};
use crate::integrals::overlap::overlap_ao_pair;
use crate::molecule::Molecule;
use ndarray::{Array2, Array4};

#[path = "integrals/molecular_eri_derivative_contraction.rs"]
mod eri_derivative_contraction;
#[path = "integrals/direct_fock_digestion.rs"]
mod direct_fock_digestion;
#[path = "integrals/molecular_eri_parallel.rs"]
mod eri_parallel;
#[path = "integrals/molecular_spherical_eri.rs"]
mod spherical_eri;
#[cfg(any(feature = "openblas", feature = "intel-mkl"))]
#[path = "integrals/molecular_spherical_eri_columns.rs"]
mod spherical_eri_columns;
#[path = "integrals/molecular_one_electron.rs"]
mod one_electron;

pub(crate) use eri_derivative_contraction::CanonicalEriDerivativeDensity;
#[cfg(any(feature = "openblas", feature = "intel-mkl"))]
pub(crate) use spherical_eri_columns::SphericalEriColumns;

/// Symmetry-packed chemists-notation AO electron-repulsion integrals.
///
/// AO pairs are stored canonically with the larger AO index first. Pair pairs
/// are stored canonically as well, retaining one value for the complete
/// eightfold permutational equivalence class.
#[derive(Debug, Clone)]
pub struct PackedAoEri {
    number_of_aos: usize,
    values: Vec<f64>,
}

impl PackedAoEri {
    /// Mutable symmetry-unique storage for integral builders. Each element
    /// corresponds to a lower-triangular pair of lower-triangular AO pairs;
    /// parallel builders must partition this slice into disjoint entries.
    pub(crate) fn values_mut(&mut self) -> &mut [f64] {
        &mut self.values
    }

    /// Allocates unique AO-pair-pair ERI storage for number_of_aos AOs.
    pub fn zeros(number_of_aos: usize) -> Self {
        let number_of_pairs = number_of_aos * (number_of_aos + 1) / 2;
        Self {
            number_of_aos,
            values: vec![0.0; number_of_pairs * (number_of_pairs + 1) / 2],
        }
    }

    /// Number of atomic orbitals represented by this integral set.
    pub fn number_of_aos(&self) -> usize {
        self.number_of_aos
    }

    /// True only when this object contains no AO ERI storage.
    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    /// Returns the requested ERI using full permutational symmetry.
    #[inline]
    pub fn get(&self, mu: usize, nu: usize, lambda: usize, sigma: usize) -> f64 {
        assert!(mu < self.number_of_aos);
        assert!(nu < self.number_of_aos);
        assert!(lambda < self.number_of_aos);
        assert!(sigma < self.number_of_aos);
        self.values[packed_eri_index(mu, nu, lambda, sigma)]
    }

    /// Returns an ERI from two already-canonical AO-pair indices.
    ///
    /// Response contractions reuse the same AO pairs for many Davidson trial
    /// vectors. Accepting pair indices avoids repeating the four AO-index
    /// comparisons and triangular-index products in that innermost loop.
    #[inline(always)]
    pub(crate) fn get_pair(&self, first_pair: usize, second_pair: usize) -> f64 {
        let number_of_pairs = self.number_of_aos * (self.number_of_aos + 1) / 2;
        debug_assert!(first_pair < number_of_pairs && second_pair < number_of_pairs);
        let (larger, smaller) = if first_pair >= second_pair {
            (first_pair, second_pair)
        } else {
            (second_pair, first_pair)
        };
        // Both pair indices are bounded above by number_of_pairs, so their
        // canonical triangular offset is within the packed allocation.
        unsafe {
            *self
                .values
                .get_unchecked(larger * (larger + 1) / 2 + smaller)
        }
    }

    /// Returns one complete lower-triangular row in AO-pair space.
    ///
    /// Row pair contains the integrals whose second pair index runs from zero
    /// through pair. Exposing this layout inside the molecular integral builder
    /// permits shell blocks to be written sequentially without canonicalizing
    /// all four AO indices again for every scalar integral.
    fn pair_row_mut(&mut self, pair: usize) -> &mut [f64] {
        let number_of_pairs = self.number_of_aos * (self.number_of_aos + 1) / 2;
        debug_assert!(pair < number_of_pairs);
        let start = pair * (pair + 1) / 2;
        &mut self.values[start..start + pair + 1]
    }

    /// Returns one complete lower-triangular row in AO-pair space.
    ///
    /// The packed Fock builder already traverses canonical pair rows. Giving it
    /// direct sequential access avoids reconstructing and canonicalizing four
    /// AO indices for every integral during every SCF iteration.
    #[inline]
    pub(crate) fn pair_row(&self, pair: usize) -> &[f64] {
        let number_of_pairs = self.number_of_aos * (self.number_of_aos + 1) / 2;
        debug_assert!(pair < number_of_pairs);
        let start = pair * (pair + 1) / 2;
        &self.values[start..start + pair + 1]
    }

    /// Expands one row of the symmetric AO-pair matrix into caller storage.
    pub(crate) fn unpack_pair_row_into(&self, pair: usize, output: &mut [f64]) {
        let number_of_pairs = self.number_of_aos * (self.number_of_aos + 1) / 2;
        assert!(pair < number_of_pairs);
        assert_eq!(output.len(), number_of_pairs);
        output[..=pair].copy_from_slice(self.pair_row(pair));
        for later_pair in pair + 1..number_of_pairs {
            output[later_pair] = self.pair_row(later_pair)[pair];
        }
    }

    /// Materializes the conventional dense tensor only for compatibility.
    pub fn to_tensor(&self) -> Array4<f64> {
        let mut tensor = Array4::<f64>::zeros((
            self.number_of_aos,
            self.number_of_aos,
            self.number_of_aos,
            self.number_of_aos,
        ));
        for mu in 0..self.number_of_aos {
            for nu in 0..self.number_of_aos {
                for lambda in 0..self.number_of_aos {
                    for sigma in 0..self.number_of_aos {
                        tensor[(mu, nu, lambda, sigma)] = self.get(mu, nu, lambda, sigma);
                    }
                }
            }
        }
        tensor
    }

    /// Packs a dense tensor by retaining the canonical member of every
    /// permutational equivalence class. This is intended for compatibility
    /// conversions and assumes the supplied tensor obeys ERI symmetry.
    pub fn from_tensor(tensor: &Array4<f64>) -> Self {
        let (nao, n1, n2, n3) = tensor.dim();
        assert_eq!((n1, n2, n3), (nao, nao, nao));
        let mut packed = Self::zeros(nao);
        for mu in 0..nao {
            for nu in 0..=mu {
                let pair_ab = ao_pair_index(mu, nu);
                for lambda in 0..nao {
                    for sigma in 0..=lambda {
                        if ao_pair_index(lambda, sigma) > pair_ab {
                            continue;
                        }
                        packed.set_canonical(
                            mu,
                            nu,
                            lambda,
                            sigma,
                            tensor[(mu, nu, lambda, sigma)],
                        );
                    }
                }
            }
        }
        packed
    }

    fn set_canonical(&mut self, mu: usize, nu: usize, lambda: usize, sigma: usize, value: f64) {
        self.values[packed_eri_index(mu, nu, lambda, sigma)] = value;
    }
}

#[inline]
fn ao_pair_index(first: usize, second: usize) -> usize {
    let (larger, smaller) = if first >= second {
        (first, second)
    } else {
        (second, first)
    };
    larger * (larger + 1) / 2 + smaller
}

#[inline]
fn packed_eri_index(mu: usize, nu: usize, lambda: usize, sigma: usize) -> usize {
    let first_pair = ao_pair_index(mu, nu);
    let second_pair = ao_pair_index(lambda, sigma);
    let (larger, smaller) = if first_pair >= second_pair {
        (first_pair, second_pair)
    } else {
        (second_pair, first_pair)
    };
    larger * (larger + 1) / 2 + smaller
}
/// One molecular basis shell and the first AO it occupies in flattened order.
struct OsMolecularShell {
    first_ao: usize,
    atom_index: usize,
    shell: OsShell,
}

/// Density-weighted thresholds of the direct Fock builds, relative to the
/// integral tolerance.
///
/// What density weighting discards changes from one SCF iteration to the next
/// and accumulates over incremental builds. It then acts as noise in the energy
/// that can exceed a 1e-10 Eh convergence threshold and prolong the SCF. With
/// these factors propanal/def2-TZVP converges in as many iterations as with
/// stored integrals (HF 16, PBE 14); a primitive factor of 0.1 needed 46 and 37.
const FOCK_QUARTET_FACTOR: f64 = 0.1;
/// Primitive contributions are more numerous than quartets, hence tighter.
const FOCK_PRIMITIVE_FACTOR: f64 = 0.01;

/// Counts shell quartets rejected or evaluated by the latest molecular pass.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct OsScreeningStatistics {
    pub considered_shell_quartets: usize,
    pub schwarz_screened_shell_quartets: usize,
    pub csam_screened_shell_quartets: usize,
    pub density_screened_shell_quartets: usize,
    pub evaluated_shell_quartets: usize,
}

/// Selects the shell-quartet estimator used before primitive ERI evaluation.
///
/// Schwarz is a rigorous Coulomb-metric upper bound. CSAM augments it with
/// two-centre monopole estimates and is usually tighter for distant shell
/// pairs. CSAM is deliberately opt-in because it is an established practical
/// estimate, not a strict mathematical upper bound.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum EriShellScreening {
    /// Rigorous Cauchy-Schwarz shell-quartet bound.
    #[default]
    Schwarz,
    /// Cauchy-Schwarz with the approximate multipole distance estimator.
    Csam,
}

impl EriShellScreening {
    /// Human-readable label used in RHF diagnostics.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Schwarz => "Cauchy-Schwarz",
            Self::Csam => "CSAM distance-aware",
        }
    }
}

/// Reusable molecular data for screened Obara-Saika tensor and Fock builds.
///
/// Ordered primitive pairs and their HRR matrices are prepared once. The
/// Cauchy-Schwarz bounds are then shared by tensor construction and every SCF
/// iteration.
pub(crate) struct PreparedMolecularOsIntegrals {
    number_of_aos: usize,
    shells: Vec<OsMolecularShell>,
    prepared_ordered_pairs: Vec<PreparedOsShellPair>,
    prepared_gradient_bra_pairs: Option<Vec<PreparedGradientShellPair>>,
    prepared_gradient_ket_pairs: Option<Vec<PreparedGradientShellPair>>,
    schwarz_bounds: Vec<f64>,
    csam_factors: Vec<f64>,
    integral_tolerance: f64,
    screening: EriShellScreening,
    use_hybrid: bool,
    engine: OsEngine,
    gradient_engine: EriGradientEngine,
    shell_block: Vec<f64>,
    statistics: OsScreeningStatistics,
}

impl PreparedMolecularOsIntegrals {
    /// Build packed, normalized AO integrals in hartree for a validated
    /// radial kernel using the standard shell transformations. This private
    /// cache never escapes into a full-Coulomb gradient or Fock build.
    /// A zero tolerance disables both shell and primitive screening, as in
    /// the independent Hermite implementation. Skip the entire 1/r
    /// Schwarz-bound pass since none of those bounds would be used.
    pub(crate) fn packed_radial(
        molecule: &mut Molecule,
        spherical: bool,
        kernel: crate::integrals::range_separated::CoulombKernel,
    ) -> PackedAoEri {
        let mut prepared = Self::unbounded_cache(molecule, 0.0, true, EriShellScreening::Schwarz);
        for pair in &mut prepared.prepared_ordered_pairs {
            pair.energy_kernel = kernel;
        }
        if spherical {
            prepared.build_packed_eri_spherical()
        } else {
            prepared.build_packed_eri()
        }
    }

    fn new(molecule: &mut Molecule, integral_tolerance: f64) -> Self {
        Self::new_with_hybrid(
            molecule,
            integral_tolerance,
            false,
            EriShellScreening::Schwarz,
        )
    }

    fn new_hybrid(
        molecule: &mut Molecule,
        integral_tolerance: f64,
        screening: EriShellScreening,
    ) -> Self {
        Self::new_with_hybrid(molecule, integral_tolerance, true, screening)
    }

    /// Prepare full-Coulomb shell pairs and the requested screening bounds
    /// at the supplied integral tolerance (hartree). This path is also used
    /// for the ordinary molecular Fock and derivative engines.
    fn new_with_hybrid(
        molecule: &mut Molecule,
        integral_tolerance: f64,
        use_hybrid: bool,
        screening: EriShellScreening,
    ) -> Self {
        let mut prepared =
            Self::unbounded_cache(molecule, integral_tolerance, use_hybrid, screening);
        prepared.compute_schwarz_bounds();
        if screening == EriShellScreening::Csam {
            prepared.compute_csam_factors();
        }
        prepared
    }

    /// Prepare Gaussian products, HRR transforms and recurrence buffers
    /// without evaluating any shell quartets. A caller using a nonzero
    /// threshold must populate the bounds before returning this object.
    /// All input Gaussian centers and exponents use atomic units.
    fn unbounded_cache(
        molecule: &mut Molecule,
        integral_tolerance: f64,
        use_hybrid: bool,
        screening: EriShellScreening,
    ) -> Self {
        assert!(
            integral_tolerance.is_finite() && integral_tolerance >= 0.0,
            "OS integral tolerance must be finite and nonnegative"
        );
        molecule.flatten_atom_orbital_info_for_hamiltonian();
        let number_of_aos = molecule.ao_data_flat.len();

        let mut shells = Vec::new();
        let mut first_ao = 0usize;
        for (atom_index, atom) in molecule.atom.iter().enumerate() {
            for basis_shell in &atom.basis.shells {
                let reference_angular = basis_shell
                    .lshells
                    .first()
                    .expect("molecular basis shell contains at least one Cartesian component");
                let reference = ContractedGaussian::new(
                    &atom.coord,
                    reference_angular,
                    &basis_shell.exponents,
                    &basis_shell.coefficients,
                );
                let shell = os_shell_from_normalized_ao(reference);
                assert_eq!(basis_shell.lshells.len(), n_cart(shell.l));
                shells.push(OsMolecularShell {
                    first_ao,
                    atom_index,
                    shell,
                });
                first_ao += basis_shell.lshells.len();
            }
        }
        assert_eq!(
            first_ao, number_of_aos,
            "OS shell layout does not match flattened AOs"
        );

        // Every directed pair is retained because recurrence-cost ordering may
        // reverse a canonical shell pair without changing its physical ERIs.
        let number_of_shells = shells.len();
        let mut prepared_ordered_pairs = Vec::with_capacity(number_of_shells * number_of_shells);
        for first in 0..number_of_shells {
            for second in 0..number_of_shells {
                prepared_ordered_pairs.push(PreparedOsShellPair::from_shells(
                    &shells[first].shell,
                    &shells[second].shell,
                ));
            }
        }

        let number_of_pairs = number_of_shells * (number_of_shells + 1) / 2;
        Self {
            number_of_aos,
            shells,
            prepared_ordered_pairs,
            prepared_gradient_bra_pairs: None,
            prepared_gradient_ket_pairs: None,
            schwarz_bounds: vec![0.0; number_of_pairs],
            csam_factors: vec![1.0; number_of_pairs],
            integral_tolerance,
            screening,
            use_hybrid,
            engine: OsEngine::new(),
            gradient_engine: EriGradientEngine::new(),
            shell_block: Vec::new(),
            statistics: OsScreeningStatistics::default(),
        }
    }

    /// Returns statistics from the most recent tensor or direct Fock build.
    pub(crate) fn statistics(&self) -> OsScreeningStatistics {
        self.statistics
    }

    /// Prepares derivative-decorated primitive pairs only when requested.
    ///
    /// Energy-only calculations leave both optional arrays absent. Gradient
    /// calculations build them once and share their immutable contents across
    /// every shell quartet and every Rayon worker.
    fn ensure_gradient_ordered_pairs(&mut self) {
        if self.prepared_gradient_bra_pairs.is_some() {
            return;
        }
        self.prepared_gradient_bra_pairs = Some(
            self.prepared_ordered_pairs
                .iter()
                .map(|pair| PreparedGradientShellPair::from_energy_pair(pair, 0, 1))
                .collect(),
        );
        self.prepared_gradient_ket_pairs = Some(
            self.prepared_ordered_pairs
                .iter()
                .map(|pair| PreparedGradientShellPair::from_energy_pair(pair, 2, 3))
                .collect(),
        );
    }

    /// Builds screened, symmetry-packed AO ERIs for RHF and post-HF methods.
    pub(crate) fn build_packed_eri(&mut self) -> PackedAoEri {
        hybrid::reset_energy_kernel_coverage();
        if eri_parallel::rayon_parallelism_is_active() {
            let (integrals, statistics) = self.build_packed_eri_parallel();
            self.statistics = statistics;
            hybrid::print_energy_kernel_coverage();
            return integrals;
        }

        let mut integrals = PackedAoEri::zeros(self.number_of_aos);
        self.statistics = OsScreeningStatistics::default();

        for shell_a in 0..self.shells.len() {
            for shell_b in 0..=shell_a {
                let pair_ab = shell_pair_index(shell_a, shell_b);
                for shell_c in 0..self.shells.len() {
                    for shell_d in 0..=shell_c {
                        let pair_cd = shell_pair_index(shell_c, shell_d);
                        if pair_cd > pair_ab {
                            continue;
                        }
                        self.statistics.considered_shell_quartets += 1;

                        let (quartet_bound, csam_tighter) =
                            self.shell_quartet_bound(shell_a, shell_b, shell_c, shell_d);
                        if self.integral_tolerance > 0.0 && quartet_bound <= self.integral_tolerance
                        {
                            if csam_tighter {
                                self.statistics.csam_screened_shell_quartets += 1;
                            } else {
                                self.statistics.schwarz_screened_shell_quartets += 1;
                            }
                            continue;
                        }

                        let original_shells = [shell_a, shell_b, shell_c, shell_d];
                        let primitive_tolerance = self.primitive_tolerance(original_shells, 1.0);
                        let order = self.evaluate_quartet(original_shells, primitive_tolerance);
                        self.statistics.evaluated_shell_quartets += 1;
                        self.store_unique_block_in_packed(
                            original_shells,
                            order,
                            pair_ab,
                            pair_cd,
                            &mut integrals,
                        );
                    }
                }
            }
        }
        hybrid::print_energy_kernel_coverage();
        integrals
    }

    /// Materializes a dense tensor only for compatibility with callers that
    /// explicitly request an Array4 representation.
    pub(crate) fn build_tensor(&mut self) -> Array4<f64> {
        self.build_packed_eri().to_tensor()
    }

    /// Builds the RHF Fock matrix without constructing or scanning an AO tensor.
    pub(crate) fn build_direct_fock(
        &mut self,
        core_hamiltonian: &Array2<f64>,
        density: &Array2<f64>,
    ) -> anyhow::Result<Array2<f64>> {
        self.build_direct_fock_scaled(core_hamiltonian, density, 1.0)
    }

    /// Closed-shell direct build with a scaled exact exchange, in Hartree:
    ///
    ///   F = H + J[P] - (a/2) K[P],
    ///
    /// where `density` is the spin-summed AO density P and `exchange_fraction`
    /// is the dimensionless a: 1 for Hartree-Fock, 0.25 for PBE0, 0 for a pure
    /// functional. The map is linear in P for fixed a, as incremental builds
    /// require. The density screening weights exchange blocks by |a|, so a pure
    /// Coulomb build skips quartets that only matter for exchange. `density`
    /// and the result are in the Cartesian AO basis of the prepared shells.
    pub(crate) fn build_direct_fock_scaled(
        &mut self,
        core_hamiltonian: &Array2<f64>,
        density: &Array2<f64>,
        exchange_fraction: f64,
    ) -> anyhow::Result<Array2<f64>> {
        let nao = self.number_of_aos;
        if core_hamiltonian.dim() != (nao, nao) || density.dim() != (nao, nao) {
            anyhow::bail!("direct OS Fock matrices do not match the AO dimension");
        }

        let mut fock = core_hamiltonian.clone();
        self.statistics = OsScreeningStatistics::default();
        // Compute shell-pair density maxima once per SCF cycle. Reusing this
        // table avoids rescanning six AO blocks for every shell quartet.
        let density_bounds = self.density_shell_pair_maxima(density);

        if eri_parallel::rayon_parallelism_is_active() {
            let (parallel_fock, statistics) =
                self.build_direct_fock_parallel(core_hamiltonian, density, &density_bounds, exchange_fraction);
            self.statistics = statistics;
            return Ok(parallel_fock);
        }

        for shell_a in 0..self.shells.len() {
            for shell_b in 0..=shell_a {
                let pair_ab = shell_pair_index(shell_a, shell_b);
                for shell_c in 0..self.shells.len() {
                    for shell_d in 0..=shell_c {
                        let pair_cd = shell_pair_index(shell_c, shell_d);
                        if pair_cd > pair_ab {
                            continue;
                        }
                        self.statistics.considered_shell_quartets += 1;

                        let original_shells = [shell_a, shell_b, shell_c, shell_d];
                        let (quartet_bound, csam_tighter) =
                            self.shell_quartet_bound(shell_a, shell_b, shell_c, shell_d);
                        if self.integral_tolerance > 0.0 && quartet_bound <= self.integral_tolerance
                        {
                            if csam_tighter {
                                self.statistics.csam_screened_shell_quartets += 1;
                            } else {
                                self.statistics.schwarz_screened_shell_quartets += 1;
                            }
                            continue;
                        }

                        let density_bound =
                            self.quartet_density_bound_scaled(original_shells, &density_bounds, exchange_fraction);
                        if density_bound == 0.0
                            || (self.integral_tolerance > 0.0
                                && quartet_bound * density_bound <= self.fock_tolerance())
                        {
                            self.statistics.density_screened_shell_quartets += 1;
                            continue;
                        }

                        let primitive_tolerance =
                            self.fock_primitive_tolerance(original_shells, density_bound);
                        let order = self.evaluate_quartet(original_shells, primitive_tolerance);
                        self.statistics.evaluated_shell_quartets += 1;
                        self.accumulate_unique_block_in_fock(
                            original_shells,
                            order,
                            pair_ab,
                            pair_cd,
                            density,
                            exchange_fraction,
                            &mut fock,
                        );
                    }
                }
            }
        }

        // The update equations are symmetry complete. Averaging removes only
        // roundoff-level differences caused by a different accumulation order.
        for row in 0..nao {
            for column in 0..row {
                let value = 0.5 * (fock[(row, column)] + fock[(column, row)]);
                fock[(row, column)] = value;
                fock[(column, row)] = value;
            }
        }
        Ok(fock)
    }

    /// Builds both spin Focks directly from screened shell quartets.
    ///
    /// This is the memory-bounded Pople--Nesbet counterpart to
    /// build_direct_fock. It keeps only worker-local Fock matrices, never a
    /// four-index AO tensor. Coulomb updates use P alpha + P beta, while the
    /// exchange updates use their individual one-spin density matrices.
    pub(crate) fn build_direct_open_shell_focks(
        &mut self,
        core_hamiltonian: &Array2<f64>,
        alpha_density: &Array2<f64>,
        beta_density: &Array2<f64>,
    ) -> anyhow::Result<(Array2<f64>, Array2<f64>)> {
        self.build_direct_open_shell_focks_scaled(core_hamiltonian, alpha_density, beta_density, 1.0)
    }

    /// Spin-resolved direct build with a scaled exact exchange, in Hartree:
    ///
    ///   F_s = H + J[P_alpha + P_beta] - a K[P_s],   s = alpha, beta.
    ///
    /// The densities are one-spin AO densities, so there is no factor of one
    /// half on K. See [`Self::build_direct_fock_scaled`] for
    /// `exchange_fraction` (a), its screening and the AO representation.
    pub(crate) fn build_direct_open_shell_focks_scaled(
        &mut self,
        core_hamiltonian: &Array2<f64>,
        alpha_density: &Array2<f64>,
        beta_density: &Array2<f64>,
        exchange_fraction: f64,
    ) -> anyhow::Result<(Array2<f64>, Array2<f64>)> {
        let nao = self.number_of_aos;
        if core_hamiltonian.dim() != (nao, nao)
            || alpha_density.dim() != (nao, nao)
            || beta_density.dim() != (nao, nao)
        {
            anyhow::bail!("direct open-shell Fock matrices do not match the AO dimension");
        }
        let total_density = alpha_density + beta_density;
        let density_bounds =
            self.open_shell_density_shell_pair_maxima(alpha_density, beta_density, &total_density);
        self.statistics = OsScreeningStatistics::default();

        if eri_parallel::rayon_parallelism_is_active() {
            let (focks, statistics) = self.build_direct_open_shell_focks_parallel(
                core_hamiltonian,
                alpha_density,
                beta_density,
                &total_density,
                &density_bounds,
                exchange_fraction,
            );
            self.statistics = statistics;
            return Ok(focks);
        }

        let mut alpha_fock = core_hamiltonian.clone();
        let mut beta_fock = core_hamiltonian.clone();
        for shell_a in 0..self.shells.len() {
            for shell_b in 0..=shell_a {
                let pair_ab = shell_pair_index(shell_a, shell_b);
                for shell_c in 0..self.shells.len() {
                    for shell_d in 0..=shell_c {
                        let pair_cd = shell_pair_index(shell_c, shell_d);
                        if pair_cd > pair_ab {
                            continue;
                        }
                        self.statistics.considered_shell_quartets += 1;
                        let original = [shell_a, shell_b, shell_c, shell_d];
                        let (bound, csam_tighter) =
                            self.shell_quartet_bound(shell_a, shell_b, shell_c, shell_d);
                        if self.integral_tolerance > 0.0 && bound <= self.integral_tolerance {
                            if csam_tighter {
                                self.statistics.csam_screened_shell_quartets += 1;
                            } else {
                                self.statistics.schwarz_screened_shell_quartets += 1;
                            }
                            continue;
                        }
                        let density_bound = self.quartet_density_bound_scaled(original, &density_bounds, exchange_fraction);
                        if density_bound == 0.0
                            || (self.integral_tolerance > 0.0
                                && bound * density_bound <= self.fock_tolerance())
                        {
                            self.statistics.density_screened_shell_quartets += 1;
                            continue;
                        }
                        let order = self.evaluate_quartet(
                            original,
                            self.fock_primitive_tolerance(original, density_bound),
                        );
                        self.statistics.evaluated_shell_quartets += 1;
                        self.for_each_unique_ao_quartet(
                            original,
                            order,
                            pair_ab,
                            pair_cd,
                            |mu, nu, lambda, sigma, value| {
                                accumulate_open_shell_fock_quartet(
                                    &mut alpha_fock,
                                    &mut beta_fock,
                                    alpha_density,
                                    beta_density,
                                    &total_density,
                                    mu,
                                    nu,
                                    lambda,
                                    sigma,
                                    value,
                                    exchange_fraction,
                                );
                            },
                        );
                    }
                }
            }
        }
        symmetrize_direct_fock(&mut alpha_fock);
        symmetrize_direct_fock(&mut beta_fock);
        Ok((alpha_fock, beta_fock))
    }

    /// Contracts analytical ERI derivatives directly into the RHF gradient.
    ///
    /// Only symmetry-unique shell and AO quartets are evaluated. Each fused
    /// value-and-derivative block is consumed immediately, so this path never
    /// allocates a four-index derivative tensor. The density coefficient is
    /// the exact derivative of the closed-shell Coulomb-exchange energy with
    /// respect to one canonical ERI.
    pub(crate) fn build_direct_two_electron_gradient(
        &mut self,
        density: &Array2<f64>,
        number_of_atoms: usize,
    ) -> anyhow::Result<Vec<[f64; 3]>> {
        let nao = self.number_of_aos;
        if density.dim() != (nao, nao) {
            anyhow::bail!("RHF ERI-gradient density does not match the AO dimension");
        }

        let mut gradient = vec![[0.0; 3]; number_of_atoms];
        self.statistics = OsScreeningStatistics::default();
        self.ensure_gradient_ordered_pairs();
        reset_gradient_kernel_coverage();
        let density_bounds = self.density_shell_pair_maxima(density);

        if eri_parallel::rayon_parallelism_is_active() {
            let (parallel_gradient, statistics) = self.build_direct_two_electron_gradient_parallel(
                density,
                number_of_atoms,
                &density_bounds,
            );
            self.statistics = statistics;
            print_gradient_kernel_coverage();
            return Ok(parallel_gradient);
        }

        for shell_a in 0..self.shells.len() {
            for shell_b in 0..=shell_a {
                let pair_ab = shell_pair_index(shell_a, shell_b);
                for shell_c in 0..self.shells.len() {
                    for shell_d in 0..=shell_c {
                        let pair_cd = shell_pair_index(shell_c, shell_d);
                        if pair_cd > pair_ab {
                            continue;
                        }
                        self.statistics.considered_shell_quartets += 1;

                        let original_shells = [shell_a, shell_b, shell_c, shell_d];
                        let (quartet_bound, csam_tighter) =
                            self.shell_quartet_bound(shell_a, shell_b, shell_c, shell_d);
                        if self.integral_tolerance > 0.0 && quartet_bound <= self.integral_tolerance
                        {
                            if csam_tighter {
                                self.statistics.csam_screened_shell_quartets += 1;
                            } else {
                                self.statistics.schwarz_screened_shell_quartets += 1;
                            }
                            continue;
                        }

                        // Bound the exact closed-shell Coulomb-exchange
                        // coefficient with the three products of shell-pair
                        // density maxima which actually occur in it.
                        let density_bound = self
                            .two_electron_gradient_density_bound(original_shells, &density_bounds);
                        if density_bound == 0.0
                            || (self.integral_tolerance > 0.0
                                && quartet_bound * density_bound <= self.integral_tolerance)
                        {
                            self.statistics.density_screened_shell_quartets += 1;
                            continue;
                        }

                        // The derivative kernel uses the same primitive-pair
                        // ordering as the energy engine. A tighter threshold is
                        // used here because coordinate derivatives may be
                        // larger than their parent integral.
                        let primitive_tolerance =
                            0.1 * self.primitive_tolerance(original_shells, density_bound);
                        let order =
                            self.evaluate_gradient_quartet(original_shells, primitive_tolerance);
                        self.record_gradient_kernel(original_shells, order);
                        self.statistics.evaluated_shell_quartets += 1;
                        self.accumulate_unique_block_in_two_electron_gradient(
                            original_shells,
                            order,
                            pair_ab,
                            pair_cd,
                            density,
                            &mut gradient,
                        );
                    }
                }
            }
        }
        print_gradient_kernel_coverage();
        Ok(gradient)
    }

    /// Records the selected derivative kernel and its primitive workload when
    /// the optional coverage diagnostic is enabled.
    fn record_gradient_kernel(&self, original_shells: [usize; 4], order: [usize; 4]) {
        if !gradient_kernel_coverage_enabled() {
            return;
        }
        let evaluated_shells = order.map(|position| original_shells[position]);
        let angular = evaluated_shells.map(|shell| self.shells[shell].shell.l);
        let shell_count = self.shells.len();
        let bra_pair = evaluated_shells[0] * shell_count + evaluated_shells[1];
        let ket_pair = evaluated_shells[2] * shell_count + evaluated_shells[3];
        let bra_pairs = self
            .prepared_gradient_bra_pairs
            .as_ref()
            .expect("gradient bra pairs are prepared");
        let ket_pairs = self
            .prepared_gradient_ket_pairs
            .as_ref()
            .expect("gradient ket pairs are prepared");
        let primitive_quartets =
            bra_pairs[bra_pair].primitive_pairs.len() * ket_pairs[ket_pair].primitive_pairs.len();
        record_gradient_kernel_coverage(angular, self.use_hybrid, primitive_quartets);
    }

    /// Evaluates one shell quartet with the derivative engine in the same
    /// recurrence-cost order used by the scalar hybrid integral builder.
    fn evaluate_gradient_quartet(
        &mut self,
        original_shells: [usize; 4],
        primitive_tolerance: f64,
    ) -> [usize; 4] {
        let order = self.recurrence_order(original_shells);
        let evaluated_shells = [
            original_shells[order[0]],
            original_shells[order[1]],
            original_shells[order[2]],
            original_shells[order[3]],
        ];
        let [a_index, b_index, c_index, d_index] = evaluated_shells;
        let number_of_shells = self.shells.len();
        let bra_pair = a_index * number_of_shells + b_index;
        let ket_pair = c_index * number_of_shells + d_index;
        let a = &self.shells[a_index].shell;
        let b = &self.shells[b_index].shell;
        let c = &self.shells[c_index].shell;
        let d = &self.shells[d_index].shell;

        let gradient_bra_pairs = self
            .prepared_gradient_bra_pairs
            .as_ref()
            .expect("gradient bra pairs are prepared");
        let gradient_ket_pairs = self
            .prepared_gradient_ket_pairs
            .as_ref()
            .expect("gradient ket pairs are prepared");
        self.gradient_engine.evaluate_prepared_gradient_jets(
            a,
            b,
            c,
            d,
            &gradient_bra_pairs[bra_pair],
            &gradient_ket_pairs[ket_pair],
            primitive_tolerance,
            self.use_hybrid,
        );
        order
    }

    /// Applies density weights and maps derivative centres back to atoms.
    #[allow(clippy::too_many_arguments)]
    fn accumulate_unique_block_in_two_electron_gradient(
        &self,
        original_shells: [usize; 4],
        order: [usize; 4],
        pair_ab: usize,
        pair_cd: usize,
        density: &Array2<f64>,
        gradient: &mut [[f64; 3]],
    ) {
        let [shell_a, shell_b, shell_c, shell_d] = original_shells;
        let dimensions = [
            n_cart(self.shells[shell_a].shell.l),
            n_cart(self.shells[shell_b].shell.l),
            n_cart(self.shells[shell_c].shell.l),
            n_cart(self.shells[shell_d].shell.l),
        ];
        let evaluated_dimensions = [
            dimensions[order[0]],
            dimensions[order[1]],
            dimensions[order[2]],
            dimensions[order[3]],
        ];
        let evaluated_strides = [
            evaluated_dimensions[1] * evaluated_dimensions[2] * evaluated_dimensions[3],
            evaluated_dimensions[2] * evaluated_dimensions[3],
            evaluated_dimensions[3],
            1,
        ];
        let mut original_strides = [0usize; 4];
        for evaluated_position in 0..4 {
            original_strides[order[evaluated_position]] = evaluated_strides[evaluated_position];
        }
        let block_length = evaluated_dimensions.iter().product();
        let block = self.gradient_engine.current_jets(block_length);
        let evaluated_atoms =
            order.map(|position| self.shells[original_shells[position]].atom_index);

        let first_aos = [
            self.shells[shell_a].first_ao,
            self.shells[shell_b].first_ao,
            self.shells[shell_c].first_ao,
            self.shells[shell_d].first_ao,
        ];
        for ia in 0..dimensions[0] {
            for ib in 0..dimensions[1] {
                if shell_a == shell_b && ib > ia {
                    continue;
                }
                let mu = first_aos[0] + ia;
                let nu = first_aos[1] + ib;
                let ao_pair_ab = shell_pair_index(mu, nu);
                let outer_offset = ia * original_strides[0] + ib * original_strides[1];

                for ic in 0..dimensions[2] {
                    let lambda = first_aos[2] + ic;
                    let inner_offset = outer_offset + ic * original_strides[2];
                    for id in 0..dimensions[3] {
                        if shell_c == shell_d && id > ic {
                            continue;
                        }
                        let sigma = first_aos[3] + id;
                        let ao_pair_cd = shell_pair_index(lambda, sigma);
                        if pair_ab == pair_cd && ao_pair_cd > ao_pair_ab {
                            continue;
                        }

                        let coefficient =
                            canonical_rhf_eri_energy_coefficient(density, mu, nu, lambda, sigma);
                        if coefficient == 0.0 {
                            continue;
                        }
                        let block_index = inner_offset + id * original_strides[3];
                        let integral = block[block_index];

                        for center in 0..3 {
                            let atom = evaluated_atoms[center];
                            for axis in 0..3 {
                                gradient[atom][axis] +=
                                    coefficient * integral.derivative[3 * center + axis];
                            }
                        }
                        let atom = evaluated_atoms[3];
                        for axis in 0..3 {
                            let derivative = -integral.derivative[axis]
                                - integral.derivative[3 + axis]
                                - integral.derivative[6 + axis];
                            gradient[atom][axis] += coefficient * derivative;
                        }
                    }
                }
            }
        }
    }
    fn compute_schwarz_bounds(&mut self) {
        if eri_parallel::rayon_parallelism_is_active() {
            self.schwarz_bounds = self.compute_schwarz_bounds_parallel();
            return;
        }

        for shell_a in 0..self.shells.len() {
            for shell_b in 0..=shell_a {
                let original_shells = [shell_a, shell_b, shell_a, shell_b];
                let order = self.evaluate_quartet(original_shells, 0.0);
                let na = n_cart(self.shells[shell_a].shell.l);
                let nb = n_cart(self.shells[shell_b].shell.l);
                let mut maximum = 0.0_f64;
                for ia in 0..na {
                    for ib in 0..nb {
                        let value = self
                            .block_value_with_shells(original_shells, [ia, ib, ia, ib], order)
                            .abs();
                        maximum = maximum.max(value);
                    }
                }
                self.schwarz_bounds[shell_pair_index(shell_a, shell_b)] = maximum.sqrt();
            }
        }
    }

    /// Precomputes the CSAM two-centre attenuation matrix.
    ///
    /// The factor T_ac is the shell maximum of sqrt((aa|cc)) divided by
    /// sqrt(Q_aa Q_cc). The construction is symmetric and clamped to one so
    /// CSAM can only tighten, never loosen, the ordinary Schwarz estimate.
    fn compute_csam_factors(&mut self) {
        if eri_parallel::rayon_parallelism_is_active() {
            self.csam_factors = self.compute_csam_factors_parallel();
            return;
        }

        let shell_count = self.shells.len();
        for shell_a in 0..shell_count {
            let q_aa = self.schwarz_bounds[shell_pair_index(shell_a, shell_a)];
            for shell_c in 0..=shell_a {
                let q_cc = self.schwarz_bounds[shell_pair_index(shell_c, shell_c)];
                let denominator = (q_aa * q_cc).sqrt();
                let factor = if denominator == 0.0 {
                    0.0
                } else {
                    let original_shells = [shell_a, shell_a, shell_c, shell_c];
                    let order = self.evaluate_quartet(original_shells, 0.0);
                    let na = n_cart(self.shells[shell_a].shell.l);
                    let nc = n_cart(self.shells[shell_c].shell.l);
                    let mut maximum = 0.0_f64;
                    for ia in 0..na {
                        for ic in 0..nc {
                            maximum = maximum.max(
                                self.block_value_with_shells(
                                    original_shells,
                                    [ia, ia, ic, ic],
                                    order,
                                )
                                .abs(),
                            );
                        }
                    }
                    (maximum.sqrt() / denominator).min(1.0)
                };
                let pair = shell_pair_index(shell_a, shell_c);
                self.csam_factors[pair] = factor;
            }
        }
    }

    /// Returns the selected shell-quartet estimate and whether CSAM tightened
    /// the ordinary Schwarz bound for this quartet.
    #[inline]
    fn shell_quartet_bound(
        &self,
        shell_a: usize,
        shell_b: usize,
        shell_c: usize,
        shell_d: usize,
    ) -> (f64, bool) {
        let pair_ab = shell_pair_index(shell_a, shell_b);
        let pair_cd = shell_pair_index(shell_c, shell_d);
        let schwarz = self.schwarz_bounds[pair_ab] * self.schwarz_bounds[pair_cd];
        if self.screening != EriShellScreening::Csam {
            return (schwarz, false);
        }

        let t_ac = self.csam_factors[shell_pair_index(shell_a, shell_c)];
        let t_bd = self.csam_factors[shell_pair_index(shell_b, shell_d)];
        let t_ad = self.csam_factors[shell_pair_index(shell_a, shell_d)];
        let t_bc = self.csam_factors[shell_pair_index(shell_b, shell_c)];
        let csam = schwarz * (t_ac * t_bd).max(t_ad * t_bc);
        (csam.min(schwarz), csam < schwarz)
    }

    /// Evaluates a shell quartet in an angular-momentum-oriented order.
    ///
    /// The higher-angular-momentum shell is placed first within each pair, and
    /// the pair with greater total angular momentum is placed on the bra. This
    /// changes recurrence cost while the original canonical ordering remains
    /// available for symmetry-unique tensor and Fock traversal.
    fn evaluate_quartet(
        &mut self,
        original_shells: [usize; 4],
        primitive_tolerance: f64,
    ) -> [usize; 4] {
        let order = self.recurrence_order(original_shells);
        let evaluated_shells = [
            original_shells[order[0]],
            original_shells[order[1]],
            original_shells[order[2]],
            original_shells[order[3]],
        ];
        let [a_index, b_index, c_index, d_index] = evaluated_shells;
        let a = &self.shells[a_index].shell;
        let b = &self.shells[b_index].shell;
        let c = &self.shells[c_index].shell;
        let d = &self.shells[d_index].shell;
        let block_length = n_cart(a.l) * n_cart(b.l) * n_cart(c.l) * n_cart(d.l);
        if self.shell_block.len() < block_length {
            self.shell_block.resize(block_length, 0.0);
        }

        let number_of_shells = self.shells.len();
        let bra_pair = a_index * number_of_shells + b_index;
        let ket_pair = c_index * number_of_shells + d_index;
        let angular = [a.l, b.l, c.l, d.l];
        let coverage_start = hybrid::energy_kernel_coverage_enabled().then(std::time::Instant::now);
        let handled_by_hybrid = self.use_hybrid
            && hybrid::try_eri_shell_block_prepared_screened(
                a,
                b,
                c,
                d,
                &self.prepared_ordered_pairs[bra_pair],
                &self.prepared_ordered_pairs[ket_pair],
                primitive_tolerance,
                &mut self.shell_block[..block_length],
            );
        if !handled_by_hybrid {
            self.engine.eri_shell_block_prepared_screened(
                a,
                b,
                c,
                d,
                &self.prepared_ordered_pairs[bra_pair],
                &self.prepared_ordered_pairs[ket_pair],
                primitive_tolerance,
                &mut self.shell_block[..block_length],
            );
        }
        if let Some(start) = coverage_start {
            let elapsed = start.elapsed().as_nanos().min(u64::MAX as u128) as u64;
            let primitive_quartets = self.prepared_ordered_pairs[bra_pair].primitive_pair_count()
                * self.prepared_ordered_pairs[ket_pair].primitive_pair_count();
            hybrid::record_energy_kernel_measurement(angular, primitive_quartets, elapsed);
        }
        order
    }

    fn recurrence_order(&self, original_shells: [usize; 4]) -> [usize; 4] {
        let mut bra = [0usize, 1usize];
        let mut ket = [2usize, 3usize];
        if self.shells[original_shells[bra[1]]].shell.l
            > self.shells[original_shells[bra[0]]].shell.l
        {
            bra.swap(0, 1);
        }
        if self.shells[original_shells[ket[1]]].shell.l
            > self.shells[original_shells[ket[0]]].shell.l
        {
            ket.swap(0, 1);
        }

        let bra_l = self.shells[original_shells[bra[0]]].shell.l
            + self.shells[original_shells[bra[1]]].shell.l;
        let ket_l = self.shells[original_shells[ket[0]]].shell.l
            + self.shells[original_shells[ket[1]]].shell.l;
        // Equal-total pairs use their descending shell angular momenta as a
        // deterministic tie-break. This maps symmetry-equivalent shell classes
        // onto one hybrid kernel orientation and avoids duplicate variants.
        let bra_signature = (
            bra_l,
            self.shells[original_shells[bra[0]]].shell.l,
            self.shells[original_shells[bra[1]]].shell.l,
        );
        let ket_signature = (
            ket_l,
            self.shells[original_shells[ket[0]]].shell.l,
            self.shells[original_shells[ket[1]]].shell.l,
        );
        if ket_signature > bra_signature {
            [ket[0], ket[1], bra[0], bra[1]]
        } else {
            [bra[0], bra[1], ket[0], ket[1]]
        }
    }

    fn primitive_tolerance(&self, original_shells: [usize; 4], density_bound: f64) -> f64 {
        if self.integral_tolerance == 0.0 {
            return 0.0;
        }
        let order = self.recurrence_order(original_shells);
        let number_of_shells = self.shells.len();
        let bra_pair = original_shells[order[0]] * number_of_shells + original_shells[order[1]];
        let ket_pair = original_shells[order[2]] * number_of_shells + original_shells[order[3]];
        let primitive_quartets = self.prepared_ordered_pairs[bra_pair].primitive_pair_count()
            * self.prepared_ordered_pairs[ket_pair].primitive_pair_count();

        // Never loosen the primitive threshold when density elements are below
        // one. For large density blocks, tighten it in proportion to their size.
        self.integral_tolerance / density_bound.max(1.0) / primitive_quartets.max(1) as f64
    }

    /// Shell-quartet threshold (Hartree) on (integral bound) x (density bound)
    /// in Fock builds; see [`FOCK_QUARTET_FACTOR`].
    fn fock_tolerance(&self) -> f64 {
        FOCK_QUARTET_FACTOR * self.integral_tolerance
    }

    /// Primitive threshold for a Fock build, where every integral is multiplied
    /// by a density element no larger than `density_bound`.
    ///
    /// The neglected part of a Fock element is the integral error times that
    /// element, so small density differences admit a looser integral threshold
    /// at the same Fock error; see [`FOCK_PRIMITIVE_FACTOR`]. Unlike
    /// [`Self::primitive_tolerance`] this is not meant for stored integrals or
    /// gradients.
    fn fock_primitive_tolerance(&self, original_shells: [usize; 4], density_bound: f64) -> f64 {
        let strict = self.primitive_tolerance(original_shells, density_bound);
        if density_bound > 0.0 {
            strict * FOCK_PRIMITIVE_FACTOR * density_bound.max(1.0) / density_bound
        } else {
            strict
        }
    }

    fn block_value_with_shells(
        &self,
        original_shells: [usize; 4],
        original_components: [usize; 4],
        order: [usize; 4],
    ) -> f64 {
        let evaluated_shells = [
            original_shells[order[0]],
            original_shells[order[1]],
            original_shells[order[2]],
            original_shells[order[3]],
        ];
        let evaluated_components = [
            original_components[order[0]],
            original_components[order[1]],
            original_components[order[2]],
            original_components[order[3]],
        ];
        let nb = n_cart(self.shells[evaluated_shells[1]].shell.l);
        let nc = n_cart(self.shells[evaluated_shells[2]].shell.l);
        let nd = n_cart(self.shells[evaluated_shells[3]].shell.l);
        self.shell_block[(evaluated_components[0] * nb + evaluated_components[1]) * (nc * nd)
            + evaluated_components[2] * nd
            + evaluated_components[3]]
    }

    fn store_unique_block_in_packed(
        &self,
        original_shells: [usize; 4],
        order: [usize; 4],
        pair_ab: usize,
        pair_cd: usize,
        integrals: &mut PackedAoEri,
    ) {
        let [shell_a, shell_b, shell_c, shell_d] = original_shells;
        let na = n_cart(self.shells[shell_a].shell.l);
        let nb = n_cart(self.shells[shell_b].shell.l);
        let nc = n_cart(self.shells[shell_c].shell.l);
        let nd = n_cart(self.shells[shell_d].shell.l);

        // The recurrence-cost ordering can permute the four original shells.
        // Convert that permutation into four fixed flat-buffer strides once per
        // shell quartet instead of reconstructing arrays for every AO integral.
        let evaluated_shells = [
            original_shells[order[0]],
            original_shells[order[1]],
            original_shells[order[2]],
            original_shells[order[3]],
        ];
        let evaluated_dimensions = [
            n_cart(self.shells[evaluated_shells[0]].shell.l),
            n_cart(self.shells[evaluated_shells[1]].shell.l),
            n_cart(self.shells[evaluated_shells[2]].shell.l),
            n_cart(self.shells[evaluated_shells[3]].shell.l),
        ];
        let evaluated_strides = [
            evaluated_dimensions[1] * evaluated_dimensions[2] * evaluated_dimensions[3],
            evaluated_dimensions[2] * evaluated_dimensions[3],
            evaluated_dimensions[3],
            1,
        ];
        let mut original_strides = [0usize; 4];
        for evaluated_position in 0..4 {
            original_strides[order[evaluated_position]] = evaluated_strides[evaluated_position];
        }

        for ia in 0..na {
            for ib in 0..nb {
                if shell_a == shell_b && ib > ia {
                    continue;
                }

                let mu = self.shells[shell_a].first_ao + ia;
                let nu = self.shells[shell_b].first_ao + ib;
                let ao_pair_ab = shell_pair_index(mu, nu);
                let outer_offset = ia * original_strides[0] + ib * original_strides[1];

                for ic in 0..nc {
                    let lambda = self.shells[shell_c].first_ao + ic;
                    let inner_offset = outer_offset + ic * original_strides[2];
                    for id in 0..nd {
                        if shell_c == shell_d && id > ic {
                            continue;
                        }

                        let sigma = self.shells[shell_d].first_ao + id;
                        let ao_pair_cd = shell_pair_index(lambda, sigma);
                        if pair_ab == pair_cd && ao_pair_cd > ao_pair_ab {
                            continue;
                        }

                        let block_index = inner_offset + id * original_strides[3];
                        let value = self.shell_block[block_index];
                        if ao_pair_ab >= ao_pair_cd {
                            integrals.pair_row_mut(ao_pair_ab)[ao_pair_cd] = value;
                        } else {
                            // Shell-pair ordering and AO-pair ordering differ at
                            // block boundaries. Keep the exceptional crossover
                            // canonical without reconstructing four AO indices.
                            integrals.pair_row_mut(ao_pair_cd)[ao_pair_ab] = value;
                        }
                    }
                }
            }
        }
    }

    fn accumulate_unique_block_in_fock(
        &self,
        original_shells: [usize; 4],
        order: [usize; 4],
        pair_ab: usize,
        pair_cd: usize,
        density: &Array2<f64>,
        exchange_fraction: f64,
        fock: &mut Array2<f64>,
    ) {
        self.for_each_unique_ao_quartet(
            original_shells,
            order,
            pair_ab,
            pair_cd,
            |mu, nu, lambda, sigma, value| {
                // One canonical ERI contributes to six Fock locations. The
                // equality factors account for collapsed pair and pair-pair
                // permutations. This is the integral-direct RHF assembly used
                // by mature conventional SCF implementations.
                let mut weighted = value;
                if mu == nu {
                    weighted *= 0.5;
                }
                if lambda == sigma {
                    weighted *= 0.5;
                }
                if mu == lambda && nu == sigma {
                    weighted *= 0.5;
                }

                if exchange_fraction != 0.0 {
                    let exchange = exchange_fraction * weighted;
                    fock[(mu, lambda)] -= density[(nu, sigma)] * exchange;
                    fock[(nu, sigma)] -= density[(mu, lambda)] * exchange;

                    fock[(mu, sigma)] -= density[(nu, lambda)] * exchange;
                    fock[(nu, lambda)] -= density[(mu, sigma)] * exchange;
                }

                let coulomb_weighted = 4.0 * weighted;
                fock[(mu, nu)] += density[(lambda, sigma)] * coulomb_weighted;
                fock[(lambda, sigma)] += density[(mu, nu)] * coulomb_weighted;
            },
        );
    }
    fn for_each_unique_ao_quartet<F>(
        &self,
        original_shells: [usize; 4],
        order: [usize; 4],
        pair_ab: usize,
        pair_cd: usize,
        mut consume: F,
    ) where
        F: FnMut(usize, usize, usize, usize, f64),
    {
        let [shell_a, shell_b, shell_c, shell_d] = original_shells;
        let na = n_cart(self.shells[shell_a].shell.l);
        let nb = n_cart(self.shells[shell_b].shell.l);
        let nc = n_cart(self.shells[shell_c].shell.l);
        let nd = n_cart(self.shells[shell_d].shell.l);
        for ia in 0..na {
            for ib in 0..nb {
                if shell_a == shell_b && ib > ia {
                    continue;
                }
                let mu = self.shells[shell_a].first_ao + ia;
                let nu = self.shells[shell_b].first_ao + ib;
                let ao_pair_ab = shell_pair_index(mu, nu);
                for ic in 0..nc {
                    for id in 0..nd {
                        if shell_c == shell_d && id > ic {
                            continue;
                        }
                        let lambda = self.shells[shell_c].first_ao + ic;
                        let sigma = self.shells[shell_d].first_ao + id;
                        let ao_pair_cd = shell_pair_index(lambda, sigma);
                        if pair_ab == pair_cd && ao_pair_cd > ao_pair_ab {
                            continue;
                        }
                        let value =
                            self.block_value_with_shells(original_shells, [ia, ib, ic, id], order);
                        consume(mu, nu, lambda, sigma, value);
                    }
                }
            }
        }
    }

    /// Bounds the exact pure-Coulomb derivative coefficient `4 P_ab P_cd`
    /// with shell-pair density maxima. Canonical equality factors never exceed
    /// one, so omitting them keeps this bound rigorous.
    fn coulomb_gradient_density_bound(
        &self,
        original_shells: [usize; 4],
        density_bounds: &[f64],
    ) -> f64 {
        self.restricted_gradient_density_bound(original_shells, density_bounds, 0.0)
    }

    /// Bounds a restricted Coulomb plus scaled exact-exchange derivative
    /// coefficient using the shell-pair density maxima that occur in it.
    fn restricted_gradient_density_bound(
        &self,
        original_shells: [usize; 4],
        density_bounds: &[f64],
        exact_exchange_fraction: f64,
    ) -> f64 {
        let [a, b, c, d] = original_shells;
        let shell_count = self.shells.len();
        let bound = |first, second| density_bounds[first * shell_count + second];
        4.0 * bound(a, b) * bound(c, d)
            + exact_exchange_fraction * (bound(a, c) * bound(b, d) + bound(a, d) * bound(b, c))
    }

    /// Bounds the closed-shell ERI energy coefficient for one shell quartet.
    ///
    /// The exact coefficient contains one Coulomb density product and two
    /// exchange products. Retaining those products separately is substantially
    /// tighter than squaring one maximum across all six shell pairs.
    fn two_electron_gradient_density_bound(
        &self,
        original_shells: [usize; 4],
        density_bounds: &[f64],
    ) -> f64 {
        self.restricted_gradient_density_bound(original_shells, density_bounds, 1.0)
    }
    fn quartet_density_bound(&self, original_shells: [usize; 4], density_bounds: &[f64]) -> f64 {
        self.quartet_density_bound_scaled(original_shells, density_bounds, 1.0)
    }

    /// Largest density element a quartet meets in F = J - a K/2. Coulomb
    /// blocks have weight one and exchange blocks |a|/2, the relative weights
    /// of the two updates. `exchange_fraction` is the dimensionless a.
    fn quartet_density_bound_scaled(
        &self,
        original_shells: [usize; 4],
        density_bounds: &[f64],
        exchange_fraction: f64,
    ) -> f64 {
        let exchange = 0.5 * exchange_fraction.abs();
        let [a, b, c, d] = original_shells;
        let shell_count = self.shells.len();
        let bound = |first, second| density_bounds[first * shell_count + second];
        bound(a, b)
            .max(bound(c, d))
            .max(exchange * bound(a, c))
            .max(exchange * bound(a, d))
            .max(exchange * bound(b, c))
            .max(exchange * bound(b, d))
    }

    fn density_shell_pair_maxima(&self, density: &Array2<f64>) -> Vec<f64> {
        let shell_count = self.shells.len();
        let mut maxima = vec![0.0; shell_count * shell_count];
        for first_shell in 0..shell_count {
            let first = &self.shells[first_shell];
            for second_shell in 0..=first_shell {
                let second = &self.shells[second_shell];
                let mut maximum = 0.0_f64;
                for first_component in 0..n_cart(first.shell.l) {
                    for second_component in 0..n_cart(second.shell.l) {
                        maximum = maximum.max(
                            density[(
                                first.first_ao + first_component,
                                second.first_ao + second_component,
                            )]
                                .abs(),
                        );
                    }
                }
                maxima[first_shell * shell_count + second_shell] = maximum;
                maxima[second_shell * shell_count + first_shell] = maximum;
            }
        }
        maxima
    }

    /// Rigorous shell-pair maxima for direct open-shell Fock screening.
    fn open_shell_density_shell_pair_maxima(
        &self,
        alpha: &Array2<f64>,
        beta: &Array2<f64>,
        total: &Array2<f64>,
    ) -> Vec<f64> {
        let shell_count = self.shells.len();
        let mut maxima = vec![0.0_f64; shell_count * shell_count];
        for first_shell in 0..shell_count {
            let first = &self.shells[first_shell];
            for second_shell in 0..=first_shell {
                let second = &self.shells[second_shell];
                let mut maximum = 0.0_f64;
                for first_component in 0..n_cart(first.shell.l) {
                    for second_component in 0..n_cart(second.shell.l) {
                        let row = first.first_ao + first_component;
                        let column = second.first_ao + second_component;
                        maximum = maximum
                            .max(alpha[(row, column)].abs())
                            .max(beta[(row, column)].abs())
                            .max(total[(row, column)].abs());
                    }
                }
                maxima[first_shell * shell_count + second_shell] = maximum;
                maxima[second_shell * shell_count + first_shell] = maximum;
            }
        }
        maxima
    }
}

#[inline]
fn shell_pair_index(first: usize, second: usize) -> usize {
    let (larger, smaller) = if first >= second {
        (first, second)
    } else {
        (second, first)
    };
    larger * (larger + 1) / 2 + smaller
}

/// Returns the closed-shell energy derivative with respect to one canonical
/// chemists-notation AO integral. Equality factors account for permutations
/// which collapse when indices or AO pairs coincide.
#[inline(always)]
fn canonical_rhf_eri_energy_coefficient(
    density: &Array2<f64>,
    mu: usize,
    nu: usize,
    lambda: usize,
    sigma: usize,
) -> f64 {
    let mut symmetry_factor = 1.0;
    if mu == nu {
        symmetry_factor *= 0.5;
    }
    if lambda == sigma {
        symmetry_factor *= 0.5;
    }
    if mu == lambda && nu == sigma {
        symmetry_factor *= 0.5;
    }

    symmetry_factor
        * (4.0 * density[(mu, nu)] * density[(lambda, sigma)]
            - density[(mu, lambda)] * density[(nu, sigma)]
            - density[(mu, sigma)] * density[(nu, lambda)])
}

/// Applies one canonical ERI to simultaneous alpha and beta direct Focks.
#[allow(clippy::too_many_arguments)]
fn accumulate_open_shell_fock_quartet(
    alpha_fock: &mut Array2<f64>,
    beta_fock: &mut Array2<f64>,
    alpha_density: &Array2<f64>,
    beta_density: &Array2<f64>,
    total_density: &Array2<f64>,
    mu: usize,
    nu: usize,
    lambda: usize,
    sigma: usize,
    value: f64,
    exchange_fraction: f64,
) {
    let mut weighted = value;
    if mu == nu {
        weighted *= 0.5;
    }
    if lambda == sigma {
        weighted *= 0.5;
    }
    if mu == lambda && nu == sigma {
        weighted *= 0.5;
    }
    let exchange_weighted = 2.0 * weighted * exchange_fraction;
    for (fock, density) in [
        (&mut *alpha_fock, alpha_density),
        (&mut *beta_fock, beta_density),
    ] {
        if exchange_fraction == 0.0 {
            break;
        }
        fock[(mu, lambda)] -= density[(nu, sigma)] * exchange_weighted;
        fock[(nu, sigma)] -= density[(mu, lambda)] * exchange_weighted;
        fock[(mu, sigma)] -= density[(nu, lambda)] * exchange_weighted;
        fock[(nu, lambda)] -= density[(mu, sigma)] * exchange_weighted;
    }
    let coulomb_weighted = 4.0 * weighted;
    let first = total_density[(lambda, sigma)] * coulomb_weighted;
    let second = total_density[(mu, nu)] * coulomb_weighted;
    alpha_fock[(mu, nu)] += first;
    alpha_fock[(lambda, sigma)] += second;
    beta_fock[(mu, nu)] += first;
    beta_fock[(lambda, sigma)] += second;
}

fn symmetrize_direct_fock(fock: &mut Array2<f64>) {
    for row in 0..fock.nrows() {
        for column in 0..row {
            let value = 0.5 * (fock[(row, column)] + fock[(column, row)]);
            fock[(row, column)] = value;
            fock[(column, row)] = value;
        }
    }
}

impl Molecule {
    /// Return one AO electron-repulsion integral `(mu nu | lambda sigma)`.
    ///
    /// The AO basis is taken from `ao_data_flat`; primitive normalization and
    /// contraction are handled by the McMurchie–Davidson ERI engine.
    pub fn electron_repulsion_integral(
        &mut self,
        mu: usize,
        nu: usize,
        lambda: usize,
        sigma: usize,
    ) -> f64 {
        self.flatten_atom_orbital_info_for_hamiltonian();
        let nao = self.ao_data_flat.len();
        for index in [mu, nu, lambda, sigma] {
            assert!(
                index < nao,
                "ERI AO index {index} is out of bounds for {nao} AOs"
            );
        }

        let ao = |index: usize| {
            let data = &self.ao_data_flat[index];
            ContractedGaussian::new(&data.center, &data.lquant, &data.exps, &data.coeffs)
        };
        EriEngine::new().eri_ao_quartet(ao(mu), ao(nu), ao(lambda), ao(sigma))
    }

    /// Return one AO ERI from the optimized Obara-Saika shell-block engine.
    ///
    /// This scalar convenience API is useful for checks. Bulk work should use
    /// build_eri_tensor_obara_saika, which retains the supplied engine's
    /// contraction-before-HRR optimization for complete shell quartets.
    pub fn electron_repulsion_integral_obara_saika(
        &mut self,
        mu: usize,
        nu: usize,
        lambda: usize,
        sigma: usize,
    ) -> f64 {
        self.flatten_atom_orbital_info_for_hamiltonian();
        let nao = self.ao_data_flat.len();
        for index in [mu, nu, lambda, sigma] {
            assert!(
                index < nao,
                "OS ERI AO index {index} is out of bounds for {nao} AOs"
            );
        }

        let ao = |index: usize| {
            let data = &self.ao_data_flat[index];
            ContractedGaussian::new(&data.center, &data.lquant, &data.exps, &data.coeffs)
        };
        eri_ao_quartet_obara_saika(&mut OsEngine::new(), ao(mu), ao(nu), ao(lambda), ao(sigma))
    }

    /// Builds the complete unscreened Cartesian AO ERI tensor with Obara-Saika.
    pub fn build_eri_tensor_obara_saika(&mut self) -> Array4<f64> {
        PreparedMolecularOsIntegrals::new(self, 0.0).build_tensor()
    }

    /// Builds a Cartesian AO ERI tensor with shell and primitive screening.
    ///
    /// A zero tolerance requests the exact unscreened tensor. Positive values
    /// are interpreted as absolute integral thresholds in atomic units.
    pub fn build_eri_tensor_obara_saika_screened(
        &mut self,
        integral_tolerance: f64,
    ) -> Array4<f64> {
        PreparedMolecularOsIntegrals::new(self, integral_tolerance).build_tensor()
    }

    /// Prepares the reusable molecular OS data required by integral-direct SCF.
    pub(crate) fn prepare_obara_saika_integrals(
        &mut self,
        integral_tolerance: f64,
        screening: EriShellScreening,
    ) -> PreparedMolecularOsIntegrals {
        PreparedMolecularOsIntegrals::new_with_hybrid(self, integral_tolerance, false, screening)
    }

    /// Prepares reusable molecular data for the hybrid low-L and OS ERI path.
    pub(crate) fn prepare_hybrid_obara_saika_integrals(
        &mut self,
        integral_tolerance: f64,
        screening: EriShellScreening,
    ) -> PreparedMolecularOsIntegrals {
        PreparedMolecularOsIntegrals::new_hybrid(self, integral_tolerance, screening)
    }

    /// Builds symmetry-packed AO ERIs with the McMurchie-Davidson engine.
    ///
    /// Each canonical AO-pair quartet is evaluated once. The dense tensor is
    /// deliberately not materialized during this construction.
    pub fn build_packed_eri(&mut self) -> PackedAoEri {
        self.flatten_atom_orbital_info_for_hamiltonian();
        let nao = self.ao_data_flat.len();
        let mut integrals = PackedAoEri::zeros(nao);
        let mut engine = EriEngine::new();

        let ao = |index: usize| {
            let data = &self.ao_data_flat[index];
            ContractedGaussian::new(&data.center, &data.lquant, &data.exps, &data.coeffs)
        };

        // The same AO pair appears in every quartet sharing its first or
        // second pair index. Build each normalized Hermite pair once rather
        // than recreating it for every symmetry-unique quartet.
        let mut prepared_pairs = Vec::with_capacity(nao * (nao + 1) / 2);
        for mu in 0..nao {
            for nu in 0..=mu {
                prepared_pairs.push(PreparedEriPair::from_normalized_aos(ao(mu), ao(nu)));
            }
        }

        if eri_parallel::rayon_parallelism_is_active() {
            return eri_parallel::build_mcmurchie_packed_eri_parallel(nao, &prepared_pairs);
        }

        for mu in 0..nao {
            for nu in 0..=mu {
                let pair_ab = ao_pair_index(mu, nu);
                for lambda in 0..nao {
                    for sigma in 0..=lambda {
                        let pair_cd = ao_pair_index(lambda, sigma);
                        if pair_cd > pair_ab {
                            continue;
                        }
                        let value = engine.eri_prepared_pair_quartet(
                            &prepared_pairs[pair_ab],
                            &prepared_pairs[pair_cd],
                        );
                        integrals.set_canonical(mu, nu, lambda, sigma, value);
                    }
                }
            }
        }
        integrals
    }

    /// Builds the complete chemists-notation AO ERI tensor on explicit request.
    pub fn build_eri_tensor(&mut self) -> Array4<f64> {
        self.build_packed_eri().to_tensor()
    }

    pub fn build_overlap_matrix(&mut self) -> Array2<f64> {
        self.flatten_atom_orbital_info_for_hamiltonian();
        let aos = &self.ao_data_flat;
        one_electron::build_symmetric(aos.len(), |i, j| {
            let (a, b) = (&aos[i], &aos[j]);
            overlap_ao_pair(&a.lquant, &b.lquant, &a.exps, &b.exps,
                &a.coeffs, &b.coeffs, &a.center, &b.center)
        })
    }

    /// Builds the Cartesian AO electric-dipole integral matrices
    /// `<mu|x|nu>`, `<mu|y|nu>`, `<mu|z|nu>` (bohr), referenced to the
    /// coordinate origin the molecule's own atomic coordinates are given in.
    ///
    /// This is the position operator itself, not yet the physical dipole:
    /// the electronic contribution to a dipole moment is `-Tr(P, D)` (the
    /// electron's negative charge) and the nuclear contribution is
    /// `sum_A Z_A R_A`, evaluated in the same coordinate frame, exactly as
    /// [`crate::properties::dipolemoment::dipole_exact`] expects. Every
    /// ab-initio method (RHF/UHF/ROHF, MP2, RI-MP2, RKS, UKS) can therefore
    /// share this one Cartesian-AO integral driver; only the density matrix
    /// handed to `dipole_exact` differs between them.
    pub fn build_dipole_matrices(&mut self) -> [Array2<f64>; 3] {
        self.flatten_atom_orbital_info_for_hamiltonian();

        let nao = self.ao_data_flat.len();
        let mut dipole = [
            Array2::<f64>::zeros((nao, nao)),
            Array2::<f64>::zeros((nao, nao)),
            Array2::<f64>::zeros((nao, nao)),
        ];
        let origin = [0.0f64; 3];
        let orders: [[isize; 3]; 3] = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];

        for i in 0..nao {
            for j in i..nao {
                for (axis, order) in orders.iter().enumerate() {
                    let value = multipole_ao_pair_mcmurchie(
                        &self.ao_data_flat[i].lquant,
                        &self.ao_data_flat[j].lquant,
                        order,
                        &self.ao_data_flat[i].exps,
                        &self.ao_data_flat[j].exps,
                        &self.ao_data_flat[i].coeffs,
                        &self.ao_data_flat[j].coeffs,
                        &self.ao_data_flat[i].center,
                        &self.ao_data_flat[j].center,
                        &origin,
                    );
                    dipole[axis][(i, j)] = value;
                    dipole[axis][(j, i)] = value;
                }
            }
        }

        dipole
    }

    pub fn build_kinetic_matrix(&mut self) -> Array2<f64> {
        self.flatten_atom_orbital_info_for_hamiltonian();
        let aos = &self.ao_data_flat;
        one_electron::build_symmetric(aos.len(), |i, j| {
            let (a, b) = (&aos[i], &aos[j]);
            kinetic_ao_pair_sym(&a.lquant, &b.lquant, &a.exps, &b.exps,
                &a.coeffs, &b.coeffs, &a.center, &b.center)
        })
    }

    /// Build electron-ion attraction in Cartesian AOs, including scalar ECPs.
    /// The Coulomb tail uses Z_eff=Z-N_core; the bundled integral engine adds
    /// the short-range local potential and nonlocal angular projectors once.
    pub fn build_nuclear_attraction_matrix(&mut self) -> Array2<f64> {
        self.flatten_atom_orbital_info_for_hamiltonian();

        // nuclear centers and charges for the electron-nuclear attraction integral:
        let centers: Vec<[f64; 3]> = self.atom.iter().map(|a| a.coord).collect();
        let charges: Vec<f64> = self.atom.iter().map(|a| a.effective_nuclear_charge() as f64).collect();

        let aos = &self.ao_data_flat;
        let mut potential = one_electron::build_symmetric(aos.len(), |i, j| {
            let (a, b) = (&aos[i], &aos[j]);
            nuclear_ao_pair(&a.lquant, &b.lquant, &a.exps, &b.exps,
                &a.coeffs, &b.coeffs, &a.center, &b.center, &centers, &charges)
        });
        if self.has_ecp() {
            potential += &crate::integrals::ecp::matrix(self)
                .unwrap_or_else(|error| panic!("failed to build scalar ECP Hamiltonian: {error:#}"));
        }
        potential
    }

    pub fn build_nuclear_attraction_erf_matrix(
        &mut self,
        centers: &[[f64; 3]],
        zeff: &[f64],
        beta: &[f64],
    ) -> Array2<f64> {
        self.flatten_atom_orbital_info_for_hamiltonian();

        let nao = self.ao_data_flat.len();
        let mut nr = Array2::<f64>::zeros((nao, nao));

        for i in 0..nao {
            for j in i..nao {
                let nr_ao = nuclear_attraction_erf_ao_pair(
                    &self.ao_data_flat[i].lquant,
                    &self.ao_data_flat[j].lquant,
                    &self.ao_data_flat[i].exps,
                    &self.ao_data_flat[j].exps,
                    &self.ao_data_flat[i].coeffs,
                    &self.ao_data_flat[j].coeffs,
                    &self.ao_data_flat[i].center,
                    &self.ao_data_flat[j].center,
                    centers,
                    zeff,
                    beta,
                );

                nr[(i, j)] = nr_ao;
                nr[(j, i)] = nr_ao;
            }
        }

        nr
    }

    pub fn build_nuclear_attraction_erf_matrix_recursion(
        &mut self,
        centers: &[[f64; 3]],
        zeff: &[f64],
        beta: &[f64],
    ) -> Array2<f64> {
        self.flatten_atom_orbital_info_for_hamiltonian();

        let nao = self.ao_data_flat.len();
        let mut nr = Array2::<f64>::zeros((nao, nao));

        for i in 0..nao {
            for j in i..nao {
                let mut val = 0.0;
                for ((c, &z), &b) in centers.iter().zip(zeff.iter()).zip(beta.iter()) {
                    let v = nuclear_attraction_erf_ao_pair_contracted_recursion(
                        &self.ao_data_flat[i].lquant,
                        &self.ao_data_flat[j].lquant,
                        &self.ao_data_flat[i].exps,
                        &self.ao_data_flat[j].exps,
                        &self.ao_data_flat[i].coeffs,
                        &self.ao_data_flat[j].coeffs,
                        &self.ao_data_flat[i].center,
                        &self.ao_data_flat[j].center,
                        c,
                        b,
                    );
                    val += -z * v;
                }
                nr[(i, j)] = val;
                nr[(j, i)] = val;
            }
        }

        nr
    }

    pub fn build_nuclear_attraction_erf_matrix_sp(
        &mut self,
        centers: &[[f64; 3]],
        zeff: &[f64],
        beta: &[f64],
    ) -> Array2<f64> {
        self.flatten_atom_orbital_info_for_hamiltonian();

        let nao = self.ao_data_flat.len();
        let mut nr = Array2::<f64>::zeros((nao, nao));

        for i in 0..nao {
            for j in i..nao {
                let mut val = 0.0;
                for ((c, &z), &b) in centers.iter().zip(zeff.iter()).zip(beta.iter()) {
                    let v = nuclear_attraction_erf_ao_pair_contracted_sp(
                        &self.ao_data_flat[i].lquant,
                        &self.ao_data_flat[j].lquant,
                        &self.ao_data_flat[i].exps,
                        &self.ao_data_flat[j].exps,
                        &self.ao_data_flat[i].coeffs,
                        &self.ao_data_flat[j].coeffs,
                        &self.ao_data_flat[i].center,
                        &self.ao_data_flat[j].center,
                        c,
                        b,
                    );
                    val += -z * v;
                }
                nr[(i, j)] = val;
                nr[(j, i)] = val;
            }
        }

        nr
    }

    pub fn build_gaussian_operator_matrix_sp(
        &mut self,
        centers: &[[f64; 3]],
        alphas: &[f64],
        coeffs: &[f64],
    ) -> Array2<f64> {
        self.flatten_atom_orbital_info_for_hamiltonian();

        let nao = self.ao_data_flat.len();
        let mut mat = Array2::<f64>::zeros((nao, nao));

        for i in 0..nao {
            for j in i..nao {
                let mut val = 0.0;
                for ((c, &a), &w) in centers.iter().zip(alphas.iter()).zip(coeffs.iter()) {
                    let v = gaussian_operator_ao_pair_sp(
                        &self.ao_data_flat[i].lquant,
                        &self.ao_data_flat[j].lquant,
                        &self.ao_data_flat[i].exps,
                        &self.ao_data_flat[j].exps,
                        &self.ao_data_flat[i].coeffs,
                        &self.ao_data_flat[j].coeffs,
                        &self.ao_data_flat[i].center,
                        &self.ao_data_flat[j].center,
                        c,
                        a,
                    );
                    val += w * v;
                }
                mat[(i, j)] = val;
                mat[(j, i)] = val;
            }
        }

        mat
    }

    pub fn build_gaussian_operator_matrix_recursion(
        &mut self,
        centers: &[[f64; 3]],
        alphas: &[f64],
        coeffs: &[f64],
    ) -> Array2<f64> {
        self.flatten_atom_orbital_info_for_hamiltonian();

        let nao = self.ao_data_flat.len();
        let mut mat = Array2::<f64>::zeros((nao, nao));

        for i in 0..nao {
            for j in i..nao {
                let mut val = 0.0;
                for ((c, &a), &w) in centers.iter().zip(alphas.iter()).zip(coeffs.iter()) {
                    let v = gaussian_operator_ao_pair_recursion(
                        &self.ao_data_flat[i].lquant,
                        &self.ao_data_flat[j].lquant,
                        &self.ao_data_flat[i].exps,
                        &self.ao_data_flat[j].exps,
                        &self.ao_data_flat[i].coeffs,
                        &self.ao_data_flat[j].coeffs,
                        &self.ao_data_flat[i].center,
                        &self.ao_data_flat[j].center,
                        c,
                        a,
                    );
                    val += w * v;
                }
                mat[(i, j)] = val;
                mat[(j, i)] = val;
            }
        }

        mat
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn molecular_eri_api_builds_complete_symmetric_tensor() {
        let mut h2 = Molecule::new(
            "2
H2
H 0.000000 0.000000 0.000000
H 0.000000 0.000000 0.740848
",
        )
        .basis("sto-3g");

        let direct = h2.electron_repulsion_integral(1, 0, 1, 0);
        let tensor = h2.build_eri_tensor();
        assert_eq!(tensor.dim(), (2, 2, 2, 2));
        assert!((tensor[(1, 0, 1, 0)] - direct).abs() < 1.0e-13);

        for index in [(0, 1, 1, 0), (1, 0, 0, 1), (0, 1, 0, 1), (1, 0, 1, 0)] {
            assert!((tensor[index] - direct).abs() < 1.0e-13);
        }
        assert!((tensor[(0, 0, 0, 0)] - 0.7746).abs() < 1.0e-4);
    }

    #[test]
    fn molecular_os_eri_tensor_matches_mcmurchie_for_water_sto3g() {
        let water_geometry = "3

O 0.00000 0.00000 0.12008
H 0.00000 0.71604 -0.48061
H 0.00000 -0.71604 -0.48061
";
        let mut water = Molecule::new(water_geometry).basis("sto-3g");

        let mcmurchie = water.build_eri_tensor();
        let obara_saika = water.build_eri_tensor_obara_saika();
        assert_eq!(mcmurchie.dim(), obara_saika.dim());

        for (&reference, &value) in mcmurchie.iter().zip(obara_saika.iter()) {
            let tolerance = 1.0e-11 * reference.abs().max(1.0);
            assert!(
                (value - reference).abs() <= tolerance,
                "OS ERI {value:.16e} differs from McMurchie ERI {reference:.16e}"
            );
        }
    }

    #[test]
    fn schwarz_screening_rejects_distant_shell_quartets() {
        let mut molecule = Molecule::new(
            "2
distant hydrogen atoms
H 0.0 0.0 0.0
H 0.0 0.0 50.0
",
        )
        .basis("sto-3g");
        let mut prepared = PreparedMolecularOsIntegrals::new(&mut molecule, 1.0e-12);

        let _tensor = prepared.build_tensor();
        let statistics = prepared.statistics();
        assert!(statistics.schwarz_screened_shell_quartets > 0);
        assert_eq!(
            statistics.considered_shell_quartets,
            statistics.schwarz_screened_shell_quartets + statistics.evaluated_shell_quartets
        );
    }
    #[test]
    fn csam_preparation_stays_bounded_and_matches_unscreened_schwarz_eris() {
        let water_geometry = "3

O 0.00000 0.00000 0.12008
H 0.00000 0.71604 -0.48061
H 0.00000 -0.71604 -0.48061
";
        let mut water = Molecule::new(water_geometry).basis("sto-3g");
        let mut schwarz = PreparedMolecularOsIntegrals::new_with_hybrid(
            &mut water,
            0.0,
            true,
            EriShellScreening::Schwarz,
        );
        let reference = schwarz.build_packed_eri();

        let mut csam = PreparedMolecularOsIntegrals::new_with_hybrid(
            &mut water,
            0.0,
            true,
            EriShellScreening::Csam,
        );
        assert!(csam
            .csam_factors
            .iter()
            .all(|&factor| { factor.is_finite() && (0.0..=1.0 + 1.0e-14).contains(&factor) }));
        let value = csam.build_packed_eri();
        assert_eq!(reference.values.len(), value.values.len());
        for (&reference, &value) in reference.values.iter().zip(&value.values) {
            assert!((reference - value).abs() < 1.0e-12);
        }
    }

    #[test]
    fn zero_density_rejects_every_direct_fock_quartet() {
        let mut molecule = Molecule::new(
            "2
H2
H 0.0 0.0 0.0
H 0.0 0.0 0.740848
",
        )
        .basis("sto-3g");
        let mut prepared = PreparedMolecularOsIntegrals::new(&mut molecule, 1.0e-12);
        let core = Array2::<f64>::zeros((2, 2));
        let density = Array2::<f64>::zeros((2, 2));

        let fock = prepared.build_direct_fock(&core, &density).unwrap();
        let statistics = prepared.statistics();
        assert!(fock.iter().all(|value| *value == 0.0));
        assert_eq!(statistics.evaluated_shell_quartets, 0);
        assert!(statistics.density_screened_shell_quartets > 0);
    }
}
