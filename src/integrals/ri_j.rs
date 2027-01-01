//! In-core and memory-bounded resolution-of-the-identity Coulomb builders.
//!
//! The in-core path is the reference implementation. The streamed path keeps
//! only the auxiliary metric and Schwarz bounds, regenerating shell blocks in
//! two passes. Neither path changes the exact-ERI SCF defaults.

use std::time::Instant;

use anyhow::{bail, Result};
use ndarray::{Array1, Array2};

use crate::hamiltonian::hartree_fock::RhfBasisRepresentation;
use crate::molecule::Molecule;
use crate::numeric::memory::default_max_memory_mb;

use super::ri_auxiliary_basis::{AuxiliaryBasisRole, RiAuxiliaryBasis};
use super::ri_metric::CoulombMetricFactor;
use super::ri_three_center::{
    build_ri_coulomb_integrals, build_ri_coulomb_metric, build_ri_three_center_screening,
    number_of_orbital_functions, stream_ri_three_center_integrals, RiCoulombIntegrals,
    RiThreeCenterScreening, RiThreeCenterStreamStatistics,
};
use super::ri_three_center_gradient::contract_ri_j_derivatives;

const DEFAULT_METRIC_RANK_THRESHOLD: f64 = 1.0e-10;

/// Reusable in-core RI-J integral domain at one molecular geometry.
#[derive(Clone, Debug)]
pub struct InCoreRiJ {
    auxiliary_basis: RiAuxiliaryBasis,
    integrals: RiCoulombIntegrals,
    metric: CoulombMetricFactor,
    coordinates: Vec<[f64; 3]>,
}

/// Coulomb AO matrix and its one-half density contraction.
#[derive(Clone, Debug)]
pub struct RiJBuild {
    /// Fitted Coulomb matrix in the orbital AO basis.
    pub matrix: Array2<f64>,
    /// Classical Hartree energy, one-half Tr[P J].
    pub energy: f64,
}

/// Fixed-density derivative of the fitted Coulomb energy.
#[derive(Clone, Debug)]
pub struct RiJGradient {
    /// Derivative arising from the three-center integrals.
    pub three_center: Vec<[f64; 3]>,
    /// Derivative arising from the auxiliary Coulomb metric.
    pub metric: Vec<[f64; 3]>,
    /// Sum of the three-center and metric contributions.
    pub total: Vec<[f64; 3]>,
}

/// Setup timings for the memory-bounded RI-J backend.
#[derive(Clone, Copy, Debug, Default)]
pub struct RiJSetupTimings {
    /// Construction of the two-center auxiliary Coulomb metric.
    pub metric_integrals_seconds: f64,
    /// Rank analysis and factorization of the Coulomb metric.
    pub metric_factorization_seconds: f64,
    /// Construction of three-center Schwarz shell bounds.
    pub screening_bounds_seconds: f64,
}

/// Per-density timings for a two-pass streamed RI-J build.
#[derive(Clone, Copy, Debug, Default)]
pub struct RiJBuildTimings {
    /// First three-center pass forming the auxiliary projection.
    pub first_pass_seconds: f64,
    /// Coulomb-metric triangular or pseudoinverse solve.
    pub metric_solve_seconds: f64,
    /// Second three-center pass forming the AO Coulomb matrix.
    pub second_pass_seconds: f64,
    /// Screening counters from the first three-center pass.
    pub first_pass_statistics: RiThreeCenterStreamStatistics,
    /// Screening counters from the second three-center pass.
    pub second_pass_statistics: RiThreeCenterStreamStatistics,
}

/// Timed output from a streamed RI-J contraction.
#[derive(Clone, Debug)]
pub struct TimedRiJBuild {
    /// Fitted Coulomb matrix and energy.
    pub coulomb: RiJBuild,
    /// Timings for this density contraction.
    pub timings: RiJBuildTimings,
}

/// Memory-bounded RI-J backend that evaluates three-center integrals twice.
#[derive(Clone, Debug)]
pub struct StreamedRiJ {
    auxiliary_basis: RiAuxiliaryBasis,
    metric: CoulombMetricFactor,
    representation: RhfBasisRepresentation,
    number_of_aos: usize,
    integral_tolerance: f64,
    screening: Option<RiThreeCenterScreening>,
    coordinates: Vec<[f64; 3]>,
    setup_timings: RiJSetupTimings,
}

/// Requested storage policy for an RI-J calculation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RiJStorageMode {
    /// Retain three-center data when it fits, otherwise use two streamed passes.
    #[default]
    Auto,
    /// Require the complete packed three-center tensor to fit the memory budget.
    InCore,
    /// Never retain the complete three-center tensor.
    Streamed,
}

/// Backend selected for a prepared RI-J provider.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RiJBackendKind {
    /// Complete packed three-center tensor retained at fixed geometry.
    InCore,
    /// Three-center shell blocks regenerated in two contraction passes.
    Streamed,
}

/// Standalone RI-J setup options; SCF integration will embed this unchanged.
#[derive(Clone, Debug)]
pub struct RiJOptions {
    /// Coulomb-fitting basis-library name.
    pub auxiliary_basis: String,
    /// Cartesian or real-spherical orbital and auxiliary representation.
    pub representation: RhfBasisRepresentation,
    /// In-core/streamed selection policy.
    pub storage: RiJStorageMode,
    /// Maximum storage and scratch budget in MiB.
    pub max_memory_mb: usize,
    /// Three-center Schwarz and value threshold for the streamed backend.
    pub integral_tolerance: f64,
    /// Relative eigenvalue cutoff after diagonal metric scaling.
    pub metric_rank_threshold: f64,
}

impl Default for RiJOptions {
    fn default() -> Self {
        Self {
            auxiliary_basis: "def2-universal-jfit".to_string(),
            representation: RhfBasisRepresentation::default(),
            storage: RiJStorageMode::Auto,
            max_memory_mb: default_max_memory_mb(),
            integral_tolerance: 1.0e-12,
            metric_rank_threshold: DEFAULT_METRIC_RANK_THRESHOLD,
        }
    }
}

impl RiJOptions {
    fn validate(&self) -> Result<()> {
        if self.auxiliary_basis.trim().is_empty() {
            bail!("RI-J auxiliary basis name must not be empty");
        }
        if self.max_memory_mb == 0 {
            bail!("RI-J max_memory_mb must be positive");
        }
        if !self.integral_tolerance.is_finite() || self.integral_tolerance < 0.0 {
            bail!("RI-J integral tolerance must be finite and nonnegative");
        }
        if !self.metric_rank_threshold.is_finite()
            || self.metric_rank_threshold <= 0.0
            || self.metric_rank_threshold >= 1.0
        {
            bail!("RI-J metric rank threshold must lie between zero and one");
        }
        Ok(())
    }
}

/// Adaptive standalone RI-J provider with reversible backend selection.
#[derive(Clone, Debug)]
pub enum RiJProvider {
    /// In-core reference/backend.
    InCore(InCoreRiJ),
    /// Memory-bounded two-pass backend.
    Streamed(StreamedRiJ),
}

impl RiJProvider {
    /// Prepares the requested backend and enforces the memory policy.
    pub fn prepare(molecule: &Molecule, options: &RiJOptions) -> Result<Self> {
        options.validate()?;
        let auxiliary = RiAuxiliaryBasis::load_coulomb(
            molecule,
            &options.auxiliary_basis,
            options.representation,
        )?;
        let number_of_aos = number_of_orbital_functions(molecule, options.representation)?;
        let required_in_core_bytes =
            estimated_in_core_bytes(number_of_aos, auxiliary.number_of_functions())?;
        let budget_bytes = options
            .max_memory_mb
            .checked_mul(1024 * 1024)
            .ok_or_else(|| anyhow::anyhow!("RI-J memory budget overflows usize"))?;
        let selected = select_backend(
            options.storage,
            required_in_core_bytes,
            budget_bytes,
            options.max_memory_mb,
        )?;
        Ok(match selected {
            RiJBackendKind::InCore => Self::InCore(InCoreRiJ::new_with_metric_rank_threshold(
                molecule,
                &options.auxiliary_basis,
                options.representation,
                options.metric_rank_threshold,
            )?),
            RiJBackendKind::Streamed => Self::Streamed(StreamedRiJ::new_with_thresholds(
                molecule,
                &options.auxiliary_basis,
                options.representation,
                options.integral_tolerance,
                options.metric_rank_threshold,
            )?),
        })
    }

    /// Actual backend chosen after applying the memory policy.
    pub const fn backend_kind(&self) -> RiJBackendKind {
        match self {
            Self::InCore(_) => RiJBackendKind::InCore,
            Self::Streamed(_) => RiJBackendKind::Streamed,
        }
    }

    /// Builds a fitted Coulomb matrix from a spin-summed AO density.
    pub fn build(&self, molecule: &Molecule, density: &Array2<f64>) -> Result<RiJBuild> {
        match self {
            Self::InCore(backend) => {
                validate_geometry(&backend.coordinates, molecule)?;
                backend.build(density)
            }
            Self::Streamed(backend) => backend.build(molecule, density),
        }
    }

    /// Contracts the fixed-density analytical RI-J integral derivative.
    pub fn fixed_density_gradient(
        &self,
        molecule: &Molecule,
        density: &Array2<f64>,
    ) -> Result<RiJGradient> {
        match self {
            Self::InCore(backend) => backend.fixed_density_gradient(molecule, density),
            Self::Streamed(backend) => backend.fixed_density_gradient(molecule, density),
        }
    }
}

fn select_backend(
    storage: RiJStorageMode,
    required_in_core_bytes: usize,
    budget_bytes: usize,
    budget_mb: usize,
) -> Result<RiJBackendKind> {
    Ok(match storage {
        RiJStorageMode::Auto if required_in_core_bytes <= budget_bytes => RiJBackendKind::InCore,
        RiJStorageMode::Auto => RiJBackendKind::Streamed,
        RiJStorageMode::InCore => {
            if required_in_core_bytes > budget_bytes {
                bail!(
                    "in-core RI-J requires {:.1} MiB, exceeding max_memory_mb={}",
                    required_in_core_bytes as f64 / (1024.0 * 1024.0),
                    budget_mb
                );
            }
            RiJBackendKind::InCore
        }
        RiJStorageMode::Streamed => RiJBackendKind::Streamed,
    })
}

/// Estimated retained bytes for the in-core RI-J state and AO result.
pub fn estimated_in_core_bytes(
    number_of_aos: usize,
    number_of_auxiliaries: usize,
) -> Result<usize> {
    let pairs = number_of_aos
        .checked_mul(number_of_aos + 1)
        .and_then(|value| value.checked_div(2))
        .ok_or_else(|| anyhow::anyhow!("RI-J AO-pair dimension overflow"))?;
    let elements = pairs
        .checked_mul(number_of_auxiliaries)
        .and_then(|value| {
            number_of_auxiliaries
                .checked_mul(number_of_auxiliaries)
                .and_then(|metric| value.checked_add(metric))
        })
        .and_then(|value| {
            number_of_aos
                .checked_mul(number_of_aos)
                .and_then(|matrix| value.checked_add(matrix))
        })
        .ok_or_else(|| anyhow::anyhow!("RI-J in-core memory estimate overflow"))?;
    elements
        .checked_mul(std::mem::size_of::<f64>())
        .ok_or_else(|| anyhow::anyhow!("RI-J in-core byte estimate overflow"))
}

impl InCoreRiJ {
    /// Builds and factors a reusable Coulomb-fitting domain.
    pub fn new(
        molecule: &Molecule,
        auxiliary_basis_name: &str,
        representation: RhfBasisRepresentation,
    ) -> Result<Self> {
        Self::new_with_metric_rank_threshold(
            molecule,
            auxiliary_basis_name,
            representation,
            DEFAULT_METRIC_RANK_THRESHOLD,
        )
    }

    /// Builds an in-core domain with an explicit metric rank threshold.
    pub fn new_with_metric_rank_threshold(
        molecule: &Molecule,
        auxiliary_basis_name: &str,
        representation: RhfBasisRepresentation,
        metric_rank_threshold: f64,
    ) -> Result<Self> {
        let auxiliary_basis =
            RiAuxiliaryBasis::load_coulomb(molecule, auxiliary_basis_name, representation)?;
        let integrals = build_ri_coulomb_integrals(molecule, &auxiliary_basis, representation)?;
        let metric = CoulombMetricFactor::factor_with_relative_threshold(
            &integrals.metric,
            metric_rank_threshold,
        )?;
        Ok(Self {
            auxiliary_basis,
            integrals,
            metric,
            coordinates: molecular_coordinates(molecule),
        })
    }

    /// Number of orbital AO functions in this RI-J domain.
    pub const fn number_of_aos(&self) -> usize {
        self.integrals.three_center.number_of_aos()
    }

    /// Number of Coulomb-fitting functions in this RI-J domain.
    pub const fn number_of_auxiliaries(&self) -> usize {
        self.integrals.three_center.number_of_auxiliaries()
    }

    /// Numerical rank retained from the scaled auxiliary Coulomb metric.
    pub fn metric_rank(&self) -> usize {
        self.metric.rank()
    }

    /// Basis-library name of the Coulomb-fitting basis.
    pub fn auxiliary_basis_name(&self) -> &str {
        self.auxiliary_basis.name()
    }

    /// Declared role of the auxiliary basis.
    pub const fn auxiliary_basis_role(&self) -> AuxiliaryBasisRole {
        self.auxiliary_basis.role()
    }

    /// Builds J from a spin-summed AO density.
    ///
    /// In canonical AO-pair notation, this evaluates
    /// g_P = sum_mn P_mn (mn|P), solves V d = g, and forms
    /// J_mn = sum_P (mn|P) d_P. Off-diagonal packed density elements carry
    /// their factor of two explicitly.
    pub fn build(&self, density: &Array2<f64>) -> Result<RiJBuild> {
        validate_density(density, self.number_of_aos())?;
        let pair_density = packed_density(density);
        let projection = self.project_density(&pair_density);
        let fitted_density = self.metric.solve(&projection)?;
        let three_center = &self.integrals.three_center;
        let number_of_pairs = pair_density.len();
        let mut pair_coulomb = Vec::with_capacity(number_of_pairs);
        for pair in 0..number_of_pairs {
            pair_coulomb.push(
                three_center
                    .pair_row(pair)
                    .iter()
                    .zip(fitted_density.iter())
                    .map(|(&integral, &coefficient)| integral * coefficient)
                    .sum::<f64>(),
            );
        }

        let energy_from_pairs = 0.5
            * pair_density
                .iter()
                .zip(pair_coulomb.iter())
                .map(|(&density_value, &coulomb_value)| density_value * coulomb_value)
                .sum::<f64>();
        let energy_from_auxiliary = 0.5 * projection.dot(&fitted_density);
        debug_assert!(
            (energy_from_pairs - energy_from_auxiliary).abs()
                <= 1.0e-10 * energy_from_pairs.abs().max(1.0)
        );

        Ok(RiJBuild {
            matrix: expand_pair_matrix(self.number_of_aos(), &pair_coulomb),
            energy: energy_from_auxiliary,
        })
    }

    /// Contracts the analytical integral derivative of the RI-J energy.
    ///
    /// The AO density is held fixed. SCF gradient drivers must add their
    /// one-electron, overlap-response, XC, exchange, and nuclear terms.
    pub fn fixed_density_gradient(
        &self,
        molecule: &Molecule,
        density: &Array2<f64>,
    ) -> Result<RiJGradient> {
        validate_geometry(&self.coordinates, molecule)?;
        validate_density(density, self.number_of_aos())?;
        let pair_density = packed_density(density);
        let projection = self.project_density(&pair_density);
        let fitted_density = self.metric.solve(&projection)?;
        let derivative = contract_ri_j_derivatives(
            molecule,
            &self.auxiliary_basis,
            self.auxiliary_basis.representation(),
            &pair_density,
            &fitted_density,
            0.0,
            None,
        )?;
        Ok(finish_gradient(derivative.three_center, derivative.metric))
    }

    fn project_density(&self, pair_density: &[f64]) -> Array1<f64> {
        let mut projection = Array1::<f64>::zeros(self.number_of_auxiliaries());
        for (pair, &density_value) in pair_density.iter().enumerate() {
            if density_value == 0.0 {
                continue;
            }
            for (target, &integral) in projection
                .iter_mut()
                .zip(self.integrals.three_center.pair_row(pair))
            {
                *target += density_value * integral;
            }
        }
        projection
    }
}

impl StreamedRiJ {
    /// Prepares an exact two-pass RI-J backend without storing three-center data.
    pub fn new(
        molecule: &Molecule,
        auxiliary_basis_name: &str,
        representation: RhfBasisRepresentation,
    ) -> Result<Self> {
        Self::new_screened(molecule, auxiliary_basis_name, representation, 0.0)
    }

    /// Prepares a two-pass backend that discards sufficiently small values.
    pub fn new_screened(
        molecule: &Molecule,
        auxiliary_basis_name: &str,
        representation: RhfBasisRepresentation,
        integral_tolerance: f64,
    ) -> Result<Self> {
        Self::new_with_thresholds(
            molecule,
            auxiliary_basis_name,
            representation,
            integral_tolerance,
            DEFAULT_METRIC_RANK_THRESHOLD,
        )
    }

    /// Prepares a streamed backend with explicit integral and rank thresholds.
    pub fn new_with_thresholds(
        molecule: &Molecule,
        auxiliary_basis_name: &str,
        representation: RhfBasisRepresentation,
        integral_tolerance: f64,
        metric_rank_threshold: f64,
    ) -> Result<Self> {
        if !integral_tolerance.is_finite() || integral_tolerance < 0.0 {
            bail!("RI-J integral tolerance must be finite and nonnegative");
        }
        let auxiliary_basis =
            RiAuxiliaryBasis::load_coulomb(molecule, auxiliary_basis_name, representation)?;
        let number_of_aos = number_of_orbital_functions(molecule, representation)?;
        let metric_integral_start = Instant::now();
        let metric_integrals = build_ri_coulomb_metric(&auxiliary_basis, representation)?;
        let metric_integrals_seconds = metric_integral_start.elapsed().as_secs_f64();
        let metric_factorization_start = Instant::now();
        let metric = CoulombMetricFactor::factor_with_relative_threshold(
            &metric_integrals,
            metric_rank_threshold,
        )?;
        let metric_factorization_seconds = metric_factorization_start.elapsed().as_secs_f64();
        let screening_start = Instant::now();
        let screening = (integral_tolerance > 0.0)
            .then(|| build_ri_three_center_screening(molecule, &auxiliary_basis, representation))
            .transpose()?;
        let screening_bounds_seconds = screening_start.elapsed().as_secs_f64();
        Ok(Self {
            auxiliary_basis,
            metric,
            representation,
            number_of_aos,
            integral_tolerance,
            screening,
            coordinates: molecular_coordinates(molecule),
            setup_timings: RiJSetupTimings {
                metric_integrals_seconds,
                metric_factorization_seconds,
                screening_bounds_seconds,
            },
        })
    }

    /// Number of orbital AO functions.
    pub const fn number_of_aos(&self) -> usize {
        self.number_of_aos
    }

    /// Number of functions in the Coulomb-fitting basis.
    pub const fn number_of_auxiliaries(&self) -> usize {
        self.auxiliary_basis.number_of_functions()
    }

    /// Numerical rank retained from the scaled Coulomb metric.
    pub fn metric_rank(&self) -> usize {
        self.metric.rank()
    }

    /// Timings paid once at geometry setup.
    pub const fn setup_timings(&self) -> RiJSetupTimings {
        self.setup_timings
    }

    /// Configured post-evaluation integral threshold.
    pub const fn integral_tolerance(&self) -> f64 {
        self.integral_tolerance
    }

    /// Builds J while discarding the detailed pass timings.
    pub fn build(&self, molecule: &Molecule, density: &Array2<f64>) -> Result<RiJBuild> {
        Ok(self.build_with_timings(molecule, density)?.coulomb)
    }

    /// Builds J and reports the two integral passes and metric solve separately.
    pub fn build_with_timings(
        &self,
        molecule: &Molecule,
        density: &Array2<f64>,
    ) -> Result<TimedRiJBuild> {
        validate_geometry(&self.coordinates, molecule)?;
        validate_density(density, self.number_of_aos())?;
        let pair_density = packed_density(density);
        let mut projection = Array1::<f64>::zeros(self.number_of_auxiliaries());

        let first_pass_start = Instant::now();
        let first_pass_statistics = stream_ri_three_center_integrals(
            molecule,
            &self.auxiliary_basis,
            self.representation,
            self.integral_tolerance,
            self.screening.as_ref(),
            |mu, nu, auxiliary, integral| {
                projection[auxiliary] += pair_density[ao_pair_index(mu, nu)] * integral;
            },
        )?;
        let first_pass_seconds = first_pass_start.elapsed().as_secs_f64();

        let solve_start = Instant::now();
        let fitted_density = self.metric.solve(&projection)?;
        let metric_solve_seconds = solve_start.elapsed().as_secs_f64();

        let second_pass_start = Instant::now();
        let mut pair_coulomb = vec![0.0; pair_density.len()];
        let second_pass_statistics = stream_ri_three_center_integrals(
            molecule,
            &self.auxiliary_basis,
            self.representation,
            self.integral_tolerance,
            self.screening.as_ref(),
            |mu, nu, auxiliary, integral| {
                pair_coulomb[ao_pair_index(mu, nu)] += integral * fitted_density[auxiliary];
            },
        )?;
        let second_pass_seconds = second_pass_start.elapsed().as_secs_f64();

        let energy = 0.5 * projection.dot(&fitted_density);
        let energy_from_pairs = 0.5
            * pair_density
                .iter()
                .zip(pair_coulomb.iter())
                .map(|(&density_value, &coulomb_value)| density_value * coulomb_value)
                .sum::<f64>();
        debug_assert!((energy - energy_from_pairs).abs() <= 1.0e-10 * energy.abs().max(1.0));
        Ok(TimedRiJBuild {
            coulomb: RiJBuild {
                matrix: expand_pair_matrix(self.number_of_aos(), &pair_coulomb),
                energy,
            },
            timings: RiJBuildTimings {
                first_pass_seconds,
                metric_solve_seconds,
                second_pass_seconds,
                first_pass_statistics,
                second_pass_statistics,
            },
        })
    }

    /// Contracts the analytical fixed-density RI-J integral derivative.
    pub fn fixed_density_gradient(
        &self,
        molecule: &Molecule,
        density: &Array2<f64>,
    ) -> Result<RiJGradient> {
        validate_geometry(&self.coordinates, molecule)?;
        validate_density(density, self.number_of_aos())?;
        let pair_density = packed_density(density);
        let mut projection = Array1::<f64>::zeros(self.number_of_auxiliaries());
        stream_ri_three_center_integrals(
            molecule,
            &self.auxiliary_basis,
            self.representation,
            self.integral_tolerance,
            self.screening.as_ref(),
            |mu, nu, auxiliary, integral| {
                projection[auxiliary] += pair_density[ao_pair_index(mu, nu)] * integral;
            },
        )?;
        let fitted_density = self.metric.solve(&projection)?;
        let derivative = contract_ri_j_derivatives(
            molecule,
            &self.auxiliary_basis,
            self.representation,
            &pair_density,
            &fitted_density,
            self.integral_tolerance,
            self.screening.as_ref(),
        )?;
        Ok(finish_gradient(derivative.three_center, derivative.metric))
    }
}

pub(crate) fn validate_density(density: &Array2<f64>, expected_aos: usize) -> Result<()> {
    if density.nrows() != expected_aos || density.ncols() != expected_aos {
        bail!(
            "RI-J density has dimensions {} by {}, expected {} by {}",
            density.nrows(),
            density.ncols(),
            expected_aos,
            expected_aos
        );
    }
    if density.iter().any(|value| !value.is_finite()) {
        bail!("RI-J density contains a non-finite value");
    }
    for first in 0..expected_aos {
        for second in 0..first {
            let scale = density[(first, second)]
                .abs()
                .max(density[(second, first)].abs())
                .max(1.0);
            if (density[(first, second)] - density[(second, first)]).abs() > 1.0e-10 * scale {
                bail!("RI-J density must be symmetric");
            }
        }
    }
    Ok(())
}

pub(crate) fn packed_density(density: &Array2<f64>) -> Vec<f64> {
    let number_of_aos = density.nrows();
    let mut packed = Vec::with_capacity(number_of_aos * (number_of_aos + 1) / 2);
    for first in 0..number_of_aos {
        for second in 0..=first {
            let multiplicity = if first == second { 1.0 } else { 2.0 };
            packed.push(multiplicity * density[(first, second)]);
        }
    }
    packed
}

fn molecular_coordinates(molecule: &Molecule) -> Vec<[f64; 3]> {
    molecule.atom.iter().map(|atom| atom.coord).collect()
}

fn validate_geometry(reference: &[[f64; 3]], molecule: &Molecule) -> Result<()> {
    if reference.len() != molecule.atom.len() {
        bail!("RI-J backend and molecule have different atom counts");
    }
    for (stored, atom) in reference.iter().zip(molecule.atom.iter()) {
        for axis in 0..3 {
            if (stored[axis] - atom.coord[axis]).abs() > 1.0e-12 {
                bail!("RI-J backend was prepared at a different molecular geometry");
            }
        }
    }
    Ok(())
}

fn finish_gradient(three_center: Vec<[f64; 3]>, metric: Vec<[f64; 3]>) -> RiJGradient {
    let total = three_center
        .iter()
        .zip(metric.iter())
        .map(|(three_center, metric)| {
            [
                three_center[0] + metric[0],
                three_center[1] + metric[1],
                three_center[2] + metric[2],
            ]
        })
        .collect();
    RiJGradient {
        three_center,
        metric,
        total,
    }
}

#[inline]
pub(crate) fn ao_pair_index(first: usize, second: usize) -> usize {
    let (larger, smaller) = if first >= second {
        (first, second)
    } else {
        (second, first)
    };
    larger * (larger + 1) / 2 + smaller
}

pub(crate) fn expand_pair_matrix(number_of_aos: usize, pair_values: &[f64]) -> Array2<f64> {
    debug_assert_eq!(pair_values.len(), number_of_aos * (number_of_aos + 1) / 2);
    let mut matrix = Array2::<f64>::zeros((number_of_aos, number_of_aos));
    let mut pair = 0usize;
    for first in 0..number_of_aos {
        for second in 0..=first {
            matrix[(first, second)] = pair_values[pair];
            matrix[(second, first)] = pair_values[pair];
            pair += 1;
        }
    }
    matrix
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::correlation::dft::build_coulomb_matrix;
    use crate::hamiltonian::hartree_fock::{RhfEriAlgorithm, RhfOptions};

    const H2: &str = "2
H2
H 0.000000 0.000000 0.000000
H 0.000000 0.000000 0.740848
";

    #[test]
    fn adaptive_storage_respects_memory_and_explicit_modes() {
        assert_eq!(
            select_backend(RiJStorageMode::Auto, 100, 100, 1).unwrap(),
            RiJBackendKind::InCore
        );
        assert_eq!(
            select_backend(RiJStorageMode::Auto, 101, 100, 1).unwrap(),
            RiJBackendKind::Streamed
        );
        assert_eq!(
            select_backend(RiJStorageMode::Streamed, 10, 100, 1).unwrap(),
            RiJBackendKind::Streamed
        );
        assert!(select_backend(RiJStorageMode::InCore, 101, 100, 1).is_err());
    }

    fn def2_jfit_errors(representation: RhfBasisRepresentation) -> (f64, f64) {
        let mut molecule = Molecule::new(H2).basis("def2-svp");
        let ri = InCoreRiJ::new(&molecule, "def2-universal-jfit", representation).unwrap();
        assert_eq!(ri.auxiliary_basis_role(), AuxiliaryBasisRole::Coulomb);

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
        let exact = build_coulomb_matrix(&rhf.density, exact_integrals).unwrap();
        let fitted = ri.build(&rhf.density).unwrap();
        let energy_error = exact.energy - fitted.energy;
        let maximum_matrix_error = exact
            .matrix
            .iter()
            .zip(fitted.matrix.iter())
            .map(|(&left, &right)| (left - right).abs())
            .fold(0.0_f64, f64::max);
        (energy_error, maximum_matrix_error)
    }

    fn assert_def2_jfit_accuracy(representation: RhfBasisRepresentation) {
        let (energy_error, maximum_matrix_error) = def2_jfit_errors(representation);
        assert!(energy_error >= -1.0e-10, "RI-J must be variational");
        assert!(
            energy_error < 2.0e-3,
            "RI-J energy error = {energy_error:e}"
        );
        assert!(
            maximum_matrix_error < 2.0e-2,
            "RI-J maximum matrix error = {maximum_matrix_error:e}"
        );
    }

    #[test]
    fn cartesian_def2_jfit_tracks_exact_coulomb_for_a_fixed_density() {
        assert_def2_jfit_accuracy(RhfBasisRepresentation::Cartesian);
    }

    #[test]
    fn spherical_def2_jfit_tracks_exact_coulomb_for_a_fixed_density() {
        assert_def2_jfit_accuracy(RhfBasisRepresentation::Spherical);
    }

    #[test]
    fn rejects_a_nonsymmetric_density() {
        let molecule = Molecule::new(H2).basis("def2-svp");
        let ri = InCoreRiJ::new(
            &molecule,
            "def2-universal-jfit",
            RhfBasisRepresentation::Cartesian,
        )
        .unwrap();
        let mut density = Array2::<f64>::zeros((ri.number_of_aos(), ri.number_of_aos()));
        density[(1, 0)] = 1.0;
        assert!(ri.build(&density).is_err());
    }

    #[test]
    fn fitted_coulomb_matrix_is_the_density_derivative_of_its_energy() {
        let molecule = Molecule::new(H2).basis("def2-svp");
        let ri = InCoreRiJ::new(
            &molecule,
            "def2-universal-jfit",
            RhfBasisRepresentation::Cartesian,
        )
        .unwrap();
        let number_of_aos = ri.number_of_aos();
        let density = Array2::from_shape_fn((number_of_aos, number_of_aos), |(row, column)| {
            0.1 / (1 + row.abs_diff(column)) as f64
        });
        let reference = ri.build(&density).unwrap();
        let step = 1.0e-5;

        for &(row, column) in &[(0usize, 0usize), (1usize, 0usize)] {
            let mut plus = density.clone();
            let mut minus = density.clone();
            plus[(row, column)] += step;
            minus[(row, column)] -= step;
            if row != column {
                plus[(column, row)] += step;
                minus[(column, row)] -= step;
            }
            let derivative =
                (ri.build(&plus).unwrap().energy - ri.build(&minus).unwrap().energy) / (2.0 * step);
            let expected = if row == column {
                reference.matrix[(row, column)]
            } else {
                2.0 * reference.matrix[(row, column)]
            };
            assert!((derivative - expected).abs() < 2.0e-9);
        }
    }

    #[test]
    fn fixed_density_gradient_matches_geometry_finite_difference() {
        const BOHR_TO_ANGSTROM: f64 = 0.529_177_210_903;
        const STEP_BOHR: f64 = 2.0e-4;

        let molecule = Molecule::new(H2).basis("def2-svp");
        let ri = InCoreRiJ::new(
            &molecule,
            "def2-universal-jfit",
            RhfBasisRepresentation::Cartesian,
        )
        .unwrap();
        let number_of_aos = ri.number_of_aos();
        let density = Array2::from_shape_fn((number_of_aos, number_of_aos), |(row, column)| {
            0.1 / (1 + row.abs_diff(column)) as f64
        });
        let analytic = ri
            .fixed_density_gradient(&molecule, &density)
            .unwrap()
            .total[1][2];

        let displaced_energy = |displacement_bohr: f64| {
            let distance = 0.740_848 + displacement_bohr * BOHR_TO_ANGSTROM;
            let geometry = format!(
                "2
H2
H 0.0 0.0 0.0
H 0.0 0.0 {distance:.12}
"
            );
            let displaced = Molecule::new(&geometry).basis("def2-svp");
            InCoreRiJ::new(
                &displaced,
                "def2-universal-jfit",
                RhfBasisRepresentation::Cartesian,
            )
            .unwrap()
            .build(&density)
            .unwrap()
            .energy
        };
        let finite_difference =
            (displaced_energy(STEP_BOHR) - displaced_energy(-STEP_BOHR)) / (2.0 * STEP_BOHR);
        assert!(
            (analytic - finite_difference).abs() < 2.0e-6,
            "analytic = {analytic:e}, finite difference = {finite_difference:e}"
        );
    }

    #[test]
    fn two_pass_streamed_build_matches_the_in_core_reference() {
        let molecule = Molecule::new(H2).basis("def2-svp");
        let in_core = InCoreRiJ::new(
            &molecule,
            "def2-universal-jfit",
            RhfBasisRepresentation::Cartesian,
        )
        .unwrap();
        let streamed = StreamedRiJ::new(
            &molecule,
            "def2-universal-jfit",
            RhfBasisRepresentation::Cartesian,
        )
        .unwrap();
        assert_eq!(streamed.number_of_aos(), in_core.number_of_aos());
        assert_eq!(
            streamed.number_of_auxiliaries(),
            in_core.number_of_auxiliaries()
        );
        assert_eq!(streamed.metric_rank(), in_core.metric_rank());

        let number_of_aos = in_core.number_of_aos();
        let density = Array2::from_shape_fn((number_of_aos, number_of_aos), |(row, column)| {
            0.1 / (1 + row.abs_diff(column)) as f64
        });
        let reference = in_core.build(&density).unwrap();
        let candidate = streamed.build_with_timings(&molecule, &density).unwrap();
        assert!((candidate.coulomb.energy - reference.energy).abs() < 2.0e-12);
        for (left, right) in candidate.coulomb.matrix.iter().zip(reference.matrix.iter()) {
            assert!((left - right).abs() < 2.0e-12);
        }
        let reference_gradient = in_core.fixed_density_gradient(&molecule, &density).unwrap();
        let candidate_gradient = streamed
            .fixed_density_gradient(&molecule, &density)
            .unwrap();
        for (left, right) in reference_gradient
            .total
            .iter()
            .flatten()
            .zip(candidate_gradient.total.iter().flatten())
        {
            assert!((left - right).abs() < 2.0e-11);
        }
        assert!(candidate.timings.first_pass_seconds >= 0.0);
        assert!(candidate.timings.metric_solve_seconds >= 0.0);
        assert!(candidate.timings.second_pass_seconds >= 0.0);
    }

    #[test]
    fn streamed_backend_rejects_a_different_geometry() {
        let molecule = Molecule::new(H2).basis("def2-svp");
        let streamed = StreamedRiJ::new(
            &molecule,
            "def2-universal-jfit",
            RhfBasisRepresentation::Cartesian,
        )
        .unwrap();
        let displaced = Molecule::new(
            "2
H2
H 0.000000 0.000000 0.000000
H 0.000000 0.000000 0.750000
",
        )
        .basis("def2-svp");
        let density = Array2::<f64>::zeros((streamed.number_of_aos(), streamed.number_of_aos()));
        assert!(streamed.build(&displaced, &density).is_err());
    }

    #[test]
    fn schwarz_screening_skips_distant_shell_triples_with_controlled_error() {
        let molecule = Molecule::new(
            "2
stretched H2
H 0.000000 0.000000 0.000000
H 0.000000 0.000000 8.000000
",
        )
        .basis("def2-svp");
        let reference = InCoreRiJ::new(
            &molecule,
            "def2-universal-jfit",
            RhfBasisRepresentation::Cartesian,
        )
        .unwrap();
        let screened = StreamedRiJ::new_screened(
            &molecule,
            "def2-universal-jfit",
            RhfBasisRepresentation::Cartesian,
            1.0e-10,
        )
        .unwrap();
        let density = Array2::from_shape_fn(
            (reference.number_of_aos(), reference.number_of_aos()),
            |(row, column)| 0.1 / (1 + row.abs_diff(column)) as f64,
        );
        let exact = reference.build(&density).unwrap();
        let candidate = screened.build_with_timings(&molecule, &density).unwrap();
        assert!(
            candidate
                .timings
                .first_pass_statistics
                .screened_shell_triples
                > 0
        );
        assert_eq!(
            candidate
                .timings
                .first_pass_statistics
                .screened_shell_triples,
            candidate
                .timings
                .second_pass_statistics
                .screened_shell_triples
        );
        assert!((candidate.coulomb.energy - exact.energy).abs() < 2.0e-8);
        let maximum_error = candidate
            .coulomb
            .matrix
            .iter()
            .zip(exact.matrix.iter())
            .map(|(&left, &right)| (left - right).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            maximum_error < 2.0e-8,
            "maximum J error = {maximum_error:e}"
        );

        const STEP_BOHR: f64 = 2.0e-4;
        const BOHR_TO_ANGSTROM: f64 = 0.529_177_210_903;
        let analytic = screened
            .fixed_density_gradient(&molecule, &density)
            .unwrap()
            .total[1][2];
        let displaced_energy = |displacement_bohr: f64| {
            let distance = 8.0 + displacement_bohr * BOHR_TO_ANGSTROM;
            let geometry = format!(
                "2
stretched H2
H 0.0 0.0 0.0
H 0.0 0.0 {distance:.12}
"
            );
            let displaced = Molecule::new(&geometry).basis("def2-svp");
            let backend = StreamedRiJ::new_screened(
                &displaced,
                "def2-universal-jfit",
                RhfBasisRepresentation::Cartesian,
                1.0e-10,
            )
            .unwrap();
            backend.build(&displaced, &density).unwrap().energy
        };
        let finite_difference =
            (displaced_energy(STEP_BOHR) - displaced_energy(-STEP_BOHR)) / (2.0 * STEP_BOHR);
        assert!(
            (analytic - finite_difference).abs() < 2.0e-6,
            "screened analytic = {analytic:e}, finite difference = {finite_difference:e}"
        );
    }
}
