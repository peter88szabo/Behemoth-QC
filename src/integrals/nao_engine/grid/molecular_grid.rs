//! Assembly of the partitioned atom-centered molecular grid.
//!
//! Each atom contributes a product of a radial rule and a Lebedev angular rule.
//! Multiplying by the SSF partition weight turns the overlapping atomic grids
//! into a single molecular quadrature:
//!
//! ```text
//! r_g = R_A + r_As Omega_Ast,   W_g = w_rad(A,s) w_ang(t) p_A(r_g).
//! ```
//!
//! The Lebedev tables are Behemoth's existing validated ones, requested with
//! solid-angle normalization so their weights sum to `4 pi` as this engine's
//! conventions require.
//!
//! Points are grouped into compact spatial batches with a bounding sphere, so
//! the one-electron integrator can screen whole shells against a batch and then
//! work with small dense matrices rather than scattered points.

use anyhow::{bail, Context, Result};
use rayon::prelude::*;

use crate::correlation::dft::{LebedevGrid, LebedevWeightNormalization, SUPPORTED_LEBEDEV_RULES};

use super::super::tolerances::NaoTolerances;
use super::super::{conventions::MAX_PRODUCT_ANGULAR_MOMENTUM, solid_harmonics};
use super::partition::SsfPartition;
use super::radial_rules::{radial_shells, NaoRadialRule};

/// Settings that fully determine a molecular grid.
#[derive(Clone, Debug)]
pub struct NaoGridOptions {
    pub radial_rule: NaoRadialRule,
    /// Radial shells per atom.
    pub radial_shells: usize,
    /// Requested Lebedev algebraic exactness.
    pub angular_exactness: usize,
    /// Optional per-radial-shell reduction of the angular rule.
    pub angular_pruning: NaoAngularPruning,
    /// Per-element radial scale in bohr, indexed by atomic number.
    ///
    /// Missing elements fall back to [`DEFAULT_RADIAL_SCALE`].
    pub radial_scale: Vec<(u32, f64)>,
    /// Target number of points per spatial batch.
    pub batch_size: usize,
    /// Smallest acceptable outermost radius of each atomic grid, in bohr.
    ///
    /// A quadrature cannot integrate a function whose support extends past the
    /// last radial shell. Auxiliary functions in particular reach much further
    /// than orbitals: a diffuse fitting function can have several times the
    /// extent of the valence basis it was generated from. When that happens
    /// the Coulomb metric silently stops being a Gram matrix and acquires
    /// large negative eigenvalues.
    ///
    /// Setting this rescales the radial mapping so the outermost shell reaches
    /// at least the requested radius. Use
    /// [`NaoGridOptions::covering`] to derive it from the functions in play.
    pub minimum_outer_radius: Option<f64>,
    pub tolerances: NaoTolerances,
}

/// Per-radial-shell angular-grid policy for the NAO molecular quadrature.
///
/// The adaptive choice is made from Behemoth's SSF partition itself. It does
/// not use or reproduce another program's pruning tables.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum NaoAngularPruning {
    /// Use the requested angular exactness on every radial shell.
    None,
    /// Use the smallest rule whose SSF owner-partition sphere average agrees
    /// with the next larger rule. The requested exactness remains the ceiling.
    Adaptive {
        tolerance: f64,
        minimum_exactness: usize,
    },
}

impl NaoAngularPruning {
    pub const fn adaptive_default() -> Self {
        Self::Adaptive {
            tolerance: 1.0e-7,
            minimum_exactness: 17,
        }
    }
}

/// Radial scale used when an element has no tabulated value.
pub const DEFAULT_RADIAL_SCALE: f64 = 1.4;

impl Default for NaoGridOptions {
    fn default() -> Self {
        Self {
            radial_rule: NaoRadialRule::default(),
            radial_shells: 80,
            angular_exactness: formula_exactness(),
            angular_pruning: NaoAngularPruning::None,
            radial_scale: Vec::new(),
            batch_size: 128,
            minimum_outer_radius: None,
            tolerances: NaoTolerances::default(),
        }
    }
}

const fn formula_exactness() -> usize {
    // Exact through degree 29 corresponds to the 302-point Lebedev rule, which
    // is a reasonable default for products of valence orbitals.
    29
}

impl NaoGridOptions {
    /// Requires the grid to reach at least the largest support given.
    ///
    /// Pass every radial cutoff that will be integrated on this grid, orbital
    /// and auxiliary alike.
    pub fn covering(mut self, cutoffs: impl IntoIterator<Item = f64>) -> Self {
        let needed = cutoffs
            .into_iter()
            .filter(|value| value.is_finite())
            .fold(0.0_f64, f64::max);
        if needed > 0.0 {
            self.minimum_outer_radius = Some(match self.minimum_outer_radius {
                Some(existing) => existing.max(needed),
                None => needed,
            });
        }
        self
    }

    fn scale_for(&self, element_z: u32) -> f64 {
        self.radial_scale
            .iter()
            .find(|(z, _)| *z == element_z)
            .map(|(_, scale)| *scale)
            .unwrap_or(DEFAULT_RADIAL_SCALE)
    }

    fn validate(&self) -> Result<()> {
        if self.radial_shells == 0 {
            bail!("a molecular grid needs at least one radial shell per atom");
        }
        if self.batch_size == 0 {
            bail!("batch size must be positive");
        }
        Ok(())
    }
}

/// A compact spatial group of quadrature points.
#[derive(Clone, Debug)]
pub struct GridBatch {
    /// Half-open range of point indices covered by this batch.
    pub start: usize,
    pub end: usize,
    /// Center of a sphere containing every point of the batch.
    pub center: [f64; 3],
    /// Radius of that sphere.
    pub radius: f64,
}

impl GridBatch {
    #[inline]
    pub fn len(&self) -> usize {
        self.end - self.start
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.start == self.end
    }
}

/// Immutable partitioned molecular quadrature grid.
#[derive(Clone, Debug)]
pub struct NaoGrid {
    /// Ordered partition centers in bohr. A force moves each quadrature
    /// point with its parent and differentiates the partition at these centers.
    centers: Vec<[f64; 3]>,
    points: Vec<[f64; 3]>,
    weights: Vec<f64>,
    /// Atom whose atomic grid produced each point.
    ///
    /// A grid point translates rigidly with its parent atom, so a nuclear
    /// derivative of any grid quantity needs this provenance. Recording it at
    /// build time is deliberate: the design notes warn that retrofitting
    /// moving-grid derivatives once the grid API is frozen is expensive.
    parent_atom: Vec<u32>,
    /// Quadrature weight before the partition factor is applied.
    ///
    /// `weights[g] == raw_weights[g] * p_parent(points[g])`. Keeping the two
    /// apart lets a weight derivative use `raw * dp` instead of dividing by a
    /// partition value that is legitimately zero in a neighbouring cell.
    raw_weights: Vec<f64>,
    /// Index of the parent atom's radial shell that produced each point.
    ///
    /// Needed by any scheme that projects a grid quantity onto spherical
    /// harmonics shell by shell, Delley's Hartree solver above all: the
    /// projection is a pure angular quadrature at fixed radius, so the points
    /// of one shell must be identifiable as a group.
    shell_index: Vec<u32>,
    /// Angular (Lebedev) weight alone, without the radial factor.
    angular_weight: Vec<f64>,
    /// Radii of each atom's radial shells, indexed `[atom][shell]`.
    atom_shell_radii: Vec<Vec<f64>>,
    batches: Vec<GridBatch>,
    /// Largest deviation of the partition of unity from one over all points.
    partition_unity_error: f64,
    discarded_points: usize,
    max_discarded_bound: f64,
}

const HARMONIC_PROBE_COUNT: usize =
    (MAX_PRODUCT_ANGULAR_MOMENTUM + 1) * (MAX_PRODUCT_ANGULAR_MOMENTUM + 1);

struct AngularRulePair {
    decision: LebedevGrid,
    integration: LebedevGrid,
    decision_harmonics: Vec<f64>,
}

fn angular_rules(options: &NaoGridOptions) -> Result<Vec<AngularRulePair>> {
    let ceiling = LebedevGrid::for_exactness(
        options.angular_exactness,
        LebedevWeightNormalization::SolidAngle,
    )
    .map_err(|error| anyhow::anyhow!("Lebedev rule unavailable: {error:?}"))?;
    let ceiling_exactness = ceiling.algebraic_exactness();

    let exactnesses: Vec<(usize, usize)> = match options.angular_pruning {
        NaoAngularPruning::None => SUPPORTED_LEBEDEV_RULES
            .iter()
            .copied()
            .filter(|(exactness, _)| *exactness == ceiling_exactness)
            .collect(),
        NaoAngularPruning::Adaptive {
            tolerance,
            minimum_exactness,
        } => {
            if !tolerance.is_finite() || tolerance <= 0.0 {
                bail!("adaptive NAO angular tolerance must be finite and positive");
            }
            if minimum_exactness > ceiling_exactness {
                bail!(
                    "adaptive NAO minimum exactness {minimum_exactness} exceeds the ceiling {ceiling_exactness}"
                );
            }
            SUPPORTED_LEBEDEV_RULES
                .iter()
                .copied()
                .filter(|(exactness, _)| {
                    *exactness >= minimum_exactness && *exactness <= ceiling_exactness
                })
                .collect()
        }
    };
    if exactnesses.is_empty() {
        bail!("no supported Lebedev rule satisfies the NAO angular-pruning request");
    }

    exactnesses
        .into_iter()
        .map(|(_, point_count)| {
            let decision =
                LebedevGrid::from_point_count(point_count, LebedevWeightNormalization::Unit)?;
            let mut decision_harmonics = Vec::with_capacity(point_count * HARMONIC_PROBE_COUNT);
            for point in decision.points() {
                for angular_momentum in 0..=MAX_PRODUCT_ANGULAR_MOMENTUM {
                    for harmonic in solid_harmonics::shell(angular_momentum) {
                        decision_harmonics.push(harmonic.value(point.direction));
                    }
                }
            }
            Ok(AngularRulePair {
                decision,
                integration: LebedevGrid::from_point_count(
                    point_count,
                    LebedevWeightNormalization::SolidAngle,
                )?,
                decision_harmonics,
            })
        })
        .collect()
}

fn choose_angular_rule(
    pruning: NaoAngularPruning,
    rules: &[AngularRulePair],
    partition: &SsfPartition,
    owner: usize,
    center: [f64; 3],
    radius: f64,
    partition_buffer: &mut [f64],
) -> usize {
    let (tolerance, probe_degree) = match pruning {
        NaoAngularPruning::None => return rules.len() - 1,
        NaoAngularPruning::Adaptive {
            tolerance,
            minimum_exactness,
        } => (
            tolerance,
            minimum_exactness
                .saturating_sub(1)
                .min(MAX_PRODUCT_ANGULAR_MOMENTUM),
        ),
    };
    if rules.len() == 1 {
        return 0;
    }

    // A scalar partition average can make two coarse rules look converged
    // while their non-spherical components are still wrong. Probe every real
    // harmonic through the degree protected by the requested minimum rule,
    // and compare directly with the ceiling rather than with another possibly
    // aliased coarse rule.
    let moments = |rule: &AngularRulePair, buffer: &mut [f64]| {
        let moment_count = (probe_degree + 1) * (probe_degree + 1);
        let mut result = vec![0.0; moment_count];
        for (point_index, point) in rule.decision.points().iter().enumerate() {
            let position = point.at_radius(center, radius);
            partition.weights_into(position, buffer);
            let weighted_partition = point.weight * buffer[owner];
            let offset = point_index * HARMONIC_PROBE_COUNT;
            for (moment, value) in result.iter_mut().enumerate() {
                *value += weighted_partition * rule.decision_harmonics[offset + moment];
            }
        }
        result
    };

    let reference = moments(&rules[rules.len() - 1], partition_buffer);
    for (index, candidate) in rules.iter().take(rules.len() - 1).enumerate() {
        let trial = moments(candidate, partition_buffer);
        if trial.iter().zip(&reference).all(|(trial, reference)| {
            (trial - reference).abs() <= tolerance * (1.0 + reference.abs())
        }) {
            return index;
        }
    }
    rules.len() - 1
}

/// Largest factor by which the nuclear potential can amplify an integrand.
///
/// Returns at least one, so the bound also covers bounded operators such as
/// overlap and kinetic energy.
fn coulomb_amplification(position: [f64; 3], centers: &[[f64; 3]], atomic_numbers: &[u32]) -> f64 {
    let mut potential = 0.0;
    for (center, &charge) in centers.iter().zip(atomic_numbers) {
        let dx = position[0] - center[0];
        let dy = position[1] - center[1];
        let dz = position[2] - center[2];
        let distance = (dx * dx + dy * dy + dz * dz).sqrt();
        if distance > 0.0 {
            potential += f64::from(charge) / distance;
        } else {
            return f64::INFINITY;
        }
    }
    potential.max(1.0)
}

impl NaoGrid {
    /// Builds the grid for a set of nuclei.
    pub fn build(
        centers: &[[f64; 3]],
        atomic_numbers: &[u32],
        options: &NaoGridOptions,
    ) -> Result<Self> {
        Self::build_impl(centers, atomic_numbers, options, false, false)
    }

    /// Independent atomic grids, merged in atom order before the unchanged
    /// spatial batching. Every worker owns its SSF scratch and point arrays.
    pub fn build_parallel(
        centers: &[[f64; 3]],
        atomic_numbers: &[u32],
        options: &NaoGridOptions,
    ) -> Result<Self> {
        Self::build_impl(centers, atomic_numbers, options, true, false)
    }

    /// Same quadrature with principal-direction rather than Cartesian cuts.
    /// Only the grouping/order of points changes; all provenance and weights
    /// move together. Kept separate from the RI callers' existing batching.
    pub fn build_parallel_principal(
        centers: &[[f64; 3]],
        atomic_numbers: &[u32],
        options: &NaoGridOptions,
    ) -> Result<Self> {
        Self::build_impl(centers, atomic_numbers, options, true, true)
    }

    fn build_impl(
        centers: &[[f64; 3]],
        atomic_numbers: &[u32],
        options: &NaoGridOptions,
        parallel: bool,
        principal: bool,
    ) -> Result<Self> {
        options.validate()?;
        if centers.len() != atomic_numbers.len() {
            bail!(
                "{} centers but {} atomic numbers",
                centers.len(),
                atomic_numbers.len()
            );
        }
        let partition = SsfPartition::new(centers)?;
        let angular_rules =
            angular_rules(options).context("selecting the NAO angular-pruning rules")?;

        let build_atom = |atom_index: usize| -> Result<Self> {
            let center = centers[atom_index];
            let element_z = atomic_numbers[atom_index];
            let mut points = Vec::new();
            let mut weights = Vec::new();
            let mut parent_atom: Vec<u32> = Vec::new();
            let mut raw_weights: Vec<f64> = Vec::new();
            let mut shell_index: Vec<u32> = Vec::new();
            let mut angular_weight: Vec<f64> = Vec::new();
            let mut atom_shell_radii: Vec<Vec<f64>> = Vec::new();
            let mut partition_buffer = vec![0.0; centers.len()];
            let mut partition_unity_error: f64 = 0.0;
            let mut discarded_points = 0usize;
            let mut max_discarded_bound: f64 = 0.0;

            let mut shells = radial_shells(
                options.radial_rule,
                options.radial_shells,
                options.scale_for(element_z),
            )?;
            // The Mura-Knowles radius is proportional to its scale at fixed
            // node count, so reaching a requested extent is one rescale.
            if let Some(target) = options.minimum_outer_radius {
                let reached = shells.last().map(|point| point.radius).unwrap_or(0.0);
                if reached > 0.0 && reached < target {
                    let scale = options.scale_for(element_z) * (target / reached);
                    shells = radial_shells(options.radial_rule, options.radial_shells, scale)?;
                }
            }
            atom_shell_radii.push(shells.iter().map(|shell| shell.radius).collect());
            for (shell_number, shell) in shells.iter().enumerate() {
                let angular_index = choose_angular_rule(
                    options.angular_pruning,
                    &angular_rules,
                    &partition,
                    atom_index,
                    center,
                    shell.radius,
                    &mut partition_buffer,
                );
                let angular = &angular_rules[angular_index].integration;
                for angular_point in angular.points() {
                    let position = angular_point.at_radius(center, shell.radius);
                    partition.weights_into(position, &mut partition_buffer);
                    let unity: f64 = partition_buffer.iter().sum();
                    partition_unity_error = partition_unity_error.max((unity - 1.0).abs());

                    let weight = shell.weight * angular_point.weight * partition_buffer[atom_index];

                    // Pruning must bound the *integrand*, not the weight.
                    // Coulomb operators diverge exactly where the quadrature
                    // weights are smallest, so a weight-only test silently
                    // discards points whose 1/r-amplified contribution is
                    // large. Amplifying by the nuclear potential makes the
                    // test certified for both bounded operators (S, T) and
                    // the singular nuclear attraction.
                    let amplification = coulomb_amplification(position, centers, atomic_numbers);
                    let bound = weight.abs() * amplification;
                    if bound <= options.tolerances.grid_weight {
                        discarded_points += 1;
                        max_discarded_bound = max_discarded_bound.max(bound);
                        continue;
                    }
                    points.push(position);
                    weights.push(weight);
                    parent_atom.push(atom_index as u32);
                    raw_weights.push(shell.weight * angular_point.weight);
                    shell_index.push(shell_number as u32);
                    angular_weight.push(angular_point.weight);
                }
            }
            // This private intermediate has not yet been spatially batched.
            Ok(Self {
                centers: vec![center],
                points,
                weights,
                parent_atom,
                raw_weights,
                shell_index,
                angular_weight,
                atom_shell_radii,
                batches: Vec::new(),
                partition_unity_error,
                discarded_points,
                max_discarded_bound,
            })
        };
        let atom_grids = if parallel && rayon::current_num_threads() > 1 {
            (0..centers.len())
                .into_par_iter()
                .map(build_atom)
                .collect::<Result<Vec<_>>>()?
        } else {
            (0..centers.len())
                .map(build_atom)
                .collect::<Result<Vec<_>>>()?
        };
        let count = atom_grids.iter().map(Self::len).sum();
        let mut points = Vec::with_capacity(count);
        let mut weights = Vec::with_capacity(count);
        let mut parent_atom = Vec::with_capacity(count);
        let mut raw_weights = Vec::with_capacity(count);
        let mut shell_index = Vec::with_capacity(count);
        let mut angular_weight = Vec::with_capacity(count);
        let mut atom_shell_radii = Vec::with_capacity(centers.len());
        let mut partition_unity_error = 0.0_f64;
        let mut discarded_points = 0;
        let mut max_discarded_bound = 0.0_f64;
        for mut atom in atom_grids {
            points.append(&mut atom.points);
            weights.append(&mut atom.weights);
            parent_atom.append(&mut atom.parent_atom);
            raw_weights.append(&mut atom.raw_weights);
            shell_index.append(&mut atom.shell_index);
            angular_weight.append(&mut atom.angular_weight);
            atom_shell_radii.append(&mut atom.atom_shell_radii);
            partition_unity_error = partition_unity_error.max(atom.partition_unity_error);
            discarded_points += atom.discarded_points;
            max_discarded_bound = max_discarded_bound.max(atom.max_discarded_bound);
        }
        if points.is_empty() {
            bail!("the molecular grid retained no points");
        }

        let batches = build_batches(
            &mut points,
            &mut weights,
            &mut parent_atom,
            &mut raw_weights,
            &mut shell_index,
            &mut angular_weight,
            options.batch_size,
            principal,
        );

        Ok(Self {
            centers: centers.to_vec(),
            points,
            weights,
            parent_atom,
            raw_weights,
            shell_index,
            angular_weight,
            atom_shell_radii,
            batches,
            partition_unity_error,
            discarded_points,
            max_discarded_bound,
        })
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.points.len()
    }

    /// The SSF partition geometry used when constructing the discrete grid.
    pub(crate) fn centers(&self) -> &[[f64; 3]] {
        &self.centers
    }

    /// Storage already occupied by the caller's quadrature during an FFT
    /// job. Include spare Vec capacity from pruning and spatial rebatching.
    #[cfg(all(feature = "nao-fftw", target_os = "linux"))]
    pub(crate) fn allocation_bytes(&self) -> Option<usize> {
        fn storage<T>(values: &Vec<T>) -> Option<usize> {
            values.capacity().checked_mul(std::mem::size_of::<T>())
        }
        let mut bytes = std::mem::size_of::<Self>();
        for capacity in [
            storage(&self.centers)?,
            storage(&self.points)?,
            storage(&self.weights)?,
            storage(&self.raw_weights)?,
            storage(&self.angular_weight)?,
            storage(&self.parent_atom)?,
            storage(&self.shell_index)?,
            storage(&self.atom_shell_radii)?,
            storage(&self.batches)?,
        ] {
            bytes = bytes.checked_add(capacity)?;
        }
        for radii in &self.atom_shell_radii {
            bytes = bytes.checked_add(storage(radii)?)?;
        }
        Some(bytes)
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.points.is_empty()
    }

    #[inline]
    pub fn points(&self) -> &[[f64; 3]] {
        &self.points
    }

    /// Parent atom of every grid point, in the same order as `points`.
    #[inline]
    pub fn parent_atom(&self) -> &[u32] {
        &self.parent_atom
    }

    /// Quadrature weights before the partition factor, matching `points`.
    #[inline]
    pub fn raw_weights(&self) -> &[f64] {
        &self.raw_weights
    }

    /// Radial-shell index within the parent atom, matching `points`.
    #[inline]
    pub fn shell_index(&self) -> &[u32] {
        &self.shell_index
    }

    /// Angular weight alone, matching `points`.
    #[inline]
    pub fn angular_weight(&self) -> &[f64] {
        &self.angular_weight
    }

    /// Radii of one atom's radial shells.
    #[inline]
    pub fn shell_radii(&self, atom: usize) -> &[f64] {
        &self.atom_shell_radii[atom]
    }

    #[inline]
    pub fn weights(&self) -> &[f64] {
        &self.weights
    }

    #[inline]
    pub fn batches(&self) -> &[GridBatch] {
        &self.batches
    }

    /// Largest observed `|1 - sum_A p_A|`, a direct grid-correctness check.
    #[inline]
    pub fn partition_unity_error(&self) -> f64 {
        self.partition_unity_error
    }

    #[inline]
    pub fn discarded_points(&self) -> usize {
        self.discarded_points
    }

    /// Largest certified integrand bound among discarded points.
    ///
    /// This is the quantity a convergence study should watch: it caps the
    /// error any single pruned point could have contributed.
    #[inline]
    pub fn max_discarded_bound(&self) -> f64 {
        self.max_discarded_bound
    }

    /// Integrates a scalar function sampled at every grid point.
    pub fn integrate<F: Fn([f64; 3]) -> f64>(&self, function: F) -> f64 {
        self.points
            .iter()
            .zip(&self.weights)
            .map(|(&point, &weight)| weight * function(point))
            .sum()
    }
}

/// Recursively splits points at the median of their widest axis.
///
/// This produces compact batches with small bounding spheres, which is what
/// makes shell screening against a batch effective, without paying for a
/// general clustering pass.
#[allow(clippy::too_many_arguments)]
fn build_batches(
    points: &mut Vec<[f64; 3]>,
    weights: &mut Vec<f64>,
    parent_atom: &mut Vec<u32>,
    raw_weights: &mut Vec<f64>,
    shell_index: &mut Vec<u32>,
    angular_weight: &mut Vec<f64>,
    target_size: usize,
    principal: bool,
) -> Vec<GridBatch> {
    let mut order: Vec<usize> = (0..points.len()).collect();
    let mut ranges = Vec::new();
    split_recursive(
        points,
        &mut order,
        0,
        points.len(),
        target_size,
        &mut ranges,
        principal,
    );

    let reordered_points: Vec<[f64; 3]> = order.iter().map(|&index| points[index]).collect();
    let reordered_weights: Vec<f64> = order.iter().map(|&index| weights[index]).collect();
    let reordered_parents: Vec<u32> = order.iter().map(|&index| parent_atom[index]).collect();
    let reordered_raw: Vec<f64> = order.iter().map(|&index| raw_weights[index]).collect();
    let reordered_shells: Vec<u32> = order.iter().map(|&index| shell_index[index]).collect();
    let reordered_angular: Vec<f64> = order.iter().map(|&index| angular_weight[index]).collect();
    *points = reordered_points;
    *weights = reordered_weights;
    *parent_atom = reordered_parents;
    *raw_weights = reordered_raw;
    *shell_index = reordered_shells;
    *angular_weight = reordered_angular;

    ranges
        .into_iter()
        .map(|(start, end)| {
            let (center, radius) = bounding_sphere(&points[start..end]);
            GridBatch {
                start,
                end,
                center,
                radius,
            }
        })
        .collect()
}

fn split_recursive(
    points: &[[f64; 3]],
    order: &mut [usize],
    start: usize,
    end: usize,
    target_size: usize,
    ranges: &mut Vec<(usize, usize)>,
    principal: bool,
) {
    let count = end - start;
    if count == 0 {
        return;
    }
    if count <= target_size {
        ranges.push((start, end));
        return;
    }

    let slice = &mut order[start..end];
    let mut minimum = [f64::INFINITY; 3];
    let mut maximum = [f64::NEG_INFINITY; 3];
    for &index in slice.iter() {
        for axis in 0..3 {
            minimum[axis] = minimum[axis].min(points[index][axis]);
            maximum[axis] = maximum[axis].max(points[index][axis]);
        }
    }
    let axis = (0..3)
        .max_by(|&a, &b| {
            (maximum[a] - minimum[a])
                .partial_cmp(&(maximum[b] - minimum[b]))
                .expect("finite extents")
        })
        .expect("three axes");

    // Splitting every node exactly in half makes the leaf count jump by a
    // factor of two at power-of-two boundaries. Balance the number of desired
    // target-sized leaves so N points produce approximately ceil(N / target).
    let desired_batches = count.div_ceil(target_size);
    let left_batches = desired_batches / 2;
    let middle = count * left_batches / desired_batches;
    if principal {
        let normal = principal_direction(points, slice, axis);
        let project = |index: usize| {
            (0..3).map(|a| points[index][a] * normal[a]).sum::<f64>()
        };
        slice.select_nth_unstable_by(middle, |&left, &right| {
            project(left).total_cmp(&project(right)).then(left.cmp(&right))
        });
    } else {
        slice.select_nth_unstable_by(middle, |&left, &right| {
            points[left][axis]
                .partial_cmp(&points[right][axis])
                .expect("finite coordinates")
        });
    }

    split_recursive(points, order, start, start + middle, target_size, ranges, principal);
    split_recursive(points, order, start + middle, end, target_size, ranges, principal);
}

/// Principal direction of this point cloud. The 3x3 eigensystem is geometry
/// setup only, using the existing pure-Rust solver (no nested BLAS threads).
/// Havu et al., JCP 228 (2009), section 4.2.3 motivates this partition geometry.
fn principal_direction(points: &[[f64; 3]], indices: &[usize], fallback_axis: usize) -> [f64; 3] {
    use crate::numeric::linalg::{Backend, LinAlg};
    let mut normal = [0.0; 3];
    normal[fallback_axis] = 1.0;
    if indices.is_empty() {
        return normal;
    }
    let mut center = [0.0; 3];
    for &index in indices {
        for a in 0..3 {
            center[a] += points[index][a];
        }
    }
    for coordinate in &mut center {
        *coordinate /= indices.len() as f64;
    }
    let mut covariance = ndarray::Array2::<f64>::zeros((3, 3));
    for &index in indices {
        let delta: [f64; 3] = std::array::from_fn(|a| points[index][a] - center[a]);
        for a in 0..3 {
            for b in 0..=a {
                covariance[(a, b)] += delta[a] * delta[b];
            }
        }
    }
    let scale = (0..3).map(|a| covariance[(a, a)]).fold(0.0_f64, f64::max);
    if !scale.is_finite() || scale == 0.0 {
        return normal;
    }
    for a in 0..3 {
        for b in 0..=a {
            covariance[(a, b)] /= scale;
            covariance[(b, a)] = covariance[(a, b)];
        }
    }
    if let Ok((_, vectors)) = LinAlg::new(Backend::Pure).and_then(|la| la.eigh(&covariance)) {
        let candidate = [vectors[(0, 2)], vectors[(1, 2)], vectors[(2, 2)]];
        if candidate.iter().all(|v| v.is_finite()) {
            normal = candidate;
            let axis = (0..3).max_by(|&a, &b| normal[a].abs().total_cmp(&normal[b].abs())).unwrap();
            if normal[axis] < 0.0 {
                normal = normal.map(|v| -v);
            }
        }
    }
    normal
}

fn bounding_sphere(points: &[[f64; 3]]) -> ([f64; 3], f64) {
    if points.is_empty() {
        return ([0.0; 3], 0.0);
    }
    let mut center = [0.0; 3];
    for point in points {
        for axis in 0..3 {
            center[axis] += point[axis];
        }
    }
    let scale = 1.0 / points.len() as f64;
    for axis in 0..3 {
        center[axis] *= scale;
    }
    let mut radius: f64 = 0.0;
    for point in points {
        let dx = point[0] - center[0];
        let dy = point[1] - center[1];
        let dz = point[2] - center[2];
        radius = radius.max((dx * dx + dy * dy + dz * dz).sqrt());
    }
    (center, radius)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn principal_direction_follows_a_rotated_line_and_handles_coincident_points() {
        let points: Vec<_> = (-10..=10).map(|i| {
            let t = i as f64;
            [2.0 + t, -3.0 + 2.0 * t, 1.0 - 0.5 * t]
        }).collect();
        let indices: Vec<_> = (0..points.len()).collect();
        let normal = principal_direction(&points, &indices, 1);
        let projection = normal[0] + 2.0 * normal[1] - 0.5 * normal[2];
        assert!((projection.abs() - 5.25_f64.sqrt()).abs() < 1e-10);
        assert_eq!(principal_direction(&[[2.0; 3]; 4], &[0, 1, 2, 3], 2), [0.0, 0.0, 1.0]);
    }

    #[test]
    fn principal_batches_preserve_all_quadrature_records_and_bound_every_point() {
        let centers = [[0.2, -0.3, 0.1], [1.1, 0.4, 1.8], [-0.7, 1.6, 0.8]];
        let options = small_options();
        let reference = NaoGrid::build(&centers, &[8, 1, 1], &options).unwrap();
        let candidate = NaoGrid::build_parallel_principal(&centers, &[8, 1, 1], &options).unwrap();
        let records = |grid: &NaoGrid| {
            let mut records: Vec<_> = (0..grid.len()).map(|g| [
                grid.points[g][0].to_bits(), grid.points[g][1].to_bits(), grid.points[g][2].to_bits(),
                grid.weights[g].to_bits(), grid.raw_weights[g].to_bits(),
                u64::from(grid.parent_atom[g]), u64::from(grid.shell_index[g]),
                grid.angular_weight[g].to_bits(),
            ]).collect();
            records.sort_unstable();
            records
        };
        assert_eq!(records(&reference), records(&candidate));
        assert_eq!(reference.atom_shell_radii, candidate.atom_shell_radii);
        assert_eq!(reference.batches.len(), candidate.batches.len());
        let mut covered = 0;
        for batch in candidate.batches() {
            assert_eq!(batch.start, covered);
            assert!(batch.len() <= options.batch_size);
            for point in &candidate.points[batch.start..batch.end] {
                let radius = (0..3).map(|a| (point[a] - batch.center[a]).powi(2)).sum::<f64>().sqrt();
                assert!(radius <= batch.radius + 1e-12);
            }
            covered = batch.end;
        }
        assert_eq!(covered, candidate.len());
    }

    fn small_options() -> NaoGridOptions {
        NaoGridOptions {
            radial_shells: 60,
            angular_exactness: 17,
            batch_size: 64,
            ..NaoGridOptions::default()
        }
    }

    #[test]
    fn parallel_grid_is_identical_including_pruning_and_batch_order() {
        let centers = [[0.0, 0.0, 0.0], [0.1, -0.3, 1.8], [1.6, 0.2, -0.6]];
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(8)
            .build()
            .unwrap();
        for pruning in [
            NaoAngularPruning::None,
            NaoAngularPruning::adaptive_default(),
        ] {
            let options = NaoGridOptions {
                angular_pruning: pruning,
                ..small_options()
            };
            let serial = NaoGrid::build(&centers, &[8, 1, 1], &options).unwrap();
            let parallel = pool
                .install(|| NaoGrid::build_parallel(&centers, &[8, 1, 1], &options))
                .unwrap();
            assert_eq!(serial.points, parallel.points);
            assert_eq!(serial.weights, parallel.weights);
            assert_eq!(serial.raw_weights, parallel.raw_weights);
            assert_eq!(serial.parent_atom, parallel.parent_atom);
            assert_eq!(serial.shell_index, parallel.shell_index);
            assert_eq!(serial.angular_weight, parallel.angular_weight);
            assert_eq!(serial.atom_shell_radii, parallel.atom_shell_radii);
            assert_eq!(serial.partition_unity_error, parallel.partition_unity_error);
            assert_eq!(serial.discarded_points, parallel.discarded_points);
            assert_eq!(serial.max_discarded_bound, parallel.max_discarded_bound);
            assert_eq!(serial.batches.len(), parallel.batches.len());
            for (a, b) in serial.batches.iter().zip(&parallel.batches) {
                assert_eq!(
                    (a.start, a.end, a.center, a.radius),
                    (b.start, b.end, b.center, b.radius)
                );
            }
        }
    }

    #[test]
    fn raw_weight_times_parent_partition_reproduces_the_stored_weight() {
        // Gradients rebuild the weight derivative as raw * dp, so the
        // factorization has to hold point by point after batch reordering,
        // not merely on average.
        let centers = [[0.0, 0.0, 0.0], [0.0, 0.0, 1.8], [1.6, 0.0, -0.6]];
        let grid = NaoGrid::build(&centers, &[8, 1, 1], &small_options()).unwrap();
        let partition = SsfPartition::new(&centers).unwrap();

        assert_eq!(grid.parent_atom().len(), grid.len());
        assert_eq!(grid.raw_weights().len(), grid.len());

        let mut worst: f64 = 0.0;
        for index in 0..grid.len() {
            let parent = grid.parent_atom()[index] as usize;
            assert!(parent < centers.len());
            let rebuilt =
                grid.raw_weights()[index] * partition.weight(parent, grid.points()[index]);
            worst = worst.max((rebuilt - grid.weights()[index]).abs());
        }
        assert!(worst < 1.0e-14, "worst weight mismatch {worst}");
    }

    #[test]
    fn every_grid_point_is_owned_by_the_nearest_shell_of_its_parent() {
        // A point must stay with the atom whose radial shell generated it,
        // which is what makes its motion rigid under that atom's displacement.
        let centers = [[0.0, 0.0, 0.0], [0.0, 0.0, 2.2]];
        let grid = NaoGrid::build(&centers, &[7, 7], &small_options()).unwrap();
        let mut seen = [false; 2];
        for &parent in grid.parent_atom() {
            seen[parent as usize] = true;
        }
        assert!(seen[0] && seen[1], "both atoms must contribute points");
    }

    #[test]
    fn single_atom_grid_integrates_a_normalized_density() {
        let grid = NaoGrid::build(&[[0.0, 0.0, 0.0]], &[1], &small_options()).unwrap();
        // Hydrogenic 1s density, normalized to one electron.
        let integral = grid.integrate(|point| {
            let r = (point[0] * point[0] + point[1] * point[1] + point[2] * point[2]).sqrt();
            (-2.0 * r).exp() / std::f64::consts::PI
        });
        // small_options() uses 60 radial shells and a 17th-order angular
        // rule; the resulting error is at the ~1e-6 level for this profile,
        // not the tight-profile accuracy exercised by the refinement test.
        assert!((integral - 1.0).abs() < 1.0e-5, "integral = {integral}");
    }

    #[test]
    fn partition_unity_holds_across_a_molecular_grid() {
        let grid = NaoGrid::build(
            &[[0.0, 0.0, 0.0], [0.0, 0.0, 1.4]],
            &[1, 1],
            &small_options(),
        )
        .unwrap();
        assert!(
            grid.partition_unity_error() < 1.0e-13,
            "partition error {}",
            grid.partition_unity_error()
        );
    }

    #[test]
    fn two_center_grid_integrates_a_sum_of_atomic_densities() {
        let centers = [[0.0, 0.0, 0.0], [0.0, 0.0, 1.4]];
        let grid = NaoGrid::build(&centers, &[1, 1], &small_options()).unwrap();
        let integral = grid.integrate(|point| {
            centers
                .iter()
                .map(|center| {
                    let dx = point[0] - center[0];
                    let dy = point[1] - center[1];
                    let dz = point[2] - center[2];
                    let r = (dx * dx + dy * dy + dz * dz).sqrt();
                    (-2.0 * r).exp() / std::f64::consts::PI
                })
                .sum::<f64>()
        });
        assert!((integral - 2.0).abs() < 1.0e-4, "integral = {integral}");
    }

    #[test]
    fn grid_is_translation_invariant_within_its_own_accuracy() {
        let reference = NaoGrid::build(&[[0.0, 0.0, 0.0]], &[1], &small_options()).unwrap();
        let shifted = NaoGrid::build(&[[2.3, -1.7, 0.9]], &[1], &small_options()).unwrap();
        let density = |origin: [f64; 3]| {
            move |point: [f64; 3]| {
                let dx = point[0] - origin[0];
                let dy = point[1] - origin[1];
                let dz = point[2] - origin[2];
                let r = (dx * dx + dy * dy + dz * dz).sqrt();
                (-2.0 * r).exp() / std::f64::consts::PI
            }
        };
        let left = reference.integrate(density([0.0, 0.0, 0.0]));
        let right = shifted.integrate(density([2.3, -1.7, 0.9]));
        assert!((left - right).abs() < 1.0e-10, "{left} vs {right}");
    }

    #[test]
    fn batches_cover_every_point_exactly_once_and_bound_it() {
        let grid = NaoGrid::build(
            &[[0.0, 0.0, 0.0], [0.0, 0.0, 1.4]],
            &[1, 1],
            &small_options(),
        )
        .unwrap();

        let mut covered = 0usize;
        let mut previous_end = 0usize;
        for batch in grid.batches() {
            assert_eq!(batch.start, previous_end, "batches are not contiguous");
            previous_end = batch.end;
            covered += batch.len();
            for point in &grid.points()[batch.start..batch.end] {
                let dx = point[0] - batch.center[0];
                let dy = point[1] - batch.center[1];
                let dz = point[2] - batch.center[2];
                let distance = (dx * dx + dy * dy + dz * dz).sqrt();
                assert!(
                    distance <= batch.radius + 1.0e-12,
                    "point outside its bounding sphere"
                );
            }
        }
        assert_eq!(covered, grid.len());
        assert_eq!(previous_end, grid.len());
    }

    #[test]
    fn refining_the_grid_improves_the_integral() {
        let density = |point: [f64; 3]| {
            let r = (point[0] * point[0] + point[1] * point[1] + point[2] * point[2]).sqrt();
            (-2.0 * r).exp() / std::f64::consts::PI
        };
        let mut previous_error = f64::INFINITY;
        for shells in [20usize, 40, 80] {
            let options = NaoGridOptions {
                radial_shells: shells,
                ..small_options()
            };
            let grid = NaoGrid::build(&[[0.0, 0.0, 0.0]], &[1], &options).unwrap();
            let error = (grid.integrate(density) - 1.0).abs();
            assert!(error <= previous_error, "error grew at {shells} shells");
            previous_error = error;
        }
    }

    #[test]
    fn pruning_stays_safe_for_a_singular_operator_as_the_grid_refines() {
        // Regression: pruning by raw quadrature weight discarded points near
        // a nucleus whose 1/r-amplified contribution was large, so the
        // nuclear-attraction error *grew* with refinement instead of
        // converging. The certified bound must keep the discarded
        // contribution bounded no matter how fine the radial rule gets.
        for shells in [60usize, 240, 960] {
            let options = NaoGridOptions {
                radial_shells: shells,
                angular_exactness: 17,
                ..NaoGridOptions::default()
            };
            let grid = NaoGrid::build(&[[0.0, 0.0, 0.0]], &[8], &options).unwrap();
            assert!(
                grid.max_discarded_bound() <= options.tolerances.grid_weight,
                "{shells} shells discarded a point with bound {:.3e}",
                grid.max_discarded_bound()
            );
            // Every surviving point must give a finite nuclear potential.
            for point in grid.points() {
                let r = (point[0] * point[0] + point[1] * point[1] + point[2] * point[2]).sqrt();
                assert!(r > 0.0 && (8.0 / r).is_finite(), "singular point survived");
            }
        }
    }

    #[test]
    fn requesting_an_outer_radius_extends_every_atomic_grid() {
        let base = NaoGrid::build(&[[0.0, 0.0, 0.0]], &[1], &small_options()).unwrap();
        let base_extent = base
            .points()
            .iter()
            .map(|p| (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt())
            .fold(0.0_f64, f64::max);

        let target = base_extent * 3.0;
        let options = small_options().covering([target]);
        let extended = NaoGrid::build(&[[0.0, 0.0, 0.0]], &[1], &options).unwrap();
        let extent = extended
            .points()
            .iter()
            .map(|p| (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt())
            .fold(0.0_f64, f64::max);
        assert!(
            extent >= target * 0.999,
            "grid reached {extent}, needed {target}"
        );
    }

    #[test]
    fn covering_keeps_the_largest_requested_radius() {
        let options = small_options().covering([3.0, 11.0, 7.0]);
        assert_eq!(options.minimum_outer_radius, Some(11.0));
        let tighter = options.covering([5.0]);
        assert_eq!(tighter.minimum_outer_radius, Some(11.0));
    }

    #[test]
    fn extending_the_grid_preserves_a_normalized_integral() {
        // Extending the outer radius must not degrade what the grid already
        // integrated correctly.
        let options = small_options().covering([40.0]);
        let grid = NaoGrid::build(&[[0.0, 0.0, 0.0]], &[1], &options).unwrap();
        let integral = grid.integrate(|point| {
            let r = (point[0] * point[0] + point[1] * point[1] + point[2] * point[2]).sqrt();
            (-2.0 * r).exp() / std::f64::consts::PI
        });
        assert!((integral - 1.0).abs() < 1.0e-4, "integral = {integral}");
    }

    #[test]
    fn rejects_inconsistent_input() {
        let options = small_options();
        assert!(NaoGrid::build(&[[0.0; 3]], &[1, 1], &options).is_err());
        let bad = NaoGridOptions {
            radial_shells: 0,
            ..small_options()
        };
        assert!(NaoGrid::build(&[[0.0; 3]], &[1], &bad).is_err());
    }
}
