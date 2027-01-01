//! Construction and storage of atom-centred molecular integration grids.
//!
//! This layer combines radial nodes, Lebedev directions, and Becke atomic
//! fractions. It does not evaluate basis functions or densities. Coordinates
//! and weights are stored in separate contiguous arrays so later AO kernels
//! can traverse one component without loading an unrelated point object.

use anyhow::{bail, Context, Result};
use std::ops::Range;
mod spatial;

use crate::molecule::Molecule;

use rayon::prelude::*;

use super::grid_pruning::{
    candidate_angular_orders, new_amg_model, new_cache, plan_atom_angular_orders,
};
use super::grid_pruning_amg::AmgModel;
use super::grid_trajectory_freeze::GridPlans;
use super::lebedev::{LebedevGrid, LebedevWeightNormalization};
use super::partition::{grid_centers, BeckePartition, BeckeRadiusAdjustment};
use super::radial::{radial_grid, RadialScheme};

pub use super::grid_pruning::GridPruning;

/// User-controlled choices that determine molecular quadrature accuracy.
#[derive(Clone, Debug, PartialEq)]
pub struct MolecularGridOptions {
    /// Radial transformation used on every atom.
    pub radial_scheme: RadialScheme,
    /// Number of radial nodes generated for each atom.
    pub radial_points: usize,
    /// Supported Lebedev point count used on every radial shell that
    /// pruning does not reduce. Acts as the ceiling `pruning` prunes below.
    pub angular_points: usize,
    /// Heteronuclear atomic-size correction in the Becke partition.
    pub radius_adjustment: BeckeRadiusAdjustment,
    /// Discards final molecular weights with magnitude at or below this value.
    /// Zero disables final weight-cutoff filtering; angular pruning is controlled separately.
    pub weight_cutoff: f64,
    /// Reduction of the angular grid at radial shells that do not need the
    /// full `angular_points` order. Production DFT defaults to AMG pruning
    /// (`GridPruning::amg_default`, frozen topology), which keeps the energy a
    /// continuous function of the geometry; `GridPruning::None` remains
    /// available for unpruned reference calculations.
    pub pruning: GridPruning,
}

impl Default for MolecularGridOptions {
    fn default() -> Self {
        Self {
            radial_scheme: RadialScheme::default(),
            radial_points: 75,
            angular_points: 302,
            radius_adjustment: BeckeRadiusAdjustment::default(),
            weight_cutoff: 0.0,
            pruning: GridPruning::amg_default(),
        }
    }
}

/// A discrete, four-step choice of grid density, given in place of manually
/// choosing radial and angular point counts.
///
/// The point counts below were chosen independently for this project.
/// `Standard` reproduces the values this project has validated against
/// external references and used for its own performance benchmarking (75
/// radial points and a 302-point Lebedev ceiling), so it is also
/// `MolecularGridOptions`'s `Default`. `Coarse` and `Economy` trade accuracy
/// for a smaller grid; `Fine` spends more points than `Standard` needs for
/// ordinary chemical accuracy, for calculations that specifically call for
/// tighter quadrature (for instance, validating a new functional
/// implementation against an external reference).
///
/// Every level's `angular_points` is a ceiling, not a fixed per-shell count:
/// with production-default adaptive pruning, shells use no more than that
/// ceiling. Setting `pruning` to `GridPruning::None` restores the unpruned
/// reference grid.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum GridLevel {
    /// Cheapest available preset. Suitable for quick, approximate screening,
    /// not for production energies or gradients.
    Coarse,
    /// A budget preset between `Coarse` and `Standard`.
    Economy,
    /// This project's validated, benchmarked grid: 75 radial points, 302
    /// Lebedev point ceiling with adaptive pruning. Matches
    /// `MolecularGridOptions::default()`.
    #[default]
    Standard,
    /// Denser than `Standard`, for calculations that specifically need
    /// tighter quadrature than ordinary chemical accuracy requires.
    Fine,
}

impl GridLevel {
    /// Numbers this project uses for the level, for a compact diagnostic
    /// label (see `name`) independent of the enum variant's own name.
    pub const fn level_number(self) -> u8 {
        match self {
            Self::Coarse => 1,
            Self::Economy => 2,
            Self::Standard => 3,
            Self::Fine => 4,
        }
    }

    /// Recovers a level from its number (see `level_number`).
    pub const fn from_level_number(level_number: u8) -> Option<Self> {
        match level_number {
            1 => Some(Self::Coarse),
            2 => Some(Self::Economy),
            3 => Some(Self::Standard),
            4 => Some(Self::Fine),
            _ => None,
        }
    }

    /// Radial point count used by this level.
    pub const fn radial_points(self) -> usize {
        match self {
            Self::Coarse => 35,
            Self::Economy => 50,
            Self::Standard => 75,
            Self::Fine => 99,
        }
    }

    /// Lebedev angular point count used by this level.
    ///
    /// Every value here is one of `lebedev::SUPPORTED_LEBEDEV_RULES`, so
    /// `MolecularGridOptions::validate` accepts every level unconditionally.
    pub const fn angular_points(self) -> usize {
        match self {
            Self::Coarse => 110,
            Self::Economy => 194,
            Self::Standard => 302,
            Self::Fine => 590,
        }
    }

    /// Label printed in DFT calculation diagnostics.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Coarse => "coarse (level 1)",
            Self::Economy => "economy (level 2)",
            Self::Standard => "standard (level 3)",
            Self::Fine => "fine (level 4)",
        }
    }
}

impl MolecularGridOptions {
    /// Builds an adaptively pruned grid at one of this project's four
    /// discrete density presets, leaving the radial scheme and Becke
    /// partition at their own defaults. Use struct-update syntax afterward
    /// to override any setting.
    pub fn from_level(level: GridLevel) -> Self {
        Self {
            radial_points: level.radial_points(),
            angular_points: level.angular_points(),
            weight_cutoff: 0.0,
            ..Self::default()
        }
    }

    /// Rejects ambiguous or physically invalid quadrature settings.
    pub fn validate(&self) -> Result<()> {
        if self.radial_points == 0 {
            bail!("DFT radial_points must be greater than zero");
        }
        if !self.weight_cutoff.is_finite() || self.weight_cutoff < 0.0 {
            bail!("DFT weight_cutoff must be finite and nonnegative");
        }
        // Construction performs the authoritative supported-rule lookup.
        LebedevGrid::from_point_count(self.angular_points, LebedevWeightNormalization::SolidAngle)
            .map_err(|error| anyhow::anyhow!(error))?;
        self.pruning.validate(self.angular_points)?;
        Ok(())
    }
}

/// One atom's contribution to the molecular grid, generated independently of
/// every other atom's and concatenated in atom order afterward.
struct AtomGridPart {
    x: Vec<f64>,
    y: Vec<f64>,
    z: Vec<f64>,
    weights: Vec<f64>,
    base_weights: Vec<f64>,
    candidate_points: usize,
    discarded_absolute_weight: f64,
}

/// Point-count and discarded-weight diagnostics for one molecular grid.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct MolecularGridStatistics {
    /// Points before the optional final-weight cutoff.
    pub candidate_points: usize,
    /// Points stored and used by integration.
    pub retained_points: usize,
    /// Sum of absolute weights rejected by the cutoff.
    pub discarded_absolute_weight: f64,
    /// Radial shells over all atoms.
    pub shells: usize,
    /// Shells whose pruning-selected order exceeded the angular ceiling and
    /// were reduced to it. Only `GridPruning::Amg` can select above the
    /// ceiling; every other scheme reports zero.
    pub ceiling_capped_shells: usize,
    /// Wall time spent deciding per-shell angular orders, in seconds.
    pub planning_seconds: f64,
}

/// Complete molecular quadrature in structure-of-arrays layout.
#[derive(Clone, Debug)]
pub struct MolecularGrid {
    /// One-time point values collected only by the fixed-geometry grid experiment.
    /// The batch start refers to the final, spatially sorted quadrature.
    #[cfg(all(test, feature = "libxc"))]
    pub(crate) pilot_data: Option<std::sync::Arc<std::sync::Mutex<Vec<[f64; 2]>>>>,
    x: Vec<f64>,
    y: Vec<f64>,
    z: Vec<f64>,
    weights: Vec<f64>,
    base_weights: Vec<f64>,
    owners: Vec<usize>,
    /// Actual angular order per radial shell, in atom and radial order.
    /// Frozen trajectories can share settings yet use different shell plans.
    /// A result retains this small array without retaining all grid points.
    pub(crate) angular_orders: std::sync::Arc<[usize]>,
    statistics: MolecularGridStatistics,
}

impl MolecularGrid {
    /// Keep a strict subset of nodes and replace their weights for a
    /// fixed-geometry quadrature audit. Indices must be unique. The angular
    /// orders retain the provenance of the parent rule. This object cannot be
    /// used for moving-grid derivatives.
    #[cfg(all(test, feature = "libxc"))]
    pub(crate) fn positive_subset(&self, selected: &[(usize, f64)]) -> Result<Self> {
        anyhow::ensure!(!selected.is_empty(), "empty XC subset");
        let mut used = vec![false; self.len()];
        let mut out = Self {
            x: Vec::with_capacity(selected.len()),
            y: Vec::with_capacity(selected.len()),
            z: Vec::with_capacity(selected.len()),
            owners: Vec::with_capacity(selected.len()),
            weights: Vec::with_capacity(selected.len()),
            base_weights: Vec::with_capacity(selected.len()),
            pilot_data: None,
            angular_orders: self.angular_orders.clone(),
            statistics: self.statistics,
        };
        for &(i, w) in selected {
            anyhow::ensure!(
                i < self.len() && !used[i] && w.is_finite() && w > 0. && self.weights[i] > 0.,
                "invalid positive node"
            );
            used[i] = true;
            out.x.push(self.x[i]);
            out.y.push(self.y[i]);
            out.z.push(self.z[i]);
            out.owners.push(self.owners[i]);
            out.weights.push(w);
            let base = self.base_weights[i] * (w / self.weights[i]);
            anyhow::ensure!(base.is_finite() && base > 0., "invalid base weight");
            out.base_weights.push(base);
        }
        out.statistics.retained_points = selected.len();
        out.statistics.discarded_absolute_weight += self
            .weights
            .iter()
            .zip(used)
            .filter_map(|(&w, keep)| (!keep).then_some(w.abs()))
            .sum::<f64>();
        Ok(out)
    }

    /// Scale the final molecular weights and the parent radial-angular weights
    /// consistently in the opt-in fixed-geometry quadrature tests. Never call
    /// this on a moving grid without differentiating the factors as well.
    #[cfg(all(test, feature = "libxc"))]
    pub(crate) fn scale_positive_weights(&mut self, factors: &[f64]) -> Result<()> {
        anyhow::ensure!(
            factors.len() == self.len()
                && factors
                    .iter()
                    .zip(&self.weights)
                    .all(|(&f, &w)| { f > 0. && w > 0. && (w * f).is_finite() && w * f > 0. }),
            "expected one strictly positive quadrature weight per retained point"
        );
        for ((w, base), f) in self
            .weights
            .iter_mut()
            .zip(&mut self.base_weights)
            .zip(factors)
        {
            *w *= f;
            *base *= f;
        }
        Ok(())
    }

    /// Allocated coordinate/weight/owner storage retained across SCF and gradient.
    pub(crate) fn storage_bytes(&self) -> Result<usize> {
        let floats = [
            self.x.capacity(),
            self.y.capacity(),
            self.z.capacity(),
            self.weights.capacity(),
            self.base_weights.capacity(),
        ]
        .into_iter()
        .try_fold(0usize, |total, n| total.checked_add(n))
        .ok_or_else(|| anyhow::anyhow!("molecular-grid storage overflow"))?;
        crate::numeric::memory::array_bytes::<f64>(floats)
            .and_then(|n| {
                n.checked_add(crate::numeric::memory::array_bytes::<usize>(
                    self.owners.capacity().checked_add(self.angular_orders.len())?,
                )?)
            })
            .ok_or_else(|| anyhow::anyhow!("molecular-grid storage overflow"))
    }

    /// Builds the uncontracted molecular quadrature for a fixed geometry.
    pub fn build(molecule: &Molecule, options: &MolecularGridOptions) -> Result<Self> {
        options.validate()?;
        if molecule.atom.is_empty() {
            bail!("a molecular DFT grid requires at least one atom");
        }

        let (centers, charges) = grid_centers(molecule);
        let partition = BeckePartition::new(&centers, &charges, options.radius_adjustment)?;
        let pruning_cache = new_cache(options.pruning, options.angular_points)?;
        // Resolve the scope on the driver thread. Only immutable angular
        // orders go to the Rayon workers. Each independent calculation
        // plans from its own geometry, even for identical element lists.
        let scope = GridPlans::active(options.pruning);
        let frozen = scope.as_ref().and_then(|plans| plans.find(options, &charges));
        let amg_model = if frozen.is_some() {
            None
        } else {
            new_amg_model(options.pruning, &centers, &charges, options.angular_points)?
        };

        // Angular orders are decided for every shell of every atom before
        // any point is generated. The per-shell schemes could decide inside
        // the point loop, but AMG smooths its profile along the radial grid
        // and so needs the whole atom first; one planning pass serves both.
        let planning_started = std::time::Instant::now();
        let plans = molecule
            .atom
            .par_iter()
            .enumerate()
            .map(|(owner, atom)| {
                let radial =
                    radial_grid(options.radial_scheme, options.radial_points, atom.grid_charge())?;
                if let Some(frozen) = &frozen {
                    let plan = &frozen[owner];
                    if plan.orders.len() != radial.len() {
                        bail!("frozen grid has {} shells for an atom with {} radial points", plan.orders.len(), radial.len());
                    }
                    return Ok((radial, plan.clone()));
                }
                let mut partition_weights = vec![0.0; molecule.atom.len()];
                let mut partition_distances = vec![0.0; molecule.atom.len()];
                let plan = plan_atom_angular_orders(
                    options.pruning,
                    &pruning_cache,
                    amg_model.as_ref(),
                    &partition,
                    owner,
                    atom.coord,
                    atom.grid_charge(),
                    &radial,
                    options.angular_points,
                    &mut partition_weights,
                    &mut partition_distances,
                )?;
                Ok((radial, plan))
            })
            .collect::<Result<Vec<_>>>()?;
        let planning_seconds = planning_started.elapsed().as_secs_f64();
        if let Some(model) = &amg_model {
            print_amg_summary(molecule, &plans, options, model, planning_seconds);
        }
        // Every angular rule the selected pruning scheme can pick is built
        // once, up front, and then shared immutably by every atom. Building
        // eagerly (rather than filling a cache lazily as orders are first
        // selected) is what lets the per-atom work below run concurrently:
        // there is no shared mutable state left in the inner loops.
        let angular_rules = candidate_angular_orders(options.pruning, options.angular_points)
            .into_iter()
            .map(|points| {
                LebedevGrid::from_point_count(points, LebedevWeightNormalization::SolidAngle)
                    .map(|rule| (points, rule))
                    .map_err(|error| anyhow::anyhow!(error))
            })
            .collect::<Result<std::collections::HashMap<_, _>>>()?;
        let largest_angular = angular_rules
            .values()
            .map(LebedevGrid::len)
            .max()
            .unwrap_or(0);
        // Only a capacity hint: pruning can reduce how many angular points a
        // shell actually uses, so the true point count is accumulated below
        // as each shell is generated, not assumed equal to this upper bound.
        let capacity_estimate = options
            .radial_points
            .checked_mul(largest_angular)
            .context("molecular DFT grid point count overflow")?;

        // Atoms are independent, so each one's shells are generated
        // concurrently and the parts are concatenated in ascending atom order
        // afterward. Ordering the merge by atom rather than by completion
        // keeps the assembled grid, and therefore every quantity later summed
        // over it, identical to the serial result regardless of worker count.
        let atom_parts = molecule
            .atom
            .par_iter()
            .enumerate()
            .map(|(owner, atom)| -> Result<AtomGridPart> {
                let mut part = AtomGridPart {
                    x: Vec::with_capacity(capacity_estimate),
                    y: Vec::with_capacity(capacity_estimate),
                    z: Vec::with_capacity(capacity_estimate),
                    weights: Vec::with_capacity(capacity_estimate),
                    base_weights: Vec::with_capacity(capacity_estimate),
                    candidate_points: 0,
                    discarded_absolute_weight: 0.0,
                };
                let mut partition_weights = vec![0.0; molecule.atom.len()];
                let mut partition_distances = vec![0.0; molecule.atom.len()];
                let (radial, plan) = &plans[owner];
                for (radial_point, &shell_angular_points) in radial.iter().zip(&plan.orders) {
                    let radial_weight = radial_point.radius.powi(2) * radial_point.weight;
                    let shell_angular = angular_rules
                        .get(&shell_angular_points)
                        .expect("pruning returned an angular order that was not prebuilt");
                    part.candidate_points += shell_angular.len();
                    for angular_point in shell_angular.points() {
                        let point = angular_point.at_radius(atom.coord, radial_point.radius);
                        partition.weights_with_scratch(
                            point,
                            &mut partition_weights,
                            &mut partition_distances,
                        );
                        let weight =
                            radial_weight * angular_point.weight * partition_weights[owner];
                        if weight.abs() <= options.weight_cutoff {
                            part.discarded_absolute_weight += weight.abs();
                            continue;
                        }
                        part.x.push(point[0]);
                        part.y.push(point[1]);
                        part.z.push(point[2]);
                        part.weights.push(weight);
                        part.base_weights.push(radial_weight * angular_point.weight);
                    }
                }
                Ok(part)
            })
            .collect::<Result<Vec<_>>>()?;

        let total_points = atom_parts.iter().map(|part| part.weights.len()).sum();
        let mut grid = Self {
            #[cfg(all(test, feature = "libxc"))]
            pilot_data: None,
            x: Vec::with_capacity(total_points),
            y: Vec::with_capacity(total_points),
            z: Vec::with_capacity(total_points),
            weights: Vec::with_capacity(total_points),
            base_weights: Vec::with_capacity(total_points),
            owners: Vec::with_capacity(total_points),
            angular_orders: plans.iter().flat_map(|(_, plan)| plan.orders.iter().copied()).collect(),
            statistics: MolecularGridStatistics {
                shells: plans.iter().map(|(_, plan)| plan.orders.len()).sum(),
                ceiling_capped_shells: plans.iter().map(|(_, plan)| plan.capped_shells).sum(),
                planning_seconds,
                ..MolecularGridStatistics::default()
            },
        };
        for (owner, part) in atom_parts.into_iter().enumerate() {
            grid.statistics.candidate_points += part.candidate_points;
            grid.statistics.discarded_absolute_weight += part.discarded_absolute_weight;
            grid.owners
                .resize(grid.owners.len() + part.weights.len(), owner);
            grid.x.extend(part.x);
            grid.y.extend(part.y);
            grid.z.extend(part.z);
            grid.weights.extend(part.weights);
            grid.base_weights.extend(part.base_weights);
        }

        grid.statistics.retained_points = grid.weights.len();
        if let Some(scope) = scope {
            if frozen.is_none() {
                scope.remember(options, charges, plans.into_iter().map(|(_, plan)| plan));
                println!(
                    "DFT grid: angular orders frozen for this calculation ({} atoms, {} angular points)",
                    molecule.atom.len(), grid.statistics.candidate_points
                );
            }
        }
        Ok(grid)
    }

    /// Number of points retained after optional weight pruning.
    pub fn len(&self) -> usize {
        self.weights.len()
    }

    /// True only when the selected cutoff removed every point.
    pub fn is_empty(&self) -> bool {
        self.weights.is_empty()
    }

    /// Grid construction and pruning statistics.
    pub const fn statistics(&self) -> MolecularGridStatistics {
        self.statistics
    }

    /// Returns one point without constructing a permanent array-of-structures.
    #[inline]
    pub fn point(&self, index: usize) -> [f64; 3] {
        [self.x[index], self.y[index], self.z[index]]
    }

    /// Read-only final molecular quadrature weights.
    pub fn weights(&self) -> &[f64] {
        &self.weights
    }

    /// Radial-Jacobian times angular-rule weights before Becke partitioning.
    /// This is retained so moving-grid response can change only the molecular
    /// partition while preserving radial/angular topology exactly.
    pub(crate) fn base_weights(&self) -> &[f64] {
        &self.base_weights
    }

    /// Atom that generated each radial-angular point.
    pub fn owners(&self) -> &[usize] {
        &self.owners
    }

    /// Moves every radial/angular point rigidly with its owner atom and
    /// recomputes Becke fractions at a new geometry without changing point
    /// count, ordering, angular pruning, or weight-cutoff membership.
    pub(crate) fn rebuild_with_frozen_topology(
        &self,
        reference_centers: &[[f64; 3]],
        molecule: &Molecule,
        radius_adjustment: BeckeRadiusAdjustment,
    ) -> Result<Self> {
        if reference_centers.len() != molecule.atom.len() {
            bail!("moving-grid topology reference and molecule atom counts differ");
        }
        if self
            .owners
            .iter()
            .any(|&owner| owner >= reference_centers.len())
        {
            bail!("moving-grid topology contains an invalid owner atom");
        }
        let (new_centers, charges) = grid_centers(molecule);
        let partition = BeckePartition::new(&new_centers, &charges, radius_adjustment)?;
        let mut rebuilt = self.clone();
        let mut fractions = vec![0.0; molecule.atom.len()];
        for point in 0..self.len() {
            let owner = self.owners[point];
            let moved = std::array::from_fn(|axis| {
                self.point(point)[axis] + new_centers[owner][axis] - reference_centers[owner][axis]
            });
            partition.weights(moved, &mut fractions);
            rebuilt.x[point] = moved[0];
            rebuilt.y[point] = moved[1];
            rebuilt.z[point] = moved[2];
            rebuilt.weights[point] = self.base_weights[point] * fractions[owner];
        }
        Ok(rebuilt)
    }

    /// Borrows a contiguous range for memory-sized AO processing.
    pub fn batch(&self, range: Range<usize>) -> MolecularGridBatch<'_> {
        assert!(range.start <= range.end && range.end <= self.len());
        MolecularGridBatch {
            x: &self.x[range.clone()],
            y: &self.y[range.clone()],
            z: &self.z[range.clone()],
            weights: &self.weights[range.clone()],
            owners: &self.owners[range],
        }
    }
}

/// One-off report of what AMG pruning decided, printed when the grid is
/// built so the user can see whether the threshold or the ceiling chose the
/// shells and what the planning cost. Grouped by element because the
/// profile is a property of the element's environment, not of the atom index.
fn print_amg_summary(
    molecule: &Molecule,
    plans: &[(Vec<super::radial::RadialPoint>, super::grid_pruning::AtomAngularPlan)],
    options: &MolecularGridOptions,
    model: &AmgModel,
    planning_seconds: f64,
) {
    let shells: usize = plans.iter().map(|(_, plan)| plan.orders.len()).sum();
    let points: usize = plans.iter().map(|(_, plan)| plan.orders.iter().sum::<usize>()).sum();
    let capped: usize = plans.iter().map(|(_, plan)| plan.capped_shells).sum();
    let smoothed: usize = plans.iter().map(|(_, plan)| plan.smoothed_shells).sum();
    let floored: usize = plans.iter().map(|(_, plan)| plan.floored_shells).sum();
    println!(
        "AMG angular pruning: {} atoms, {} shells, {} angular points ({:.1}/shell, ceiling {}), T_ang {:.1e}, {} shells capped at the ceiling, {} smoothed, {} floored, planned in {:.3} s",
        molecule.atom.len(),
        shells,
        points,
        points as f64 / shells.max(1) as f64,
        options.angular_points,
        model.angular_threshold(),
        capped,
        smoothed,
        floored,
        planning_seconds,
    );
    let mut elements: Vec<u8> = molecule.atom.iter().map(|atom| atom.grid_charge()).collect();
    elements.sort_unstable();
    elements.dedup();
    for element in elements {
        let mut count = 0usize;
        let mut element_points = 0usize;
        let mut element_shells = 0usize;
        let mut lowest = usize::MAX;
        let mut highest = 0usize;
        let mut at_ceiling = 0usize;
        for (atom, (_, plan)) in molecule.atom.iter().zip(plans) {
            if atom.grid_charge() != element {
                continue;
            }
            count += 1;
            element_shells += plan.orders.len();
            for &order in &plan.orders {
                element_points += order;
                lowest = lowest.min(order);
                highest = highest.max(order);
                at_ceiling += usize::from(order == options.angular_points);
            }
        }
        println!(
            "  Z={element:<2} {count:>3} atoms: {:.1} points/shell, orders {lowest}..{highest}, {at_ceiling}/{element_shells} shells at the ceiling",
            element_points as f64 / element_shells.max(1) as f64,
        );
    }
}

/// Borrowed point batch consumed by AO and XC integration kernels.
#[derive(Clone, Copy, Debug)]
pub struct MolecularGridBatch<'a> {
    pub x: &'a [f64],
    pub y: &'a [f64],
    pub z: &'a [f64],
    pub weights: &'a [f64],
    pub owners: &'a [usize],
}

impl MolecularGridBatch<'_> {
    /// Number of points represented by every borrowed component slice.
    pub fn len(&self) -> usize {
        self.weights.len()
    }

    /// True only for an empty range.
    pub fn is_empty(&self) -> bool {
        self.weights.is_empty()
    }

    /// Reconstructs one coordinate for shell evaluation.
    #[inline]
    pub fn point(&self, index: usize) -> [f64; 3] {
        [self.x[index], self.y[index], self.z[index]]
    }
}
