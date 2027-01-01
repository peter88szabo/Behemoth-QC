//! Optional, per-radial-shell reduction of the angular grid.
//!
//! The molecular grid's cost is dominated by how many angular points are
//! evaluated at every radial shell of every atom. A fixed angular order
//! large enough to resolve the most demanding shell -- typically one in the
//! bonding region, where a neighboring atom's Becke partition boundary cuts
//! across the shell -- wastes points at every other shell: close to the
//! nucleus the partition weight is essentially the constant 1.0 (no angular
//! structure to resolve at all), and far from every atom it settles again.
//! Pruning trades a fixed angular order for a per-shell one, chosen no
//! larger than it needs to be.
//!
//! The following independent schemes are offered:
//!
//! - `Adaptive` picks the angular order per shell so that a convergence
//!   criterion is met to within a requested tolerance, bounded below by a
//!   minimum order. Successive Lebedev rules compare only the sphere-average
//!   Becke partition weight, not density, tau, XC energy, or force error.
//!   Agreement of this proxy is not an XC accuracy guarantee.
//! - `TightAdaptive` uses a fixed radial-shell schedule inspired by Psi4's
//!   ROBUST pruning: degree 7 near the nucleus, nominal degree minus 6 in
//!   the next quarter, and the full angular rule throughout the outer half.
//!   Despite its input name, it does not use an adaptive error estimator.
//!   It preserves every requested radial node and does not inspect density
//!   or partition averages. See Psi4's `RadialPruneMgr::ShellPruning`:
//!   <https://github.com/psi4/psi4/blob/master/psi4/src/psi4/libfock/cubature.cc>.
//! - `StaticThreshold` picks angular order from a fixed rule keyed on the
//!   ratio of the shell radius to a tabulated atomic radius, with no
//!   per-shell convergence check, so it is cheaper to evaluate than
//!   `Adaptive`. The thresholds and the two-level (full order inside a
//!   "bonding window", reduced order elsewhere) shape are an independently
//!   chosen parameterization for this project, not derived from any
//!   external source.
//! - `CorePruned` replaces the tight schedule's overresolved middle region
//!   with several angular degrees while raising its core rule to degree 11.
//! - `Multizone` selects angular degrees from element-scaled physical radii,
//!   inspired by FHI-aims' fixed species grids, not by its numerical tables.
//! - `MultizoneLight` extends the reduced-angular hydrogen zones of Multizone.
//!   Its force error must be checked for the intended system and grid.
//! - `MultizoneLoose` extends those hydrogen zones further for a looser
//!   calibrated force tolerance, without changing either existing mode.
//!   These experimental modes use H/C/O schedules with a TightAdaptive
//!   fallback for other elements. None estimates density or force error.
//! - `Amg` is the Molpro-style density-aware scheme of `grid_pruning_amg.rs`:
//!   a Slater-atom model of the XC integrand is integrated on every shell
//!   with each candidate rule and the smallest rule matching a 1202-point
//!   probe to within a threshold is kept. Unlike the fixed schedules it is
//!   planned per atom (its smoothing needs the whole radial profile), so it
//!   goes through `plan_atom_angular_orders`, not the per-shell chooser.
//!
//! `MolecularGridOptions` uses AMG pruning (`amg_default`, frozen topology) by
//! default for production DFT. `Adaptive` re-selects its shell orders from
//! the current geometry, so its point set -- and the energy -- jump when atoms
//! move by as little as 1e-3 bohr (CH...NH3 UKS PBE0/def2-SVP: ~1e-5 Eh steps,
//! finite-difference forces off by ~3e-3 Eh/bohr). It is continuous only while
//! a `TrajectoryGridFreeze` is engaged (MD, geometry optimisation, scans).
//! `GridPruning::None` remains an explicit option for reference calculations
//! in which every shell must retain the full requested angular order.

use anyhow::{bail, Result};

use super::grid_pruning_amg::{AmgModel, ANGULAR_THRESHOLD_FRACTION, NEIGHBOUR_FACTOR};
use super::lebedev::{LebedevGrid, LebedevWeightNormalization, SUPPORTED_LEBEDEV_RULES};
use super::partition::{bragg_slater_radius_bohr, BeckePartition};
use super::radial::RadialPoint;

/// Controls whether, and how aggressively, the angular grid is reduced at
/// radial shells that do not need its full requested order.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum GridPruning {
    /// Every radial shell uses the grid's full requested angular order.
    /// This reproduces the project's original, validated grid exactly.
    #[default]
    None,
    /// Each shell uses the smallest supported angular order, no smaller than
    /// `minimum_angular_points`, at which the sphere-average Becke partition
    /// weight for that atom agrees with the next larger supported order to
    /// within `tolerance`. Never exceeds the grid's own requested angular
    /// point count, which acts as the ceiling this scheme prunes below.
    Adaptive {
        /// Largest acceptable difference between two consecutive supported
        /// orders' sphere-averaged partition weight. Smaller is more
        /// conservative (closer to the unpruned grid).
        tolerance: f64,
        /// Smallest angular order ever used, regardless of how quickly
        /// convergence is reached. Must be one of
        /// `lebedev::SUPPORTED_LEBEDEV_RULES`'s point counts.
        minimum_angular_points: usize,
    },
    /// Fixed, Psi4-ROBUST-style shell pruning (`pruning = tight_adaptive`).
    /// Keeps the full angular rule on the outer half of the radial shells,
    /// reduces the next quarter by six algebraic degrees (rounding upward
    /// to a supported rule), and uses degree 7 on the innermost quarter.
    /// All rules are capped by the requested angular point count; Z >= 36
    /// is left unpruned. Shell boundaries follow Psi4's outer-to-inner
    /// indexing, converted from our ascending radial order. No tunable
    /// partition tolerance, density dependence, or radial-node reduction.
    TightAdaptive,
    /// Experimental fixed H/C/O shell-index schedule (`core_pruned`).
    /// Uses degrees 11/23/29/35/nominal in successive inner regions while
    /// preserving the tight schedule's full-rule outer half. Other elements
    /// retain TightAdaptive. All requested radial nodes are preserved.
    CorePruned,
    /// Experimental fixed H/C/O radius-based schedule (`multizone`).
    /// Uses Bragg-Slater-scaled radii and gradually increasing angular rules.
    /// This is an independent Gaussian-grid parameterization, not an FHI-aims
    /// grid port or a force-error guarantee. Other elements use TightAdaptive.
    Multizone,
    /// Lighter opt-in radius schedule (`multizone_light`). Preserves all
    /// radial nodes and the original Multizone mode. Experimental H/C/O
    /// parameterization, not a runtime force-error bound; other elements
    /// retain TightAdaptive.
    MultizoneLight,
    /// Looser opt-in radius schedule (`multizone_loose`). Preserves all
    /// radial nodes and full grid response. Its H/C/O calibration is not
    /// a universal force-error bound; other elements retain TightAdaptive.
    MultizoneLoose,
    /// Molpro-style adaptive pruning (`pruning = amg`): per shell, the
    /// smallest supported rule, no smaller than `minimum_angular_points`,
    /// that integrates a Slater-atom model of the XC integrand to within
    /// one tenth of `threshold` of a 1202-point probe, confirmed by the next
    /// three orders and smoothed along the radial grid; then capped at the
    /// grid's angular ceiling. See `grid_pruning_amg.rs` for what is ported
    /// from the paper and what differs.
    Amg {
        /// Molpro's `T_grid`. The angular threshold applied to each shell's
        /// model integral is `0.1 * threshold` (its Eq. 40); smaller is more
        /// conservative.
        threshold: f64,
        /// Smallest angular order ever used. Must be one of
        /// `lebedev::SUPPORTED_LEBEDEV_RULES`'s point counts.
        minimum_angular_points: usize,
        /// Inside this many Bragg-Slater radii of a nucleus the selected
        /// order is floored by the `multizone_light` schedule
        /// (`amg_valence_floor`); `None` leaves the model alone everywhere.
        valence_floor: Option<f64>,
        /// Hydrogen's own floor radius factor (`amg_valence_floor_h`);
        /// `None` means the same factor as every other element. Hydrogen's
        /// multizone zones extend to 3.1 radii, so it can need a wider floor.
        valence_floor_hydrogen: Option<f64>,
        /// Reuse the initial angular profile within one calculation
        /// (`amg_freeze`). An explicit `TrajectoryGridFreeze::engage()`
        /// requests a fixed topology independently of this setting.
        /// Standalone builds have no shared state.
        freeze: bool,
    },
    /// Each shell uses the grid's full requested angular order when its
    /// radius, divided by this atom's Bragg-Slater radius, falls strictly
    /// between `inner_threshold` and `outer_threshold` -- the region where a
    /// neighboring atom's partition boundary is most likely to cut across
    /// the shell -- and `minimum_angular_points` everywhere else (both
    /// closer to the nucleus, where the partition weight is essentially the
    /// constant 1.0, and farther out, where it has settled again). No
    /// per-shell convergence check is performed, so building this scheme is
    /// cheaper than `Adaptive`.
    StaticThreshold {
        /// Radius ratio below which the reduced order is used.
        inner_threshold: f64,
        /// Radius ratio above which the reduced order is used again.
        outer_threshold: f64,
        /// Angular order used outside the `(inner_threshold, outer_threshold)`
        /// window. Must be one of `lebedev::SUPPORTED_LEBEDEV_RULES`'s point
        /// counts.
        minimum_angular_points: usize,
    },
}

impl GridPruning {
    /// A representative adaptive setting: `tolerance = 1.0e-6` and a minimum
    /// order of 50 points (small enough to matter near a nucleus, still
    /// exact through 11th-degree spherical harmonics).
    pub const fn adaptive_default() -> Self {
        Self::Adaptive {
            tolerance: 1.0e-6,
            minimum_angular_points: 50,
        }
    }

    /// A representative static-threshold setting: the full angular order is
    /// used between 0.3 and 4 times a shell's own Bragg-Slater atomic radius
    /// (loosely, "from just past the atomic core to well past a typical
    /// bond"), and the minimum order of 86 points everywhere else. Chosen by
    /// direct measurement against a real molecular SCF energy (not merely
    /// grid point count) to keep the total-energy shift from an unpruned
    /// reference grid comfortably under 5e-5 Hartree on a representative
    /// medium-sized molecule while still meaningfully reducing point count;
    /// a narrower window or higher minimum trades some of that reduction
    /// for further accuracy margin.
    pub const fn static_threshold_default() -> Self {
        Self::StaticThreshold {
            inner_threshold: 0.3,
            outer_threshold: 4.0,
            minimum_angular_points: 86,
        }
    }

    /// `T_grid = 1e-10` (so `T_ang = 1e-11`) with a 26-point (degree 7)
    /// floor, matching the core rule of `TightAdaptive`.
    ///
    /// Molpro's own default is `T_grid = 1e-6`. On the project's
    /// Isoprene-OH + O2 benchmark that setting reproduces the paper's
    /// energy accuracy class (about 1 microhartree per atom) but leaves
    /// gradient components off by up to 2e-4 Eh/bohr, because the spherical
    /// atomic model under-resolves the valence shells. 1e-10 brings the
    /// gradients to the 1e-6 Eh/bohr class of the accepted `multizone_loose`
    /// profile while still using fewer points; see
    /// the AMG pruning implementation.
    pub const fn amg_default() -> Self {
        Self::Amg {
            threshold: 1.0e-10,
            minimum_angular_points: 26,
            valence_floor: None,
            valence_floor_hydrogen: None,
            freeze: true,
        }
    }

    /// One-line description for calculation headers.
    pub fn description(self) -> String {
        match self {
            Self::None => "none (full angular order on every shell)".to_string(),
            Self::Adaptive {
                tolerance,
                minimum_angular_points,
            } => format!(
                "adaptive (partition-average tolerance {tolerance:.1e}, minimum {minimum_angular_points} points)"
            ),
            Self::TightAdaptive => "tight_adaptive (fixed Psi4-ROBUST-style shell schedule)".to_string(),
            Self::CorePruned => "core_pruned (fixed H/C/O shell-index schedule)".to_string(),
            Self::Multizone => "multizone (fixed H/C/O radius schedule)".to_string(),
            Self::MultizoneLight => "multizone_light (fixed H/C/O radius schedule)".to_string(),
            Self::MultizoneLoose => "multizone_loose (fixed H/C/O radius schedule)".to_string(),
            Self::Amg {
                threshold,
                minimum_angular_points,
                valence_floor,
                valence_floor_hydrogen,
                freeze,
            } => format!(
                "amg (Molpro-style model integrand, T_grid {threshold:.1e}, T_ang {:.1e}, minimum {minimum_angular_points} points, valence floor {}{}, {})",
                ANGULAR_THRESHOLD_FRACTION * threshold,
                valence_floor.map_or("none".to_string(), |factor| format!("{factor} R_BS")),
                valence_floor_hydrogen.map_or(String::new(), |factor| format!(" (H {factor} R_BS)")),
                if freeze { "frozen topology" } else { "replanned per geometry" },
            ),
            Self::StaticThreshold {
                inner_threshold,
                outer_threshold,
                minimum_angular_points,
            } => format!(
                "static (full order for {inner_threshold} < r/R <= {outer_threshold}, {minimum_angular_points} points outside)"
            ),
        }
    }

    /// Rejects settings that cannot possibly be honored.
    pub(super) fn validate(self, ceiling_angular_points: usize) -> Result<()> {
        match self {
            Self::None | Self::TightAdaptive | Self::CorePruned | Self::Multizone
            | Self::MultizoneLight | Self::MultizoneLoose => {}
            Self::Adaptive {
                tolerance,
                minimum_angular_points,
            } => {
                if !tolerance.is_finite() || tolerance <= 0.0 {
                    bail!("adaptive grid pruning tolerance must be finite and positive");
                }
                validate_minimum_angular_points(minimum_angular_points, ceiling_angular_points)?;
            }
            Self::Amg {
                threshold,
                minimum_angular_points,
                valence_floor,
                valence_floor_hydrogen,
                ..
            } => {
                if !threshold.is_finite() || threshold <= 0.0 {
                    bail!("amg grid pruning threshold must be finite and positive");
                }
                for factor in [valence_floor, valence_floor_hydrogen].into_iter().flatten() {
                    if !factor.is_finite() || factor < 0.0 {
                        bail!("amg_valence_floor and amg_valence_floor_h must be finite, nonnegative radius factors");
                    }
                }
                validate_minimum_angular_points(minimum_angular_points, ceiling_angular_points)?;
            }
            Self::StaticThreshold {
                inner_threshold,
                outer_threshold,
                minimum_angular_points,
            } => {
                if !inner_threshold.is_finite() || inner_threshold < 0.0 {
                    bail!("static-threshold grid pruning inner_threshold must be finite and nonnegative");
                }
                if !outer_threshold.is_finite() || outer_threshold <= inner_threshold {
                    bail!(
                        "static-threshold grid pruning outer_threshold must be finite and greater than inner_threshold"
                    );
                }
                validate_minimum_angular_points(minimum_angular_points, ceiling_angular_points)?;
            }
        }
        Ok(())
    }
}

fn validate_minimum_angular_points(
    minimum_angular_points: usize,
    ceiling_angular_points: usize,
) -> Result<()> {
    if !SUPPORTED_LEBEDEV_RULES
        .iter()
        .any(|&(_, points)| points == minimum_angular_points)
    {
        bail!(
            "grid pruning minimum_angular_points ({minimum_angular_points}) must be a supported Lebedev point count"
        );
    }
    if minimum_angular_points > ceiling_angular_points {
        bail!(
            "grid pruning minimum_angular_points ({minimum_angular_points}) cannot exceed the grid's angular_points ({ceiling_angular_points})"
        );
    }
    Ok(())
}

/// Order-keyed set of `Unit`-normalized Lebedev rules used only to evaluate
/// the pruning convergence criterion. Kept separate from the main grid's
/// `SolidAngle`-normalized rules, which are unaffected by pruning decisions.
///
/// Built eagerly and then shared immutably, so grid construction can evaluate
/// pruning for many atoms concurrently rather than serializing on a lazily
/// filled cache.
pub(super) struct PruningLebedevCache {
    orders: Vec<usize>,
    grids: Vec<LebedevGrid>,
}

impl PruningLebedevCache {
    /// Builds every supported order from `minimum` through `ceiling`,
    /// inclusive.
    fn new(minimum: usize, ceiling: usize) -> Result<Self> {
        let orders = supported_orders_between(minimum, ceiling);
        let grids = orders
            .iter()
            .map(|&points| {
                LebedevGrid::from_point_count(points, LebedevWeightNormalization::Unit)
                    .map_err(|error| anyhow::anyhow!(error))
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self { orders, grids })
    }

    /// Used when the selected scheme needs no convergence testing at all.
    fn empty() -> Self {
        Self {
            orders: Vec::new(),
            grids: Vec::new(),
        }
    }
}

fn supported_orders_between(minimum: usize, ceiling: usize) -> Vec<usize> {
    SUPPORTED_LEBEDEV_RULES
        .iter()
        .map(|&(_, points)| points)
        .filter(|&points| points >= minimum && points <= ceiling)
        .collect()
}

/// Core, intermediate, and outer rules for the tight shell schedule.
/// The caller validates the angular ceiling before constructing the grid.
fn tight_adaptive_orders(ceiling: usize) -> [usize; 3] {
    let nominal_degree = SUPPORTED_LEBEDEV_RULES
        .iter()
        .find(|&&(_, points)| points == ceiling)
        .expect("validated Lebedev ceiling")
        .0;
    let reduced_degree = nominal_degree.saturating_sub(6);
    let intermediate = SUPPORTED_LEBEDEV_RULES
        .iter()
        .find(|&&(degree, _)| degree >= reduced_degree)
        .expect("reduced degree cannot exceed the supported ceiling")
        .1;
    [26.min(ceiling), intermediate, ceiling]
}

fn tight_adaptive_angular_points(
    nuclear_charge: u8,
    radial_index: usize,
    radial_points: usize,
    ceiling: usize,
) -> usize {
    debug_assert!(radial_index < radial_points);
    if nuclear_charge >= 36 {
        return ceiling;
    }
    // Psi4 indexes from the outermost shell, while radial_grid() returns
    // increasing radii. Keep its inclusive half/three-quarter boundaries,
    // including odd radial counts (99 -> 24 core, 25 middle, 50 outer).
    let outer_index = (radial_points - 1 - radial_index) as f64;
    let count = radial_points as f64;
    if outer_index <= count / 2.0 {
        ceiling
    } else {
        let [core, intermediate, _] = tight_adaptive_orders(ceiling);
        if outer_index <= 3.0 * count / 4.0 {
            intermediate
        } else {
            core
        }
    }
}

/// Map an experimental profile's degree to a supported, ceiling-capped rule.
fn experimental_angular_points(degree_at_590: usize, ceiling: usize) -> usize {
    // Refine with ceilings above degree 41; cap absolute degree floors for
    // coarser grids. Every returned rule is supported and within the ceiling.
    let nominal = SUPPORTED_LEBEDEV_RULES
        .iter()
        .find(|&&(_, points)| points == ceiling)
        .expect("validated Lebedev ceiling")
        .0;
    let degree = (degree_at_590 + nominal.saturating_sub(41)).min(nominal);
    SUPPORTED_LEBEDEV_RULES
        .iter()
        .find(|&&(supported_degree, _)| supported_degree >= degree)
        .expect("degree cannot exceed validated ceiling")
        .1
}

fn experimental_fixed_angular_points(
    pruning: GridPruning,
    nuclear_charge: u8,
    radius: f64,
    radial_index: usize,
    radial_points: usize,
    ceiling: usize,
) -> Result<usize> {
    // Do not extrapolate a first-row Gaussian calibration to other elements.
    if !matches!(nuclear_charge, 1 | 6 | 8) {
        return Ok(tight_adaptive_angular_points(
            nuclear_charge, radial_index, radial_points, ceiling,
        ));
    }
    let degree = match pruning {
        GridPruning::CorePruned => {
            // Match TightAdaptive's inclusive, outer-to-inner boundaries.
            let outer_index = (radial_points - 1 - radial_index) as f64;
            let count = radial_points as f64;
            if outer_index <= 0.55 * count {
                return Ok(ceiling);
            } else if outer_index <= 0.59 * count {
                35
            } else if outer_index <= 0.65 * count {
                29
            } else if outer_index <= 0.75 * count {
                23
            } else {
                11
            }
        }
        GridPruning::Multizone | GridPruning::MultizoneLight
        | GridPruning::MultizoneLoose => {
            let ratio = radius / bragg_slater_radius_bohr(nuclear_charge)?;
            // Distinct H and C/O profiles: the carbon/oxygen middle shells
            // need higher resolution for tau-dependent nuclear forces.
            let zones: &[(f64, usize)] = if nuclear_charge == 1
                && pruning == GridPruning::MultizoneLoose {
                // User-retained profile: max component difference 9.61e-7
                // Eh/bohr against unpruned 99/590 on Isoprene-OH + O2.
                // This exceeds the initial 8e-7 target, explicitly accepted;
                // it is not a universal force-error bound.
                &[(0.60, 11), (1.20, 15), (1.80, 19), (2.70, 23),
                    (3.90, 29), (4.80, 35)]
            } else if nuclear_charge == 1 && pruning == GridPruning::MultizoneLight {
                // Frozen after eight-core r2SCAN-3c calibration against
                // unpruned 99/590 on Isoprene-OH + O2 (max component
                // difference 1.53e-7 Eh/bohr). This is not a general error
                // bound. Preserve C/O's more sensitive middle shells.
                &[(0.3875, 11), (0.775, 15), (1.1625, 19), (1.74375, 23),
                    (2.51875, 29), (3.100, 35)]
            } else if nuclear_charge == 1 {
                &[(0.10, 11), (0.20, 15), (0.30, 19), (0.45, 23),
                    (0.65, 29), (0.80, 35)]
            } else {
                &[(0.08, 11), (0.15, 23), (0.25, 29), (0.50, 35)]
            };
            match zones.iter().find(|&&(boundary, _)| ratio <= boundary) {
                Some(&(_, degree)) => degree,
                None => return Ok(ceiling),
            }
        }
        _ => unreachable!("only experimental fixed schedules reach this helper"),
    };
    Ok(experimental_angular_points(degree, ceiling))
}

/// Every angular order `choose_angular_point_count` can return for this
/// scheme, so the caller can build those (and only those) quadrature rules
/// once and share them.
pub(super) fn candidate_angular_orders(
    pruning: GridPruning,
    ceiling_angular_points: usize,
) -> Vec<usize> {
    match pruning {
        GridPruning::None => vec![ceiling_angular_points],
        GridPruning::TightAdaptive => {
            let mut orders = tight_adaptive_orders(ceiling_angular_points).to_vec();
            orders.sort_unstable();
            orders.dedup();
            orders
        }
        GridPruning::CorePruned | GridPruning::Multizone | GridPruning::MultizoneLight
        | GridPruning::MultizoneLoose => {
            let degrees: &[usize] = if pruning == GridPruning::CorePruned {
                &[11, 23, 29, 35]
            } else {
                &[11, 15, 19, 23, 29, 35]
            };
            let mut orders = tight_adaptive_orders(ceiling_angular_points).to_vec();
            orders.extend(degrees.iter().map(|&degree| {
                experimental_angular_points(degree, ceiling_angular_points)
            }));
            orders.sort_unstable();
            orders.dedup();
            orders
        }
        GridPruning::Adaptive {
            minimum_angular_points,
            ..
        }
        | GridPruning::Amg {
            minimum_angular_points,
            ..
        } => supported_orders_between(minimum_angular_points, ceiling_angular_points),
        GridPruning::StaticThreshold {
            minimum_angular_points,
            ..
        } => {
            let mut orders = vec![minimum_angular_points];
            if ceiling_angular_points != minimum_angular_points {
                orders.push(ceiling_angular_points);
            }
            orders
        }
    }
}

/// Angular orders of every radial shell of one atom, decided before any
/// point of that atom is generated.
#[derive(Clone)]
pub(super) struct AtomAngularPlan {
    /// One supported point count per radial shell, ascending in radius.
    pub(super) orders: Vec<usize>,
    /// AMG only: shells whose threshold-selected order exceeded the ceiling.
    pub(super) capped_shells: usize,
    /// AMG only: shells changed by the radial profile smoothing.
    pub(super) smoothed_shells: usize,
    /// AMG only: shells raised by the valence floor.
    pub(super) floored_shells: usize,
}

/// Builds the shared AMG model when the scheme is `Amg`, and nothing
/// otherwise. The model is the AMG analogue of `new_cache`.
pub(super) fn new_amg_model(
    pruning: GridPruning,
    centers: &[[f64; 3]],
    nuclear_charges: &[u8],
    ceiling_angular_points: usize,
) -> Result<Option<AmgModel>> {
    match pruning {
        GridPruning::Amg {
            threshold,
            minimum_angular_points,
            valence_floor,
            valence_floor_hydrogen,
            ..
        } => AmgModel::new(
            centers,
            nuclear_charges,
            threshold,
            minimum_angular_points,
            ceiling_angular_points,
            Some(NEIGHBOUR_FACTOR),
            [valence_floor, valence_floor_hydrogen.or(valence_floor)],
        )
        .map(Some),
        _ => Ok(None),
    }
}

/// The `multizone_light` order for one shell, exposed for the AMG valence
/// floor. `nuclear_charge` must be H, C or O (the schedule's own elements).
pub(super) fn multizone_light_points(
    nuclear_charge: u8,
    radius: f64,
    ceiling: usize,
) -> Result<usize> {
    experimental_fixed_angular_points(GridPruning::MultizoneLight, nuclear_charge, radius, 0, 1, ceiling)
}

/// Decides the angular order of every shell of one atom.
///
/// The per-shell schemes are evaluated shell by shell exactly as before;
/// `Amg` plans the whole atom at once because its smoothing looks along the
/// radial profile. `amg_model` must be `Some` exactly when `pruning` is
/// `Amg` (see `new_amg_model`).
pub(super) fn plan_atom_angular_orders(
    pruning: GridPruning,
    cache: &PruningLebedevCache,
    amg_model: Option<&AmgModel>,
    partition: &BeckePartition,
    owner: usize,
    atom_coord: [f64; 3],
    nuclear_charge: u8,
    radial: &[RadialPoint],
    ceiling_angular_points: usize,
    partition_weights: &mut [f64],
    partition_distances: &mut [f64],
) -> Result<AtomAngularPlan> {
    if matches!(pruning, GridPruning::Amg { .. }) {
        let model = amg_model
            .ok_or_else(|| anyhow::anyhow!("AMG pruning selected without its model being built"))?;
        let plan = model.plan_atom(partition, owner, radial);
        return Ok(AtomAngularPlan {
            orders: plan.orders,
            capped_shells: plan.capped_shells,
            smoothed_shells: plan.smoothed_shells,
            floored_shells: plan.floored_shells,
        });
    }
    let orders = radial
        .iter()
        .enumerate()
        .map(|(radial_index, radial_point)| {
            choose_angular_point_count(
                pruning,
                cache,
                partition,
                owner,
                atom_coord,
                nuclear_charge,
                radial_point.radius,
                radial_index,
                radial.len(),
                ceiling_angular_points,
                partition_weights,
                partition_distances,
            )
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(AtomAngularPlan {
        orders,
        capped_shells: 0,
        smoothed_shells: 0,
        floored_shells: 0,
    })
}

/// Chooses the angular point count for one atom's radial shell.
///
/// `ceiling_angular_points` is both the grid's own requested angular order
/// and the largest value this function can return; pruning only ever
/// reduces below it. `partition_weights`/`partition_distances` are
/// caller-owned scratch of length `partition.atom_count()`, reused across
/// calls to avoid a heap allocation per shell.
pub(super) fn choose_angular_point_count(
    pruning: GridPruning,
    cache: &PruningLebedevCache,
    partition: &BeckePartition,
    owner: usize,
    atom_coord: [f64; 3],
    nuclear_charge: u8,
    radius: f64,
    radial_index: usize,
    radial_points: usize,
    ceiling_angular_points: usize,
    partition_weights: &mut [f64],
    partition_distances: &mut [f64],
) -> Result<usize> {
    match pruning {
        GridPruning::None => Ok(ceiling_angular_points),
        GridPruning::TightAdaptive => Ok(tight_adaptive_angular_points(
            nuclear_charge,
            radial_index,
            radial_points,
            ceiling_angular_points,
        )),
        GridPruning::CorePruned | GridPruning::Multizone | GridPruning::MultizoneLight
        | GridPruning::MultizoneLoose => {
            experimental_fixed_angular_points(
                pruning, nuclear_charge, radius, radial_index, radial_points,
                ceiling_angular_points,
            )
        }
        GridPruning::Amg { .. } => {
            bail!("AMG pruning is planned per atom by plan_atom_angular_orders, not per shell")
        }
        GridPruning::Adaptive { tolerance, .. } => {
            if cache.orders.len() <= 1 {
                // No smaller supported order to compare against: the minimum
                // and the ceiling coincide, so there is nothing left to prune.
                return Ok(ceiling_angular_points);
            }

            let sphere_average = |index: usize,
                                  partition_weights: &mut [f64],
                                  partition_distances: &mut [f64]|
             -> f64 {
                let mut sum = 0.0;
                for angular_point in cache.grids[index].points() {
                    let point = angular_point.at_radius(atom_coord, radius);
                    partition.weights_with_scratch(point, partition_weights, partition_distances);
                    sum += angular_point.weight * partition_weights[owner];
                }
                sum
            };

            let mut previous_average = sphere_average(0, partition_weights, partition_distances);
            for index in 1..cache.orders.len() {
                let current_average = sphere_average(index, partition_weights, partition_distances);
                if (current_average - previous_average).abs() <= tolerance {
                    return Ok(cache.orders[index - 1]);
                }
                previous_average = current_average;
            }
            Ok(*cache.orders.last().expect("checked nonempty above"))
        }
        GridPruning::StaticThreshold {
            inner_threshold,
            outer_threshold,
            minimum_angular_points,
        } => {
            let atomic_radius = bragg_slater_radius_bohr(nuclear_charge)?;
            let ratio = radius / atomic_radius;
            if ratio > inner_threshold && ratio <= outer_threshold {
                Ok(ceiling_angular_points)
            } else {
                Ok(minimum_angular_points)
            }
        }
    }
}

pub(super) fn new_cache(
    pruning: GridPruning,
    ceiling_angular_points: usize,
) -> Result<PruningLebedevCache> {
    match pruning {
        // These schemes do not evaluate a convergence criterion, so no rules are
        // needed for the pruning decision itself.
        // AMG keeps its own probe/candidate rules inside `AmgModel`.
        GridPruning::None | GridPruning::TightAdaptive | GridPruning::CorePruned
        | GridPruning::Multizone | GridPruning::MultizoneLight
        | GridPruning::MultizoneLoose | GridPruning::StaticThreshold { .. }
        | GridPruning::Amg { .. } => Ok(PruningLebedevCache::empty()),
        GridPruning::Adaptive {
            minimum_angular_points,
            ..
        } => PruningLebedevCache::new(minimum_angular_points, ceiling_angular_points),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn experimental_pruning_respects_supported_rules_and_fallbacks() {
        for mode in [GridPruning::CorePruned, GridPruning::Multizone,
            GridPruning::MultizoneLight, GridPruning::MultizoneLoose] {
            for &(_, ceiling) in SUPPORTED_LEBEDEV_RULES {
                let candidates = candidate_angular_orders(mode, ceiling);
                assert!(candidates.windows(2).all(|w| w[0] < w[1]));
                assert!(candidates.iter().all(|&n| n <= ceiling));
                for count in [1, 2, 4, 35, 75, 99, 100] {
                    for shell in 0..count {
                        for charge in [1, 2, 6, 7, 8, 35, 36] {
                            let n = experimental_fixed_angular_points(
                                mode, charge, shell as f64 / count as f64 * 10.0,
                                shell, count, ceiling,
                            ).unwrap();
                            assert!(candidates.contains(&n));
                            if !matches!(charge, 1 | 6 | 8) {
                                assert_eq!(n, tight_adaptive_angular_points(charge, shell, count, ceiling));
                            }
                        }
                    }
                }
                let cache = new_cache(mode, ceiling).unwrap();
                assert!(cache.orders.is_empty() && cache.grids.is_empty());
            }
        }
    }

    #[test]
    fn core_pruned_keeps_outer_half_and_refines_the_core() {
        let expected = [(24, 50), (10, 194), (6, 302), (4, 434), (55, 590)];
        let mut shell = 0;
        for (count, points) in expected {
            for _ in 0..count {
                assert_eq!(experimental_fixed_angular_points(
                    GridPruning::CorePruned, 6, 0.0, shell, 99, 590,
                ).unwrap(), points);
                shell += 1;
            }
        }
        assert_eq!(shell, 99);
        assert_eq!(experimental_angular_points(11, 974), 194);
    }

    #[test]
    fn multizone_uses_element_scaled_radius_boundaries() {
        for charge in [1, 6, 8] {
            let transitions: &[(f64, usize, usize)] = if charge == 1 {
                &[(0.10, 50, 86), (0.20, 86, 146), (0.30, 146, 194),
                    (0.45, 194, 302), (0.65, 302, 434), (0.80, 434, 590)]
            } else {
                &[(0.08, 50, 194), (0.15, 194, 302), (0.25, 302, 434),
                    (0.50, 434, 590)]
            };
            let scale = bragg_slater_radius_bohr(charge).unwrap();
            for &(boundary, inside, outside) in transitions {
                for (factor, expected) in [(1.0 - 1e-10, inside), (1.0 + 1e-10, outside)] {
                    assert_eq!(experimental_fixed_angular_points(
                        GridPruning::Multizone, charge, boundary * scale * factor, 0, 99, 590,
                    ).unwrap(), expected);
                }
            }
        }
    }

    #[test]
    fn multizone_light_hydrogen_boundaries_are_fixed() {
        let scale = bragg_slater_radius_bohr(1).unwrap();
        for (boundary, inside, outside) in [
            (0.3875, 50, 86), (0.775, 86, 146), (1.1625, 146, 194),
            (1.74375, 194, 302), (2.51875, 302, 434), (3.1, 434, 590),
        ] {
            for (factor, expected) in [(1.0 - 1e-10, inside), (1.0 + 1e-10, outside)] {
                assert_eq!(experimental_fixed_angular_points(
                    GridPruning::MultizoneLight, 1, boundary * scale * factor,
                    0, 99, 590,
                ).unwrap(), expected);
            }
        }
    }

    #[test]
    fn multizone_light_prunes_more_without_increasing_any_shell() {
        for charge in [1, 6, 8] {
            let scale = bragg_slater_radius_bohr(charge).unwrap();
            let mut reduced = false;
            for shell in 0..1000 {
                let radius = (shell as f64 + 0.5) / 100.0 * scale;
                let light = experimental_fixed_angular_points(
                    GridPruning::MultizoneLight, charge, radius, 0, 99, 590,
                ).unwrap();
                let original = experimental_fixed_angular_points(
                    GridPruning::Multizone, charge, radius, 0, 99, 590,
                ).unwrap();
                assert!(light <= original);
                reduced |= light < original;
            }
            assert_eq!(reduced, charge == 1);
        }
    }

    #[test]
    fn multizone_loose_hydrogen_boundaries_are_fixed() {
        let scale = bragg_slater_radius_bohr(1).unwrap();
        for (boundary, inside, outside) in [
            (0.60, 50, 86), (1.20, 86, 146), (1.80, 146, 194),
            (2.70, 194, 302), (3.90, 302, 434), (4.80, 434, 590),
        ] {
            for (factor, expected) in [(1.0 - 1e-10, inside), (1.0 + 1e-10, outside)] {
                assert_eq!(experimental_fixed_angular_points(
                    GridPruning::MultizoneLoose, 1, boundary * scale * factor,
                    0, 99, 590,
                ).unwrap(), expected);
            }
        }
    }

    #[test]
    fn multizone_loose_prunes_more_without_changing_carbon_oxygen() {
        for charge in [1, 6, 8] {
            let scale = bragg_slater_radius_bohr(charge).unwrap();
            let mut reduced = false;
            for shell in 0..1000 {
                let radius = (shell as f64 + 0.5) / 100.0 * scale;
                let loose = experimental_fixed_angular_points(
                    GridPruning::MultizoneLoose, charge, radius, 0, 99, 590,
                ).unwrap();
                let light = experimental_fixed_angular_points(
                    GridPruning::MultizoneLight, charge, radius, 0, 99, 590,
                ).unwrap();
                assert!(loose <= light);
                reduced |= loose < light;
            }
            assert_eq!(reduced, charge == 1);
        }
    }

    #[test]
    fn tight_adaptive_matches_psi4_robust_shell_boundaries() {
        // Exact fixtures include odd and even shell counts. Psi4 uses
        // inclusive boundaries in reversed shell order, not n/4 core shells.
        for (radial, ceiling, core_shells, middle_shells, middle_points) in [
            (99, 590, 24, 25, 434),
            (100, 590, 24, 25, 434),
            (75, 302, 18, 19, 194),
            (35, 110, 8, 9, 50),
        ] {
            for charge in [1, 2, 6, 8, 35] {
                for shell in 0..radial {
                    let expected = if shell < core_shells {
                        26
                    } else if shell < core_shells + middle_shells {
                        middle_points
                    } else {
                        ceiling
                    };
                    assert_eq!(
                        tight_adaptive_angular_points(charge, shell, radial, ceiling),
                        expected,
                        "Z={charge}, grid={radial}/{ceiling}, ascending shell={shell}"
                    );
                }
            }
        }
    }

    #[test]
    fn tight_adaptive_respects_every_supported_ceiling_and_small_radial_count() {
        for &(_, ceiling) in SUPPORTED_LEBEDEV_RULES {
            let candidates = candidate_angular_orders(GridPruning::TightAdaptive, ceiling);
            assert!(candidates.windows(2).all(|pair| pair[0] < pair[1]));
            assert!(candidates.iter().all(|&points| points <= ceiling));
            for radial in [1, 2, 3, 4, 5, 35, 75, 99, 100] {
                for shell in 0..radial {
                    let selected = tight_adaptive_angular_points(8, shell, radial, ceiling);
                    assert!(candidates.contains(&selected));
                    assert!(SUPPORTED_LEBEDEV_RULES.iter().any(|&(_, n)| n == selected));
                }
            }
        }
        // Subtract algebraic degrees, not points; tiny ceilings stay supported.
        assert_eq!(tight_adaptive_orders(350), [26, 230, 350]);
        assert_eq!(tight_adaptive_orders(1454), [26, 1202, 1454]);
        assert_eq!(tight_adaptive_orders(6), [6, 6, 6]);
    }

    #[test]
    fn tight_adaptive_leaves_heavy_atoms_unpruned() {
        for charge in [36, 54, 118] {
            for shell in 0..99 {
                assert_eq!(tight_adaptive_angular_points(charge, shell, 99, 590), 590);
            }
        }
    }

    #[test]
    fn tight_adaptive_does_not_build_partition_probe_grids() {
        let cache = new_cache(GridPruning::TightAdaptive, 590).unwrap();
        assert!(cache.orders.is_empty());
        assert!(cache.grids.is_empty());
    }
}
