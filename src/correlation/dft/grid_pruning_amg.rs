//! Molpro-style adaptive angular pruning (`pruning = amg`) and its
//! force-tuned variants.
//!
//! Every fixed schedule in `grid_pruning.rs` decides an angular order from
//! *where* a shell is (its radius or shell index). The Adaptive Molpro Grid
//! (AMG) of Hesselmann, Werner and Knowles, J. Chem. Phys. 157, 234106
//! (2022) instead asks *what the shell has to integrate*: a cheap model of
//! the exchange-correlation integrand is integrated on the shell with every
//! candidate Lebedev rule, and the smallest rule that reproduces a
//! high-order probe to within a threshold is kept. The angular order thus
//! follows the density: low where the model integrand is spherical about
//! the atom, high where a neighbour's Becke cell boundary and density tail
//! cut across the shell, and low again far out, where the fixed schedules
//! still keep the full ceiling.
//!
//! What is ported literally from the paper:
//!
//! - the trial integrand of its Eq. (32), `-1/2 rho eps_xc^PW92(rho)` plus
//!   the density-sampling term `3/20 exp((ln rho)^2/72) rho^(7/6)`;
//! - the linear-scaling two-centre model functional of its Eqs. (36)-(37):
//!   one-centre atomic density plus pair terms `rho_A + rho_B` weighted by
//!   the pair cell fraction `P_A / (P_A + P_B)`, the pair sum restricted to
//!   neighbours within `sqrt(f_neigh) r_min` of its Eq. (34), `f_neigh = 4`;
//! - Slater atomic densities (Slater's 1930 shielding rules with Leach's
//!   effective principal quantum numbers) for the model density;
//! - the `sqrt(N_rad)` shell scaling of its Eq. (28);
//! - the selection rule of its Sec. IV C: the lowest order whose deviation
//!   from the `L = 59` (1202-point) probe is at or below `T_ang`, together
//!   with the next three higher orders, using Kahan-compensated sums; and
//! - its two-pass smoothing of the resulting order profile along the
//!   radial grid (convexity, then one- and two-point extrema).
//!
//! What is deliberately different:
//!
//! - the density-sampling term uses the bounded logarithm proposed in the
//!   project's grid design note: the literal `exp((ln rho)^2/72) rho^(7/6)`
//!   has a minimum at `rho = e^-42` and grows again below it, and the
//!   outermost Treutler-Ahlrichs shells reach such model densities. With
//!   `l = 24 tanh(ln rho / 24)` in place of `ln rho` in the quadratic the
//!   term is monotone in the density and vanishes with it;
//! - the selection is capped at the grid's own angular ceiling afterwards,
//!   as every other scheme in this project is, and the number of shells the
//!   cap changed is reported so the user sees when the ceiling, not the
//!   threshold, decided a shell;
//! - the default `T_grid` is 1e-10, not Molpro's 1e-6 (see
//!   `GridPruning::amg_default`
//!   for the measurements behind that choice). The threshold convention
//!   here is absolute: solid-angle weights summing to 4 pi, the `r^2 dr`
//!   radial weight, and the `sqrt(N_rad)` factor, so a model integral is an
//!   energy-like quantity; the paper does not state its weight
//!   normalisation, so equal numerical thresholds need not mean equal grids.
//!
//! The Slater model density is spherical about every atom, so this
//! predictor is blind to angular structure in the true density that no
//! neighbour causes: the report above measured gradient components off by
//! 2e-4 Eh/bohr at Molpro's threshold and a plateau near 2e-6 Eh/bohr for
//! r2SCAN at any threshold, traced to under-resolved valence shells of the
//! bonded carbons. Two additions address molecular dynamics:
//!
//! - `valence_floor`: the selected order is floored, inside a radius of
//!   `factor` Bragg-Slater radii, by the `multizone_light` schedule (H zones
//!   for hydrogen, the C/O zones for every heavier element). AMG alone still
//!   decides the outer shells, which is where its savings are. Measured on
//!   Isoprene-OH + O2 it brings the gradient error from 2.2e-6 to 7.5e-7
//!   Eh/bohr for 25% more points, and stays faster than `multizone_light`.
//! - `freeze` (the default) keeps the first per-atom order profiles within
//!   one calculation. Independent jobs start fresh. The grid driver owns
//!   this lifetime in `grid_trajectory_freeze.rs`. An optimization, a
//!   finite-difference Hessian or an MD trajectory can keep a single
//!   angular topology. Use care with NVE
//!   drift measurements.
//!
//! Pilot-density models (the paper's kernel, PBE, or a local force density
//! integrated on a real preliminary-SCF density) were implemented and
//! measured in the same report: they reached `multizone_light` force
//! accuracy but were slower than it, so they were removed.

use std::f64::consts::PI;

use anyhow::{bail, Result};

use super::functionals::{DiracExchange, LdaFunctional, Pw92Correlation};
use super::lebedev::{LebedevGrid, LebedevWeightNormalization, SUPPORTED_LEBEDEV_RULES};
use super::partition::{bragg_slater_radius_bohr, BeckePartition};
use super::radial::RadialPoint;

/// Point count of the `L = 59` Lebedev rule the paper integrates the model
/// with to obtain the reference every candidate order is measured against.
pub(super) const PROBE_POINTS: usize = 1202;

/// Molpro's `FACNEIGH`: the pair sum runs over atoms within
/// `sqrt(NEIGHBOUR_FACTOR)` times the nearest-neighbour distance of the
/// atom being pruned (paper Eq. 34).
pub(super) const NEIGHBOUR_FACTOR: f64 = 4.0;

/// Molpro's `f_ang`: the angular threshold is this fraction of the grid
/// threshold (paper Eq. 40).
pub(super) const ANGULAR_THRESHOLD_FRACTION: f64 = 0.1;

/// Half-width of the bounded logarithm in the density-sampling term of the
/// trial integrand. Below `rho = e^-24` the term decays as a pure power.
const LOG_DENSITY_BOUND: f64 = 24.0;

/// How many supported orders above a candidate must also meet the threshold
/// before the candidate is accepted (paper Sec. IV C).
const CONFIRMING_ORDERS: usize = 3;

/// Everything the per-atom planner needs that does not depend on the atom.
///
/// Built once per molecular grid and shared read-only by the concurrent
/// per-atom planning, like the Lebedev rules of the other schemes.
pub(super) struct AmgModel {
    centers: Vec<[f64; 3]>,
    charges: Vec<u8>,
    atoms: Vec<SlaterAtom>,
    /// Ascending supported rules from the minimum order through the probe,
    /// solid-angle normalized so the model integral is in energy units.
    rules: Vec<(usize, LebedevGrid)>,
    angular_threshold: f64,
    ceiling_points: usize,
    /// `None` sums the pair term over every other atom, which is the exact
    /// two-centre model but scales quadratically with molecule size.
    neighbour_factor: Option<f64>,
    /// Radius factors (Bragg-Slater units) inside which the multizone_light
    /// floor applies: `[heavier elements, hydrogen]`.
    valence_floor: [Option<f64>; 2],
}

/// Per-atom result of the planner.
pub(super) struct AmgAtomPlan {
    /// Angular point count for every radial shell, ascending in radius.
    pub(super) orders: Vec<usize>,
    /// Shells whose threshold-selected order exceeded the grid ceiling and
    /// were reduced to it.
    pub(super) capped_shells: usize,
    /// Shells changed by the profile smoothing.
    pub(super) smoothed_shells: usize,
    /// Shells raised by the valence floor.
    pub(super) floored_shells: usize,
}

impl AmgModel {
    /// Prepares Slater atomic densities and the candidate/probe rules.
    ///
    /// `grid_threshold` is Molpro's `T_grid`; the angular threshold used for
    /// the per-shell decision is `ANGULAR_THRESHOLD_FRACTION` times it.
    /// `valence_floor` holds the floor radius factors for heavier elements
    /// and for hydrogen.
    pub(super) fn new(
        centers: &[[f64; 3]],
        nuclear_charges: &[u8],
        grid_threshold: f64,
        minimum_angular_points: usize,
        ceiling_points: usize,
        neighbour_factor: Option<f64>,
        valence_floor: [Option<f64>; 2],
    ) -> Result<Self> {
        if centers.len() != nuclear_charges.len() {
            bail!("AMG pruning received {} centres for {} nuclear charges", centers.len(), nuclear_charges.len());
        }
        let atoms = nuclear_charges
            .iter()
            .map(|&charge| SlaterAtom::new(charge))
            .collect::<Result<Vec<_>>>()?;
        // The probe must sit above every candidate; a ceiling above the
        // paper's L = 59 becomes the probe itself.
        let probe_points = PROBE_POINTS.max(ceiling_points);
        let rules = SUPPORTED_LEBEDEV_RULES
            .iter()
            .map(|&(_, points)| points)
            .filter(|&points| points >= minimum_angular_points && points <= probe_points)
            .map(|points| {
                LebedevGrid::from_point_count(points, LebedevWeightNormalization::SolidAngle)
                    .map(|rule| (points, rule))
                    .map_err(|error| anyhow::anyhow!(error))
            })
            .collect::<Result<Vec<_>>>()?;
        if rules.len() < 2 {
            bail!(
                "AMG pruning needs at least one candidate order below its {probe_points}-point probe; minimum_angular_points = {minimum_angular_points} leaves none"
            );
        }
        for factor in valence_floor.into_iter().flatten() {
            if !factor.is_finite() || factor < 0.0 {
                bail!("amg_valence_floor must be a finite, nonnegative radius factor");
            }
        }
        Ok(Self {
            centers: centers.to_vec(),
            charges: nuclear_charges.to_vec(),
            atoms,
            rules,
            angular_threshold: ANGULAR_THRESHOLD_FRACTION * grid_threshold,
            ceiling_points,
            neighbour_factor,
            valence_floor,
        })
    }

    /// Angular threshold actually applied per shell.
    pub(super) fn angular_threshold(&self) -> f64 {
        self.angular_threshold
    }

    /// Atoms whose pair term enters the model for `owner` (paper Eq. 34).
    fn neighbours(&self, owner: usize) -> Vec<usize> {
        let others = (0..self.centers.len()).filter(|&atom| atom != owner);
        let Some(factor) = self.neighbour_factor else {
            return others.collect();
        };
        let nearest = (0..self.centers.len())
            .filter(|&atom| atom != owner)
            .map(|atom| distance(self.centers[owner], self.centers[atom]))
            .fold(f64::INFINITY, f64::min);
        let cutoff = factor.sqrt() * nearest;
        others
            .filter(|&atom| distance(self.centers[owner], self.centers[atom]) <= cutoff)
            .collect()
    }

    /// Model integral of paper Eq. (36) for one shell and one angular rule,
    /// before the `sqrt(N_rad) w_rad` prefactor, which is common to every
    /// rule on the shell and applied by the caller.
    fn shell_model(
        &self,
        partition: &BeckePartition,
        owner: usize,
        neighbours: &[usize],
        radius: f64,
        (own_density, own_value): (f64, f64),
        rule: &LebedevGrid,
    ) -> f64 {
        let mut sum = KahanSum::default();
        // One-centre term: spherical, so exactly the rule's weight sum
        // times the kernel; kept so the model is the paper's, not a
        // difference of pair terms.
        sum.add(rule.weight_sum() * own_value);
        for &neighbour in neighbours {
            let neighbour_center = self.centers[neighbour];
            for point in rule.points() {
                let position = point.at_radius(self.centers[owner], radius);
                let neighbour_distance = distance(position, neighbour_center);
                let pair_fraction =
                    partition.pair_fraction(owner, neighbour, radius, neighbour_distance);
                let density = own_density + self.atoms[neighbour].density(neighbour_distance);
                // Reuse the one-centre value only for exact equality
                // in working precision. Keep even a zero term in the
                // compensated sum, so its roundoff history is preserved.
                let value = if density == own_density {
                    own_value
                } else {
                    trial_integrand(density)
                };
                sum.add(point.weight * pair_fraction * value);
            }
        }
        sum.value()
    }

    /// Selects the angular order of every radial shell of one atom.
    pub(super) fn plan_atom(
        &self,
        partition: &BeckePartition,
        owner: usize,
        radial: &[RadialPoint],
    ) -> AmgAtomPlan {
        let neighbours = self.neighbours(owner);
        let shell_scale = (radial.len() as f64).sqrt();
        let probe_index = self.rules.len() - 1;

        let mut ladder_indices = Vec::with_capacity(radial.len());
        for shell in radial {
            let prefactor = shell_scale * shell.radius.powi(2) * shell.weight;
            // The spherical owner density and its local model energy
            // (atomic units) depend on the shell radius alone.
            let own = self.atoms[owner].density(shell.radius);
            let one_center = (own, trial_integrand(own));
            let evaluate = |index: usize| -> f64 {
                let rule = &self.rules[index].1;
                prefactor
                    * self.shell_model(partition, owner, &neighbours, shell.radius, one_center, rule)
            };
            let probe = evaluate(probe_index);
            // Confirm the candidate interval from the high-order end.
            // One failed quadrature can exclude a whole interval.
            let selected = first_confirmed_order(probe_index, |index| {
                (evaluate(index) - probe).abs() <= self.angular_threshold
            });
            ladder_indices.push(selected);
        }

        let before_smoothing = ladder_indices.clone();
        smooth_profile(&mut ladder_indices);
        let smoothed_shells = ladder_indices
            .iter()
            .zip(&before_smoothing)
            .filter(|(after, before)| after != before)
            .count();

        let mut capped_shells = 0;
        let mut floored_shells = 0;
        let nuclear_charge = self.charges[owner];
        let orders = ladder_indices
            .iter()
            .zip(radial)
            .map(|(&index, shell)| {
                let mut points = self.rules[index].0;
                let floor_factor = self.valence_floor[usize::from(nuclear_charge == 1)];
                if let Some(factor) = floor_factor {
                    if let Some(floor) =
                        valence_floor_points(nuclear_charge, shell.radius, factor, self.ceiling_points)
                    {
                        if floor > points {
                            floored_shells += 1;
                            points = floor;
                        }
                    }
                }
                if points > self.ceiling_points {
                    capped_shells += 1;
                    self.ceiling_points
                } else {
                    points
                }
            })
            .collect();
        AmgAtomPlan {
            orders,
            capped_shells,
            smoothed_shells,
            floored_shells,
        }
    }
}

/// `multizone_light` order inside `factor` Bragg-Slater radii of the
/// nucleus, `None` outside. Hydrogen uses its own zones; every heavier
/// element uses the carbon/oxygen zones, which the schedule already shares
/// between C and O.
fn valence_floor_points(
    nuclear_charge: u8,
    radius: f64,
    factor: f64,
    ceiling: usize,
) -> Option<usize> {
    let atomic_radius = bragg_slater_radius_bohr(nuclear_charge).ok()?;
    if radius > factor * atomic_radius {
        return None;
    }
    let schedule_charge = if nuclear_charge == 1 { 1 } else { 6 };
    // The multizone schedules are keyed on the shell radius relative to the
    // element's own Bragg-Slater radius, so a heavier element is given the
    // carbon zones at its own scaled radius.
    let scaled_radius = radius / atomic_radius * bragg_slater_radius_bohr(schedule_charge).ok()?;
    super::grid_pruning::multizone_light_points(schedule_charge, scaled_radius, ceiling).ok()
}

/// Paper Eq. (32) with the bounded logarithm of the design note:
/// `-1/2 rho eps_xc^PW92(rho) + 3/20 exp(7/6 ln rho + l^2/72)`,
/// `l = 24 tanh(ln rho / 24)`. Positive for every positive density, zero at
/// zero density, and monotone in the density (the tail's log-derivative is
/// `7/6 + l sech^2(ln rho / 24) / 36 >= 7/6 - 24/36 > 0`).
fn trial_integrand(density: f64) -> f64 {
    if !(density > 0.0) {
        return 0.0;
    }
    let log_density = density.ln();
    // Closed-shell LDA energy densities rho * eps_xc from the production
    // functionals themselves, so the model shares their PW92 parameters.
    let exchange = DiracExchange.evaluate_restricted(density).energy_density;
    let correlation = Pw92Correlation.evaluate_restricted(density).energy_density;
    let xc_term = -0.5 * (exchange + correlation);
    let bounded = LOG_DENSITY_BOUND * (log_density / LOG_DENSITY_BOUND).tanh();
    let sampling_term = 0.15 * (7.0 / 6.0 * log_density + bounded * bounded / 72.0).exp();
    xc_term + sampling_term
}

/// Find the lowest passing angular rule, including the three confirmation
/// orders used by AMG. The probe itself and higher orders pass by definition.
/// A failed trial at j disqualifies *every* candidate i <= k <= j in the
/// current [i, i+3] window. Inspecting its right edge first can therefore
/// reject four candidates with just one model integral. This is exact even
/// when errors oscillate with order. It assumes no monotonicity.
///
/// left is the earliest possible candidate. Between left and confirmed_end
/// all tests already passed. Evaluate the new right edge downwards, stopping
/// at the first failure. The passing suffix can be reused on the next step.
/// Every evaluated trial belongs to the original search and is sampled at
/// most once. No shell integral, grid weight or tolerance changes.
fn first_confirmed_order(probe: usize, mut passes: impl FnMut(usize) -> bool) -> usize {
    let mut left = 0;
    let mut confirmed_end = 0;
    while left < probe {
        let end = probe.min(left + CONFIRMING_ORDERS + 1);
        let failure = (confirmed_end..end).rev().find(|&j| !passes(j));
        match failure {
            None => return left,
            Some(j) => {
                left = j + 1;
                confirmed_end = end;
            }
        }
    }
    probe
}

/// Paper Sec. IV C: first make the profile convex where a shell sits below
/// both neighbours, then remove one- and two-point local extrema. Operates
/// on ladder indices, which are monotone in the point count, so the same
/// min/max decisions apply to the orders themselves.
fn smooth_profile(profile: &mut [usize]) {
    let count = profile.len();
    for index in 2..count {
        let floor = profile[index].min(profile[index - 2]);
        if profile[index - 1] < floor {
            profile[index - 1] = floor;
        }
    }
    let mut index = 1;
    while index + 1 < count {
        let left = profile[index - 1];
        let value = profile[index];
        if index + 2 < count && profile[index + 1] == value {
            let right = profile[index + 2];
            if (value < left && value < right) || (value > left && value > right) {
                let replacement = left.max(right);
                profile[index] = replacement;
                profile[index + 1] = replacement;
                index += 2;
                continue;
            }
        }
        let right = profile[index + 1];
        if (value < left && value < right) || (value > left && value > right) {
            profile[index] = left.max(right);
        }
        index += 1;
    }
}

/// Compensated summation (Kahan), which the paper found necessary to keep
/// the selected orders monotone near the nucleus at tight thresholds.
#[derive(Clone, Copy, Debug, Default)]
struct KahanSum {
    sum: f64,
    compensation: f64,
}

impl KahanSum {
    #[inline]
    fn add(&mut self, term: f64) {
        let corrected = term - self.compensation;
        let next = self.sum + corrected;
        self.compensation = (next - self.sum) - corrected;
        self.sum = next;
    }

    fn value(self) -> f64 {
        self.sum
    }
}

/// Spherical Slater-orbital density of a neutral ground-state atom.
///
/// Each shielding group of Slater's rules contributes
/// `N (2 zeta)^(2n*+1) / (4 pi Gamma(2n*+1)) r^(2n*-2) exp(-2 zeta r)`,
/// which integrates to its `N` electrons. Exponents come from Slater's
/// rules, J. C. Slater, Phys. Rev. 36, 57 (1930), with the effective
/// principal quantum numbers 1, 2, 3, 3.7 for n = 1..4 (Leach, Molecular
/// Modelling, 1997), as the paper uses. H through Kr are covered by the
/// ground-state configurations tabulated in `slater_groups`.
struct SlaterAtom {
    shells: Vec<SlaterShell>,
}

struct SlaterShell {
    /// `N (2 zeta)^(2n*+1) / (4 pi Gamma(2n*+1))`.
    prefactor: f64,
    /// `2n* - 2`.
    radial_power: f64,
    /// `2 zeta`.
    decay: f64,
}

impl SlaterAtom {
    fn new(nuclear_charge: u8) -> Result<Self> {
        let groups = slater_groups(nuclear_charge)?;
        let charge = f64::from(nuclear_charge);
        let shells = groups
            .iter()
            .enumerate()
            .map(|(index, group)| {
                let shielding = slater_shielding(&groups, index);
                let zeta = (charge - shielding) / group.effective_principal();
                let n_star = group.effective_principal();
                let exponent = 2.0 * n_star + 1.0;
                let prefactor =
                    group.electrons * (2.0 * zeta).powf(exponent) / (4.0 * PI * gamma(exponent));
                SlaterShell {
                    prefactor,
                    radial_power: 2.0 * n_star - 2.0,
                    decay: 2.0 * zeta,
                }
            })
            .collect();
        Ok(Self { shells })
    }

    #[inline]
    fn density(&self, radius: f64) -> f64 {
        self.shells
            .iter()
            .map(|shell| {
                // Every atom has a 1s shell. Its r^0 factor is unity
                // even at the nucleus. Keep the general noninteger power
                // for effective Slater principal quantum numbers.
                let amplitude = if shell.radial_power == 0.0 {
                    shell.prefactor
                } else {
                    shell.prefactor * radius.powf(shell.radial_power)
                };
                amplitude * (-shell.decay * radius).exp()
            })
            .sum()
    }
}

/// One shielding group of Slater's rules, in his ordering
/// `[1s] [2s2p] [3s3p] [3d] [4s4p]`.
#[derive(Clone, Copy, Debug, PartialEq)]
struct SlaterGroup {
    principal: u8,
    kind: SlaterGroupKind,
    electrons: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SlaterGroupKind {
    Sp,
    D,
}

impl SlaterGroup {
    fn effective_principal(self) -> f64 {
        match self.principal {
            1 => 1.0,
            2 => 2.0,
            3 => 3.0,
            4 => 3.7,
            5 => 4.0,
            6 => 4.2,
            other => unreachable!("no Slater n* for principal quantum number {other}"),
        }
    }
}

/// Ground-state occupations of Slater's groups for H through Kr, including
/// the Cr and Cu `3d^5 4s^1` / `3d^10 4s^1` exceptions.
fn slater_groups(nuclear_charge: u8) -> Result<Vec<SlaterGroup>> {
    let z = u32::from(nuclear_charge);
    if z == 0 || z > 36 {
        bail!("AMG grid pruning's Slater atomic densities cover H through Kr, not Z={nuclear_charge}");
    }
    let sp = |principal: u8, electrons: u32| SlaterGroup {
        principal,
        kind: SlaterGroupKind::Sp,
        electrons: f64::from(electrons),
    };
    let d = |principal: u8, electrons: u32| SlaterGroup {
        principal,
        kind: SlaterGroupKind::D,
        electrons: f64::from(electrons),
    };
    let mut groups = vec![sp(1, z.min(2))];
    if z > 2 {
        groups.push(sp(2, (z - 2).min(8)));
    }
    if z > 10 {
        groups.push(sp(3, (z - 10).min(8)));
    }
    if z > 18 {
        let (d_electrons, sp_electrons) = match z {
            19..=20 => (0, z - 18),
            24 => (5, 1),
            29 => (10, 1),
            21..=30 => (z - 20, 2),
            _ => (10, z - 28),
        };
        if d_electrons > 0 {
            groups.push(d(3, d_electrons));
        }
        groups.push(sp(4, sp_electrons));
    }
    Ok(groups)
}

/// Slater's shielding constant for an electron in `groups[index]`.
fn slater_shielding(groups: &[SlaterGroup], index: usize) -> f64 {
    let group = groups[index];
    let same_group = if group.principal == 1 { 0.30 } else { 0.35 };
    let mut shielding = same_group * (group.electrons - 1.0);
    for (other_index, other) in groups.iter().enumerate() {
        if other_index == index {
            continue;
        }
        let factor = match group.kind {
            SlaterGroupKind::Sp => {
                if other.principal + 1 == group.principal {
                    0.85
                } else if other.principal + 1 < group.principal {
                    1.0
                } else {
                    0.0
                }
            }
            SlaterGroupKind::D => {
                if other_index < index {
                    1.0
                } else {
                    0.0
                }
            }
        };
        shielding += factor * other.electrons;
    }
    shielding
}

/// Lanczos approximation (g = 7, nine coefficients) of the gamma function,
/// accurate to about 1e-15 for the positive arguments used here.
fn gamma(x: f64) -> f64 {
    const G: f64 = 7.0;
    const COEFFICIENTS: [f64; 9] = [
        0.999_999_999_999_809_93,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_13,
        -176.615_029_162_140_59,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_571_6e-6,
        1.505_632_735_149_311_6e-7,
    ];
    if x < 0.5 {
        return PI / ((PI * x).sin() * gamma(1.0 - x));
    }
    let x = x - 1.0;
    let mut series = COEFFICIENTS[0];
    for (index, &coefficient) in COEFFICIENTS.iter().enumerate().skip(1) {
        series += coefficient / (x + index as f64);
    }
    let t = x + G + 0.5;
    (2.0 * PI).sqrt() * t.powf(x + 0.5) * (-t).exp() * series
}

#[inline]
fn distance(first: [f64; 3], second: [f64; 3]) -> f64 {
    ((first[0] - second[0]).powi(2)
        + (first[1] - second[1]).powi(2)
        + (first[2] - second[2]).powi(2))
    .sqrt()
}

#[cfg(test)]
#[path = "grid_pruning_amg_tests.rs"]
mod tests;
