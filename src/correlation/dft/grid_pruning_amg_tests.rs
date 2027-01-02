//! Unit tests for the AMG pruning model: the pieces the paper specifies
//! (Slater densities, trial integrand, Kahan sums, profile smoothing) and
//! the behaviour of the per-atom planner on a real molecule.

use std::f64::consts::PI;

use super::*;
use crate::correlation::dft::partition::BeckeRadiusAdjustment;
use crate::correlation::dft::radial::{radial_grid, RadialScheme};

#[test]
fn gamma_function_matches_known_values_and_recurrence() {
    assert!((gamma(5.0) - 24.0).abs() < 1e-12);
    assert!((gamma(1.0) - 1.0).abs() < 1e-14);
    assert!((gamma(0.5) - PI.sqrt()).abs() < 1e-14);
    // Gamma(2 n* + 1) for n* = 3.7 is the only non-integer argument used.
    let x = 8.4;
    assert!((gamma(x) - (x - 1.0) * gamma(x - 1.0)).abs() < 1e-9 * gamma(x));
}

#[test]
fn slater_rules_reproduce_textbook_effective_charges() {
    // H: zeta = 1; He 1s: 2 - 0.30 = 1.70; C 2sp: 6 - (0.35*3 + 0.85*2) = 3.25;
    // Zn 4s (group 4 of [1s][2sp][3sp][3d][4sp]): 30 - (0.35*1 + 0.85*18 + 1.0*10) = 4.35.
    let effective = |z: u8, group: usize| {
        let groups = slater_groups(z).unwrap();
        f64::from(z) - slater_shielding(&groups, group)
    };
    assert!((effective(1, 0) - 1.0).abs() < 1e-12);
    assert!((effective(2, 0) - 1.70).abs() < 1e-12);
    assert!((effective(6, 1) - 3.25).abs() < 1e-12);
    assert!((effective(30, 4) - 4.35).abs() < 1e-12);
    // Zn 3d: 30 - (0.35*9 + 1.0*18) = 8.85 (every group to its left shields fully).
    assert!((effective(30, 3) - 8.85).abs() < 1e-12);
}

#[test]
fn slater_configurations_cover_hydrogen_through_krypton_with_the_exceptions() {
    for z in 1..=36u8 {
        let groups = slater_groups(z).unwrap();
        let electrons: f64 = groups.iter().map(|group| group.electrons).sum();
        assert_eq!(electrons, f64::from(z), "Z={z}");
        assert!(groups.iter().all(|group| group.electrons > 0.0), "Z={z}");
    }
    let d_and_sp = |z: u8| {
        let groups = slater_groups(z).unwrap();
        let d = groups.iter().find(|g| g.kind == SlaterGroupKind::D).map(|g| g.electrons);
        let sp4 = groups.iter().find(|g| g.principal == 4).map(|g| g.electrons);
        (d, sp4)
    };
    assert_eq!(d_and_sp(24), (Some(5.0), Some(1.0)));
    assert_eq!(d_and_sp(29), (Some(10.0), Some(1.0)));
    assert_eq!(d_and_sp(26), (Some(6.0), Some(2.0)));
    assert_eq!(d_and_sp(36), (Some(10.0), Some(8.0)));
    assert_eq!(d_and_sp(20), (None, Some(2.0)));
    assert!(slater_groups(0).is_err());
    assert!(slater_groups(37).is_err());
}

#[test]
fn slater_densities_integrate_to_the_electron_count() {
    // Hydrogen is exact: rho = exp(-2r)/pi.
    let hydrogen = SlaterAtom::new(1).unwrap();
    for radius in [0.0, 0.5, 1.0, 3.0] {
        assert!((hydrogen.density(radius) - (-2.0 * radius).exp() / PI).abs() < 1e-14);
    }
    // Every element's density carries Z electrons; the M4 radial rule with
    // many points integrates these exponentials essentially exactly.
    for z in [1u8, 2, 6, 8, 10, 14, 18, 24, 26, 29, 35, 36] {
        let atom = SlaterAtom::new(z).unwrap();
        let radial = radial_grid(RadialScheme::TreutlerAhlrichsM4, 400, z).unwrap();
        let electrons: f64 = radial
            .iter()
            .map(|point| 4.0 * PI * point.radius.powi(2) * point.weight * atom.density(point.radius))
            .sum();
        assert!((electrons - f64::from(z)).abs() < 1e-6, "Z={z}: {electrons}");
    }
}

#[test]
fn trial_integrand_is_positive_monotone_and_vanishes_at_zero_density() {
    assert_eq!(trial_integrand(0.0), 0.0);
    assert_eq!(trial_integrand(-1.0), 0.0);
    let mut previous = 0.0;
    // Below about 1e-250 the bounded tail underflows to exactly zero.
    for exponent in -250..=3 {
        let density = 10f64.powi(exponent);
        let value = trial_integrand(density);
        assert!(value.is_finite() && value > previous, "rho=1e{exponent}: {value} after {previous}");
        previous = value;
    }
    // The literal Molpro tail would exceed 1 at rho = 1e-40; the bounded
    // version keeps it far below the angular thresholds in use.
    assert!(trial_integrand(1e-40) < 1e-30);
    // At ordinary densities the tail is close to the literal one.
    let density: f64 = 1e-3;
    let literal = 0.15 * ((density.ln()).powi(2) / 72.0).exp() * density.powf(7.0 / 6.0);
    let xc = trial_integrand(density) - literal;
    assert!(xc > 0.0 && xc < literal, "xc part {xc}, literal tail {literal}");
}

#[test]
fn kahan_sum_recovers_what_naive_summation_loses() {
    let mut kahan = KahanSum::default();
    let mut naive = 0.0f64;
    for _ in 0..1_000_000 {
        kahan.add(0.1);
        naive += 0.1;
    }
    assert!((kahan.value() - 100_000.0).abs() < 1e-9);
    assert!((naive - 100_000.0).abs() > (kahan.value() - 100_000.0).abs());
}

#[test]
fn smoothing_removes_dips_and_spikes_but_leaves_monotone_profiles_alone() {
    // A peak has to be at least three shells wide to survive: the paper
    // treats one- and two-shell extrema as numerical noise.
    let mut monotone = vec![0, 0, 1, 2, 3, 5, 5, 5, 4, 3, 2, 1, 0];
    let original = monotone.clone();
    smooth_profile(&mut monotone);
    assert_eq!(monotone, original);

    // Convexity pass: a one-point dip below both neighbours is raised.
    let mut dip = vec![2, 3, 1, 3, 2];
    smooth_profile(&mut dip);
    assert_eq!(dip, [2, 3, 3, 3, 2]);

    // A one-point spike is lowered to the higher neighbour.
    let mut spike = vec![1, 1, 4, 1, 1];
    smooth_profile(&mut spike);
    assert_eq!(spike, [1, 1, 1, 1, 1]);

    // A two-point plateau above both neighbours is lowered to max(neighbours).
    let mut plateau = vec![1, 2, 5, 5, 3, 3];
    smooth_profile(&mut plateau);
    assert_eq!(plateau, [1, 2, 3, 3, 3, 3]);

    // Single-shell and two-shell profiles are untouched.
    let mut tiny = vec![7];
    smooth_profile(&mut tiny);
    assert_eq!(tiny, [7]);
    let mut pair = vec![7, 1];
    smooth_profile(&mut pair);
    assert_eq!(pair, [7, 1]);
}

fn water() -> (Vec<[f64; 3]>, Vec<u8>) {
    let angstrom = 1.0 / 0.529_177_210_903;
    (
        vec![
            [0.0, 0.0, 0.0],
            [0.0, 0.757 * angstrom, 0.586 * angstrom],
            [0.0, -0.757 * angstrom, 0.586 * angstrom],
        ],
        vec![8, 1, 1],
    )
}

#[test]
fn isolated_atom_gets_the_minimum_order_everywhere() {
    let centers = vec![[0.0, 0.0, 0.0]];
    let charges = vec![8u8];
    let partition = BeckePartition::new(&centers, &charges, BeckeRadiusAdjustment::BraggSlater).unwrap();
    let model = AmgModel::new(&centers, &charges, 1e-6, 26, 590, Some(NEIGHBOUR_FACTOR), [None, None]).unwrap();
    let radial = radial_grid(RadialScheme::TreutlerAhlrichsM4, 75, 8).unwrap();
    let plan = model.plan_atom(&partition, 0, &radial);
    assert_eq!(plan.orders.len(), 75);
    assert!(plan.orders.iter().all(|&order| order == 26));
    assert_eq!(plan.capped_shells, 0);
}

#[test]
fn water_profile_rises_in_the_bonding_region_and_falls_again_outside() {
    let (centers, charges) = water();
    let partition = BeckePartition::new(&centers, &charges, BeckeRadiusAdjustment::BraggSlater).unwrap();
    let model = AmgModel::new(&centers, &charges, 1e-6, 26, 590, Some(NEIGHBOUR_FACTOR), [None, None]).unwrap();
    for (owner, radial_points) in [(0usize, 99usize), (1, 99)] {
        let radial = radial_grid(RadialScheme::TreutlerAhlrichsM4, radial_points, charges[owner]).unwrap();
        let plan = model.plan_atom(&partition, owner, &radial);
        assert_eq!(plan.orders.len(), radial_points);
        assert!(plan.orders.iter().all(|&order| order >= 26 && order <= 590));
        assert!(plan.orders.iter().all(|&order| SUPPORTED_LEBEDEV_RULES.iter().any(|&(_, n)| n == order)));
        // Innermost shells: nothing but the atom's own spherical core.
        assert_eq!(plan.orders[0], 26, "owner {owner}: {:?}", plan.orders);
        // Somewhere the neighbours' cell boundaries demand a real rule.
        let peak = *plan.orders.iter().max().unwrap();
        assert!(peak >= 194, "owner {owner} peaked at {peak}: {:?}", plan.orders);
        // And the outermost shells relax again below the peak.
        let last = *plan.orders.last().unwrap();
        assert!(last < peak, "owner {owner}: last {last}, peak {peak}");
    }
}

#[test]
fn tighter_threshold_never_uses_fewer_points_and_ceiling_caps_are_counted() {
    let (centers, charges) = water();
    let partition = BeckePartition::new(&centers, &charges, BeckeRadiusAdjustment::BraggSlater).unwrap();
    let radial = radial_grid(RadialScheme::TreutlerAhlrichsM4, 75, 8).unwrap();
    let total = |threshold: f64, ceiling: usize| {
        let model = AmgModel::new(&centers, &charges, threshold, 26, ceiling, Some(NEIGHBOUR_FACTOR), [None, None]).unwrap();
        let plan = model.plan_atom(&partition, 0, &radial);
        (plan.orders.iter().sum::<usize>(), plan.capped_shells)
    };
    let (loose, _) = total(1e-4, 1202);
    let (default, _) = total(1e-6, 1202);
    let (tight, _) = total(1e-8, 1202);
    assert!(loose <= default && default <= tight, "{loose} {default} {tight}");
    assert!(loose < tight);
    // Capping at a low ceiling reports the shells it changed and never
    // returns an order above the ceiling.
    let (capped_total, capped) = total(1e-8, 110);
    assert!(capped > 0);
    assert!(capped_total <= 75 * 110);
}

#[test]
fn neighbour_cutoff_keeps_bonded_partners_and_drops_distant_atoms() {
    let mut centers = water().0;
    let mut charges = water().1;
    // A far helium 20 bohr away must not enter the oxygen's pair sum.
    centers.push([20.0, 0.0, 0.0]);
    charges.push(2);
    let model = AmgModel::new(&centers, &charges, 1e-6, 26, 590, Some(NEIGHBOUR_FACTOR), [None, None]).unwrap();
    assert_eq!(model.neighbours(0), vec![1, 2]);
    // The cutoff is relative to each atom's own nearest neighbour: for the
    // helium that is the 20-bohr oxygen, so its 40-bohr cutoff spans water.
    assert_eq!(model.neighbours(3), vec![0, 1, 2]);
    let all = AmgModel::new(&centers, &charges, 1e-6, 26, 590, None, [None, None]).unwrap();
    assert_eq!(all.neighbours(0), vec![1, 2, 3]);
}

#[test]
fn model_rejects_unsupported_settings() {
    let (centers, charges) = water();
    assert!(AmgModel::new(&centers, &[8, 1], 1e-6, 26, 590, None, [None, None]).is_err());
    assert!(AmgModel::new(&centers, &charges, 1e-6, 1202, 590, None, [None, None]).is_err());
    assert!(AmgModel::new(&[[0.0; 3]], &[37], 1e-6, 26, 590, None, [None, None]).is_err());
    assert!(AmgModel::new(&centers, &charges, 1e-6, 26, 590, None, [Some(-1.0), None]).is_err());
}

#[test]
fn valence_floor_raises_only_inner_shells_and_counts_them() {
    let (centers, charges) = water();
    let partition = BeckePartition::new(&centers, &charges, BeckeRadiusAdjustment::BraggSlater).unwrap();
    let radial = radial_grid(RadialScheme::TreutlerAhlrichsM4, 99, 8).unwrap();
    let plain = AmgModel::new(&centers, &charges, 1e-6, 26, 590, Some(NEIGHBOUR_FACTOR), [None, None]).unwrap();
    let floored = AmgModel::new(&centers, &charges, 1e-6, 26, 590, Some(NEIGHBOUR_FACTOR), [Some(1.5), Some(1.5)]).unwrap();
    let plain_plan = plain.plan_atom(&partition, 0, &radial);
    let floored_plan = floored.plan_atom(&partition, 0, &radial);
    assert!(floored_plan.floored_shells > 0);
    let atomic_radius = bragg_slater_radius_bohr(8).unwrap();
    for ((shell, &a), &b) in radial.iter().zip(&plain_plan.orders).zip(&floored_plan.orders) {
        assert!(b >= a);
        if shell.radius > 1.5 * atomic_radius {
            assert_eq!(a, b, "outer shell at {} bohr must be untouched", shell.radius);
        } else {
            let floor = valence_floor_points(8, shell.radius, 1.5, 590).unwrap();
            assert!(b >= floor);
        }
    }
    // Hydrogen and a heavier element use their own zone tables.
    assert_eq!(valence_floor_points(1, 0.1 * bragg_slater_radius_bohr(1).unwrap(), 1.0, 590), Some(50));
    assert_eq!(valence_floor_points(14, 0.1 * bragg_slater_radius_bohr(14).unwrap(), 1.0, 590), Some(194));
    assert_eq!(valence_floor_points(6, 5.0, 1.0, 590), None);
}

/// Exhaustively compare every pattern of passing and failing quadratures
/// through fourteen candidates, including nonmonotone errors and short
/// confirmation windows at the probe. No skipped candidate can be valid.
#[test]
fn confirmation_search_is_exact_and_never_resamples() {
    for probe in 0..=14 {
        for mask in 0..(1usize << probe) {
            let passes = |j| (mask & (1usize << j)) != 0;
            let reference = (0..probe)
                .find(|&i| (i..probe.min(i + CONFIRMING_ORDERS + 1)).all(passes))
                .unwrap_or(probe);
            let mut visits = 0_usize;
            let selected = first_confirmed_order(probe, |j| {
                assert!(j < probe && visits & (1 << j) == 0);
                visits |= 1 << j;
                passes(j)
            });
            assert_eq!(selected, reference, "probe={probe} mask={mask:b}");
            assert!(visits >> probe.min(reference + CONFIRMING_ORDERS + 1) == 0);
        }
    }
    let mut calls = 0;
    let selected = first_confirmed_order(16, |_| {
        calls += 1;
        false
    });
    assert_eq!(selected, 16);
    assert_eq!(calls, 4);
}
