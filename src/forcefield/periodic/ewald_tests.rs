//! Ewald checks against an exactly known lattice sum and against the
//! properties any correct implementation must have.

use super::cell::PeriodicCell;
use super::ewald::{ewald_energy_and_gradient, Charge, EwaldParameters};

/// The Madelung constant of rocksalt, 1.747565, is the classic exact test of a
/// periodic Coulomb sum: for a NaCl lattice of nearest-neighbour spacing `a`
/// the energy per ion pair is `-M / a`. A unit cell of eight alternating
/// charges reproduces it if, and only if, the real, reciprocal, self and
/// excluded pieces are all assembled correctly -- an error in any one of them
/// shifts the answer.
#[test]
fn the_rocksalt_madelung_constant_is_reproduced() {
    const MADELUNG: f64 = 1.747_564_594_633_18;
    let spacing = 1.0;
    let cell = PeriodicCell::cubic(2.0 * spacing).unwrap();
    // Eight ions on the corners of a 2x2x2 cube, charges alternating.
    let mut x = Vec::new();
    let mut charges = Vec::new();
    let mut atom = 0;
    for i in 0..2 {
        for j in 0..2 {
            for k in 0..2 {
                x.extend_from_slice(&[i as f64 * spacing, j as f64 * spacing, k as f64 * spacing]);
                charges.push(Charge {
                    atom,
                    charge: if (i + j + k) % 2 == 0 { 1.0 } else { -1.0 },
                });
                atom += 1;
            }
        }
    }
    // alpha must be large enough that the real-space sum has genuinely died
    // by the cutoff: erfc(alpha r_cut) with alpha = 6/L and r_cut = L/2 is
    // 2e-5, whereas the conventional 3.5/L would leave 1.3% of it behind.
    let parameters =
        EwaldParameters { alpha: 6.0 / cell.length(), real_cutoff: cell.maximum_cutoff(), k_max: 15 };
    let mut grad = vec![0.0; x.len()];
    let energy = ewald_energy_and_gradient(&x, &charges, &[], &cell, parameters, &mut grad).unwrap();
    // The Madelung constant is defined per ion *pair*, so eight ions are four
    // pairs and the energy per ion is -M / (2 a).
    let per_ion = energy / 8.0;
    let expected = -MADELUNG / (2.0 * spacing);
    assert!(
        (per_ion - expected).abs() / expected.abs() < 1e-4,
        "Ewald gives {per_ion:.8} per ion against the Madelung value {expected:.8}"
    );
}

/// The splitting parameter is a numerical device, not physics: the total must
/// not depend on it. This is the check that catches a self-energy or
/// reciprocal-prefactor mistake, since those break the balance between the two
/// halves without breaking either alone.
#[test]
fn the_energy_is_independent_of_the_splitting_parameter() {
    let cell = PeriodicCell::cubic(12.0).unwrap();
    let (x, charges) = scattered_charges();
    let mut energies = Vec::new();
    // Only over the range where the real-space sum is genuinely converged at
    // r_cut = L/2. `erfc(alpha r_cut)` is 1.3e-2 at alpha = 3.5/L and 4e-4 at
    // 5/L, so those points measure real-space truncation rather than the
    // splitting; from 6/L it is 2e-5 and the three points below agree to 1e-8.
    for scale in [6.0, 7.0, 8.0] {
        let parameters = EwaldParameters {
            alpha: scale / cell.length(),
            real_cutoff: cell.maximum_cutoff(),
            // More k vectors are needed as alpha grows, since the reciprocal
            // damping weakens.
            k_max: (scale * 2.5) as usize,
        };
        let mut grad = vec![0.0; x.len()];
        energies.push(ewald_energy_and_gradient(&x, &charges, &[], &cell, parameters, &mut grad).unwrap());
    }
    let first = energies[0];
    for e in &energies {
        assert!(
            // The residual is the real-space tail at the smallest alpha used:
            // erfc(3.0) = 2.2e-5 at alpha = 6/L leaves about 1e-6, while 7/L
            // and 8/L agree with each other to 5e-8.
            (e - first).abs() < 2e-6,
            "alpha changed the energy: {energies:?}"
        );
    }
}

#[test]
fn gradients_match_finite_differences() {
    let cell = PeriodicCell::cubic(12.0).unwrap();
    let (x, charges) = scattered_charges();
    let parameters = EwaldParameters { alpha: 3.5 / cell.length(), real_cutoff: cell.maximum_cutoff(), k_max: 8 };
    let mut analytic = vec![0.0; x.len()];
    ewald_energy_and_gradient(&x, &charges, &[], &cell, parameters, &mut analytic).unwrap();
    let h = 1.0e-5;
    let mut worst = 0.0f64;
    for k in 0..x.len() {
        let mut plus = x.clone();
        plus[k] += h;
        let mut minus = x.clone();
        minus[k] -= h;
        let ep = ewald_energy_and_gradient(&plus, &charges, &[], &cell, parameters, &mut vec![0.0; x.len()]).unwrap();
        let em = ewald_energy_and_gradient(&minus, &charges, &[], &cell, parameters, &mut vec![0.0; x.len()]).unwrap();
        worst = worst.max(((ep - em) / (2.0 * h) - analytic[k]).abs());
    }
    assert!(worst < 1e-6, "worst Ewald gradient error {worst:.3e}");
}

/// A periodic sum exerts no net force on the cell.
#[test]
fn there_is_no_net_force() {
    let cell = PeriodicCell::cubic(12.0).unwrap();
    let (x, charges) = scattered_charges();
    let parameters = EwaldParameters { alpha: 3.5 / cell.length(), real_cutoff: cell.maximum_cutoff(), k_max: 8 };
    let mut grad = vec![0.0; x.len()];
    ewald_energy_and_gradient(&x, &charges, &[], &cell, parameters, &mut grad).unwrap();
    for a in 0..3 {
        let force: f64 = (0..x.len() / 3).map(|i| -grad[3 * i + a]).sum();
        assert!(force.abs() < 1e-9, "net force component {a} is {force}");
    }
}

/// Translating the whole system through the periodic boundary must change
/// nothing at all.
#[test]
fn the_energy_is_invariant_under_translation_through_the_boundary() {
    let cell = PeriodicCell::cubic(12.0).unwrap();
    let (x, charges) = scattered_charges();
    let parameters = EwaldParameters { alpha: 3.5 / cell.length(), real_cutoff: cell.maximum_cutoff(), k_max: 8 };
    let reference =
        ewald_energy_and_gradient(&x, &charges, &[], &cell, parameters, &mut vec![0.0; x.len()]).unwrap();
    for shift in [3.7, 12.0, -8.4] {
        let moved: Vec<f64> = x.iter().enumerate().map(|(k, v)| if k % 3 == 0 { v + shift } else { *v }).collect();
        let energy =
            ewald_energy_and_gradient(&moved, &charges, &[], &cell, parameters, &mut vec![0.0; x.len()]).unwrap();
        assert!(
            (energy - reference).abs() < 1e-9,
            "shifting by {shift} changed the energy by {}",
            energy - reference
        );
    }
}

/// A neutral pair of charges, alone in a large box, must approach its isolated
/// Coulomb energy.
#[test]
fn a_distant_pair_approaches_its_isolated_coulomb_energy() {
    let cell = PeriodicCell::cubic(60.0).unwrap();
    let r = 3.0;
    let x = vec![0.0, 0.0, 0.0, r, 0.0, 0.0];
    let charges = vec![Charge { atom: 0, charge: 1.0 }, Charge { atom: 1, charge: -1.0 }];
    let parameters = EwaldParameters::for_accuracy(&cell, 8.0);
    let mut grad = vec![0.0; 6];
    let energy = ewald_energy_and_gradient(&x, &charges, &[], &cell, parameters, &mut grad).unwrap();
    let isolated = -1.0 / r;
    assert!(
        (energy - isolated).abs() < 5e-3,
        "a dipole in a 60 bohr box gave {energy:.6}, isolated is {isolated:.6}"
    );
}

fn scattered_charges() -> (Vec<f64>, Vec<Charge>) {
    // Neutral overall, deliberately asymmetric, nothing on a lattice.
    let positions = [
        [1.3, 2.7, 0.4], [4.9, 1.1, 3.8], [8.2, 6.4, 2.2], [2.5, 9.1, 7.7],
        [6.6, 3.3, 9.5], [10.4, 7.8, 5.1], [0.7, 5.5, 11.2], [7.1, 10.9, 1.6],
    ];
    let values = [0.8, -0.4, 0.6, -0.9, 0.3, -0.5, 0.7, -0.6];
    let mut x = Vec::new();
    let mut charges = Vec::new();
    for (atom, (p, q)) in positions.iter().zip(values).enumerate() {
        x.extend_from_slice(p);
        charges.push(Charge { atom, charge: q });
    }
    (x, charges)
}

/// Zinc blende tests what rocksalt cannot: a two-atom basis rather than ions
/// on a simple cubic lattice, tetrahedral rather than octahedral
/// coordination, and doubly charged ions. The structure factor has to be
/// right for a non-trivial basis, not merely for alternating signs.
///
/// Conventional cell a = 5.42 A, four ZnS formula units, nearest-neighbour
/// distance a sqrt(3) / 4. The zinc-blende Madelung constant is 1.63805 in
/// the convention `E = -M N z+ |z-| / r0` per cell of `N` formula units.
#[test]
fn the_zinc_blende_madelung_constant_is_reproduced() {
    const ANGSTROM: f64 = 1.0 / 0.529_177_210_903;
    const MADELUNG: f64 = 1.638_05;
    let a = 5.42 * ANGSTROM;
    let cell = PeriodicCell::cubic(a).unwrap();
    // Sulfur on the fcc lattice, zinc on the same shifted by (1/4, 1/4, 1/4).
    let anions = [[0.00, 0.00, 0.00], [0.00, 0.50, 0.50], [0.50, 0.50, 0.00], [0.50, 0.00, 0.50]];
    let mut x = Vec::new();
    let mut charges = Vec::new();
    let mut atom = 0;
    for f in anions {
        x.extend_from_slice(&[f[0] * a, f[1] * a, f[2] * a]);
        charges.push(Charge { atom, charge: -2.0 });
        atom += 1;
    }
    for f in anions {
        x.extend_from_slice(&[(f[0] + 0.25) * a, (f[1] + 0.25) * a, (f[2] + 0.25) * a]);
        charges.push(Charge { atom, charge: 2.0 });
        atom += 1;
    }
    let parameters =
        EwaldParameters { alpha: 6.0 / cell.length(), real_cutoff: cell.maximum_cutoff(), k_max: 16 };
    let mut grad = vec![0.0; x.len()];
    let energy = ewald_energy_and_gradient(&x, &charges, &[], &cell, parameters, &mut grad).unwrap();

    let r0 = a * 3f64.sqrt() / 4.0;
    let expected = -4.0 * MADELUNG * 2.0 * 2.0 / r0;
    assert!(
        (energy - expected).abs() / expected.abs() < 1e-4,
        "zinc blende gives {energy:.6} Eh against the Madelung value {expected:.6} Eh"
    );
    // A perfect crystal sits at a stationary point of its own lattice sum.
    let largest = grad.iter().fold(0.0f64, |m, g| m.max(g.abs()));
    assert!(largest < 1e-6, "an ideal lattice should feel no force, largest is {largest:.3e}");
}

/// `EwaldParameters::for_accuracy` has to deliver the accuracy it promises,
/// otherwise a caller asking for six figures silently gets three.
///
/// The rule it uses -- put the real-space cutoff at half the box, choose alpha
/// so `erfc(alpha r_cut)` has already fallen to the requested tolerance, then
/// take `k_max = alpha L sqrt(-ln tol) / pi` -- is the same one the Fortran
/// `ewald-summation` reference derives, once its Gaussian width `eta` is
/// converted by `alpha = 1 / (sqrt(2) eta)`. This checks that it behaves.
#[test]
fn requested_accuracy_is_actually_delivered() {
    let cell = PeriodicCell::cubic(12.0).unwrap();
    let (x, charges) = scattered_charges();
    // A deliberately over-converged reference.
    let tight = EwaldParameters { alpha: 9.0 / cell.length(), real_cutoff: cell.maximum_cutoff(), k_max: 28 };
    let reference =
        ewald_energy_and_gradient(&x, &charges, &[], &cell, tight, &mut vec![0.0; x.len()]).unwrap();

    let mut previous = f64::INFINITY;
    for precision in [3.0, 4.0, 5.0, 6.0] {
        let parameters = EwaldParameters::for_accuracy(&cell, precision);
        let energy =
            ewald_energy_and_gradient(&x, &charges, &[], &cell, parameters, &mut vec![0.0; x.len()]).unwrap();
        let error = (energy - reference).abs();
        assert!(
            error < 10f64.powf(-precision + 1.0),
            "asking for 1e-{precision} gave an error of {error:.3e} \
             (alpha {:.4}, k_max {})",
            parameters.alpha,
            parameters.k_max
        );
        assert!(error <= previous * 1.05, "accuracy went backwards at 1e-{precision}");
        previous = error.max(1e-15);
    }
}

/// The automatic choice has to respond to how full the cell is, and must never
/// hand back a real-space cutoff the minimum image cannot support.
#[test]
fn the_splitting_parameter_adapts_to_the_cell_and_respects_the_minimum_image() {
    // A dense cell: 216 waters in an 18.65 A box is 648 charges. The
    // cost-optimal alpha there would want a real-space cutoff longer than half
    // the box, so the minimum-image floor binds.
    const ANGSTROM: f64 = 1.0 / 0.529_177_210_903;
    let dense = PeriodicCell::cubic(18.65 * ANGSTROM).unwrap();
    let packed = EwaldParameters::for_system(&dense, 648, 6.0);
    let floor = EwaldParameters::for_accuracy(&dense, 6.0);
    assert!(
        (packed.alpha - floor.alpha).abs() < 1e-12,
        "a densely packed cell should sit on the minimum-image floor: {} against {}",
        packed.alpha, floor.alpha
    );

    // A sparse cell: the same box with a handful of charges can afford a
    // smaller alpha, trading a dearer real-space sum for a much cheaper
    // reciprocal one -- but the cutoff is still capped at half the box.
    let sparse = EwaldParameters::for_system(&dense, 4, 6.0);
    assert!(
        sparse.alpha >= floor.alpha - 1e-12,
        "alpha must never fall below the minimum-image floor"
    );

    for parameters in [packed, sparse, floor] {
        assert!(
            parameters.real_cutoff <= dense.maximum_cutoff() + 1e-12,
            "a real-space cutoff of {} exceeds half the box",
            parameters.real_cutoff
        );
        assert!(parameters.k_max >= 1);
    }

    // And the accuracy promise still holds once a charge count is supplied.
    let cell = PeriodicCell::cubic(12.0).unwrap();
    let (x, charges) = scattered_charges();
    let tight = EwaldParameters { alpha: 9.0 / cell.length(), real_cutoff: cell.maximum_cutoff(), k_max: 28 };
    let reference =
        ewald_energy_and_gradient(&x, &charges, &[], &cell, tight, &mut vec![0.0; x.len()]).unwrap();
    let chosen = EwaldParameters::for_system(&cell, charges.len(), 6.0);
    let energy =
        ewald_energy_and_gradient(&x, &charges, &[], &cell, chosen, &mut vec![0.0; x.len()]).unwrap();
    assert!(
        (energy - reference).abs() < 1e-5,
        "automatic parameters gave {energy:.10} against {reference:.10}"
    );
}

/// In a large enough cell, the periodic energy must equal the free-cluster
/// energy of the same molecules.
///
/// This is the one property that the existing periodic tests do not cover, and
/// the gap matters. Translation invariance and finite-difference gradients both
/// check the periodic energy against *itself*: they pass just as happily if the
/// energy is wrong by a constant per molecule. The Madelung tests use bare
/// ions, which have no intramolecular pairs at all, so they cannot see a
/// mishandled exclusion either.
///
/// Two molecules 8 Angstrom apart in a 60 Angstrom box interact with their own
/// images only at 60 Angstrom and beyond, where the charge-neutral molecular
/// multipoles contribute microhartrees. So the two numbers must agree to well
/// under a kcal/mol, and a missing or double-counted intramolecular exclusion
/// shows up here as hundreds of kcal/mol.
#[test]
fn a_large_periodic_cell_reproduces_the_free_cluster_energy() -> anyhow::Result<()> {
    use crate::forcefield::periodic::Periodicity;
    use crate::qmmm::SolventModel;

    const ANGSTROM_TO_BOHR: f64 = 1.0 / 0.529_177_210_903;
    const HARTREE_TO_KCAL: f64 = 627.509_474_06;

    let elements: Vec<String> = ["O", "H", "H", "O", "H", "H"].iter().map(|s| s.to_string()).collect();
    let angstrom: [f64; 18] = [
        0.000, 0.000, 0.000, 0.957, 0.000, 0.000, -0.240, 0.927, 0.000,
        8.000, 0.000, 0.000, 8.957, 0.000, 0.000, 7.760, 0.927, 0.000,
    ];
    let x: Vec<f64> = angstrom.iter().map(|v| v * ANGSTROM_TO_BOHR).collect();
    let solvent = SolventModel::consecutive("water", 0, 2, &elements)?;

    let mut free_gradient = vec![0.0; x.len()];
    let free = solvent.energy_and_gradient_in(&x, None, &mut free_gradient)?;

    let cell = PeriodicCell::cubic(60.0 * ANGSTROM_TO_BOHR)?;
    let mut periodic_gradient = vec![0.0; x.len()];
    let short_range = solvent.energy_and_gradient_in(&x, Some(Periodicity::new(&cell)), &mut periodic_gradient)?;
    let charges = solvent.ewald_charges();
    let excluded = solvent.intramolecular_pairs();
    // `for_system` takes the accuracy as an exponent: 8 means 10^-8. Passing
    // 1e-8 here once meant "10^-0.00000001", an alpha of essentially zero, and
    // a real-space cutoff of zero -- which the old all-pairs loop ignored and
    // the cell list turned into a request for 10^13 cells.
    let parameters = EwaldParameters::for_system(&cell, charges.len(), 8.0);
    let reciprocal = ewald_energy_and_gradient(&x, &charges, &excluded, &cell, parameters, &mut periodic_gradient)?;
    let periodic = short_range + reciprocal;

    let difference_kcal = (periodic - free) * HARTREE_TO_KCAL;
    assert!(
        difference_kcal.abs() < 0.05,
        "a 60 A cell should reproduce the free cluster: periodic {periodic:.8} Eh, free {free:.8} Eh, \
         difference {difference_kcal:.3} kcal/mol ({:.3} per molecule)",
        difference_kcal / 2.0
    );
    Ok(())
}

/// What a single isolated water costs, which fixes the zero of the energy
/// scale that every per-molecule comparison with the literature depends on.
///
/// SPC/Fw has no intramolecular Coulomb and harmonic bonded terms measured
/// from its own equilibrium, so one molecule at that equilibrium must cost
/// essentially nothing. If it does not, every reported per-molecule energy
/// carries a constant offset and cannot be compared with a published heat of
/// vaporization.
#[test]
fn one_isolated_water_at_equilibrium_costs_nothing() -> anyhow::Result<()> {
    use crate::forcefield::SpcFwParameters;
    use crate::qmmm::SolventModel;

    const HARTREE_TO_KCAL: f64 = 627.509_474_06;
    let p = SpcFwParameters::published();
    // The model's own equilibrium geometry, in its own units.
    let half: f64 = 0.5 * p.theta0;
    let x = vec![
        0.0, 0.0, 0.0,
        p.r0 * half.sin(), 0.0, p.r0 * half.cos(),
        -p.r0 * half.sin(), 0.0, p.r0 * half.cos(),
    ];
    let elements: Vec<String> = ["O", "H", "H"].iter().map(|s| s.to_string()).collect();
    let solvent = SolventModel::consecutive("water", 0, 1, &elements)?;
    let mut gradient = vec![0.0; 9];
    let energy = solvent.energy_and_gradient_in(&x, None, &mut gradient)?;
    assert!(
        energy.abs() * HARTREE_TO_KCAL < 1.0e-6,
        "one water at its own equilibrium costs {:.6} Eh ({:.3} kcal/mol); the energy zero is not the \
         isolated molecule, so per-molecule energies cannot be compared with a published dHvap",
        energy,
        energy * HARTREE_TO_KCAL
    );
    Ok(())
}

/// The water dimer binding energy, which is the one number that fixes the
/// scale of everything the liquid does.
///
/// Every SPC-family model binds a linear water dimer by roughly 6-7 kcal/mol
/// at an O-O distance near 2.9 Angstrom. A liquid built from pairs that bind
/// correctly cannot have a cohesive energy that is an order of magnitude off,
/// so this localizes any such error to the pair interaction itself rather
/// than to the summation over the box.
#[test]
fn the_water_dimer_binds_by_about_six_kcal_per_mole() -> anyhow::Result<()> {
    use crate::qmmm::SolventModel;

    const ANGSTROM_TO_BOHR: f64 = 1.0 / 0.529_177_210_903;
    const HARTREE_TO_KCAL: f64 = 627.509_474_06;

    // A near-linear hydrogen bond: donor H pointing at the acceptor oxygen,
    // O-O at 2.9 Angstrom along x.
    let elements: Vec<String> = ["O", "H", "H", "O", "H", "H"].iter().map(|s| s.to_string()).collect();
    let angstrom: [f64; 18] = [
        0.000, 0.000, 0.000,
        0.958, 0.000, 0.000,
        -0.240, 0.927, 0.000,
        2.900, 0.000, 0.000,
        3.200, 0.900, 0.000,
        3.200, -0.450, 0.780,
    ];
    let x: Vec<f64> = angstrom.iter().map(|v| v * ANGSTROM_TO_BOHR).collect();
    let dimer = SolventModel::consecutive("water", 0, 2, &elements)?;
    let mut g = vec![0.0; 18];
    let total = dimer.energy_and_gradient_in(&x, None, &mut g)?;

    // Each monomer on its own, at the geometry it has in the dimer, so the
    // difference is purely the interaction.
    let monomer_elements: Vec<String> = ["O", "H", "H"].iter().map(|s| s.to_string()).collect();
    let first = SolventModel::consecutive("water", 0, 1, &monomer_elements)?;
    let mut g1 = vec![0.0; 9];
    let e1 = first.energy_and_gradient_in(&x[..9], None, &mut g1)?;
    let mut g2 = vec![0.0; 9];
    let e2 = first.energy_and_gradient_in(&x[9..], None, &mut g2)?;

    let interaction = (total - e1 - e2) * HARTREE_TO_KCAL;
    assert!(
        (-12.0..-2.0).contains(&interaction),
        "the SPC/Fw water dimer should bind by a few kcal/mol, got {interaction:.3} kcal/mol \
         (total {total:.8} Eh, monomers {e1:.8} and {e2:.8} Eh)"
    );
    Ok(())
}

/// The Ewald energy of a molecular liquid must not depend on the splitting
/// parameter.
///
/// This is the test that the large-cell comparison cannot replace. For a
/// neutral molecule the self term and the intramolecular exclusion term cancel
/// each other algebraically in the small-alpha limit -- `sum q_i^2 + 2 sum
/// q_i q_j = (sum q)^2 = 0` -- so a large cell hides an error in either, or
/// in both. At the alpha a real liquid box uses they do not cancel, and an
/// error in either shows up as an energy that moves when alpha does.
///
/// Two waters in a 10 Angstrom cell, both sums converged for both alphas: the
/// energies must agree to the sums' own precision.
#[test]
fn the_ewald_energy_of_a_molecular_liquid_is_independent_of_alpha() -> anyhow::Result<()> {
    use crate::qmmm::SolventModel;

    const ANGSTROM_TO_BOHR: f64 = 1.0 / 0.529_177_210_903;
    const HARTREE_TO_KCAL: f64 = 627.509_474_06;

    let elements: Vec<String> = ["O", "H", "H", "O", "H", "H"].iter().map(|s| s.to_string()).collect();
    let angstrom: [f64; 18] = [
        1.000, 1.200, 0.800, 1.958, 1.200, 0.800, 0.760, 2.127, 0.800,
        4.100, 2.000, 3.100, 4.400, 2.900, 3.100, 4.400, 1.550, 3.880,
    ];
    let x: Vec<f64> = angstrom.iter().map(|v| v * ANGSTROM_TO_BOHR).collect();
    let solvent = SolventModel::consecutive("water", 0, 2, &elements)?;
    let charges = solvent.ewald_charges();
    let excluded = solvent.intramolecular_pairs();
    let cell = PeriodicCell::cubic(10.0 * ANGSTROM_TO_BOHR)?;

    let mut energies = Vec::new();
    for alpha in [0.35, 0.50, 0.70] {
        let parameters = EwaldParameters { alpha, real_cutoff: cell.maximum_cutoff(), k_max: 24 };
        let mut g = vec![0.0; x.len()];
        energies.push(ewald_energy_and_gradient(&x, &charges, &excluded, &cell, parameters, &mut g)?);
    }
    let spread = energies.iter().cloned().fold(f64::NEG_INFINITY, f64::max)
        - energies.iter().cloned().fold(f64::INFINITY, f64::min);
    assert!(
        spread * HARTREE_TO_KCAL < 1.0e-3,
        "the Ewald energy moved with alpha: {:?} Eh, spread {:.6} kcal/mol -- a self or exclusion term is wrong",
        energies,
        spread * HARTREE_TO_KCAL
    );
    Ok(())
}

/// Particle-mesh Ewald must reproduce the direct sum, energy and forces.
///
/// This is the test that matters for PME: it is an approximation to a
/// quantity this codebase already computes exactly, and the exact one has
/// itself been checked against analytic Madelung constants. Nothing else
/// about PME -- the splines, the influence function, the transform -- needs
/// its own reference if the whole assembly reproduces the direct answer.
///
/// The gradient is checked too, and separately, because the spline
/// derivatives are an independent piece of algebra from the spline values: an
/// energy can be right while every force is wrong.
#[test]
fn particle_mesh_ewald_reproduces_the_direct_sum() -> anyhow::Result<()> {
    use crate::forcefield::periodic::pme::PmeParameters;
    use crate::forcefield::periodic::{ewald_energy_and_gradient_with, ReciprocalMethod};
    use crate::qmmm::SolventModel;

    const ANGSTROM_TO_BOHR: f64 = 1.0 / 0.529_177_210_903;
    const HARTREE_TO_KCAL: f64 = 627.509_474_06;

    // A real molecular system: 30 waters in a box at liquid density, with
    // their intramolecular exclusions, so the exclusion and self terms are
    // exercised alongside the reciprocal one.
    let molecules = 30usize;
    let length = (molecules as f64 * 30.0).cbrt() * ANGSTROM_TO_BOHR;
    let cell = PeriodicCell::cubic(length)?;
    let mut state = 20_260_915u64;
    let mut next = || {
        state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        (state >> 11) as f64 / (1u64 << 53) as f64
    };
    let mut elements = Vec::new();
    let mut x = Vec::new();
    for _ in 0..molecules {
        let origin = [next() * length, next() * length, next() * length];
        // O, then two H at roughly the right geometry in a random direction.
        elements.extend(["O".to_string(), "H".to_string(), "H".to_string()]);
        x.extend(origin);
        for _ in 0..2 {
            let d = [next() - 0.5, next() - 0.5, next() - 0.5];
            let n = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt().max(1e-6);
            let r = 0.96 * ANGSTROM_TO_BOHR;
            x.extend([origin[0] + r * d[0] / n, origin[1] + r * d[1] / n, origin[2] + r * d[2] / n]);
        }
    }
    let solvent = SolventModel::consecutive("water", 0, molecules, &elements)?;
    let charges = solvent.ewald_charges();
    let excluded = solvent.intramolecular_pairs();
    let parameters = EwaldParameters::for_system(&cell, charges.len(), 6.0);

    let mut direct_gradient = vec![0.0; x.len()];
    let direct = ewald_energy_and_gradient_with(
        &x, &charges, &excluded, &cell, parameters, ReciprocalMethod::Direct, &mut direct_gradient,
    )?;

    // The error must fall with mesh refinement -- that is what makes PME an
    // approximation with a knob rather than an unexplained discrepancy -- and
    // must reach the direct sum's own truncation error, beyond which nothing
    // can distinguish the two.
    let mut previous = f64::INFINITY;
    for mesh_size in [16usize, 32, 64] {
        let trial = PmeParameters { mesh: mesh_size, order: 6 };
        let mut g = vec![0.0; x.len()];
        let e = ewald_energy_and_gradient_with(
            &x, &charges, &excluded, &cell, parameters, ReciprocalMethod::ParticleMesh(trial), &mut g,
        )?;
        let error = (e - direct).abs();
        assert!(
            error <= previous * 1.01 || error < 1.0e-6,
            "refining the mesh from {} to {mesh_size} must not raise the error: {previous:.3e} -> {error:.3e} Eh",
            mesh_size / 2
        );
        previous = error;
    }

    // The default sizing, from k_max, must land at the direct sum's accuracy.
    let pme = PmeParameters::for_ewald(&parameters);
    let mut mesh_gradient = vec![0.0; x.len()];
    let mesh = ewald_energy_and_gradient_with(
        &x, &charges, &excluded, &cell, parameters, ReciprocalMethod::ParticleMesh(pme), &mut mesh_gradient,
    )?;
    let energy_error = (mesh - direct).abs();
    assert!(
        energy_error < 2.0e-6,
        "PME at its default mesh ({}, order {}) differs from the direct sum by {energy_error:.3e} Eh \
         ({:.2e} kcal/mol); the direct sum's own target is 1e-6",
        pme.mesh,
        pme.order,
        energy_error * HARTREE_TO_KCAL
    );
    let worst = mesh_gradient
        .iter()
        .zip(direct_gradient.iter())
        .map(|(a, b)| (*a - *b).abs())
        .fold(0.0f64, f64::max);
    assert!(worst < 1.0e-6, "the largest PME force component error is {worst:.3e} Eh/bohr");
    Ok(())
}

/// How accurate PME is as a function of mesh size and spline order, so the
/// default is chosen from evidence rather than folklore.
#[test]
#[ignore = "parameter study, run on demand"]
fn pme_accuracy_against_mesh_and_order() -> anyhow::Result<()> {
    use crate::forcefield::periodic::pme::PmeParameters;
    use crate::forcefield::periodic::{ewald_energy_and_gradient_with, ReciprocalMethod};
    use crate::qmmm::SolventModel;

    const ANGSTROM_TO_BOHR: f64 = 1.0 / 0.529_177_210_903;
    for molecules in [30usize, 300] {
        let length = (molecules as f64 * 30.0).cbrt() * ANGSTROM_TO_BOHR;
        let cell = PeriodicCell::cubic(length)?;
        let mut state = 20_260_915u64;
        let mut next = || {
            state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        let mut elements = Vec::new();
        let mut x = Vec::new();
        for _ in 0..molecules {
            let origin = [next() * length, next() * length, next() * length];
            elements.extend(["O".to_string(), "H".to_string(), "H".to_string()]);
            x.extend(origin);
            for _ in 0..2 {
                let d = [next() - 0.5, next() - 0.5, next() - 0.5];
                let n = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt().max(1e-6);
                let r = 0.96 * ANGSTROM_TO_BOHR;
                x.extend([origin[0] + r * d[0] / n, origin[1] + r * d[1] / n, origin[2] + r * d[2] / n]);
            }
        }
        let solvent = SolventModel::consecutive("water", 0, molecules, &elements)?;
        let charges = solvent.ewald_charges();
        let excluded = solvent.intramolecular_pairs();
        let parameters = EwaldParameters::for_particle_mesh(
            &cell, 6.0, EwaldParameters::for_direct_sum(&cell, charges.len(), 6.0),
        );
        let mut direct_gradient = vec![0.0; x.len()];
        let direct = ewald_energy_and_gradient_with(
            &x, &charges, &excluded, &cell, parameters, ReciprocalMethod::Direct, &mut direct_gradient,
        )?;
        println!(
            "\n{molecules} waters ({} charges), L {:.1} bohr, alpha {:.4}, k_max {}",
            charges.len(), length, parameters.alpha, parameters.k_max
        );
        for order in [6usize, 8] {
            for factor in [15usize, 20, 25, 30, 35, 40] {
                let wanted = (factor * parameters.k_max / 10).max(2 * order);
                let mesh = crate::forcefield::periodic::fft::next_smooth_mesh(wanted);
                let trial = PmeParameters { mesh, order };
                let mut g = vec![0.0; x.len()];
                let Ok(e) = ewald_energy_and_gradient_with(
                    &x, &charges, &excluded, &cell, parameters, ReciprocalMethod::ParticleMesh(trial), &mut g,
                ) else { continue };
                let worst = g.iter().zip(direct_gradient.iter()).map(|(a, b)| (*a - *b).abs()).fold(0.0f64, f64::max);
                println!(
                    "  order {order}  k_max*{:.1}  mesh {mesh:>3}  dE {:+.2e} Eh   worst force {:.2e}",
                    factor as f64 / 10.0, e - direct, worst
                );
            }
        }
    }
    Ok(())
}
