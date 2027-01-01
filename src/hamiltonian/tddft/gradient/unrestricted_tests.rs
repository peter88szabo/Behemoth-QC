//! The open-shell excited-state gradient against a finite difference.

use anyhow::Result;
use ndarray::Array2;

use super::super::coupled_operator::CoupledOperator;
use super::super::integral_source::{PreparedIntegrals, ResponseIntegralSource};
use super::super::stratmann::{solve_stratmann, StratmannOptions};
use super::super::types::{ExactReferenceMethod, ExactResponseMode, ExactResponseOptions};
use super::super::unrestricted_coupled_operator::UnrestrictedAoCoupledOperator;
use super::{
    energy_weighted_density_spin, relaxed_difference_density_spin,
    unrestricted_excited_state_gradient, SpinBlocks, ZVectorOptions,
};
use crate::correlation::rijk::RiJkOptions;
use crate::hamiltonian::hartree_fock::{
    unrestricted_hartree_fock, HartreeFockTwoElectronMode, RhfBasisRepresentation, RhfOptions,
};
use crate::integrals::ri_jk::InCoreRiJk;
use crate::molecule::Molecule;

const AUX: &str = "def2-universal-jkfit";
const BOHR_IN_ANGSTROM: f64 = 0.529_177_210_9;

fn options() -> (RhfOptions, ExactResponseOptions) {
    (
        RhfOptions {
            two_electron_mode: HartreeFockTwoElectronMode::Rijk(RiJkOptions {
                auxiliary_basis_name: AUX.to_string(),
            }),
            // The derivative integrals work in the Cartesian AO basis.
            basis_representation: RhfBasisRepresentation::Cartesian,
            ..RhfOptions::default()
        },
        ExactResponseOptions {
            response_mode: ExactResponseMode::Coupled,
            integral_source: ResponseIntegralSource::Fitted {
                auxiliary_basis: AUX.to_string(),
            },
            ..ExactResponseOptions::default()
        },
    )
}

/// Lowest unrestricted excitation energy, and optionally its analytic gradient.
fn at_geometry(
    text: &str,
    charge: isize,
    multiplicity: usize,
    root: usize,
    want_gradient: bool,
) -> Result<(f64, Option<Vec<[f64; 3]>>)> {
    at_geometry_with_field(text, charge, multiplicity, root, want_gradient, [0.0; 3])
        .map(|(omega, gradient, _)| (omega, gradient))
}

/// As [`at_geometry`], in a uniform electric field, also returning the
/// spin-summed relaxed difference density.
#[allow(clippy::type_complexity)]
fn at_geometry_with_field(
    text: &str,
    charge: isize,
    multiplicity: usize,
    // On a closed shell the unrestricted spectrum interleaves triplets and
    // singlets, so a test can target the singlet, whose gradient the restricted
    // path already gives exactly.
    root: usize,
    want_gradient: bool,
    field: [f64; 3],
) -> Result<(f64, Option<Vec<[f64; 3]>>, Option<(Array2<f64>, [Array2<f64>; 3])>)> {
    let (scf_options, response_options) = options();
    let mut molecule = Molecule::new(text)
        .name("unrestricted_excited_gradient")
        .charge(charge)
        .multi(multiplicity)
        .basis("def2-svp");
    molecule.method.elec_field = field;
    let uhf = unrestricted_hartree_fock(&mut molecule, &scf_options)?;
    anyhow::ensure!(uhf.converged, "the unrestricted reference must converge");

    let integrals = PreparedIntegrals::prepare(
        &mut molecule,
        uhf.basis_representation,
        None,
        &response_options,
    )?;
    let nao = uhf.alpha_molecular_orbitals.nrows();
    let operator = UnrestrictedAoCoupledOperator::new(
        ExactReferenceMethod::Rhf,
        &uhf.alpha_orbital_energies,
        &uhf.beta_orbital_energies,
        uhf.alpha_electrons,
        uhf.beta_electrons,
        &uhf.alpha_molecular_orbitals,
        &uhf.beta_molecular_orbitals,
        &integrals,
        1.0,
        |_a: &Array2<f64>, _b: &Array2<f64>| {
            Ok((Array2::zeros((nao, nao)), Array2::zeros((nao, nao))))
        },
    )?;
    let solution = solve_stratmann(
        &operator,
        root + 1,
        &StratmannOptions { tolerance: 1.0e-9, ..StratmannOptions::default() },
    )?;
    let omega = solution.excitation_energies[root];
    if !want_gradient {
        return Ok((omega, None, None));
    }

    let x_plus_y = SpinBlocks::from_flat(
        &operator,
        &solution.x_plus_y.slice(ndarray::s![.., root..root + 1]).to_owned(),
    )?;
    let x_minus_y = SpinBlocks::from_flat(
        &operator,
        &solution.x_minus_y.slice(ndarray::s![.., root..root + 1]).to_owned(),
    )?;
    let relaxed = relaxed_difference_density_spin(
        &operator,
        &x_plus_y,
        &x_minus_y,
        &ZVectorOptions::default(),
    )?;
    let energies: Vec<&[f64]> = vec![&uhf.alpha_orbital_energies, &uhf.beta_orbital_energies];
    let weighted = energy_weighted_density_spin(
        &operator,
        &energies,
        omega,
        &x_plus_y,
        &x_minus_y,
        &relaxed.ao,
        &relaxed.z_vector,
    )?;

    // Per-spin transition densities, and the factors of the antisymmetric one.
    let mut transition_plus = Vec::with_capacity(2);
    let mut transition_minus = Vec::with_capacity(2);
    for spin in 0..2 {
        let occ = operator.occupied_orbitals_for(spin);
        let vir = operator.virtual_orbitals_for(spin);
        let half = occ.dot(&x_plus_y.0[spin]).dot(&vir.t());
        transition_plus.push(&half + &half.t());
        transition_minus.push((occ.to_owned(), vir.dot(&x_minus_y.0[spin].t())));
    }

    let provider = InCoreRiJk::new(&molecule, AUX, uhf.basis_representation)?;
    let gradient = unrestricted_excited_state_gradient(
        &molecule,
        &provider,
        &[uhf.alpha_density.clone(), uhf.beta_density.clone()],
        &relaxed.ao,
        &weighted,
        &transition_plus,
        Some(&transition_minus),
        1.0,
        None,
    )?;
    let total_relaxed = &relaxed.ao[0] + &relaxed.ao[1];
    let dipoles = crate::properties::dipolemoment::ao_dipole_matrices(
        &mut molecule,
        uhf.basis_representation,
    )?;
    Ok((omega, Some(gradient.total), Some((total_relaxed, dipoles))))
}

/// Water, closed shell but solved unrestricted: the lowest root is the triplet.
///
/// A closed-shell system is the right first open-shell test because every
/// spin-resolved quantity has a known counterpart, so a wrong spin factor in
/// `Gamma` shows up as a clean ratio rather than as an unfamiliar number.
/// The open-shell excited-state gradient against a finite difference.
///
/// Three states, chosen so that a wrong spin factor cannot hide:
///
/// | case | why |
/// |---|---|
/// | water, root 1 | the closed-shell singlet, whose gradient the validated restricted path gives exactly |
/// | water, root 0 | the closed-shell triplet, where the two spin blocks differ in sign |
/// | NH2 radical | a genuine doublet, where the two spin spaces differ in size |
///
/// The radical is NH2 rather than something smaller because a singly-occupied
/// *degenerate* shell has an exact zero mode -- see
/// `which_radicals_have_a_usable_lowest_root`.
///
/// The first is the sharpest: it has an exact target rather than a finite
/// difference, and it is how the two-particle density's transition weight was
/// pinned.
#[test]
#[ignore = "an unrestricted SCF and response solve per displacement"]
fn the_unrestricted_excited_state_gradient_reproduces_its_finite_difference() {
    let water = |displacement: f64, atom: usize, axis: usize| -> String {
        let mut coords = [
            [0.0_f64, 0.000000, 0.117300],
            [0.0, 0.757200, -0.469200],
            [0.0, -0.757200, -0.469200],
        ];
        coords[atom][axis] += displacement;
        format!(
            "\
O {:.10} {:.10} {:.10}
H {:.10} {:.10} {:.10}
H {:.10} {:.10} {:.10}",
            coords[0][0], coords[0][1], coords[0][2],
            coords[1][0], coords[1][1], coords[1][2],
            coords[2][0], coords[2][1], coords[2][2],
        )
    };
    let amino = |displacement: f64, atom: usize, axis: usize| -> String {
        let mut coords = [
            [0.0_f64, 0.00, 0.14],
            [0.0, 0.81, -0.48],
            [0.0, -0.81, -0.48],
        ];
        coords[atom][axis] += displacement;
        format!(
            "\
N {:.10} {:.10} {:.10}
H {:.10} {:.10} {:.10}
H {:.10} {:.10} {:.10}",
            coords[0][0], coords[0][1], coords[0][2],
            coords[1][0], coords[1][1], coords[1][2],
            coords[2][0], coords[2][1], coords[2][2],
        )
    };

    let step = 1.0e-3;
    #[allow(clippy::type_complexity)]
    let cases: Vec<(&str, isize, usize, usize, Box<dyn Fn(f64, usize, usize) -> String>, Vec<(usize, usize)>)> = vec![
        ("water singlet", 0, 1, 1, Box::new(water), vec![(0, 2), (1, 1), (1, 2)]),
        ("water triplet", 0, 1, 0, Box::new(water), vec![(0, 2), (1, 1)]),
        ("NH2 doublet", 0, 2, 0, Box::new(amino), vec![(0, 2), (1, 1), (1, 2)]),
    ];

    for (label, charge, multiplicity, root, geometry, components) in cases {
        let (_, gradient) = at_geometry(&geometry(0.0, 0, 0), charge, multiplicity, root, true)
            .unwrap();
        let gradient = gradient.unwrap();
        for (atom, axis) in components {
            let plus = at_geometry(&geometry(step, atom, axis), charge, multiplicity, root, false)
                .unwrap()
                .0;
            let minus = at_geometry(&geometry(-step, atom, axis), charge, multiplicity, root, false)
                .unwrap()
                .0;
            let numeric = (plus - minus) / (2.0 * step) * BOHR_IN_ANGSTROM;
            let analytic = gradient[atom][axis];
            println!("UFD {label:<15} {atom} {axis} {analytic:>14.8} {numeric:>14.8}");
            let scale = analytic.abs().max(numeric.abs()).max(1.0e-3);
            assert!(
                (analytic - numeric).abs() < 1.0e-5 * scale,
                "unrestricted excited-state gradient, {label} {atom}/{axis}: \
                 analytic={analytic} finite difference={numeric}"
            );
        }
    }
}

/// `tr(P mu)` must equal the field derivative of the unrestricted excitation
/// energy.
///
/// This isolates `P`, and therefore the Lagrangian and the Z-vector solve,
/// from `W` and `Gamma`. Calibrating those three against one total would let a
/// wrong constant in each cancel; each has to be pinned by a test that only it
/// can fail.
#[test]
#[ignore = "three unrestricted SCF and response solves per axis"]
fn the_unrestricted_relaxed_density_reproduces_the_field_derivative() {
    const WATER: &str =
        "\
O 0.0000 0.0000 0.1173
H 0.0000 0.7572 -0.4692
H 0.0000 -0.7572 -0.4692";
    let step = 1.0e-3;
    for axis in [1usize, 2] {
        let mut components = [0.0; 3];
        components[axis] = step;
        let plus = at_geometry_with_field(WATER, 0, 1, 0, false, components).unwrap().0;
        components[axis] = -step;
        let minus = at_geometry_with_field(WATER, 0, 1, 0, false, components).unwrap().0;
        let numeric = (plus - minus) / (2.0 * step);

        let (_, _, density) = at_geometry_with_field(WATER, 0, 1, 0, true, [0.0; 3]).unwrap();
        let (relaxed, dipoles) = density.expect("the density was requested");
        // The electrons couple as `+F . r`, so `dOmega/dF = trace(P r)`.
        let analytic = relaxed
            .iter()
            .zip(dipoles[axis].iter())
            .map(|(p, mu)| p * mu)
            .sum::<f64>();
        println!("UNORM axis {axis}: tr(P mu) route = {analytic:.10}, field derivative = {numeric:.10}");
        let scale = analytic.abs().max(numeric.abs()).max(1.0e-4);
        assert!(
            (analytic - numeric).abs() < 5.0e-4 * scale,
            "unrestricted P axis {axis}: {analytic} vs {numeric}"
        );
    }
}

/// Each group of the two-particle density, unrestricted against restricted,
/// for the same closed-shell singlet.
///
/// The two paths describe the same state -- same excitation energy, same `P`,
/// same `W`, all checked -- so every group must agree. Comparing the *sum*
/// instead would let two errors cancel, which is how the restricted side wasted
/// a day, so this asserts group by group.
///
/// The expected ratios are not arbitrary. The ground-state groups are built
/// from `P` and `D`, which are already spin-summed, so they must agree exactly.
/// The transition groups are built from one spin block, so at equal weight the
/// two spin channels together give twice the restricted value -- which is why
/// the unrestricted transition weight is half the restricted one.
///
/// Every group is also checked to vanish along `x`: water lies in the `yz`
/// plane, so any `x` component is a symmetry violation. That check is what
/// exposed a wrong channel decomposition for an indefinite density.
#[test]
#[ignore = "diagnostic"]
fn the_unrestricted_two_particle_groups_match_the_restricted_ones() {
    use super::super::coupled_operator::RestrictedAoCoupledOperator;
    use super::super::types::ExactSpinChannel;
    use super::relaxed_difference_density;
    use crate::hamiltonian::hartree_fock::restricted_hartree_fock;
    use crate::integrals::ri_jk_gradient::ExchangeChannel;

    const WATER: &str =
        "\
O 0.0000 0.0000 0.1173
H 0.0000 0.7572 -0.4692
H 0.0000 -0.7572 -0.4692";
    let (scf_options, response_options) = options();
    // Every group is reduced to its `z` component on the oxygen: the `x` and
    // `y` components are zero by symmetry and are asserted rather than read.
    let show = |label: &str, g: &crate::integrals::ri_jk_gradient::RiJkGradient| -> f64 {
        println!("GROUP {label:<20} {:.8} {:.8} {:.8}", g.total[0][0], g.total[0][1], g.total[0][2]);
        assert!(
            g.total[0][0].abs() < 1.0e-8,
            "{label} has an x component ({}); water lies in the yz plane",
            g.total[0][0]
        );
        g.total[0][2]
    };

    // ---- restricted singlet ----
    let mut molecule = Molecule::new(WATER).name("rs").charge(0).multi(1).basis("def2-svp");
    let rhf = restricted_hartree_fock(&mut molecule, &scf_options).unwrap();
    let integrals = PreparedIntegrals::prepare(
        &mut molecule,
        rhf.basis_representation,
        rhf.packed_ao_electron_repulsion_integrals.as_ref(),
        &response_options,
    )
    .unwrap();
    let nao = rhf.molecular_orbitals.nrows();
    let restricted = RestrictedAoCoupledOperator::new(
        ExactReferenceMethod::Rhf,
        &rhf.orbital_energies,
        rhf.occupied_orbitals,
        &rhf.molecular_orbitals,
        &integrals,
        ExactSpinChannel::Singlet,
        1.0,
        |d: &[Array2<f64>]| Ok(vec![Array2::zeros((nao, nao)); d.len()]),
    )
    .unwrap();
    let solution = solve_stratmann(
        &restricted,
        1,
        &StratmannOptions { tolerance: 1.0e-9, ..StratmannOptions::default() },
    )
    .unwrap();
    let (nocc, nvirt) = (
        restricted.occupied_orbitals().ncols(),
        restricted.virtual_orbitals().ncols(),
    );
    let xpy = Array2::from_shape_vec((nocc, nvirt), solution.x_plus_y.column(0).to_vec()).unwrap();
    let xmy = Array2::from_shape_vec((nocc, nvirt), solution.x_minus_y.column(0).to_vec()).unwrap();
    let relaxed =
        relaxed_difference_density(&restricted, &xpy, &xmy, &ZVectorOptions::default()).unwrap();
    let occ = restricted.occupied_orbitals();
    let vir = restricted.virtual_orbitals();
    let half = occ.dot(&xpy).dot(&vir.t());
    let q_r = &half + &half.t();
    let provider = InCoreRiJk::new(&molecule, AUX, rhf.basis_representation).unwrap();
    let zero = Array2::<f64>::zeros((nao, nao));

    let mut pd = vec![[0.0; 3]; molecule.atom.len()];
    for (density, weight) in [
        (&relaxed.ao + &rhf.density, 0.5),
        (&relaxed.ao - &rhf.density, -0.5),
    ] {
        let part = provider.channel_gradient(&molecule, &density, Vec::new(), 0.0).unwrap();
        for atom in 0..molecule.atom.len() {
            for axis in 0..3 {
                pd[atom][axis] += weight * part.total[atom][axis];
            }
        }
    }
    println!("GROUP {:<20} {:.8} {:.8} {:.8}", "R coul P.D", pd[0][0], pd[0][1], pd[0][2]);
    let r_coul_pd = pd[0][2];
    let r_coul_q =
        show("R coul Q", &provider.channel_gradient(&molecule, &q_r, Vec::new(), 0.0).unwrap());
    let mut ex = Vec::new();
    ex.extend(InCoreRiJk::symmetric_channels(&(&relaxed.ao + &rhf.density), 0.25).unwrap());
    ex.extend(InCoreRiJk::symmetric_channels(&(&relaxed.ao - &rhf.density), -0.25).unwrap());
    let r_exch_pd = show("R exch P.D", &provider.channel_gradient(&molecule, &zero, ex, 1.0).unwrap());
    let r_exch_q = show(
        "R exch Q",
        &provider
            .channel_gradient(&molecule, &zero, InCoreRiJk::symmetric_channels(&q_r, 0.5).unwrap(), 1.0)
            .unwrap(),
    );
    let rm_left = occ.to_owned();
    let rm_right = vir.dot(&xmy.t());
    let r_exch_rm = show(
        "R exch Rm",
        &provider
            .channel_gradient(
                &molecule,
                &zero,
                vec![ExchangeChannel::antisymmetric(&rm_left, &rm_right, -0.5).unwrap()],
                1.0,
            )
            .unwrap(),
    );

    // What the restricted driver itself reports, to check the groups sum.
    {
        use super::excited_state_gradient;
        let g = excited_state_gradient(
            &molecule,
            &provider,
            &rhf.density,
            &relaxed.ao,
            &Array2::zeros((nao, nao)),
            &q_r,
            Some((&rm_left, &rm_right)),
            1.0,
            None,
        )
        .unwrap();
        println!("GROUP {:<20} {:.8} {:.8} {:.8}", "R driver two", g.two_electron[0][0], g.two_electron[0][1], g.two_electron[0][2]);
    }

    // ---- unrestricted, same state (root 1 is the singlet) ----
    let mut um = Molecule::new(WATER).name("us").charge(0).multi(1).basis("def2-svp");
    let uhf = unrestricted_hartree_fock(&mut um, &scf_options).unwrap();
    let uintegrals =
        PreparedIntegrals::prepare(&mut um, uhf.basis_representation, None, &response_options)
            .unwrap();
    let unao = uhf.alpha_molecular_orbitals.nrows();
    let uop = UnrestrictedAoCoupledOperator::new(
        ExactReferenceMethod::Rhf,
        &uhf.alpha_orbital_energies,
        &uhf.beta_orbital_energies,
        uhf.alpha_electrons,
        uhf.beta_electrons,
        &uhf.alpha_molecular_orbitals,
        &uhf.beta_molecular_orbitals,
        &uintegrals,
        1.0,
        |_a: &Array2<f64>, _b: &Array2<f64>| {
            Ok((Array2::zeros((unao, unao)), Array2::zeros((unao, unao))))
        },
    )
    .unwrap();
    let usol = solve_stratmann(
        &uop,
        2,
        &StratmannOptions { tolerance: 1.0e-9, ..StratmannOptions::default() },
    )
    .unwrap();
    println!("GROUP omega restricted {:.10} unrestricted {:.10}",
        solution.excitation_energies[0], usol.excitation_energies[1]);
    let uxpy =
        SpinBlocks::from_flat(&uop, &usol.x_plus_y.slice(ndarray::s![.., 1..2]).to_owned()).unwrap();
    let uxmy =
        SpinBlocks::from_flat(&uop, &usol.x_minus_y.slice(ndarray::s![.., 1..2]).to_owned()).unwrap();
    let urelaxed =
        relaxed_difference_density_spin(&uop, &uxpy, &uxmy, &ZVectorOptions::default()).unwrap();
    let uprovider = InCoreRiJk::new(&um, AUX, uhf.basis_representation).unwrap();
    let uzero = Array2::<f64>::zeros((unao, unao));
    let ud = [uhf.alpha_density.clone(), uhf.beta_density.clone()];
    let mut uq = Vec::new();
    let mut urm = Vec::new();
    for spin in 0..2 {
        let o = uop.occupied_orbitals_for(spin);
        let v = uop.virtual_orbitals_for(spin);
        let h = o.dot(&uxpy.0[spin]).dot(&v.t());
        uq.push(&h + &h.t());
        urm.push((o.to_owned(), v.dot(&uxmy.0[spin].t())));
    }
    let p_tot = &urelaxed.ao[0] + &urelaxed.ao[1];
    let d_tot = &ud[0] + &ud[1];
    let q_tot = &uq[0] + &uq[1];

    let mut upd = vec![[0.0; 3]; um.atom.len()];
    for (density, weight) in [(&p_tot + &d_tot, 0.5), (&p_tot - &d_tot, -0.5)] {
        let part = uprovider.channel_gradient(&um, &density, Vec::new(), 0.0).unwrap();
        for atom in 0..um.atom.len() {
            for axis in 0..3 {
                upd[atom][axis] += weight * part.total[atom][axis];
            }
        }
    }
    println!("GROUP {:<20} {:.8} {:.8} {:.8}", "U coul P.D", upd[0][0], upd[0][1], upd[0][2]);
    let u_coul_pd = upd[0][2];
    let u_coul_q = show(
        "U coul Q(tot,w=1)",
        &uprovider.channel_gradient(&um, &q_tot, Vec::new(), 0.0).unwrap(),
    );
    let mut uex = Vec::new();
    for spin in 0..2 {
        uex.extend(InCoreRiJk::symmetric_channels(&(&urelaxed.ao[spin] + &ud[spin]), 0.5).unwrap());
        uex.extend(InCoreRiJk::symmetric_channels(&(&urelaxed.ao[spin] - &ud[spin]), -0.5).unwrap());
    }
    let u_exch_pd =
        show("U exch P.D", &uprovider.channel_gradient(&um, &uzero, uex, 1.0).unwrap());
    let mut uexq = Vec::new();
    let mut uexr = Vec::new();
    for spin in 0..2 {
        uexq.extend(InCoreRiJk::symmetric_channels(&uq[spin], 1.0).unwrap());
        uexr.push(ExchangeChannel::antisymmetric(&urm[spin].0, &urm[spin].1, -1.0).unwrap());
    }
    let u_exch_q =
        show("U exch Q(w=1)", &uprovider.channel_gradient(&um, &uzero, uexq, 1.0).unwrap());
    let u_exch_rm =
        show("U exch Rm(w=-1)", &uprovider.channel_gradient(&um, &uzero, uexr, 1.0).unwrap());

    // `R exch Q` and `R exch Rm` are shown at the restricted production weight
    // of 1/2 while their unrestricted counterparts are shown at 1, so their
    // ratio is 2 for the same reason the others are: one weight, two channels.
    for (label, restricted, unrestricted, expected) in [
        ("coulomb P.D", r_coul_pd, u_coul_pd, 1.0),
        ("exchange P.D", r_exch_pd, u_exch_pd, 1.0),
        ("coulomb Q", r_coul_q, u_coul_q, 2.0),
        ("exchange Q", r_exch_q, u_exch_q, 2.0),
        ("exchange Rm", r_exch_rm, u_exch_rm, 2.0),
    ] {
        let ratio = unrestricted / restricted;
        println!("RATIO {label:<14} {ratio:.8} (expected {expected})");
        assert!(
            (ratio - expected).abs() < 1.0e-6,
            "the {label} group is {ratio}x the restricted one, expected {expected}x \
             (restricted {restricted}, unrestricted {unrestricted})"
        );
    }
}

/// Which small radicals have a usable lowest root.
///
/// A full-RPA solve on an unrestricted reference can return `omega^2 <= 0`,
/// and for a radical with a singly-occupied degenerate shell it always does:
/// moving the electron to the degenerate partner costs nothing, so there is an
/// exact zero mode. This probe is how the finite-difference test's molecule
/// was chosen rather than guessed.
#[test]
#[ignore = "a probe, not an assertion"]
fn which_radicals_have_a_usable_lowest_root() {
    let cases: [(&str, &str, usize); 5] = [
        ("OH", "\
O 0.0 0.0 0.0
H 0.0 0.0 0.97", 2),
        ("NH2", "\
N 0.0 0.0 0.14
H 0.0 0.81 -0.48
H 0.0 -0.81 -0.48", 2),
        ("CH2 triplet", "\
C 0.0 0.0 0.11
H 0.0 0.99 -0.33
H 0.0 -0.99 -0.33", 3),
        ("CH3", "\
C 0.0 0.0 0.0
H 0.0 1.08 0.0
H 0.935 -0.54 0.0
H -0.935 -0.54 0.0", 2),
        ("BeH", "\
Be 0.0 0.0 0.0
H 0.0 0.0 1.34", 2),
    ];
    for (label, geometry, multiplicity) in cases {
        let mut line = format!("PROBE {label:<12}");
        for root in 0..3 {
            match at_geometry(geometry, 0, multiplicity, root, false) {
                Ok((omega, _)) => line.push_str(&format!(" {omega:>12.6}")),
                Err(error) => {
                    line.push_str(&format!("  <{error}>"));
                    break;
                }
            }
        }
        println!("{line}");
    }
}
