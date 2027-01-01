//! Physics regressions beyond checking the tabulated coefficients: functional
//! derivatives, spin reduction, frozen core and erroneous reference rejection.
use super::*;
use crate::correlation::dft::functionals::GgaFunctional;
use crate::correlation::dft::{GridPruning, RksOptions};
use crate::correlation::frozen_core::FrozenCorePolicy;
use crate::hamiltonian::hartree_fock::RhfInitialGuess;
use crate::molecule::Molecule;

/// A small gapped molecule with several occupied orbitals exercises both
/// same-spin and opposite-spin correlation without a large regression cost.
fn water() -> Molecule {
    let mut m = Molecule::new(
        "3
water
O 0 0 0
H 0 -0.757 0.587
H 0 0.757 0.587
",
    )
    .basis("sto-3g")
    .charge(0)
    .multi(1);
    m.flatten_atom_orbital_info_for_hamiltonian();
    m
}
/// Deterministic small-grid SCF with tight orbital thresholds, so spin-limit
/// and frozen-core checks measure PT2 behavior rather than loose convergence.
pub(super) fn scf() -> RksOptions {
    let mut o = RksOptions {
        max_memory_mb: 512,
        verbosity: 0,
        energy_tolerance: 1e-11,
        density_tolerance: 1e-10,
        orbital_gradient_tolerance: 1e-9,
        initial_guess: RhfInitialGuess::CoreHamiltonian,
        ..Default::default()
    };
    o.grid.radial_points = 35;
    o.grid.angular_points = 110;
    o.grid.pruning = GridPruning::None;
    o
}

#[test]
fn semilocal_potentials_are_derivatives_of_the_weighted_energy() {
    for method in [
        DoubleHybridMethod::B2Plyp,
        DoubleHybridMethod::B2GpPlyp,
        DoubleHybridMethod::OmegaB2Plyp,
        DoubleHybridMethod::OmegaB2GpPlyp,
        DoubleHybridMethod::B2KPlyp,
        DoubleHybridMethod::B2TPlyp,
        DoubleHybridMethod::Mpw2Plyp,
        DoubleHybridMethod::Mpw2KPlyp,
        DoubleHybridMethod::Mpw2NcPlyp,
        DoubleHybridMethod::Sos1PbeQidh,
        DoubleHybridMethod::Pbe0Dh,
        DoubleHybridMethod::PbeQidh,
        DoubleHybridMethod::Pbe02,
        DoubleHybridMethod::B2NcPlyp,
        DoubleHybridMethod::Sos0Pbe02,
        DoubleHybridMethod::Ls1DhPbe,
        DoubleHybridMethod::B2PiPlyp,
        DoubleHybridMethod::DsdBlypD3Bj,
        DoubleHybridMethod::DsdPbeP86D3Bj,
        DoubleHybridMethod::RevDsdPbeP86D4,
        DoubleHybridMethod::RevDodPbeP86D4,
    ] {
        let f = super::functional::Semilocal::new(method).unwrap();
        let p = [0.35, 0.19, 0.07, 0.015, 0.025];
        let evaluate = |p: [f64; 5]| f.evaluate(p[0], p[1], p[2], p[3], p[4]);
        let v = evaluate(p);
        let derivatives = [
            v.potential_alpha,
            v.potential_beta,
            v.potential_sigma_aa,
            v.potential_sigma_ab,
            v.potential_sigma_bb,
        ];
        for k in 0..5 {
            let mut plus = p;
            let mut minus = p;
            plus[k] += 1e-6;
            minus[k] -= 1e-6;
            let fd = (evaluate(plus).energy_density - evaluate(minus).energy_density) / 2e-6;
            assert!(
                (fd - derivatives[k]).abs() < 2e-9,
                "{method:?} variable {k}: {fd} vs {}",
                derivatives[k]
            );
        }
    }
}

#[test]
fn restricted_and_unrestricted_closed_shell_limits_agree() {
    for method in [
        DoubleHybridMethod::B2Plyp,
        DoubleHybridMethod::B2GpPlyp,
        DoubleHybridMethod::OmegaB2Plyp,
        DoubleHybridMethod::OmegaB2GpPlyp,
        DoubleHybridMethod::B2KPlyp,
        DoubleHybridMethod::B2TPlyp,
        DoubleHybridMethod::Mpw2Plyp,
        DoubleHybridMethod::Mpw2KPlyp,
        DoubleHybridMethod::Mpw2NcPlyp,
        DoubleHybridMethod::Sos1PbeQidh,
        DoubleHybridMethod::Pbe0Dh,
        DoubleHybridMethod::PbeQidh,
        DoubleHybridMethod::Pbe02,
        DoubleHybridMethod::B2NcPlyp,
        DoubleHybridMethod::Sos0Pbe02,
        DoubleHybridMethod::Ls1DhPbe,
        DoubleHybridMethod::B2PiPlyp,
        DoubleHybridMethod::DsdBlypD3Bj,
        DoubleHybridMethod::DsdPbeP86D3Bj,
        DoubleHybridMethod::RevDsdPbeP86D4,
        DoubleHybridMethod::RevDodPbeP86D4,
    ] {
        let options = DoubleHybridOptions {
            frozen_core: FrozenCorePolicy::AllElectron,
            ..Default::default()
        };
        let r = restricted(&mut water(), method, &scf(), &options).unwrap();
        let u = unrestricted(&mut water(), method, &scf(), &options).unwrap();
        assert!(r.energy.same_spin < 0.0 && r.energy.opposite_spin < 0.0);
        assert!((r.energy.reference_energy - u.energy.reference_energy).abs() < 2e-9);
        assert!((r.energy.opposite_spin - u.energy.opposite_spin).abs() < 2e-9);
        assert!((r.energy.same_spin - u.energy.same_spin).abs() < 2e-9);
        assert!((r.energy.total_energy - u.energy.total_energy).abs() < 2e-9);
    }
}

#[test]
fn sos1_keeps_the_qidh_reference_and_removes_same_spin_from_the_energy() {
    // Both models prescribe exactly the same variational reference, despite
    // having different PT2 weights. This catches accidental use of 1-c_OS in
    // the SCF correlation potential, and a second application of a_c to PT2.
    let options = DoubleHybridOptions {
        frozen_core: FrozenCorePolicy::AllElectron,
        ..Default::default()
    };
    let qidh = restricted(&mut water(), DoubleHybridMethod::PbeQidh, &scf(), &options).unwrap();
    let sos = restricted(
        &mut water(),
        DoubleHybridMethod::Sos1PbeQidh,
        &scf(),
        &options,
    )
    .unwrap();
    assert!((sos.energy.reference_energy - qidh.energy.reference_energy).abs() < 1e-12);
    assert!((sos.energy.opposite_spin - qidh.energy.opposite_spin).abs() < 1e-12);
    assert!((sos.energy.same_spin - qidh.energy.same_spin).abs() < 1e-12);
    assert!(
        sos.energy.same_spin < -1e-5,
        "water must exercise a nonzero SS sector"
    );
    let expected = qidh.energy.reference_energy + (4.0 / 9.0) * qidh.energy.opposite_spin;
    assert!((sos.energy.total_energy - expected).abs() < 1e-12);
    assert!((sos.energy.scaled_pt2 - (4.0 / 9.0) * sos.energy.opposite_spin).abs() < 1e-12);
}

/// Use an independent conventional four-centre transform of the fitted
/// determinant. The RI-JK choice must leave B2PLYP's two spin weights and
/// the frozen core intact, without retaining a packed tensor in the SCF.
#[test]
fn rijk_reference_b2plyp_uses_conventional_pt2() -> anyhow::Result<()> {
    use crate::correlation::dft::DftTwoElectronMode;
    use crate::hamiltonian::hartree_fock::{build_packed_eris_for_reference, RhfOptions};
    let mut m = water();
    let mut fitted = scf();
    fitted.two_electron_mode = DftTwoElectronMode::Rijk(Default::default());
    let options = DoubleHybridOptions::default();
    let method = DoubleHybridMethod::B2Plyp;
    let result = restricted(&mut m, method, &fitted, &options)?;
    let r = &result.reference;
    assert!(r.packed_ao_electron_repulsion_integrals.is_none());
    assert_eq!(result.energy.frozen_occupied, 1);
    let eris = build_packed_eris_for_reference(&mut m, &RhfOptions {
        basis_representation: r.basis_representation,
        ..Default::default()
    });
    let (os, ss, _) = super::pt2::restricted(
        &eris, super::pt2::Orbitals {
            coefficients: &r.molecular_orbitals,
            energies: &r.orbital_energies,
            occupied: r.occupied_orbitals,
        }, 1, options.denominator_tolerance, fitted.max_memory_mb,
    )?;
    assert!((result.energy.total_energy - r.total_energy - 0.27 * (os + ss)).abs() < 1e-10);
    assert!(super::driver::settings(method, &fitted, &options).is_ok());
    assert!(unrestricted(&mut water(), method, &fitted, &options).is_err());
    Ok(())
}

#[test]
fn freezing_core_changes_pt2_but_not_scf() {
    let method = DoubleHybridMethod::B2Plyp;
    let all = restricted(
        &mut water(),
        method,
        &scf(),
        &DoubleHybridOptions {
            frozen_core: FrozenCorePolicy::AllElectron,
            ..Default::default()
        },
    )
    .unwrap();
    let frozen = restricted(
        &mut water(),
        method,
        &scf(),
        &DoubleHybridOptions::default(),
    )
    .unwrap();
    assert_eq!(frozen.energy.frozen_occupied, 1);
    assert!((all.energy.reference_energy - frozen.energy.reference_energy).abs() < 1e-12);
    assert!(all.energy.scaled_pt2 < frozen.energy.scaled_pt2);
    let expected = frozen.energy.reference_energy
        + 0.27 * (frozen.energy.opposite_spin + frozen.energy.same_spin);
    assert!((frozen.energy.total_energy - expected).abs() < 1e-13);
}

#[test]
/// Changing only the post-SCF spin weights must preserve the parent PBE0-2
/// orbitals and raw OS energy. Water supplies a nonzero SS sector, so the
/// final-energy assertion detects an accidental SS contribution or a second
/// multiplication by the parent one-half PT2 fraction.
fn sos0_keeps_the_pbe02_reference_and_uses_only_opposite_spin() {
    let options = DoubleHybridOptions::default();
    let parent = restricted(&mut water(), DoubleHybridMethod::Pbe02, &scf(), &options).unwrap();
    let sos = restricted(
        &mut water(),
        DoubleHybridMethod::Sos0Pbe02,
        &scf(),
        &options,
    )
    .unwrap();
    assert!((parent.energy.reference_energy - sos.energy.reference_energy).abs() < 1e-12);
    assert!((parent.energy.opposite_spin - sos.energy.opposite_spin).abs() < 1e-12);
    assert!(sos.energy.same_spin < -1e-5);
    let expected = parent.energy.reference_energy + (2.0 / 3.0) * parent.energy.opposite_spin;
    assert!((sos.energy.total_energy - expected).abs() < 1e-12);
}

#[test]
/// A geometry-only correction must shift the final total by exactly its
/// Hartree value without modifying the variational spectrum or KS PT2.
/// This also protects the pre-existing explicit-correction library interface.
fn dispersion_changes_the_final_energy_once_without_changing_orbitals() {
    use crate::dispersion::{dft_d3::D3Config, evaluate_molecular_corrections};
    let mut corrected_scf = scf();
    corrected_scf.molecular_corrections.d3 = Some(D3Config::d3_bj("b2plyp"));
    let options = DoubleHybridOptions::default();
    let bare = restricted(&mut water(), DoubleHybridMethod::B2Plyp, &scf(), &options).unwrap();
    let corrected = restricted(
        &mut water(),
        DoubleHybridMethod::B2Plyp,
        &corrected_scf,
        &options,
    )
    .unwrap();
    let dispersion =
        evaluate_molecular_corrections(&water(), &corrected_scf.molecular_corrections).unwrap();
    assert!(dispersion.energy < -1e-6);
    assert!((bare.energy.reference_energy - corrected.energy.reference_energy).abs() < 1e-12);
    assert!((bare.energy.scaled_pt2 - corrected.energy.scaled_pt2).abs() < 1e-12);
    for (bare, corrected) in bare
        .reference
        .orbital_energies
        .iter()
        .zip(corrected.reference.orbital_energies.iter())
    {
        assert!((bare - corrected).abs() < 1e-12);
    }
    assert!((corrected.energy.dispersion_energy - dispersion.energy).abs() < 1e-14);
    assert!(
        (corrected.energy.total_energy - bare.energy.total_energy - dispersion.energy).abs()
            < 1e-12
    );
}

#[test]
/// Every complete recipe must provide a nonzero molecular correction, retain
/// a pure SCF reference and satisfy the additive energy identity. Supplying
/// another correction must fail before an SCF run can define a different fit.
fn complete_recipes_reject_extra_corrections_and_obey_energy_closure() {
    use crate::dispersion::dft_d4::D4Config;
    for method in [
        DoubleHybridMethod::DsdBlypD3Bj,
        DoubleHybridMethod::DsdPbeP86D3Bj,
        DoubleHybridMethod::RevDsdPbeP86D4,
        DoubleHybridMethod::RevDodPbeP86D4,
    ] {
        let options = DoubleHybridOptions::default();
        let r = restricted(&mut water(), method, &scf(), &options).unwrap();
        assert!(r.energy.dispersion_energy < -1e-6);
        assert_eq!(r.energy.reference_energy, r.reference.total_energy);
        let expected = r.energy.reference_energy + r.energy.scaled_pt2 + r.energy.dispersion_energy;
        assert!((expected - r.energy.total_energy).abs() < 1e-12);
        let mut duplicate = scf();
        duplicate.molecular_corrections.d4 = Some(D4Config::new("pbe"));
        let error = restricted(&mut water(), method, &duplicate, &options).unwrap_err();
        assert!(error.to_string().contains("already defines its dispersion"));
    }
}

#[test]
fn invalid_pt2_reference_is_rejected_before_transform() {
    let r = restricted(
        &mut water(),
        DoubleHybridMethod::B2Plyp,
        &scf(),
        &DoubleHybridOptions::default(),
    )
    .unwrap();
    let ao = r
        .reference
        .packed_ao_electron_repulsion_integrals
        .as_ref()
        .unwrap();
    let call = |energies: &[f64], occupied, frozen, tolerance| {
        super::pt2::restricted(
            ao,
            super::pt2::Orbitals {
                coefficients: &r.reference.molecular_orbitals,
                energies,
                occupied,
            },
            frozen,
            tolerance,
            512,
        )
    };
    let energies = &r.reference.orbital_energies;
    assert!(call(energies, 5, 6, 1e-10).is_err());
    assert!(call(energies, 5, 0, f64::NAN).is_err());
    let mut bad = energies.clone();
    bad[5] = bad[4];
    assert!(call(&bad, 5, 0, 1e-10).is_err());
    bad[5] = f64::NAN;
    assert!(call(&bad, 5, 0, 1e-10).is_err());
}
