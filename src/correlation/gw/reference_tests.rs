//! The six starting points must arrive as one object.

use ndarray::array;

use super::reference::{GwReference, GwSpin};

/// A restricted reference presents identical spin blocks.
///
/// Every routine downstream is written against two spin channels. Making the
/// restricted case *be* two identical channels, rather than a branch, is what
/// keeps `self_energy.rs` and `screening.rs` from carrying a spin `match` in
/// every loop.
#[test]
fn a_restricted_reference_duplicates_its_single_spin_block() {
    let coefficients = array![[1.0, 0.2], [0.0, 0.9]];
    let energies = vec![-0.5, 0.3];
    let reference = GwReference::restricted(coefficients.clone(), energies.clone(), 1, false, 1.0);

    assert_eq!(reference.spin, GwSpin::Restricted);
    assert_eq!(reference.coefficients[0], reference.coefficients[1]);
    assert_eq!(reference.orbital_energies[0], reference.orbital_energies[1]);
    assert_eq!(reference.occupied, [1, 1]);
    assert_eq!(reference.orbitals(), 2);
    assert!(!reference.is_kohn_sham);
}

/// An unrestricted reference keeps its two blocks distinct.
#[test]
fn an_unrestricted_reference_keeps_its_spin_blocks_separate() {
    // Three orbitals, so both channels keep a virtual space: a doublet with
    // two alpha and one beta electron.
    let alpha = array![[1.0, 0.1, 0.0], [0.0, 1.0, 0.2], [0.1, 0.0, 1.0]];
    let beta = array![[0.9, 0.3, 0.1], [0.1, 0.8, 0.0], [0.0, 0.2, 0.9]];
    let reference = GwReference::unrestricted(
        [alpha.clone(), beta.clone()],
        [vec![-0.6, -0.2, 0.4], vec![-0.5, 0.1, 0.5]],
        [2, 1],
        true,
        0.25,
    );

    assert_eq!(reference.spin, GwSpin::Unrestricted);
    assert_ne!(reference.coefficients[0], reference.coefficients[1]);
    assert_eq!(reference.occupied, [2, 1]);
    assert_eq!(reference.virtuals(), [1, 2]);
    // The particle-hole dimensions the screening will be built on.
    assert_eq!(reference.particle_hole_dimension(), [2, 2]);
    assert!(reference.is_kohn_sham);
    assert_eq!(reference.exact_exchange_fraction, 0.25);
}

/// A Kohn-Sham reference must announce itself.
///
/// It is the flag that decides whether `Sig_x - v_xc` is applied. Getting it
/// wrong does not crash: it shifts every quasiparticle energy by several eV,
/// which is exactly the magnitude a reader would mistake for physics.
#[test]
fn a_kohn_sham_reference_is_marked_and_a_hartree_fock_one_is_not() {
    let c = array![[1.0, 0.0], [0.0, 1.0]];
    let hf = GwReference::restricted(c.clone(), vec![-0.5, 0.3], 1, false, 1.0);
    let ks = GwReference::restricted(c, vec![-0.5, 0.3], 1, true, 0.25);
    assert!(!hf.is_kohn_sham, "an HF reference needs no v_xc removal");
    assert!(ks.is_kohn_sham, "a KS reference does");
}

/// Inconsistent input is refused at construction.
#[test]
fn a_reference_whose_energies_do_not_match_its_orbitals_is_refused() {
    let coefficients = array![[1.0, 0.0], [0.0, 1.0]];
    let error = GwReference::try_restricted(coefficients, vec![-0.5], 1, false, 1.0)
        .expect_err("two orbitals with one energy must be refused");
    assert!(
        error.to_string().contains("orbital energies"),
        "the message should name the mismatch: {error}"
    );
}

/// More occupied orbitals than orbitals is refused.
#[test]
fn a_reference_with_more_electrons_than_orbitals_is_refused() {
    let coefficients = array![[1.0, 0.0], [0.0, 1.0]];
    let error = GwReference::try_restricted(coefficients, vec![-0.5, 0.3], 3, false, 1.0)
        .expect_err("three occupied orbitals out of two must be refused");
    assert!(
        error.to_string().contains("occupied"),
        "the message should name the occupation: {error}"
    );
}

/// A restricted-open-shell reference shares one set of spatial orbitals
/// between two differently-occupied spin channels.
///
/// This is the shape ROHF and ROKS arrive in, and the reason neither needs a
/// GW code path of its own: the unrestricted machinery already covers a
/// reference whose coefficients coincide. QuAcK reaches the same conclusion by
/// omission -- it has `R`, `U` and `G` prefixed GW routines and no `RO` ones.
///
/// What ROHF and ROKS *do* need, and what this constructor deliberately does
/// not invent for them, is the pair of orbital-energy vectors: neither
/// `RohfResult` nor the ROKS solution carries an `orbital_energies` field, so
/// the caller must form `e_p^sigma = (C^T F_sigma C)_pp` from the spin Fock
/// matrices before calling here.
#[test]
fn a_restricted_open_shell_reference_shares_its_orbitals_across_spins() {
    let coefficients = array![[1.0, 0.1, 0.0], [0.0, 1.0, 0.2], [0.1, 0.0, 1.0]];
    let reference = GwReference::try_restricted_open_shell(
        coefficients.clone(),
        [vec![-0.7, -0.3, 0.4], vec![-0.6, -0.1, 0.5]],
        [2, 1],
        false,
        1.0,
    )
    .expect("a doublet ROHF-shaped reference is valid");

    // Unrestricted, because the occupations differ...
    assert_eq!(reference.spin, GwSpin::Unrestricted);
    // ...but the spatial orbitals are shared.
    assert_eq!(reference.coefficients[0], reference.coefficients[1]);
    assert_eq!(reference.coefficients[0], coefficients);
    // The spin channels still carry their own energies and occupations.
    assert_ne!(reference.orbital_energies[0], reference.orbital_energies[1]);
    assert_eq!(reference.occupied, [2, 1]);
    assert_eq!(reference.virtuals(), [1, 2]);
}
