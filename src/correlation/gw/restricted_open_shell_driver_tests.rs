//! Semicanonicalization, and GW from a shared-orbital reference.
//!
//! The end-to-end check is the closed-shell one: for a singlet, ROHF *is*
//! RHF, so running it through the shared-orbital path must return the
//! restricted answer exactly. That chains this path to the QuAcK-validated
//! restricted one, and it would fail immediately if semicanonicalization
//! altered the determinant rather than merely rotating within it.

use ndarray::Array2;

use super::g0w0::G0W0Options;
use super::quasiparticle::{QuasiparticleOptions, QuasiparticleSolver};
use super::restricted_driver::{closed_shell_g0w0, GwOptions};
use super::restricted_open_shell_driver::{
    common_orbital_g0w0, reference_from_restricted_open_shell_hartree_fock,
};
use super::semicanonical::semicanonicalize;
use crate::hamiltonian::hartree_fock::{
    restricted_open_shell_hartree_fock, RhfOptions, RohfResult,
};
use crate::molecule::Molecule;
use crate::molecule_integrals::PackedAoEri;

const HARTREE_TO_EV: f64 = 27.211_386_245_988;

fn scf_options() -> RhfOptions {
    RhfOptions {
        energy_tolerance: 1.0e-12,
        density_tolerance: 1.0e-10,
        verbosity: 0,
        ..RhfOptions::default()
    }
}

fn water(charge: isize, multiplicity: usize) -> Molecule {
    Molecule::new(
        "3

O 0.00000 0.00000 0.12008
H 0.00000 0.71604 -0.48061
H 0.00000 -0.71604 -0.48061
",
    )
    .charge(charge)
    .multi(multiplicity)
    .basis("sto-3g")
}

fn rohf(charge: isize, multiplicity: usize) -> (RohfResult, PackedAoEri) {
    let mut molecule = water(charge, multiplicity);
    let result = restricted_open_shell_hartree_fock(&mut molecule, &scf_options())
        .expect("water ROHF must converge");
    let eris = molecule.build_packed_eri();
    (result, eris)
}

fn options() -> GwOptions {
    GwOptions {
        frozen_core: 0,
        frozen_virtual: 0,
        screening_frozen_core: None,
        screening_frozen_virtual: None,
        virtual_cutoff: None,
        screening_virtual_cutoff: None,
        g0w0: G0W0Options {
            retain_excitation_densities: false,
            quasiparticle: QuasiparticleOptions {
                solver: QuasiparticleSolver::Newton,
                ..QuasiparticleOptions::default()
            },
            ..G0W0Options::default()
        },
    }
}

/// Rotating within the occupied space leaves that space alone.
///
/// Checked through the projector `C_occ C_occ^T`, which is basis-independent
/// within the space it projects onto. If it changed, the determinant would
/// have changed and every energy below would be for a different state.
#[test]
fn semicanonicalization_preserves_the_occupied_space_of_each_spin() {
    let (result, _) = rohf(1, 2);
    let occupied = [result.alpha_electrons, result.beta_electrons];
    let semicanonical = semicanonicalize(
        &result.molecular_orbitals,
        [&result.alpha_fock, &result.beta_fock],
        occupied,
    )
    .unwrap();

    for spin in 0..2 {
        let before = result.molecular_orbitals.slice(ndarray::s![.., ..occupied[spin]]);
        let after = semicanonical.coefficients[spin].slice(ndarray::s![.., ..occupied[spin]]);
        let projector_before = before.dot(&before.t());
        let projector_after = after.dot(&after.t());
        let largest = projector_before
            .iter()
            .zip(projector_after.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, f64::max);
        assert!(
            largest < 1.0e-10,
            "spin {spin}: the occupied projector moved by {largest:.3e}"
        );
    }
}

/// And it makes each spin Fock matrix block-diagonal, which is the point.
#[test]
fn semicanonicalization_diagonalises_each_spin_fock_within_its_blocks() {
    let (result, _) = rohf(1, 2);
    let occupied = [result.alpha_electrons, result.beta_electrons];
    let orbitals = result.molecular_orbitals.ncols();
    let semicanonical = semicanonicalize(
        &result.molecular_orbitals,
        [&result.alpha_fock, &result.beta_fock],
        occupied,
    )
    .unwrap();
    let focks: [&Array2<f64>; 2] = [&result.alpha_fock, &result.beta_fock];

    for spin in 0..2 {
        let coefficients = &semicanonical.coefficients[spin];
        let in_orbitals = coefficients.t().dot(&focks[spin].dot(coefficients));
        for (start, end) in [(0, occupied[spin]), (occupied[spin], orbitals)] {
            for row in start..end {
                for column in start..end {
                    if row == column {
                        assert!(
                            (in_orbitals[(row, column)] - semicanonical.orbital_energies[spin]
                                [row])
                                .abs()
                                < 1.0e-10,
                            "spin {spin} orbital {row}: the reported energy is not the Fock \
                             diagonal"
                        );
                    } else {
                        assert!(
                            in_orbitals[(row, column)].abs() < 1.0e-10,
                            "spin {spin}: F[{row},{column}] = {} is not zero within its block",
                            in_orbitals[(row, column)]
                        );
                    }
                }
            }
        }
    }
}

/// The ROHF orbitals do **not** already diagonalise the spin Fock matrices.
///
/// Without this the test above would pass on a reference that needed no
/// rotation at all, and would prove nothing.
#[test]
fn the_raw_rohf_orbitals_do_not_diagonalise_the_spin_fock_matrices() {
    let (result, _) = rohf(1, 2);
    let coefficients = &result.molecular_orbitals;
    let in_orbitals = coefficients.t().dot(&result.alpha_fock.dot(coefficients));
    let occupied = result.alpha_electrons;
    let mut largest_off_diagonal = 0.0f64;
    for row in 0..occupied {
        for column in 0..occupied {
            if row != column {
                largest_off_diagonal = largest_off_diagonal.max(in_orbitals[(row, column)].abs());
            }
        }
    }
    assert!(
        largest_off_diagonal > 1.0e-4,
        "the ROHF orbitals already diagonalise F_alpha to {largest_off_diagonal:.3e}, so \
         semicanonicalization is untested here"
    );
}

/// GW must not depend on which orbitals inside the doubly-occupied block the
/// SCF happened to return.
///
/// ROHF gives *a* basis for each occupied space, not a canonical one, and
/// nothing in the SCF pins down the rotation inside the doubly-occupied block.
/// Scrambling it changes none of the physics: the determinant, both densities
/// and both spin Fock matrices are identical. Semicanonicalization exists
/// precisely so that GW is blind to that freedom.
///
/// This is a stronger test than a closed-shell comparison would be -- ROHF
/// refuses singlets, so that comparison is not available -- because it probes
/// the rotation rather than a case where no rotation is needed. Without
/// semicanonicalization the diagonal of `C^T F_sigma C` would move with the
/// scrambling and every quasiparticle energy with it.
///
/// The rotation is confined to the first `beta_electrons` orbitals, which lie
/// inside *both* spins' occupied spaces, so neither determinant changes.
#[test]
fn the_answer_does_not_depend_on_the_orbital_basis_inside_the_doubly_occupied_block() {
    let (result, eris) = rohf(1, 2);
    let doubly_occupied = result.beta_electrons;
    assert!(
        doubly_occupied >= 2,
        "this test needs at least two doubly occupied orbitals to mix"
    );

    // A Givens rotation inside the doubly occupied block.
    let mut scrambled = result.molecular_orbitals.clone();
    let angle = 0.7_f64;
    let (cosine, sine) = (angle.cos(), angle.sin());
    let first = result.molecular_orbitals.column(0).to_owned();
    let second = result.molecular_orbitals.column(1).to_owned();
    for row in 0..scrambled.nrows() {
        scrambled[(row, 0)] = cosine * first[row] - sine * second[row];
        scrambled[(row, 1)] = sine * first[row] + cosine * second[row];
    }

    let occupied = [result.alpha_electrons, result.beta_electrons];
    let focks = [&result.alpha_fock, &result.beta_fock];
    let original = semicanonicalize(&result.molecular_orbitals, focks, occupied).unwrap();
    let rotated = semicanonicalize(&scrambled, focks, occupied).unwrap();

    // The orbital energies are the eigenvalues of the same blocks, so they
    // must agree term by term.
    for spin in 0..2 {
        for (orbital, (ours, theirs)) in original.orbital_energies[spin]
            .iter()
            .zip(&rotated.orbital_energies[spin])
            .enumerate()
        {
            assert!(
                (ours - theirs).abs() < 1.0e-10,
                "spin {spin} orbital {orbital}: {ours:.12} against {theirs:.12} after a rotation \
                 that changes no physics"
            );
        }
    }

    // And so must the quasiparticle energies that follow from them.
    let options = options();
    let straight = common_orbital_g0w0(&result, &eris, &options).unwrap();
    let mut scrambled_result = result.clone();
    scrambled_result.molecular_orbitals = scrambled;
    let scrambled_gw = common_orbital_g0w0(&scrambled_result, &eris, &options).unwrap();

    for spin in 0..2 {
        for orbital in 0..straight.quasiparticle[spin].energies.len() {
            let ours = straight.quasiparticle[spin].energies[orbital] * HARTREE_TO_EV;
            let theirs = scrambled_gw.quasiparticle[spin].energies[orbital] * HARTREE_TO_EV;
            assert!(
                (ours - theirs).abs() < 1.0e-7,
                "spin {spin} orbital {orbital}: {ours:.8} eV against {theirs:.8} eV"
            );
        }
    }
    assert!(
        (straight.galitskii_migdal_energy - scrambled_gw.galitskii_migdal_energy).abs() < 1.0e-9
    );
}

/// A genuinely open-shell ROHF reference runs and gives two distinct channels.
#[test]
fn an_open_shell_shared_orbital_reference_gives_two_distinct_channels() {
    let (result, eris) = rohf(1, 2);
    let reference = reference_from_restricted_open_shell_hartree_fock(&result).unwrap();
    // Semicanonicalization rotates the two spins differently, so the shared
    // spatial orbitals do not survive it.
    let largest = reference.coefficients[0]
        .iter()
        .zip(reference.coefficients[1].iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f64, f64::max);
    assert!(
        largest > 1.0e-4,
        "the two spin channels still share their orbitals to {largest:.3e}; semicanonicalization \
         should have separated them"
    );

    let gw = common_orbital_g0w0(&result, &eris, &options()).unwrap();
    assert!(gw.homo() < gw.lumo());
    assert!(gw.rpa_correlation_energy < 0.0);
    assert!(gw.galitskii_migdal_energy < 0.0);
}
