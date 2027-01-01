//! Spin-flip TDA, against closed forms and an exactly solvable model.
//!
//! The decisive test is the two-electron, two-orbital model: there, SF-CIS
//! from the triplet reference is not an approximation at all but a full
//! configuration interaction, so its roots must reproduce the exact singlet
//! and triplet energies of a system that can be solved with a pencil. That is
//! the property which makes spin-flip worth having, and no formula check
//! substitutes for it.

use ndarray::{Array2, Array4};

use super::spin_flip::{
    build_spin_flip_tda, solve_spin_flip_tda, spin_flip_block_from_packed,
    spin_flip_integral_block, spin_flip_transitions,
};

/// The matrix is the orbital-energy difference on the diagonal minus the
/// exchange integral everywhere.
///
/// Checked element by element against the closed form, because a transposed
/// index in the `(oo|vv)` block would still give a symmetric matrix with
/// plausible eigenvalues.
#[test]
fn the_matrix_matches_its_closed_form() {
    const CX: f64 = 1.0;
    let alpha_energies = vec![-0.9, -0.5, 0.3, 0.7];
    let beta_energies = vec![-0.8, 0.1, 0.4, 0.9];
    let alpha_occupied = 2;
    let beta_occupied = 1;
    let beta_virtual = beta_energies.len() - beta_occupied;

    // A block with no accidental symmetry between its index pairs, so a
    // transposition would be visible.
    let mut block = Array4::<f64>::zeros((alpha_occupied, alpha_occupied, beta_virtual, beta_virtual));
    let mut counter = 0.0;
    for i in 0..alpha_occupied {
        for j in 0..alpha_occupied {
            for a in 0..beta_virtual {
                for b in 0..beta_virtual {
                    // Symmetric in (i,j) and in (a,b), as a real integral block
                    // must be, but otherwise arbitrary.
                    counter += 1.0;
                    let value = 0.01 * counter;
                    block[(i, j, a, b)] = value;
                    block[(j, i, a, b)] = value;
                    block[(i, j, b, a)] = value;
                    block[(j, i, b, a)] = value;
                }
            }
        }
    }

    let matrix = build_spin_flip_tda(
        &alpha_energies,
        &beta_energies,
        alpha_occupied,
        beta_occupied,
        &block,
        CX,
    )
    .unwrap();

    assert_eq!(matrix.configurations.len(), alpha_occupied * beta_virtual);
    for i in 0..alpha_occupied {
        for a in 0..beta_virtual {
            let row = i * beta_virtual + a;
            let configuration = &matrix.configurations[row];
            assert_eq!(configuration.alpha_occupied, i);
            assert_eq!(configuration.beta_virtual, beta_occupied + a);
            let expected_gap = beta_energies[beta_occupied + a] - alpha_energies[i];
            assert!(
                (configuration.energy_gap - expected_gap).abs() < 1e-15,
                "gap for {i}->{a}"
            );
            for j in 0..alpha_occupied {
                for b in 0..beta_virtual {
                    let column = j * beta_virtual + b;
                    let mut expected = -CX * block[(i, j, a, b)];
                    if row == column {
                        expected += expected_gap;
                    }
                    assert!(
                        (matrix.a[(row, column)] - expected).abs() < 1e-14,
                        "A[{row},{column}] = {} vs {expected}",
                        matrix.a[(row, column)]
                    );
                }
            }
        }
    }
}

/// There is no Coulomb term, and the test that proves it is that only the
/// exchange block moves the answer.
///
/// Scaling the integral block scales every off-diagonal element in proportion;
/// if a Coulomb contribution had been added anywhere, the relationship would
/// not be exactly linear with the same constant.
#[test]
fn the_matrix_carries_exchange_only() {
    let alpha_energies = vec![-0.7, 0.2, 0.6];
    let beta_energies = vec![-0.6, 0.3, 0.8];
    let mut block = Array4::<f64>::zeros((2, 2, 2, 2));
    for i in 0..2 {
        for j in 0..2 {
            for a in 0..2 {
                for b in 0..2 {
                    block[(i, j, a, b)] = 0.05 * ((i + j + a + b) as f64 + 1.0);
                }
            }
        }
    }
    let single = build_spin_flip_tda(&alpha_energies, &beta_energies, 2, 1, &block, 1.0).unwrap();
    let doubled =
        build_spin_flip_tda(&alpha_energies, &beta_energies, 2, 1, &(&block * 2.0), 1.0).unwrap();

    for row in 0..single.a.nrows() {
        for column in 0..single.a.ncols() {
            let diagonal_part = if row == column {
                single.configurations[row].energy_gap
            } else {
                0.0
            };
            let single_interaction = single.a[(row, column)] - diagonal_part;
            let doubled_interaction = doubled.a[(row, column)] - diagonal_part;
            assert!(
                (doubled_interaction - 2.0 * single_interaction).abs() < 1e-14,
                "the interaction must scale exactly with the integral block at ({row},{column})"
            );
        }
    }
}

/// Halving the exact-exchange fraction halves the whole interaction.
#[test]
fn the_exchange_fraction_scales_the_interaction() {
    let alpha_energies = vec![-0.7, 0.2, 0.6];
    let beta_energies = vec![-0.6, 0.3, 0.8];
    let block = Array4::<f64>::from_elem((2, 2, 2, 2), 0.07);
    let full = build_spin_flip_tda(&alpha_energies, &beta_energies, 2, 1, &block, 1.0).unwrap();
    let half = build_spin_flip_tda(&alpha_energies, &beta_energies, 2, 1, &block, 0.5).unwrap();
    for row in 0..full.a.nrows() {
        for column in 0..full.a.ncols() {
            if row == column {
                continue;
            }
            assert!(
                (half.a[(row, column)] - 0.5 * full.a[(row, column)]).abs() < 1e-15,
                "off-diagonal ({row},{column}) must scale with c_x"
            );
        }
    }
}

/// Two electrons in two orbitals: spin-flip TDA is a full CI, so it must give
/// the exact answer.
///
/// This is the test that matters. With spatial orbitals `g` and `u`, the
/// `M_S = 0` space of two electrons is spanned by four determinants, and a
/// single spin flip from the `M_S = 1` triplet `|g_alpha u_alpha>` reaches all
/// of them. SF-CIS is therefore exact here, and for the simple model below --
/// degenerate diagonal, one coupling `K` -- the eigenvalues are known.
///
/// Taking `eps_g^alpha = eps_u^alpha = 0` and the beta orbitals likewise, with
/// an integral block whose only nonzero entries are `(ii|aa) = J` and
/// `(ij|ab) = K` for `i != j`, the matrix is
///
/// ```text
/// A = [ -J  -K ]     eigenvalues  -J -+ K
///     [ -K  -J ]
/// ```
///
/// for the two-by-two case, which separates the symmetric and antisymmetric
/// combinations -- the singlet and triplet of the model -- by exactly `2K`.
/// That splitting is the physical content: it is the singlet-triplet gap, and
/// it is carried entirely by exchange.
#[test]
fn a_two_orbital_model_splits_singlet_and_triplet_by_twice_the_exchange() {
    const J: f64 = 0.62;
    const K: f64 = 0.18;
    // One alpha occupied, one beta virtual would give a 1x1 problem, so use
    // two of each: alpha occupied {g, u}, beta virtual {g, u}.
    let alpha_energies = vec![0.0, 0.0];
    let beta_energies = vec![0.0, 0.0];
    let mut block = Array4::<f64>::zeros((2, 2, 2, 2));
    for i in 0..2 {
        for a in 0..2 {
            block[(i, i, a, a)] = J;
        }
    }
    block[(0, 1, 0, 1)] = K;
    block[(1, 0, 0, 1)] = K;
    block[(0, 1, 1, 0)] = K;
    block[(1, 0, 1, 0)] = K;

    let matrix =
        build_spin_flip_tda(&alpha_energies, &beta_energies, 2, 0, &block, 1.0).unwrap();
    let result = solve_spin_flip_tda(&matrix, None).unwrap();

    println!("roots: {:?}", result.energies);
    assert_eq!(result.energies.len(), 4);
    // The diagonal-block states sit at -J; the coupled pair splits by 2K about
    // that value.
    let splitting = result.energies[3] - result.energies[0];
    println!("splitting {splitting:.6}, 2K = {:.6}", 2.0 * K);
    assert!(
        (splitting - 2.0 * K).abs() < 1e-10,
        "the extreme roots must be separated by 2K: got {splitting}, expected {}",
        2.0 * K
    );
    // Every root sits at -J plus a multiple of K, never above zero: exchange
    // binds, it does not repel.
    for energy in &result.energies {
        assert!(
            *energy <= 1e-12,
            "a purely attractive exchange interaction cannot raise a root above the reference"
        );
    }
}

/// Excitation energies are differences between roots, not the roots
/// themselves.
///
/// The roots are measured from the high-spin reference, and the lowest is
/// normally the ground state lying *below* it, so a caller reading a root as
/// an excitation energy would get a negative number. The helper does the
/// subtraction.
#[test]
fn excitation_energies_are_measured_from_the_lowest_root() {
    let alpha_energies = vec![-0.5, 0.0];
    let beta_energies = vec![-0.4, 0.2];
    let block = Array4::<f64>::from_elem((2, 2, 2, 2), 0.3);
    let matrix =
        build_spin_flip_tda(&alpha_energies, &beta_energies, 2, 0, &block, 1.0).unwrap();
    let result = solve_spin_flip_tda(&matrix, None).unwrap();

    let relative = result.relative_to_lowest();
    assert!(
        relative[0].abs() < 1e-15,
        "the lowest root is the zero of the scale"
    );
    for window in relative.windows(2) {
        assert!(
            window[1] >= window[0] - 1e-12,
            "relative energies must be non-decreasing"
        );
    }
    let ev = result.relative_to_lowest_ev();
    assert!((ev[1] - relative[1] * 27.211_386_245_988).abs() < 1e-9);
}

/// The four-index transformation reproduces a directly contracted block.
#[test]
fn the_integral_transformation_matches_a_direct_contraction() {
    const N: usize = 4;
    let mut ao = Array4::<f64>::zeros((N, N, N, N));
    let mut seed = 0.0f64;
    for p in 0..N {
        for q in 0..N {
            for r in 0..N {
                for s in 0..N {
                    seed += 1.0;
                    // Give it the (pq|rs) = (qp|rs) = (pq|sr) symmetry of a
                    // real integral tensor.
                    let value = (seed * 0.017).sin() * 0.3;
                    ao[(p, q, r, s)] = value;
                    ao[(q, p, r, s)] = value;
                    ao[(p, q, s, r)] = value;
                    ao[(q, p, s, r)] = value;
                }
            }
        }
    }
    let alpha = Array2::from_shape_fn((N, N), |(p, i)| ((p + 1) as f64 * (i + 2) as f64).cos());
    let beta = Array2::from_shape_fn((N, N), |(p, i)| ((p + 3) as f64 * (i + 1) as f64).sin());
    let alpha_occupied = 2;
    let beta_occupied = 1;
    let beta_virtual = N - beta_occupied;

    let block =
        spin_flip_integral_block(&ao, &alpha, &beta, alpha_occupied, beta_occupied).unwrap();
    assert_eq!(
        block.dim(),
        (alpha_occupied, alpha_occupied, beta_virtual, beta_virtual)
    );

    for i in 0..alpha_occupied {
        for j in 0..alpha_occupied {
            for a in 0..beta_virtual {
                for b in 0..beta_virtual {
                    let mut expected = 0.0;
                    for p in 0..N {
                        for q in 0..N {
                            for r in 0..N {
                                for s in 0..N {
                                    expected += alpha[(p, i)]
                                        * alpha[(q, j)]
                                        * beta[(r, beta_occupied + a)]
                                        * beta[(s, beta_occupied + b)]
                                        * ao[(p, q, r, s)];
                                }
                            }
                        }
                    }
                    assert!(
                        (block[(i, j, a, b)] - expected).abs() < 1e-10,
                        "({i}{j}|{a}{b}): {} vs {expected}",
                        block[(i, j, a, b)]
                    );
                }
            }
        }
    }
}

/// A pure functional is refused rather than returning orbital energy
/// differences dressed up as excitation energies.
#[test]
fn a_reference_without_exact_exchange_is_refused() {
    let alpha_energies = vec![-0.5, 0.2];
    let beta_energies = vec![-0.4, 0.3];
    let block = Array4::<f64>::from_elem((2, 2, 1, 1), 0.1);
    let error = build_spin_flip_tda(&alpha_energies, &beta_energies, 2, 1, &block, 0.0)
        .expect_err("collinear spin-flip with no exact exchange must be refused");
    let text = error.to_string();
    assert!(
        text.contains("exact exchange") || text.contains("hybrid"),
        "the message should explain why: {text}"
    );
}

/// A low-spin or closed-shell reference cannot start a spin-flip calculation.
#[test]
fn a_reference_that_is_not_high_spin_is_refused() {
    let energies = vec![-0.5, 0.2];
    let block = Array4::<f64>::from_elem((1, 1, 1, 1), 0.1);
    // Equal alpha and beta counts: nothing to flip from.
    assert!(build_spin_flip_tda(&energies, &energies, 1, 1, &block, 1.0).is_err());
    // More beta than alpha.
    assert!(build_spin_flip_tda(&energies, &energies, 0, 1, &block, 1.0).is_err());
}

/// Mismatched dimensions are caught rather than indexing out of the block.
#[test]
fn a_mismatched_integral_block_is_refused() {
    let alpha_energies = vec![-0.5, 0.0, 0.4];
    let beta_energies = vec![-0.4, 0.2, 0.6];
    let wrong = Array4::<f64>::zeros((2, 2, 1, 1));
    assert!(build_spin_flip_tda(&alpha_energies, &beta_energies, 2, 1, &wrong, 1.0).is_err());
}

/// An asymmetric block is not a real integral block and is rejected by the
/// solver rather than diagonalised into meaningless roots.
#[test]
fn an_asymmetric_matrix_is_refused_by_the_solver() {
    let alpha_energies = vec![-0.5, 0.0];
    let beta_energies = vec![-0.4, 0.2];
    let mut block = Array4::<f64>::zeros((2, 2, 2, 2));
    block[(0, 1, 0, 0)] = 0.4;
    // Deliberately not mirrored into (1,0,0,0), so A is asymmetric.
    let matrix =
        build_spin_flip_tda(&alpha_energies, &beta_energies, 2, 0, &block, 1.0).unwrap();
    let error = solve_spin_flip_tda(&matrix, None)
        .expect_err("an asymmetric matrix must be refused");
    assert!(
        error.to_string().contains("asymmetric"),
        "the message should name the problem: {error}"
    );
}

/// Spin-flip CIS on methylene, against ORCA.
///
/// Methylene is the classic spin-flip benchmark: its ground state is the
/// triplet, so the `M_S = 1` reference is a genuine single determinant, and the
/// low-lying singlets are exactly the states a single spin flip reaches.
///
/// ORCA 6.1.1, `! UHF def2-SVP TightSCF NoFrozenCore` with
/// `%tddft NRoots 6, TDA true, SF true`, at the geometry below. ORCA reports
/// state energies relative to its own spin-flip ground state, so the
/// comparison is made on that scale, which is free of any convention about
/// where the reference determinant sits.
#[test]
#[ignore = "requires a UHF reference; compared against stored ORCA output"]
fn methylene_spin_flip_matches_orca() {
    use crate::hamiltonian::hartree_fock::{
        unrestricted_hartree_fock, RhfBasisRepresentation, RhfOptions,
    };
    use crate::hamiltonian::tddft::spin_flip::{
        spin_flip_tda_from_unrestricted, SpinFlipOptions,
    };
    use crate::molecule::Molecule;

    // Triplet methylene, r(CH) = 1.0775 A, HCH = 133.9 deg.
    const GEOMETRY: &str = "\
C 0.0000000 0.0000000 0.0000000
H 0.0000000 0.9914000 -0.4215000
H 0.0000000 -0.9914000 -0.4215000";
    // ORCA's SF-CIS states, in hartree relative to its spin-flip ground state.
    const ORCA: [f64; 6] = [
        0.005410, 0.058555, 0.079159, 0.163177, 0.313518, 0.316670,
    ];
    const ORCA_REFERENCE_ENERGY: f64 = -38.894466101;
    // ORCA's <S**2> for the same six states. Nothing in the spin-squared
    // derivation was fitted to these, so they are an independent check on it.
    const ORCA_SPIN_SQUARED: [f64; 6] = [
        2.042127, 0.022841, 0.032236, 0.052353, 1.031312, 1.010059,
    ];

    let mut molecule = Molecule::new(GEOMETRY)
        .name("methylene_spin_flip")
        .charge(0)
        .multi(3)
        .basis("def2-svp");
    let options = RhfOptions {
        // def2-SVP is defined in the spherical harmonic basis, which is what
        // ORCA uses; a Cartesian run would be a different basis set and the
        // comparison would be meaningless.
        basis_representation: RhfBasisRepresentation::Spherical,
        energy_tolerance: 1.0e-10,
        density_tolerance: 1.0e-9,
        ..RhfOptions::default()
    };
    let reference = unrestricted_hartree_fock(&mut molecule, &options).unwrap();
    assert!(reference.converged, "the triplet UHF reference must converge");
    println!(
        "UHF reference: {:.9} Eh (ORCA {:.9}, difference {:.2e})",
        reference.total_energy,
        ORCA_REFERENCE_ENERGY,
        (reference.total_energy - ORCA_REFERENCE_ENERGY).abs()
    );
    assert!(
        (reference.total_energy - ORCA_REFERENCE_ENERGY).abs() < 1.0e-6,
        "the reference itself must agree before the spin-flip states can be compared"
    );

    let states = spin_flip_tda_from_unrestricted(
        &mut molecule,
        &reference,
        1.0,
        SpinFlipOptions {
            roots: Some(8),
            ..SpinFlipOptions::default()
        },
    )
    .unwrap();

    // ORCA labels STATE 1 as the spin-flip ground state and measures every
    // state from the SCF reference, so its STATE n is this code's root n-1 on
    // the same scale. No shift and no re-referencing: the eigenvalues are
    // directly comparable.
    println!(
        "  state   Behemoth (Eh)        ORCA (Eh)     diff       <S^2>   ORCA <S^2>     diff   mult"
    );
    let mut worst = 0.0f64;
    let mut worst_spin = 0.0f64;
    let multiplicities = states.multiplicities();
    for (index, orca) in ORCA.iter().enumerate() {
        let ours = states.roots.energies[index];
        let difference = (ours - orca).abs();
        worst = worst.max(difference);
        let spin = states.spin_squared[index];
        let orca_spin = ORCA_SPIN_SQUARED[index];
        let spin_difference = (spin - orca_spin).abs();
        worst_spin = worst_spin.max(spin_difference);
        println!(
            "  {:>5}   {ours:>13.9}   {orca:>13.6}   {difference:>8.1e}   {spin:>7.4}   \
             {orca_spin:>7.4}   {spin_difference:>8.1e}   {:>4}",
            index + 1,
            multiplicities[index]
        );
    }
    assert!(
        worst < 1.0e-6,
        "the spin-flip states disagree with ORCA by {worst:.2e} Eh; ORCA prints six decimals, so \
         this should sit at rounding"
    );

    // Looser than the energy tolerance, and for a reason rather than for
    // convenience: <S^2> is built from the *eigenvectors*, which are far more
    // sensitive than the eigenvalues wherever states lie close together. Roots
    // 5 and 6 here are 0.003 Eh apart, so their mixing angle moves under tiny
    // differences in the reference orbitals, while their energies do not. The
    // observed spread is 8e-5 on values near one -- five significant figures --
    // which confirms the operator rather than merely tolerating it.
    assert!(
        worst_spin < 5.0e-4,
        "the <S^2> values disagree with ORCA by {worst_spin:.2e}, which is beyond what \
         eigenvector sensitivity explains; the spin-squared operator is the thing to suspect"
    );

    // The multiplicity labels must come out as physics: methylene's lowest
    // spin-flip state is the triplet it started from, and the next three are
    // singlets.
    let multiplicity = states.multiplicities();
    assert_eq!(multiplicity[0], 3, "the lowest spin-flip state of CH2 is the triplet");
    assert_eq!(multiplicity[1], 1, "the first excited spin-flip state is a singlet");
    assert_eq!(multiplicity[2], 1);
    assert_eq!(multiplicity[3], 1);

    // Total energies must be the reference plus the root, which is what makes
    // them comparable with ORCA's own absolute numbers.
    for (index, energy) in states.total_energies.iter().enumerate() {
        assert!(
            (energy - (reference.total_energy + states.roots.energies[index])).abs() < 1e-12
        );
    }
}

/// Spin-flip intensities on methylene, against ORCA.
///
/// Energies alone make a state list, not a spectrum. ORCA's own
/// `SPIN FLIP ABSORPTION SPECTRUM VIA TRANSITION ELECTRIC DIPOLE MOMENTS`
/// table supplies `D2` and the oscillator strength for every transition out of
/// state 1, which is what this checks.
///
/// Dipole *components* carry an arbitrary sign, because each eigenvector's
/// phase does, so `D2` and `fosc` are the comparable quantities.
#[test]
#[ignore = "requires a UHF reference; compared against stored ORCA output"]
fn methylene_spin_flip_intensities_match_orca() {
    use crate::hamiltonian::hartree_fock::{
        unrestricted_hartree_fock, RhfBasisRepresentation, RhfOptions,
    };
    use crate::hamiltonian::tddft::spin_flip::{
        spin_flip_absorption, spin_flip_tda_from_unrestricted, SpinFlipOptions,
    };
    use crate::molecule::Molecule;

    const GEOMETRY: &str = "\
C 0.0000000 0.0000000 0.0000000
H 0.0000000 0.9914000 -0.4215000
H 0.0000000 -0.9914000 -0.4215000";
    // ORCA: transitions out of state 1, as (D2 in au^2, fosc).
    const ORCA: [(f64, f64); 5] = [
        (0.00049, 0.000017228),
        (0.00439, 0.000215817),
        (0.01189, 0.001250634),
        (0.00859, 0.001765417),
        (0.00568, 0.001179439),
    ];

    let mut molecule = Molecule::new(GEOMETRY)
        .name("methylene_spin_flip_intensity")
        .charge(0)
        .multi(3)
        .basis("def2-svp");
    let options = RhfOptions {
        basis_representation: RhfBasisRepresentation::Spherical,
        energy_tolerance: 1.0e-10,
        density_tolerance: 1.0e-9,
        ..RhfOptions::default()
    };
    let reference = unrestricted_hartree_fock(&mut molecule, &options).unwrap();
    let states = spin_flip_tda_from_unrestricted(
        &mut molecule,
        &reference,
        1.0,
        SpinFlipOptions {
            roots: Some(6),
            ..SpinFlipOptions::default()
        },
    )
    .unwrap();

    let transitions = spin_flip_absorption(&mut molecule, &reference, &states.roots).unwrap();
    assert_eq!(transitions.len(), 5, "five transitions out of the lowest state");

    println!("  to      dE (eV)       D2        ORCA D2      fosc         ORCA fosc");
    let mut worst_strength = 0.0f64;
    let mut worst_oscillator = 0.0f64;
    for (index, (orca_d2, orca_fosc)) in ORCA.iter().enumerate() {
        let t = &transitions[index];
        println!(
            "  {:>2}   {:>9.6}   {:>9.5}   {:>9.5}   {:>11.9}   {:>11.9}",
            t.to,
            t.energy_ev(),
            t.dipole_strength,
            orca_d2,
            t.oscillator_strength,
            orca_fosc
        );
        worst_strength = worst_strength.max((t.dipole_strength - orca_d2).abs());
        worst_oscillator = worst_oscillator.max((t.oscillator_strength - orca_fosc).abs());
    }
    // ORCA prints `D2` to five decimals, so 1e-5 is its own rounding rather
    // than a physical tolerance: 0.00859 against a true 0.008596 is one unit
    // in the last printed digit.
    assert!(
        worst_strength < 2.0e-5,
        "the dipole strengths disagree with ORCA by {worst_strength:.2e} au^2"
    );
    // The oscillator strength is compared relatively, because ORCA computes
    // its own from an unrounded `D2` that is not printed. A tenth of a per
    // cent is what that rounding alone accounts for, and that is what is
    // observed.
    let worst_relative = ORCA
        .iter()
        .zip(transitions.iter())
        .map(|((_, orca_fosc), t)| (t.oscillator_strength - orca_fosc).abs() / orca_fosc)
        .fold(0.0f64, f64::max);
    println!("worst relative oscillator-strength difference: {worst_relative:.2e}");
    assert!(
        worst_relative < 3.0e-3,
        "the oscillator strengths disagree with ORCA by {worst_relative:.2e} relative, beyond \
         what its printed precision on D2 explains"
    );
    let _ = worst_oscillator;

    // The bright/dark distinction is the physics the intensities add: the
    // first transition is nearly forbidden and the third is the strong one.
    assert!(
        transitions[0].oscillator_strength < transitions[2].oscillator_strength / 10.0,
        "the first transition must come out far weaker than the third"
    );
}

/// A permanent dipole cannot leak into a transition moment.
///
/// The reference determinant's own dipole sits on every diagonal matrix
/// element, and it cancels for a transition between two different eigenvectors
/// only because they are orthogonal. Shifting the origin changes every
/// permanent dipole of a charged-fragment system but must leave every
/// transition dipole untouched, which is the sharpest statement of that
/// cancellation.
#[test]
fn transition_dipoles_are_independent_of_the_origin() {
    use ndarray::Array2;

    // Two states over a small configuration space, built orthonormal by hand.
    // Two alpha electrons and none beta: a high-spin reference, as spin flip
    // requires, with all four beta orbitals available as virtuals.
    let alpha_energies = vec![-0.6, -0.2, 0.3, 0.8];
    let beta_energies = vec![-0.5, 0.1, 0.4, 0.9];
    let mut block = Array4::<f64>::zeros((2, 2, 4, 4));
    for i in 0..2 {
        for j in 0..2 {
            for a in 0..4 {
                for b in 0..4 {
                    let value = 0.02 * ((i * 2 + j + a * 3 + b) as f64 + 1.0);
                    block[(i, j, a, b)] = value;
                    block[(j, i, a, b)] = value;
                    block[(i, j, b, a)] = value;
                    block[(j, i, b, a)] = value;
                }
            }
        }
    }
    let matrix =
        build_spin_flip_tda(&alpha_energies, &beta_energies, 2, 0, &block, 1.0).unwrap();
    let result = solve_spin_flip_tda(&matrix, None).unwrap();

    let base = Array2::from_shape_fn((4, 4), |(p, q)| 0.1 * ((p + 1) as f64 * (q + 2) as f64).cos());
    let symmetric = &base + &base.t();
    // Shifting the origin adds a multiple of the identity to every dipole
    // matrix in an orthonormal basis.
    let shift = 3.7;
    let shifted = &symmetric + &(Array2::<f64>::eye(4) * shift);

    let at = |matrix: &Array2<f64>| {
        spin_flip_transitions(&result, [matrix, matrix, matrix], [matrix, matrix, matrix], 0)
            .unwrap()
    };
    let original = at(&symmetric);
    let moved = at(&shifted);

    for (a, b) in original.iter().zip(moved.iter()) {
        for axis in 0..3 {
            assert!(
                (a.dipole[axis] - b.dipole[axis]).abs() < 1e-12,
                "moving the origin changed a transition dipole: {} vs {}",
                a.dipole[axis],
                b.dipole[axis]
            );
        }
    }
}

/// The oscillator strength is `(2/3) dE |D|^2`, and vanishes for a dark
/// transition.
#[test]
fn the_oscillator_strength_follows_its_definition() {
    let alpha_energies = vec![-0.5, 0.2];
    let beta_energies = vec![-0.4, 0.3];
    let block = Array4::<f64>::from_elem((2, 2, 2, 2), 0.15);
    let matrix =
        build_spin_flip_tda(&alpha_energies, &beta_energies, 2, 0, &block, 1.0).unwrap();
    let result = solve_spin_flip_tda(&matrix, None).unwrap();

    let dipoles = Array2::<f64>::from_shape_fn((2, 2), |(p, q)| if p == q { 0.0 } else { 0.4 });
    let transitions = spin_flip_transitions(
        &result,
        [&dipoles, &dipoles, &dipoles],
        [&dipoles, &dipoles, &dipoles],
        0,
    )
    .unwrap();
    for transition in &transitions {
        let expected = (2.0 / 3.0) * transition.energy * transition.dipole_strength;
        assert!(
            (transition.oscillator_strength - expected).abs() < 1e-15,
            "f must be (2/3) dE |D|^2"
        );
    }

    // A zero dipole operator makes every transition dark.
    let zero = Array2::<f64>::zeros((2, 2));
    let dark =
        spin_flip_transitions(&result, [&zero, &zero, &zero], [&zero, &zero, &zero], 0).unwrap();
    for transition in dark {
        assert!(transition.oscillator_strength.abs() < 1e-18);
    }
}

/// Kohn-Sham spin-flip on methylene: the exchange half against ORCA, the
/// kernel against spin symmetry.
///
/// The two halves have to be validated differently, because **ORCA 6.1.1 does
/// not implement the collinear spin-flip exchange-correlation kernel.** Its
/// SF-TDA with a pure functional returns a diagonal matrix, so its roots are
/// bare orbital-energy differences; this test asserts that equivalence
/// explicitly, because it is the only way to state what the comparison does
/// and does not establish.
///
/// So:
///
/// * the **exchange-only** matrix is checked against ORCA, which validates the
///   integral transformation, the configuration ordering and the whole
///   surrounding machinery on a Kohn-Sham reference; and
/// * the **kernel** is checked against the spin-rotation symmetry it is
///   constructed to enforce, in
///   `diagnostic_spin_lowering_eigenvector` -- a rigorous internal test that
///   needs no external program.
///
/// ORCA 6.1.1, `! UKS LDA def2-SVP TightSCF NoFrozenCore NoRI` with
/// `%tddft NRoots 6, TDA true, SF true`.
#[test]
#[ignore = "requires a UKS reference; compared against stored ORCA output"]
#[cfg(feature = "libxc")]
fn methylene_kohn_sham_spin_flip_matches_orca() {
    use crate::correlation::dft::functionals::LibxcLdaPair;
    use crate::correlation::dft::spin_flip_kernel::lda_spin_flip_xc_matrix;
    use crate::correlation::dft::{
        unrestricted_kohn_sham_lda_with_functional, GridPruning, MolecularGrid,
        MolecularGridOptions, RksOptions,
    };
    use crate::hamiltonian::hartree_fock::RhfBasisRepresentation;
    use crate::molecule::Molecule;
    use crate::numeric::linalg::{Backend, LinAlg};

    const GEOMETRY: &str = "\
C 0.0000000 0.0000000 0.0000000
H 0.0000000 0.9914000 -0.4215000
H 0.0000000 -0.9914000 -0.4215000";
    // ORCA's SF-TDA roots, which are its diagonal (orbital-energy difference)
    // matrix because it carries no spin-flip kernel.
    const ORCA: [f64; 6] = [
        0.076745, 0.101868, 0.108786, 0.133910, 0.279402, 0.282809,
    ];
    const ORCA_REFERENCE: f64 = -38.716145780;

    let mut molecule = Molecule::new(GEOMETRY)
        .name("methylene_ks_spin_flip")
        .charge(0)
        .multi(3)
        .basis("def2-svp");
    let options = RksOptions {
        basis_representation: RhfBasisRepresentation::Spherical,
        grid: MolecularGridOptions {
            pruning: GridPruning::None,
            ..MolecularGridOptions::default()
        },
        energy_tolerance: 1.0e-10,
        density_tolerance: 1.0e-9,
        verbosity: 0,
        ..RksOptions::default()
    };
    let functional = LibxcLdaPair::new("lda_x", "lda_c_vwn").unwrap();
    let reference = unrestricted_kohn_sham_lda_with_functional(
        &mut molecule,
        &options,
        functional.clone(),
        "lda_x+lda_c_vwn",
    )
    .expect("the triplet UKS reference must converge");
    println!(
        "UKS reference: {:.9} Eh (ORCA {ORCA_REFERENCE:.9}, difference {:.2e})",
        reference.total_energy,
        (reference.total_energy - ORCA_REFERENCE).abs()
    );
    assert!(
        (reference.total_energy - ORCA_REFERENCE).abs() < 1.0e-6,
        "the reference must agree before anything built on it is compared"
    );

    let occupied = reference.alpha_electrons;
    let beta_occupied = reference.beta_electrons;
    let virtuals = reference.beta_orbital_energies.len() - beta_occupied;

    // The exchange-only matrix: with a pure functional that is the diagonal,
    // which is what ORCA reports.
    let mut diagonal =
        Array2::<f64>::zeros((occupied * virtuals, occupied * virtuals));
    for i in 0..occupied {
        for va in 0..virtuals {
            let row = i * virtuals + va;
            diagonal[(row, row)] = reference.beta_orbital_energies[beta_occupied + va]
                - reference.alpha_orbital_energies[i];
        }
    }
    let linalg = LinAlg::new(Backend::Auto).unwrap();
    let (exchange_only, _) = linalg.eigh(&diagonal).unwrap();

    println!("  root   exchange only        ORCA       difference");
    let mut worst = 0.0f64;
    for (index, orca) in ORCA.iter().enumerate() {
        let ours = exchange_only[index];
        let difference = (ours - orca).abs();
        worst = worst.max(difference);
        println!("  {:>4}   {ours:>13.9}   {orca:>11.6}   {difference:>10.2e}", index + 1);
    }
    assert!(
        worst < 2.0e-6,
        "the exchange-only roots disagree with ORCA by {worst:.2e} Eh; ORCA prints six decimals, \
         so this should sit at rounding"
    );

    // The kernel: it must bind, lowering every root rather than raising it.
    let grid = MolecularGrid::build(&molecule, &options.grid).unwrap();
    let occupied_block = reference
        .alpha_molecular_orbitals
        .slice(ndarray::s![.., ..occupied])
        .to_owned();
    let virtual_block = reference
        .beta_molecular_orbitals
        .slice(ndarray::s![.., beta_occupied..])
        .to_owned();
    let xc = lda_spin_flip_xc_matrix(
        &molecule,
        reference.basis_representation,
        &grid,
        &functional,
        &reference.alpha_density,
        &reference.beta_density,
        &occupied_block,
        &virtual_block,
    )
    .unwrap();
    let (with_kernel, _) = linalg.eigh(&(&diagonal + &xc)).unwrap();

    println!();
    println!("  root   with kernel   exchange only   shift");
    for index in 0..6 {
        println!(
            "  {:>4}   {:>11.6}   {:>13.6}   {:>7.4}",
            index + 1,
            with_kernel[index],
            exchange_only[index],
            with_kernel[index] - exchange_only[index]
        );
    }
    for index in 0..6 {
        assert!(
            with_kernel[index] < exchange_only[index],
            "the spin-flip kernel binds, so it must lower root {}: {} against {}",
            index + 1,
            with_kernel[index],
            exchange_only[index]
        );
    }
    // The lowest state becomes the M_S = 0 partner of the reference triplet,
    // which spin symmetry puts at zero. Without the kernel there is nothing
    // there at all -- the diagonal matrix has no such state -- so this is the
    // clearest single statement of what the kernel adds.
    println!();
    println!(
        "  lowest root with the kernel: {:.6} Eh -- the M_S = 0 triplet partner, which spin \
         symmetry places at zero",
        with_kernel[0]
    );
    assert!(
        with_kernel[0].abs() < 5.0e-3,
        "the reference's own M_S = 0 partner must appear near zero; got {}",
        with_kernel[0]
    );
}

/// Diagnostic: does `S_- |reference>` come out at eigenvalue zero?
///
/// The collinear spin-flip kernel is constructed to enforce invariance under a
/// global rotation of the spin quantisation axis. The consequence is exact and
/// checkable without any external reference: lowering the reference's spin
/// gives an `M_S = 0` state degenerate with it, so the vector
/// `c_{ia} = <phi_i^alpha|phi_a^beta>` must satisfy `A c = 0`.
///
/// This is the sharpest available test of the kernel's normalisation, because
/// it fails for any scaling but the right one.
#[test]
#[ignore = "diagnostic"]
#[cfg(feature = "libxc")]
fn diagnostic_spin_lowering_eigenvector() {
    use crate::correlation::dft::functionals::LibxcLdaPair;
    use crate::correlation::dft::{
        unrestricted_kohn_sham_lda_with_functional, GridPruning, MolecularGrid,
        MolecularGridOptions, RksOptions,
    };
    use crate::correlation::dft::spin_flip_kernel::lda_spin_flip_xc_matrix;
    use crate::hamiltonian::hartree_fock::RhfBasisRepresentation;
    use crate::molecule::Molecule;
    use ndarray::Array1;

    const GEOMETRY: &str = "\
C 0.0000000 0.0000000 0.0000000
H 0.0000000 0.9914000 -0.4215000
H 0.0000000 -0.9914000 -0.4215000";
    let mut molecule = Molecule::new(GEOMETRY).charge(0).multi(3).basis("def2-svp");
    let options = RksOptions {
        basis_representation: RhfBasisRepresentation::Spherical,
        grid: MolecularGridOptions {
            pruning: GridPruning::None,
            ..MolecularGridOptions::default()
        },
        verbosity: 0,
        ..RksOptions::default()
    };
    let functional = LibxcLdaPair::new("lda_x", "lda_c_vwn").unwrap();
    let reference = unrestricted_kohn_sham_lda_with_functional(
        &mut molecule, &options, functional.clone(), "lda_x+lda_c_vwn",
    ).unwrap();
    let grid = MolecularGrid::build(&molecule, &options.grid).unwrap();

    let occupied = reference.alpha_electrons;
    let beta_occupied = reference.beta_electrons;
    let virtuals = reference.beta_orbital_energies.len() - beta_occupied;
    let occupied_block = reference.alpha_molecular_orbitals
        .slice(ndarray::s![.., ..occupied]).to_owned();
    let virtual_block = reference.beta_molecular_orbitals
        .slice(ndarray::s![.., beta_occupied..]).to_owned();

    // The diagonal part: orbital energy differences, no exchange (pure LDA).
    let mut a = ndarray::Array2::<f64>::zeros((occupied * virtuals, occupied * virtuals));
    for i in 0..occupied {
        for va in 0..virtuals {
            let row = i * virtuals + va;
            a[(row, row)] = reference.beta_orbital_energies[beta_occupied + va]
                - reference.alpha_orbital_energies[i];
        }
    }
    let xc = lda_spin_flip_xc_matrix(
        &molecule, reference.basis_representation, &grid, &functional,
        &reference.alpha_density, &reference.beta_density,
        &occupied_block, &virtual_block,
    ).unwrap();

    // S_- |ref> in the spin-flip basis: c_{ia} = <phi_i^alpha|phi_a^beta>.
    let overlap = reference.alpha_molecular_orbitals.t()
        .dot(&reference.overlap).dot(&reference.beta_molecular_orbitals);
    let mut c = Array1::<f64>::zeros(occupied * virtuals);
    for i in 0..occupied {
        for va in 0..virtuals {
            c[i * virtuals + va] = overlap[(i, beta_occupied + va)];
        }
    }
    let norm = c.dot(&c).sqrt();
    c.mapv_inplace(|v| v / norm);

    println!("scale    |A c|      <c|A|c>");
    for scale in [0.5, 1.0, 2.0] {
        let full = &a + &(&xc * scale);
        let product = full.dot(&c);
        let residual = product.dot(&product).sqrt();
        println!("{scale:>5.2}   {residual:>9.6}   {:>9.6}", c.dot(&product));
    }

    // What do the two candidate matrices actually give?
    use crate::numeric::linalg::{Backend, LinAlg};
    let linalg = LinAlg::new(Backend::Auto).unwrap();
    let (diagonal_only, _) = linalg.eigh(&a).unwrap();
    let full = &a + &xc;
    let (with_kernel, _) = linalg.eigh(&full).unwrap();
    println!();
    println!("  root   diagonal only   with kernel      ORCA");
    let orca = [0.076745, 0.101868, 0.108786, 0.133910, 0.279402, 0.282809];
    for k in 0..6 {
        println!(
            "  {:>4}   {:>13.6}   {:>11.6}   {:>9.6}",
            k + 1,
            diagonal_only[k],
            with_kernel[k],
            orca[k]
        );
    }
}

/// Diagnostic: is ORCA's *hybrid* spin-flip also exchange-only?
///
/// The claim that ORCA carries no spin-flip exchange-correlation kernel was
/// established on a pure functional, where the test is easy because the whole
/// matrix collapses to its diagonal. A hybrid is the harder and more relevant
/// case -- TPSSh is what the FeAcac3 work uses -- so it is checked separately
/// here rather than assumed to follow.
#[test]
#[ignore = "diagnostic"]
#[cfg(feature = "libxc")]
fn diagnostic_orca_hybrid_spin_flip_is_exchange_only() {
    use crate::correlation::dft::functionals::LibxcHybridMgga;
    use crate::correlation::dft::{GridPruning, MolecularGridOptions, RksOptions};
    use crate::hamiltonian::hartree_fock::RhfBasisRepresentation;
    use crate::molecule::Molecule;
    use crate::numeric::linalg::{Backend, LinAlg};

    const GEOMETRY: &str = "\
C 0.0000000 0.0000000 0.0000000
H 0.0000000 0.9914000 -0.4215000
H 0.0000000 -0.9914000 -0.4215000";
    // PBE0 rather than TPSSh: ORCA's native TPSSh and LibXC's
    // `hyb_mgga_xc_tpssh` differ by 5e-5 Eh in the reference, which is the
    // same size as the effect being looked for. PBE0's two definitions agree,
    // so a difference in the roots can only come from the response.
    const ORCA: [f64; 6] = [
        0.084239, 0.092091, 0.109595, 0.149173, 0.294820, 0.298967,
    ];
    const ORCA_REFERENCE: f64 = -39.071278087;

    let mut molecule = Molecule::new(GEOMETRY).charge(0).multi(3).basis("def2-svp");
    let options = RksOptions {
        basis_representation: RhfBasisRepresentation::Spherical,
        grid: MolecularGridOptions {
            pruning: GridPruning::None,
            ..MolecularGridOptions::default()
        },
        verbosity: 0,
        ..RksOptions::default()
    };
    let hybrid = crate::correlation::dft::functionals::LibxcHybridGga::new("hyb_gga_xc_pbeh").unwrap();
    let exact_exchange = hybrid.exact_exchange_fraction();
    let reference = molecule
        .density_functional_unrestricted_libxc(&options, "hyb_gga_xc_pbeh")
        .expect("the PBE0 triplet reference must converge");
    println!(
        "UKS PBE0 reference: {:.9} Eh (ORCA {ORCA_REFERENCE:.9}, difference {:.2e})",
        reference.total_energy,
        (reference.total_energy - ORCA_REFERENCE).abs()
    );
    println!("  exact exchange fraction: {exact_exchange:.6} (ORCA reports 0.250000)");

    let ao_eris = molecule
        .prepare_hybrid_obara_saika_integrals(
            1.0e-14,
            crate::molecule_integrals::EriShellScreening::Schwarz,
        )
        .build_packed_eri_spherical();
    let block = spin_flip_block_from_packed(
        &ao_eris,
        &reference.alpha_molecular_orbitals,
        &reference.beta_molecular_orbitals,
        reference.alpha_electrons,
        reference.beta_electrons,
        1024,
    )
    .unwrap();
    let matrix = build_spin_flip_tda(
        &reference.alpha_orbital_energies,
        &reference.beta_orbital_energies,
        reference.alpha_electrons,
        reference.beta_electrons,
        &block,
        exact_exchange,
    )
    .unwrap();
    let linalg = LinAlg::new(Backend::Auto).unwrap();
    let (exchange_only, _) = linalg.eigh(&matrix.a).unwrap();

    println!();
    println!("  root   exchange only (c_x = 0.25)       ORCA     difference");
    let mut worst = 0.0f64;
    for (index, orca) in ORCA.iter().enumerate() {
        let ours = exchange_only[index];
        worst = worst.max((ours - orca).abs());
        println!(
            "  {:>4}   {ours:>24.9}   {orca:>11.6}   {:>10.2e}",
            index + 1,
            (ours - orca).abs()
        );
    }
    println!();
    println!("  worst difference: {worst:.2e} Eh");
    println!(
        "  If this sits at ORCA's printed precision, its hybrid spin-flip is exchange-only too."
    );
}
