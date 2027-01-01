//! Singular and near-singular perturbative triples in small active spaces.
//! All orbital energies, tolerances and increments below are in hartree.

use super::ccsd::{closed_shell_ccsd_factors, CcsdOptions, CcsdTriples};
use super::triples::{check_triples_energy, TriplesDiagnostics};
use super::uccsd::{unrestricted_ccsd, OpenShellReference, UccsdOptions};
use crate::hamiltonian::hartree_fock::RhfOptions;
use crate::integrals::cholesky_eri::CholeskyFactors;
use crate::molecule::Molecule;
use ndarray::{arr1, Array2};

/// Synthesise a real spin reference in an orthonormal AO basis. The
/// occupation is fixed by column number, even if an empty level is lower.
/// The driver may rotate each block independently for semicanonical (T).
fn determinant(
    alpha: &[f64],
    beta: &[f64],
    electrons: [usize; 2],
    swap: bool,
) -> OpenShellReference {
    let n = alpha.len();
    assert_eq!(n, beta.len());
    let mut r = OpenShellReference {
        label: "UHF",
        coefficients: [Array2::eye(n), Array2::eye(n)],
        fock_ao: [alpha, beta].map(|e| Array2::from_diag(&arr1(e))),
        electrons,
        total_energy: -4.0,
        converged: true,
    };
    if swap {
        r.electrons.swap(0, 1);
        r.fock_ao.swap(0, 1);
    }
    r
}

/// Canonical AO pair by auxiliary-function factors. The rank-one zero
/// case makes an allowed pole 0/0. Three nonzero columns make the same
/// denominator produce a genuine divergent term.
fn factors(n: usize, zero: bool) -> CholeskyFactors {
    let pairs = n * (n + 1) / 2;
    let vectors = if zero {
        Array2::zeros((pairs, 1))
    } else {
        Array2::from_shape_fn((pairs, 3), |(i, j)| {
            0.01 * ((7 * i + 3 * j + 2) % 11) as f64
        })
    };
    CholeskyFactors {
        number_of_aos: n,
        vectors,
        threshold: 1e-10,
        pivots: vec![],
        auxiliary_basis: None,
    }
}

/// COR-13. D = −(2 + x) for the mixed-spin triple, while all single
/// and double denominators stay finite. A parent CCSD remains available
/// separately even at the pole. Verify both spin assignments and signs
/// of the pole, including a finite but inverted control on either side.
#[test]
fn mixed_spin_poles_do_not_publish_triples_after_converged_ccsd() {
    let options = UccsdOptions {
        max_memory_mb: 64,
        max_iterations: 50,
        verbosity: 0,
        triples: true,
        ..Default::default()
    };
    for swap in [false, true] {
        let at = |x: f64| determinant(&[-1., -1., 0., 0.], &[-2., -2. + x, 1., 2.], [2, 1], swap);
        for zero in [false, true] {
            let ints = factors(4, zero);
            let mut plain = options.clone();
            plain.triples = false;
            let cc = unrestricted_ccsd(&at(-2.), &ints, &plain).unwrap();
            assert!(cc.converged && cc.triples.is_none() && cc.total_energy.is_finite());
            for dx in [0., 1e-12, -1e-12] {
                let error = unrestricted_ccsd(&at(-2. + dx), &ints, &options).unwrap_err();
                let msg = error.to_string();
                let spin = if swap {
                    "beta-beta-alpha"
                } else {
                    "alpha-alpha-beta"
                };
                assert!(
                    msg.contains(spin) && msg.contains("(T) denominator") && msg.contains("Eh"),
                    "{msg}"
                );
            }
            for x in [2., -2. + 1e-8, -2. - 1e-8] {
                let r = unrestricted_ccsd(&at(x), &ints, &options).unwrap();
                assert!(r.converged);
                let t = r.triples.unwrap();
                assert!(t.energy.is_finite());
                let d = t.diagnostics.minimum_absolute_denominator.unwrap();
                assert!((d - (2. + x).abs()).abs() < 1e-14);
                assert!(
                    (t.diagnostics.orbital_gaps[usize::from(!swap)].unwrap() - x).abs() < 1e-14
                );
                if zero {
                    assert_eq!(t.energy, 0.);
                } else if x > 0. {
                    assert!((t.energy + 8.69972488556e-10).abs() < 1e-19);
                } else {
                    assert_eq!(t.energy.is_sign_negative(), x > -2.);
                    assert!((t.energy.abs() - 0.11791676).abs() < 1e-7);
                }
            }
        }
    }
}

/// Invalid input must be rejected before the semicanonical eigensolver
/// or the first printed reference energy. These cases are independent
/// of the signs or sizes of the active denominators.
#[test]
fn non_finite_parent_inputs_do_not_reach_semicanonicalisation() {
    let options = UccsdOptions {
        max_memory_mb: 64,
        verbosity: 0,
        triples: true,
        ..Default::default()
    };
    let ints = factors(4, true);
    let valid = determinant(&[-1., -1., 0., 0.], &[-2., 0., 1., 2.], [2, 1], false);
    for field in 0..3 {
        let mut r = valid.clone();
        match field {
            0 => r.total_energy = f64::INFINITY,
            1 => r.fock_ao[0][[0, 1]] = f64::NAN,
            _ => r.coefficients[1][[1, 2]] = f64::NEG_INFINITY,
        }
        let err = unrestricted_ccsd(&r, &ints, &options).unwrap_err();
        assert!(err.to_string().contains("finite"), "{err}");
    }
}

/// The closest same-spin denominator can be in the interior. Three
/// occupied levels at −1 and virtuals −5, −3, 0, 0 put the pole at
/// (−3,0,0), away from the three lowest virtuals. The two zeros are
/// different spin orbitals. This checks both aaa and bbb with no coupling.
#[test]
fn same_spin_interior_pole_is_found_without_a_frontier_assumption() {
    for swap in [false, true] {
        let r = determinant(
            &[-1., -1., -1., -5., -3., 0., 0.],
            &[-10., 1., 2., 3., 4., 5., 6.],
            [3, 1],
            swap,
        );
        let options = UccsdOptions {
            max_memory_mb: 64,
            verbosity: 0,
            triples: true,
            ..Default::default()
        };
        let e = unrestricted_ccsd(&r, &factors(7, true), &options).unwrap_err();
        let name = if swap {
            "beta-beta-beta"
        } else {
            "alpha-alpha-alpha"
        };
        assert!(e.to_string().contains(name), "{e}");
    }
}

/// Use RHF for a correctly sized four-AO result. Replace its orbitals
/// and Fock matrix with a diagonal model and supply zero factors. A
/// mixed-spin denominator with i=j or a=b is a genuine restricted term
/// even though three equal indices would be forbidden.
#[test]
fn both_closed_shell_loops_refuse_a_singular_active_window() {
    let mut m = Molecule::new(
        "\
H 0 0 0
H 0 0 0.74
H 0 0 4.0
H 0 0 4.74",
    )
    .charge(0)
    .multi(1)
    .basis("sto-3g");
    let mut r = m
        .hartree_fock_closed_shell(&RhfOptions {
            verbosity: 0,
            ..Default::default()
        })
        .unwrap();
    assert!(r.converged && r.occupied_orbitals == 2);
    r.molecular_orbitals = Array2::eye(4);
    let ints = factors(4, true);
    for triples in [
        CcsdTriples::Occupied,
        CcsdTriples::Virtual,
        CcsdTriples::Auto,
    ] {
        let mut options = CcsdOptions {
            max_memory_mb: 64,
            verbosity: 0,
            triples,
            perturbative_triples: true,
            ..Default::default()
        };
        // Put a pole solely on i=j=k and then solely on a=b=c.
        // The two allowed hole sums are −4.25 and −5.5 and the two
        // particle sums −3 and −6, interchanged in the second case.
        // Both restricted contractions must skip only the forbidden term.
        for diagonal in [[-1., -2.25, 0., -3.], [0., -3., -1., -2.25]] {
            r.fock = Array2::from_diag(&arr1(&diagonal));
            let out = closed_shell_ccsd_factors(&r, &ints, &options).unwrap();
            assert_eq!(out.triples_correction, Some(0.));
            assert_eq!(
                out.triples_diagnostics
                    .unwrap()
                    .minimum_absolute_denominator,
                Some(0.5)
            );
        }
        r.fock = Array2::from_diag(&arr1(&[-1., -1., 0., -3.]));
        let error = closed_shell_ccsd_factors(&r, &ints, &options).unwrap_err();
        assert!(error.to_string().contains("(T) denominator"), "{error}");
        // Freezing one orbital at either edge of the active window
        // leaves fewer than three active holes or particles.
        for (holes, particles) in [(1, 0), (0, 1)] {
            options.frozen_occupied_orbitals = holes;
            options.frozen_virtual_orbitals = particles;
            let out = closed_shell_ccsd_factors(&r, &ints, &options).unwrap();
            assert_eq!(out.triples_correction, Some(0.));
            assert_eq!(
                out.triples_diagnostics
                    .unwrap()
                    .minimum_absolute_denominator,
                None
            );
        }
    }
}

/// Independent enumeration in spin orbitals. Build all unordered choices of
/// three distinct orbitals and group their energy sums by alpha count.
/// Repeated *energies* are valid even when repeated indices are forbidden.
fn spin_sums(levels: [&[f64]; 2]) -> [Vec<f64>; 4] {
    let spins: Vec<_> = levels
        .iter()
        .enumerate()
        .flat_map(|(s, block)| block.iter().map(move |&e| (1 - s, e)))
        .collect();
    let mut groups: [Vec<f64>; 4] = Default::default();
    for (i, &(s, e)) in spins.iter().enumerate() {
        for (j, &(t, f)) in spins[..i].iter().enumerate() {
            for &(u, g) in &spins[..j] {
                groups[s + t + u].push(e + f + g);
            }
        }
    }
    groups
}

/// Compare both fast and inverted searches against explicit spin-conserving
/// triples. Exact binary fractions allow an equality check. The small
/// unsorted blocks include degeneracies, empty sectors and interior poles.
#[test]
fn active_minimum_matches_enumeration_of_spin_orbitals() {
    let mut seed = 0x5eeda_u64;
    let mut draw = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        seed >> 32
    };
    let mut counts = [0usize; 3];
    for trial in 0..240 {
        let blocks: [Vec<f64>; 4] = std::array::from_fn(|b| {
            let shift = if trial % 3 != 0 {
                0.
            } else if b < 2 {
                -4.
            } else {
                4.
            };
            (0..draw() % 6)
                .map(|_| (draw() % 33) as f64 / 8. - 2. + shift)
                .collect()
        });
        let holes: [&[f64]; 2] = [&blocks[0], &blocks[1]];
        let particles: [&[f64]; 2] = [&blocks[2], &blocks[3]];
        let mut minimum: Option<f64> = None;
        for (h, p) in spin_sums(holes).into_iter().zip(spin_sums(particles)) {
            for o in h {
                for &v in &p {
                    let d = (o - v).abs();
                    minimum = Some(minimum.map_or(d, |best| best.min(d)));
                }
            }
        }
        let actual = TriplesDiagnostics::check(holes, particles);
        if minimum == Some(0.) {
            assert!(actual.is_err(), "{blocks:?}");
            counts[0] += 1;
        } else {
            assert_eq!(
                actual.unwrap().minimum_absolute_denominator,
                minimum,
                "{blocks:?}"
            );
            counts[1 + usize::from(minimum.is_some())] += 1;
        }
    }
    assert!(counts.into_iter().all(|n| n > 0));
}

/// A bad spectrum or a non-finite final addition must fail even when there
/// is no zero denominator. Include both correlation and total conventions.
#[test]
fn invalid_triples_inputs_and_energy_overflow_are_errors() {
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, f64::MAX] {
        assert!(TriplesDiagnostics::check([&[-1., bad]; 2], [&[0., 1.]; 2]).is_err());
        assert!(TriplesDiagnostics::check([&[-1., -2.]; 2], [&[0., bad]; 2]).is_err());
        assert!(check_triples_energy(f64::MAX, 0., bad).is_err());
        assert!(check_triples_energy(0., f64::MAX, bad).is_err());
    }
    assert!(check_triples_energy(-0.2, -75., -0.001).is_ok());
}
