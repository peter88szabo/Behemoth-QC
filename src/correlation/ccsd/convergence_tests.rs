//! Paired restricted and unrestricted CCSD checks. All Fock levels and
//! energy differences are in Eh, all amplitude residuals are dimensionless.

use super::{check_amplitude_denominators, closed_shell_ccsd_factors, CcsdOptions};
use crate::correlation::uccsd::{unrestricted_ccsd, OpenShellReference, UccsdOptions};
use crate::hamiltonian::hartree_fock::{RhfOptions, RhfResult};
use crate::integrals::cholesky_eri::CholeskyFactors;
use crate::molecule::Molecule;
use ndarray::{arr1, arr2, Array2};

/// Use a real three-AO RHF result for dimensions, then a synthetic diagonal
/// Fock and orthonormal orbitals for both drivers. Two electrons mean that
/// a requested triples energy, when evaluated, is exactly zero. Its presence
/// distinguishes a converged parent from an unverified one.
fn references(levels: [f64; 3]) -> (RhfResult, OpenShellReference) {
    let mut m = Molecule::new(
        "\
H 0 0 0
H 0 0 0.74
H 0 0 1.48",
    )
    .charge(1)
    .multi(1)
    .basis("sto-3g");
    let mut r = m
        .hartree_fock_closed_shell(&RhfOptions {
            max_memory_mb: 256,
            verbosity: 0,
            ..Default::default()
        })
        .unwrap();
    r.molecular_orbitals = Array2::eye(3);
    r.fock = Array2::from_diag(&arr1(&levels));
    let u = OpenShellReference {
        label: "UHF",
        coefficients: [Array2::eye(3), Array2::eye(3)],
        fock_ao: [r.fock.clone(), r.fock.clone()],
        electrons: [1, 1],
        total_energy: r.total_energy,
        converged: true,
    };
    (r, u)
}

/// Two independent pair couplings (ia|ia), one for each virtual, and two
/// self interactions (aa|aa). Factors are in canonical AO pair order. All
/// other integrals vanish. Singly excited determinants decouple by parity.
fn factors() -> CholeskyFactors {
    CholeskyFactors {
        number_of_aos: 3,
        vectors: arr2(&[
            [0., 0., 0., 0.],
            [1.50e-5f64.sqrt(), 0., 0., 0.],
            [0., 0.1f64.sqrt(), 0., 0.],
            [0., 0., 1.25e-9f64.sqrt(), 0.],
            [0., 0., 0., 0.],
            [0., 0., 0., 4.],
        ]),
        threshold: 1e-10,
        pivots: vec![],
        auxiliary_basis: None,
    }
}

/// In this two-electron model CCSD is exact in the pair subspace. The
/// coupled equations reduce to (H−E)c on [1,t,u] with D = −1 Eh. For each
/// pair k the diagonal relative to the reference is 1 + (kk|kk) + 2(ik|ik).
/// Negating the residual gives Ω/D. Both drivers must return the actual
/// norm after mixing. The two norms intentionally differ.
#[test]
fn post_diis_residual_blocks_false_convergence_and_triples() {
    let (r, u) = references([-0.5, 0., 0.]);
    let ints = factors();
    for depth in [0, 8] {
        let ro = CcsdOptions {
            max_memory_mb: 256,
            verbosity: 0,
            diis_depth: depth,
            max_iterations: 2,
            perturbative_triples: true,
            ..Default::default()
        };
        let uo = UccsdOptions {
            max_memory_mb: 256,
            verbosity: 0,
            diis_depth: depth,
            max_iterations: 2,
            triples: true,
            ..Default::default()
        };
        let a = closed_shell_ccsd_factors(&r, &ints, &ro).unwrap();
        let b = unrestricted_ccsd(&u, &ints, &uo).unwrap();
        assert_eq!((a.iterations, b.iterations), (2, 2));
        let t = a.t2[[0, 0, 0, 0]];
        let z = a.t2[[0, 0, 1, 1]];
        let (v, w) = (1.50e-5, 1.25e-9);
        let e = v * t + w * z;
        assert!((e - a.correlation_energy).abs() < 1e-18);
        assert!((e - b.correlation_energy).abs() < 1e-18);
        let dt = v + (1.1 + 2. * v - e) * t;
        let dz = w + (17. + 2. * w - e) * z;
        assert!((a.amplitude_residual_norm - dt.hypot(dz)).abs() < 1e-14);
        assert!((b.amplitude_residual_norm - dt.abs().max(dz.abs())).abs() < 1e-14);
        assert!(a.amplitude_residual_norm > 4e-6 && b.amplitude_residual_norm > 4e-6);
        assert!(!a.converged && a.triples_correction.is_none());
        assert!(!b.converged && b.triples.is_none());
        if depth > 0 {
            let a = closed_shell_ccsd_factors(
                &r,
                &ints,
                &CcsdOptions {
                    max_iterations: 12,
                    ..ro
                },
            )
            .unwrap();
            let b = unrestricted_ccsd(
                &u,
                &ints,
                &UccsdOptions {
                    max_iterations: 12,
                    ..uo
                },
            )
            .unwrap();
            assert!(a.converged && b.converged && a.iterations > 2 && b.iterations > 2);
            assert!(a.amplitude_residual_norm < 1e-6 && b.amplitude_residual_norm < 1e-6);
            assert_eq!(a.triples_correction, Some(0.));
            assert_eq!(b.triples.unwrap().energy, 0.);
        }
    }
}

/// Retain valid inversions. For two holes in the same spatial orbital
/// and virtual levels 0 and −2, the mixed-spin double has a pole at −1.
/// An exactly vanishing numerator does not resolve an allowed 0/0.
#[test]
fn active_poles_fail_before_the_mp2_guess_in_both_drivers() {
    let mut ints = factors();
    ints.vectors.fill(0.);
    let ro = CcsdOptions {
        max_memory_mb: 256,
        verbosity: 0,
        ..Default::default()
    };
    let uo = UccsdOptions {
        max_memory_mb: 256,
        verbosity: 0,
        ..Default::default()
    };
    for (level, term) in [(-1.0, "singles"), (-2.0, "doubles")] {
        for dx in [0.0, 5e-13, -5e-13, 1e-8, -1e-8] {
            let (r, u) = references([-1., 0., level + dx]);
            let a = closed_shell_ccsd_factors(&r, &ints, &ro);
            let b = unrestricted_ccsd(&u, &ints, &uo);
            if dx.abs() < 1e-12 {
                for err in [a.unwrap_err(), b.unwrap_err()] {
                    let msg = err.to_string();
                    assert!(
                        msg.contains(term) && msg.contains("denominator") && msg.contains("Eh"),
                        "{msg}"
                    );
                }
            } else {
                let (a, b) = (a.unwrap(), b.unwrap());
                assert!(a.converged && b.converged);
                assert_eq!(
                    (a.amplitude_residual_norm, b.amplitude_residual_norm),
                    (0., 0.)
                );
            }
        }
    }
}

/// Cross-check the sorted search against explicit same- and opposite-spin
/// enumeration, including degenerate levels and empty spin blocks.
#[test]
fn denominator_checks_equal_explicit_spin_enumeration() {
    let mut seed = 17u64;
    let mut levels = |n: usize| {
        (0..n)
            .map(|_| {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                ((seed >> 32) % 23) as f64 - 11.0
            })
            .collect::<Vec<_>>()
    };
    for case in 0..320 {
        let occ = [levels(case % 4), levels((case / 4) % 4)];
        let vir = [levels((case / 16) % 5), levels((case / 80) % 4)];
        let mut pole = false;
        for s in 0..2 {
            for (i, &ei) in occ[s].iter().enumerate() {
                for (a, &ea) in vir[s].iter().enumerate() {
                    pole |= ei == ea;
                    for t in s..2 {
                        for (j, &ej) in occ[t].iter().enumerate() {
                            for (b, &eb) in vir[t].iter().enumerate() {
                                pole |= (s != t || (i != j && a != b)) && ei + ej == ea + eb;
                            }
                        }
                    }
                }
            }
        }
        let tested = check_amplitude_denominators([&occ[0], &occ[1]], [&vir[0], &vir[1]]);
        assert_eq!(tested.is_err(), pole, "{occ:?} {vir:?}");
    }
    check_amplitude_denominators([&[-1.], &[-4.]], [&[0., -2.], &[1., 2.]]).unwrap();
    assert!(check_amplitude_denominators([&[-1., -1.], &[]], [&[0., -2.], &[]]).is_err());
    assert!(check_amplitude_denominators([&[f64::NAN], &[]], [&[0.], &[]]).is_err());
}

#[test]
fn infinite_threshold_cannot_disable_verification() {
    assert!(CcsdOptions {
        energy_threshold: f64::INFINITY,
        ..Default::default()
    }
    .validate()
    .is_err());
    assert!(UccsdOptions {
        amplitude_threshold: f64::INFINITY,
        ..Default::default()
    }
    .validate()
    .is_err());
}
