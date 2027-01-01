//! Algebraic zero-temperature SCF regressions. S = X = I except where
//! specified. Each synthetic Fock matrix is the derivative of the energy used.

use super::*;
use crate::numeric::linalg::Backend;
use ndarray::array;

/// Match the common standard RKS thresholds in Hartree and spin-summed
/// density units. Keep the two-site regression independent of molecular grids.
fn options() -> RestrictedScfOptions {
    let mut opts = crate::hamiltonian::hartree_fock::RhfOptions::default().restricted_scf_options();
    opts.accelerator = ScfAcceleratorKind::AdaptiveDiis;
    opts.diis_start_iteration = 2;
    opts.diis_subspace = 10;
    opts.diis_watchdog_cycles = 3;
    opts
}

/// Verify that a successful result is a pure spin-summed determinant and its
/// energies are those of the rebuilt Fock matrix in the returned MO basis.
fn check_state(r: &RestrictedScfResult<()>, o: &RestrictedScfOptions) {
    assert!(r.failure.is_none(), "{:?}", r.failure);
    let last = r.iterations.last().unwrap();
    assert!(last.energy_change < o.energy_tolerance);
    assert!(last.density_rms < o.density_tolerance);
    assert!(last.commutator_rms < o.orbital_gradient_tolerance);
    let c = &r.molecular_orbitals;
    let f = c.t().dot(&r.final_build.effective_matrix.dot(c));
    let p = closed_shell_density(c, 1).unwrap();
    assert!(density_rms_change(&p, &r.density).unwrap() < 1e-14);
    for j in 0..2 {
        assert!((r.orbital_energies[j] - f[(j, j)]).abs() < 1e-14);
    }
    assert!(f[(0, 0)] <= f[(1, 1)] + 1e-14);
    assert!((last.total_energy - r.total_energy).abs() < 1e-14);
}

#[test]
fn commuting_two_cycle_never_passes_as_an_aufbau_solution() {
    // At P=diag(0,2) and t=0 the commutator vanishes identically.
    // The *next* diagonalisation puts both electrons on the other site.
    // At t>0 the symmetric projector realises the lower bound 1-2t.
    let lin = LinAlg::new(Backend::Auto).unwrap();
    let eye = Array2::eye(2);
    for accelerate in [false, true] {
        let o = RestrictedScfOptions {
            use_acceleration: accelerate,
            ..options()
        };
        for t in [0.0, 1e-12, 1e-10, 1e-9] {
            for symmetric in [false, true] {
                if symmetric && t == 0.0 {
                    continue;
                }
                let p = if symmetric {
                    Array2::ones((2, 2))
                } else {
                    array![[0., 0.], [0., 2.]]
                };
                let r = run_restricted_scf(
                    &lin,
                    &eye,
                    &eye,
                    1,
                    p,
                    0.,
                    &o,
                    |input| {
                        let p = input.density;
                        Ok(RestrictedScfBuild {
                            electronic_energy: 0.5 * (p[(0, 0)].powi(2) + p[(1, 1)].powi(2))
                                - t * (p[(0, 1)] + p[(1, 0)]),
                            effective_matrix: array![[p[(0, 0)], -t], [-t, p[(1, 1)]]],
                            method_data: (),
                        })
                    },
                    |_, _| {},
                )
                .unwrap();
                if symmetric || r.failure.is_none() {
                    check_state(&r, &o);
                    assert!((r.total_energy - (1.0 - 2.0 * t)).abs() < 1e-13);
                } else {
                    assert!(r.iterations.len() > 2);
                }
            }
        }
    }
}

#[test]
fn mixing_cannot_approve_a_fractional_or_nonstationary_density() {
    let lin = LinAlg::new(Backend::Auto).unwrap();
    let eye = Array2::eye(2);
    for kind in [
        ScfAcceleratorKind::None,
        ScfAcceleratorKind::AdaptiveDiis,
        ScfAcceleratorKind::Broyden,
    ] {
        for extreme in [false, true] {
            if extreme && kind == ScfAcceleratorKind::Broyden {
                continue;
            }
            let mut o = options();
            o.use_acceleration = true;
            o.accelerator = kind;
            let (f, p) = if extreme {
                o.density_damping = 1.0 - 1e-12;
                (array![[-0.5, 0.], [0., 0.5]], Array2::ones((2, 2)))
            } else {
                if kind != ScfAcceleratorKind::Broyden {
                    o.density_damping = 0.5;
                }
                (array![[0., 0.], [0., 1e-10]], eye.clone())
            };
            let r = run_restricted_scf(
                &lin,
                &eye,
                &eye,
                1,
                p,
                0.,
                &o,
                |input| {
                    Ok(RestrictedScfBuild {
                        electronic_energy: (input.density * &f).sum(),
                        effective_matrix: f.clone(),
                        method_data: (),
                    })
                },
                |_, _| {},
            )
            .unwrap();
            if extreme {
                assert!(r.failure.is_some());
                assert!(r.iterations.last().unwrap().commutator_rms > 0.7);
            } else {
                check_state(&r, &o);
                assert_eq!(r.density, array![[2., 0.], [0., 0.]]);
            }
        }
    }
}

#[test]
fn level_shift_never_enters_the_published_eigenvalues() {
    let lin = LinAlg::new(Backend::Auto).unwrap();
    let eye = Array2::eye(2);
    let f = array![[-0.5, 0.], [0., 0.5]];
    let mut o = options();
    o.energy_tolerance = 1e-5;
    o.density_tolerance = 1e-3;
    o.orbital_gradient_tolerance = 1e-4;
    o.level_shift = 0.4;
    // Force a shift on every trial with nonzero input residual.
    o.level_shift_removal_threshold = 0.;
    let r = run_restricted_scf(
        &lin,
        &eye,
        &eye,
        1,
        Array2::ones((2, 2)),
        0.,
        &o,
        |input| {
            Ok(RestrictedScfBuild {
                electronic_energy: (input.density * &f).sum(),
                effective_matrix: f.clone(),
                method_data: (),
            })
        },
        |_, _| {},
    )
    .unwrap();
    check_state(&r, &o);
    assert!((r.orbital_energies[1] - r.orbital_energies[0] - 1.).abs() < 1e-8);
    for threshold in [-1., f64::NAN, f64::INFINITY] {
        o.level_shift_removal_threshold = threshold;
        assert!(o.validate().is_err());
    }
}

#[test]
fn unshifted_update_checks_the_whole_occupied_space_in_the_overlap_metric() {
    let lin = LinAlg::new(Backend::Auto).unwrap();
    // S=diag(1,4,1,1), hence the second column has length 1/2.
    let c = Array2::from_diag(&array![1., 0.5, 1., 1.]);
    let check = |f: Array2<f64>| physical_orbitals(&lin, &f, &c, 2, 1e-8).unwrap();
    // Mix two eigenvectors *inside* the occupied block. The returned
    // canonical orbitals restore the spectrum while preserving the density.
    let mut f = Array2::from_diag(&array![-1., -4., 1., 2.]);
    f[(0, 1)] = 0.5;
    f[(1, 0)] = 0.5;
    let (eps, mo) = check(f).unwrap();
    assert!((eps[0] + 1.25).abs() < 1e-14 && (eps[1] + 0.75).abs() < 1e-14);
    assert!(
        density_rms_change(
            &closed_shell_density(&mo, 2).unwrap(),
            &closed_shell_density(&c, 2).unwrap()
        )
        .unwrap()
            < 1e-14
    );
    // A genuine frontier tie may be resolved either way, provided no
    // strictly lower state is empty and no strictly higher one occupied.
    assert!(check(Array2::from_diag(&array![0., -4., 0., 1.])).is_some());
    assert!(check(Array2::from_diag(&array![0., 4., 0., -1.])).is_none());
    assert!(check(Array2::from_diag(&array![-1., 4e-10, 0., 1.])).is_none());
    // Tiny occupied-virtual coupling at a tiny gap defeats a residual-only
    // check. The physical eigenvectors rotate by an order-one angle.
    let mut small = Array2::from_diag(&array![-1., 0., 1e-10, 1.]);
    small[(1, 2)] = 2e-10;
    small[(2, 1)] = 2e-10;
    assert!(check(small).is_none());
}

#[test]
fn direct_minimisation_cannot_certify_an_inverted_stationary_determinant() {
    // At a localized projector the orbital gradient of this convex density
    // functional vanishes. The determinant is nevertheless an energy maximum
    // along the rotation interchanging sites. A minimizer can stop instantly.
    let lin = LinAlg::new(Backend::Auto).unwrap();
    let eye = Array2::eye(2);
    let mut o = options();
    o.use_acceleration = false;
    o.max_iterations = 2;
    let build = |input: RestrictedScfBuildInput<'_>| {
        let p = input.density;
        Ok(RestrictedScfBuild {
            electronic_energy: 0.5 * (p[(0, 0)].powi(2) + p[(1, 1)].powi(2)),
            effective_matrix: array![[p[(0, 0)], 0.], [0., p[(1, 1)]]],
            method_data: (),
        })
    };
    let failed = run_restricted_scf(
        &lin,
        &eye,
        &eye,
        1,
        array![[0., 0.], [0., 2.]],
        0.,
        &o,
        build,
        |_, _| {},
    )
    .unwrap();
    assert!(failed.failure.is_some());
    let err = rescue_restricted_scf(&lin, &eye, &eye, 1, 0., &o, 0, failed, build, |_, _| {})
        .err()
        .expect("a zero-gradient two-cycle must fail verification");
    assert!(
        err.to_string().contains("unshifted fixed-point check"),
        "{err}"
    );
}
