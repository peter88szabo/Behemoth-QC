//! The kernel is a contraction the tests can do by hand, and it has one
//! structural property -- symmetry -- that a wrong index order would break.

use ndarray::{Array2, Array3};

use super::static_kernel::static_screened_kernel;
use crate::correlation::gw::OrbitalWindow;

/// Two occupied, three virtual, so `nS = 6` and the two blocks differ in size.
fn window() -> OrbitalWindow {
    OrbitalWindow::new(0, 0, 2, 5).unwrap()
}

/// `rho(p,q,m)`, symmetric in `p` and `q` as the real thing is.
fn density(states: usize) -> Array3<f64> {
    let orbitals = 5;
    let mut rho = Array3::<f64>::zeros((orbitals, orbitals, states));
    for p in 0..orbitals {
        for q in 0..orbitals {
            for m in 0..states {
                let value = 0.1 * (p as f64 + 1.0) * (q as f64 + 1.0) / (m as f64 + 2.0);
                rho[(p, q, m)] = value;
            }
        }
    }
    rho
}

#[test]
fn the_kernel_reproduces_the_explicit_sum() {
    let window = window();
    let excitations = vec![0.3, 0.7, 1.1, 1.5, 2.0, 2.6];
    let rho = density(excitations.len());
    let kernel = static_screened_kernel(&rho, &excitations, &window, 0.0).unwrap();

    let occupied = 2;
    let virtuals = 3;
    for i in 0..occupied {
        for a in 0..virtuals {
            for j in 0..occupied {
                for b in 0..virtuals {
                    let mut expected = 0.0;
                    for (m, &omega) in excitations.iter().enumerate() {
                        expected += rho[(i, j, m)] * rho[(occupied + a, occupied + b, m)] / omega;
                    }
                    expected *= 4.0;
                    let found = kernel[(i * virtuals + a, j * virtuals + b)];
                    assert!(
                        (found - expected).abs() < 1.0e-12,
                        "K({i}{a},{j}{b}) is {found}, the explicit sum gives {expected}"
                    );
                }
            }
        }
    }
}

/// `rho` is symmetric in its orbital indices, so the kernel must be symmetric
/// too. An `(ij)` / `(ab)` flattening done in the wrong order survives the
/// dimension checks but breaks this.
#[test]
fn the_kernel_is_symmetric() {
    let window = window();
    let excitations = vec![0.3, 0.7, 1.1, 1.5, 2.0, 2.6];
    let kernel =
        static_screened_kernel(&density(excitations.len()), &excitations, &window, 0.0).unwrap();

    for ia in 0..kernel.nrows() {
        for jb in 0..kernel.ncols() {
            assert!(
                (kernel[(ia, jb)] - kernel[(jb, ia)]).abs() < 1.0e-13,
                "K({ia},{jb}) = {} but K({jb},{ia}) = {}",
                kernel[(ia, jb)],
                kernel[(jb, ia)]
            );
        }
    }
}

/// With no screening there is no correlation part, and BSE reduces to TDHF.
#[test]
fn vanishing_excitation_densities_give_a_vanishing_kernel() {
    let window = window();
    let excitations = vec![0.3, 0.7, 1.1, 1.5, 2.0, 2.6];
    let rho = Array3::<f64>::zeros((5, 5, excitations.len()));
    let kernel = static_screened_kernel(&rho, &excitations, &window, 0.0).unwrap();
    assert_eq!(kernel, Array2::<f64>::zeros((6, 6)));
}

/// The weight is `Om/(Om^2 + eta^2)`, which is `1/Om` only at `eta = 0`.
#[test]
fn broadening_damps_the_kernel() {
    let window = window();
    let excitations = vec![0.3, 0.7, 1.1, 1.5, 2.0, 2.6];
    let rho = density(excitations.len());
    let sharp = static_screened_kernel(&rho, &excitations, &window, 0.0).unwrap();
    let broad = static_screened_kernel(&rho, &excitations, &window, 0.5).unwrap();

    assert!(
        broad[(0, 0)].abs() < sharp[(0, 0)].abs(),
        "a finite eta must reduce the weight, got {} against {}",
        broad[(0, 0)],
        sharp[(0, 0)]
    );
}

#[test]
fn a_mismatched_density_is_rejected() {
    let window = window();
    let excitations = vec![0.3, 0.7];
    let wrong = Array3::<f64>::zeros((4, 4, 2));
    assert!(static_screened_kernel(&wrong, &excitations, &window, 0.0).is_err());
    assert!(
        static_screened_kernel(&density(2), &excitations, &window, -1.0).is_err(),
        "a negative broadening is a sign error, not a damping"
    );
}
