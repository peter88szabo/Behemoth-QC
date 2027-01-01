//! Fixed-density finite differences isolate the new ERI derivative from SCF,
//! grid/Pulay terms and orbital relaxation. Both p and d Cartesian shells matter.
use super::{
    range_separated::CoulombKernel,
    range_separated_gradient::exchange_gradient,
    range_separated_molecular::{build, exchange_matrix},
};
use crate::molecule::Molecule;
use ndarray::Array2;

/// Symmetric positive spin densities with nonzero interatomic AO products.
/// They need not be idempotent: the ERI energy contraction is a polynomial in D.
fn densities(n: usize) -> (Array2<f64>, Array2<f64>) {
    let alpha = Array2::from_shape_fn((n, n), |(i, j)| {
        ((i + 1) as f64).sin() * ((j + 1) as f64).sin() / n as f64
    });
    let beta = Array2::from_shape_fn((n, n), |(i, j)| {
        0.3 * ((i + 1) as f64).cos() * ((j + 1) as f64).cos() / n as f64
    });
    (alpha, beta)
}

/// The independently contracted scalar energy whose nuclear derivative is tested.
fn energy(m: &mut Molecule, a: &Array2<f64>, b: &Array2<f64>, kernel: CoulombKernel) -> f64 {
    let eri = build(m, false, kernel, 512 * 1024 * 1024).unwrap();
    -0.5 * ((a * exchange_matrix(a, &eri).unwrap()).sum()
        + (b * exchange_matrix(b, &eri).unwrap()).sum())
}

#[test]
fn separated_exchange_gradient_matches_fixed_density_finite_differences() {
    for (xyz, basis) in [
        (
            "2
OH
O .1 0 0
H .5 .4 .7
",
            "sto-3g",
        ),
        (
            "2
CH
C .1 0 0
H .5 .4 .7
",
            "def2-svp",
        ),
    ] {
        let mut m = Molecule::new(xyz).basis(basis);
        m.flatten_atom_orbital_info_for_hamiltonian();
        let (a, b) = densities(m.ao_data_flat.len());
        for kernel in [
            CoulombKernel::Full,
            CoulombKernel::Separated {
                omega: 0.3,
                short_range: 0.2,
                long_range: 0.8,
            },
            CoulombKernel::Separated {
                omega: 0.3,
                short_range: 0.25,
                long_range: 0.0,
            },
        ] {
            let g = exchange_gradient(&m, &a, &b, kernel, 512 * 1024 * 1024).unwrap();
            for axis in 0..3 {
                assert!(g.iter().map(|g| g[axis]).sum::<f64>().abs() < 1e-11);
            }
            let step = 2e-5;
            let mut plus = m.clone();
            let mut minus = m.clone();
            plus.atom[1].coord[0] += step;
            minus.atom[1].coord[0] -= step;
            let fd = (energy(&mut plus, &a, &b, kernel) - energy(&mut minus, &a, &b, kernel))
                / (2.0 * step);
            assert!(
                (g[1][0] - fd).abs() < 2e-7,
                "{basis} {kernel:?}: analytic {} vs FD {fd}",
                g[1][0]
            );
        }
    }
}

#[test]
fn separated_exchange_gradient_has_short_long_complementarity() {
    let mut m = Molecule::new(
        "2
H2
H .1 .2 .3
H .4 .6 1.1
",
    )
    .basis("sto-3g");
    m.flatten_atom_orbital_info_for_hamiltonian();
    let (a, b) = densities(m.ao_data_flat.len());
    let full = exchange_gradient(&m, &a, &b, CoulombKernel::Full, 256 * 1024 * 1024).unwrap();
    for omega in [0.05, 0.3, 3.0] {
        let sr = exchange_gradient(
            &m,
            &a,
            &b,
            CoulombKernel::Separated {
                omega,
                short_range: 1.0,
                long_range: 0.0,
            },
            256 * 1024 * 1024,
        )
        .unwrap();
        let lr = exchange_gradient(
            &m,
            &a,
            &b,
            CoulombKernel::Separated {
                omega,
                short_range: 0.0,
                long_range: 1.0,
            },
            256 * 1024 * 1024,
        )
        .unwrap();
        for atom in 0..2 {
            for axis in 0..3 {
                assert!((full[atom][axis] - sr[atom][axis] - lr[atom][axis]).abs() < 1e-11);
            }
        }
    }
    assert!(exchange_gradient(&m, &a, &b, CoulombKernel::Full, 1).is_err());
}
