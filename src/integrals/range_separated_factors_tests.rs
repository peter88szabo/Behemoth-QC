//! Factor checks against established full-Coulomb RI and exact screened ERIs.
use super::range_separated::CoulombKernel;
use super::ri_auxiliary_basis::RiAuxiliaryBasis;
use super::{
    factorized_jk, range_separated_factors as factors, range_separated_molecular as exact,
};
use crate::hamiltonian::hartree_fock::RhfBasisRepresentation;
use crate::molecule::Molecule;
use ndarray::Array2;

/// The public fitted full limit must retain the ordinary Coulomb normalization
/// and AO order in both angular representations.
#[test]
fn separated_ri_full_limit_matches_existing_integrals() {
    for representation in [
        RhfBasisRepresentation::Cartesian,
        RhfBasisRepresentation::Spherical,
    ] {
        let mut m = Molecule::new(
            "\
O 0 0 0
H 0 -.757 .587
H 0 .757 .587",
        )
        .basis("def2-svp");
        m.flatten_atom_orbital_info_for_hamiltonian();
        let aux =
            RiAuxiliaryBasis::load_coulomb_exchange(&m, "def2-universal-jkfit", representation)
                .unwrap();
        let reference =
            super::ri_three_center::build_ri_coulomb_integrals(&m, &aux, representation).unwrap();
        let actual =
            factors::ri_integrals(&mut m, &aux, CoulombKernel::Full, 1024 * 1024 * 1024).unwrap();
        let metric = (&reference.metric - &actual.metric)
            .iter()
            .map(|v| v.abs())
            .fold(0.0, f64::max);
        let three = (&reference.three_center.pair_matrix() - &actual.three_center.pair_matrix())
            .iter()
            .map(|v| v.abs())
            .fold(0.0, f64::max);
        assert!(
            metric < 2e-9 && three < 2e-9,
            "{representation:?}: metric {metric}, three {three}"
        );
    }
}

/// Compare every packed triple and every metric entry to independent
/// Hermite products, including off-axis d shells and auxiliary g shells.
/// The basis has both recurrence orientations. Comparing the same raw
/// tensor avoids arbitrary signs or rotations of whitened metric modes.
#[test]
fn separated_ri_shells_match_unscreened_hermite() {
    let budget = 1 << 30;
    for representation in [
        RhfBasisRepresentation::Cartesian,
        RhfBasisRepresentation::Spherical,
    ] {
        let mut m = Molecule::new(
            "3
non-axial
O 0.1 0.2 -0.3
H 0.2 1.1 -0.1
H 0.7 -0.2 0.5",
        )
        .basis("cc-pvdz");
        m.flatten_atom_orbital_info_for_hamiltonian();
        let aux =
            RiAuxiliaryBasis::load_coulomb_exchange(&m, "def2-universal-jkfit", representation)
                .unwrap();
        let spherical = representation == RhfBasisRepresentation::Spherical;
        let (n, work) = exact::shell_workspace(&m, spherical, Some(&aux)).unwrap();
        let q = aux.number_of_functions();
        let min_shell_bytes = work + 8 * (4 * n * (n + 1) / 2 * q + 10 * q * q);
        assert!(min_shell_bytes > work);
        assert!(factors::ri_integrals(&mut m, &aux, CoulombKernel::Full, 1).is_err());
        for kernel in [
            CoulombKernel::Full,
            CoulombKernel::Separated {
                omega: 0.3,
                short_range: 0.,
                long_range: 1.,
            },
            CoulombKernel::Separated {
                omega: 0.11,
                short_range: 1.,
                long_range: 0.,
            },
            CoulombKernel::Separated {
                omega: 0.33,
                short_range: 0.19,
                long_range: 0.65,
            },
        ] {
            let reference = factors::ri_integrals_hermite(&mut m, &aux, kernel, budget).unwrap();
            let actual = factors::ri_integrals(&mut m, &aux, kernel, min_shell_bytes).unwrap();
            let metric = (&reference.metric - &actual.metric)
                .iter()
                .map(|x| x.abs())
                .fold(0., f64::max);
            let three = (&reference.three_center.pair_matrix()
                - &actual.three_center.pair_matrix())
                .iter()
                .map(|x| x.abs())
                .fold(0., f64::max);
            eprintln!(
                "RI_SHELL {representation:?} {kernel:?} max_metric={metric:e} max_three={three:e}"
            );
            assert!(metric < 2e-9 && three < 2e-9, "{kernel:?} {metric} {three}");
        }
    }
}

/// Check the exchange contraction for a matrix stored by pair and by Q.
/// A spatial orbital has weight 2 in a restricted density. A damped
/// density need not be idempotent and uses the dense product B_Q D B_Q.
/// The explicit four-index sums here are independent of the SCF driver.
#[test]
fn separated_ri_exchange_layouts_and_fallback() {
    let rep = RhfBasisRepresentation::Spherical;
    let mut m = Molecule::new(
        "\
H 0.1 0.0 0.0
H 0.0 -0.1 0.8",
    )
    .basis("cc-pvdz");
    let aux = RiAuxiliaryBasis::load_coulomb_exchange(&m, "def2-universal-jkfit", rep).unwrap();
    let kernel = CoulombKernel::Separated {
        omega: 0.3,
        short_range: 0.,
        long_range: 1.,
    };
    let mut f = factors::ri(&mut m, &aux, kernel, 1 << 30).unwrap();
    let n = f.number_of_aos;
    assert_eq!(f.vectors.strides()[0], 1);
    let mo = Array2::from_shape_fn((n, 4), |(i, a)| (3.0 * i as f64 + a as f64).cos() * 0.2);
    let occ = mo.slice(ndarray::s![.., ..2]);
    let p = occ.dot(&occ.t()) * 2.;
    let mut target = Array2::<f64>::zeros((n, n));
    for ((i, j), val) in target.indexed_iter_mut() {
        for a in 0..n {
            for b in 0..n {
                *val += p[(a, b)] * f.integral(i, a, j, b);
            }
        }
    }
    let limit = 6 * 8 * n * n;
    for contiguous in [false, true] {
        if contiguous {
            f.vectors = f.vectors.as_standard_layout().into_owned();
        }
        let occ = Some((&mo, 2, 2.));
        let k = factorized_jk::exchange(&f, &p, occ, 4 * limit).unwrap();
        assert!((&k - &target).iter().all(|v| v.abs() < 1e-12));
        let damped = factorized_jk::exchange(&f, &(&p * 0.8), occ, limit).unwrap();
        assert!((&damped - &(&target * 0.8)).iter().all(|v| v.abs() < 1e-12));
        let empty =
            factorized_jk::exchange(&f, &Array2::zeros((n, n)), Some((&mo, 0, 1.)), limit).unwrap();
        assert!(empty.iter().all(|v| *v == 0.));
        assert!(factorized_jk::exchange(&f, &p, occ, limit - 1).is_err());
    }
}

/// The residual-diagonal bound applies to each reconstructed ERI, not to an
/// energy. Test loose/tight decompositions for full, SR, LR and CAM operators,
/// then independently contract the fitted four-index elements to check J/K.
#[test]
fn separated_cholesky_bounds_and_factor_contractions() {
    let m = Molecule::new(
        "\
O 0 0 0
H 0 -.757 .587
H 0 .757 .587",
    )
    .basis("sto-3g");
    let budget = 512 * 1024 * 1024;
    for kernel in [
        CoulombKernel::Full,
        CoulombKernel::Separated {
            omega: 0.3,
            short_range: 1.0,
            long_range: 0.0,
        },
        CoulombKernel::Separated {
            omega: 0.3,
            short_range: 0.0,
            long_range: 1.0,
        },
        CoulombKernel::Separated {
            omega: 0.33,
            short_range: 0.19,
            long_range: 0.65,
        },
    ] {
        let reference = exact::build(&mut m.clone(), true, kernel, budget).unwrap();
        let mut previous_rank = 0;
        for threshold in [1e-2, 1e-7] {
            let f = factors::cholesky(&mut m.clone(), true, kernel, threshold, budget).unwrap();
            assert!(f.rank() >= previous_rank);
            previous_rank = f.rank();
            let n = f.number_of_aos;
            let mut largest: f64 = 0.0;
            for i in 0..n {
                for j in 0..n {
                    for k in 0..n {
                        for l in 0..n {
                            largest = largest
                                .max((reference.get(i, j, k, l) - f.integral(i, j, k, l)).abs());
                        }
                    }
                }
            }
            assert!(
                largest <= threshold * 1.001 + 1e-12,
                "{kernel:?}: {largest} > {threshold}"
            );
            let c = Array2::from_shape_fn((n, 2), |(i, j)| ((i + 2 * j + 1) as f64).sin() * 0.2);
            let density = c.dot(&c.t()) * 2.0;
            let j = factorized_jk::coulomb(&f, &density).unwrap();
            let k = factorized_jk::exchange(&f, &density, None, 64 * 1024 * 1024).unwrap();
            let ko = factorized_jk::exchange(&f, &density, Some((&c, 2, 2.0)), 64 * 1024 * 1024)
                .unwrap();
            assert!((&k - &ko).iter().all(|v| v.abs() < 1e-12));
            // A damped SCF density need not be the occupied-orbital projector.
            // Supplying stale orbitals must select the general B D B fallback,
            // rather than silently replacing the requested physical density.
            let mixed = &density * 0.7;
            let fallback =
                factorized_jk::exchange(&f, &mixed, Some((&c, 2, 2.0)), 64 * 1024 * 1024).unwrap();
            assert!((&fallback - &(&k * 0.7)).iter().all(|v| v.abs() < 1e-12));
            for mu in 0..n {
                for nu in 0..n {
                    let mut jr = 0.0;
                    let mut kr = 0.0;
                    for a in 0..n {
                        for b in 0..n {
                            jr += density[(a, b)] * f.integral(mu, nu, a, b);
                            kr += density[(a, b)] * f.integral(mu, a, nu, b);
                        }
                    }
                    assert!((j[(mu, nu)] - jr).abs() < 1e-12 && (k[(mu, nu)] - kr).abs() < 1e-12);
                }
            }
        }
    }
}
