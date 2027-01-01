use super::*;
use crate::hamiltonian::hartree_fock::RhfBasisRepresentation;
use crate::integrals::ri_metric::CoulombMetricFactor;
use ndarray::array;

#[test]
fn uks_rijk_pure_j_gradient_does_not_reserve_exchange_workspace() {
    rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap()
        .install(|| {
            let molecule = Molecule::new(
                "2
OH memory planning
O 0 0 0
H 0 0 0.97
",
            )
            .basis("def2-svp")
            .multi(2);
            let mut ri = InCoreRiJk::new(
                &molecule,
                "def2-universal-jkfit",
                RhfBasisRepresentation::Spherical,
            )
            .unwrap();
            let n = ri.number_of_aos();
            // Fixed-coefficient algebra accepts any consistent spin projectors;
            // use wide occupied spaces to make the exchange reserve measurable.
            let c = Array2::<f64>::eye(n) * 0.1;
            let density = c.dot(&c.t());
            let occupied = (0..n).collect::<Vec<_>>();
            let expected = ri
                .unrestricted_gradient(
                    &molecule, &density, &density, &c, &c, &occupied, &occupied, 0.0,
                )
                .unwrap();
            for mb in 1..64 {
                ri.max_memory_mb = mb;
                if let Ok(actual) = ri.unrestricted_gradient(
                    &molecule, &density, &density, &c, &c, &occupied, &occupied, 0.0,
                ) {
                    assert_eq!(actual.timings.occupied_transform_seconds, 0.0);
                    assert!(actual
                        .total
                        .iter()
                        .flatten()
                        .zip(expected.total.iter().flatten())
                        .all(|(a, b)| (a - b).abs() < 1e-12));
                    let exchange = ri.unrestricted_gradient(
                        &molecule, &density, &density, &c, &c, &occupied, &occupied, 1.0,
                    );
                    assert!(
                        exchange.is_err(),
                        "exchange must require more workspace than pure J"
                    );
                    return;
                }
            }
            panic!("small pure-J derivative did not fit within 63 MiB");
        });
}

fn synthetic(
    a: &[Array2<f64>],
    metric: &Array2<f64>,
    ca: &Array2<f64>,
    cb: &Array2<f64>,
    fraction: f64,
    cutoff: f64,
) -> (f64, Array2<f64>, Array1<f64>, Vec<GradientChannel>) {
    let density = ca.dot(&ca.t()) + cb.dot(&cb.t());
    let q = Array1::from_iter(a.iter().map(|ap| (ap * &density).sum()));
    let factor = CoulombMetricFactor::factor_with_relative_threshold(metric, cutoff).unwrap();
    let d = factor.solve(&q).unwrap();
    let mut channels = Vec::new();
    for c in [ca, cb] {
        let mut t = Array2::zeros((a.len(), c.ncols() * c.ncols()));
        for (p, ap) in a.iter().enumerate() {
            let transformed = c.t().dot(ap).dot(c);
            for (out, value) in t.row_mut(p).iter_mut().zip(transformed) {
                *out = value;
            }
        }
        let x = factor
            .apply_inverse_right(&t.t().to_owned())
            .unwrap()
            .t()
            .as_standard_layout()
            .into_owned();
        channels.push(GradientChannel {
            left: c.clone(),
            right: None,
            x,
            raw_t: Some(t),
            multiplicity: 1.0,
        });
    }
    // Independent four-index fitted-ERI density contraction, no occupied T.
    let inverse = factor.apply_inverse_right(&Array2::eye(a.len())).unwrap();
    let pa = ca.dot(&ca.t());
    let pb = cb.dot(&cb.t());
    let n = ca.nrows();
    let mut energy = 0.0;
    for mu in 0..n {
        for nu in 0..n {
            for la in 0..n {
                for si in 0..n {
                    let mut eri = 0.0;
                    for p in 0..a.len() {
                        for r in 0..a.len() {
                            eri += a[p][(mu, nu)] * inverse[(p, r)] * a[r][(la, si)];
                        }
                    }
                    energy += 0.5
                        * eri
                        * (density[(mu, nu)] * density[(la, si)]
                            - fraction
                                * (pa[(mu, la)] * pa[(nu, si)] + pb[(mu, la)] * pb[(nu, si)]));
                }
            }
        }
    }
    (energy, density, d, channels)
}

#[test]
fn uks_rijk_spin_adjoints_full_and_truncated_match_independent_finite_differences() {
    let a = vec![
        array![[0.3, -0.1, 0.2], [-0.1, 0.7, 0.0], [0.2, 0.0, -0.2]],
        array![[0.8, 0.4, 0.0], [0.4, -0.3, 0.1], [0.0, 0.1, 0.5]],
    ];
    let metric = array![[2.0, 0.3], [0.3, 1.1]];
    let ca = array![[0.8, -0.2], [0.1, 0.7], [-0.3, 0.2]];
    let unequal = array![[0.3], [-0.5], [0.6]];
    for cb in [&unequal, &ca, &Array2::zeros((3, 0))] {
        for fraction in [0.0, 0.2, 0.25, 1.0] {
            for cutoff in [1e-10, 0.8] {
                let (e, density, d, channels) = synthetic(&a, &metric, &ca, cb, fraction, cutoff);
                let factor =
                    CoulombMetricFactor::factor_with_relative_threshold(&metric, cutoff).unwrap();
                assert_eq!(factor.rank(), if cutoff == 0.8 { 1 } else { 2 });
                let q = Array1::from_iter(a.iter().map(|ap| (ap * &density).sum()));
                let abar = spin_three_center_adjoint_panel(&density, &d, &channels, fraction, 0..2)
                    .unwrap();
                let mbar = if factor.rank() == 2 {
                    spin_metric_adjoint(&d, &channels, fraction, false).unwrap()
                } else {
                    let bbar = -spin_metric_adjoint(&q, &channels, fraction, true).unwrap();
                    factor.spectral_inverse_adjoint(&bbar).unwrap()
                };
                let swapped = synthetic(&a, &metric, cb, &ca, fraction, cutoff);
                assert!((e - swapped.0).abs() < 1e-13);
                let swapped_bar =
                    spin_three_center_adjoint_panel(&density, &d, &swapped.3, fraction, 0..2)
                        .unwrap();
                assert!((&abar - swapped_bar).iter().all(|v| v.abs() < 1e-13));
                for h in [2e-5, 1e-5] {
                    for p in 0..2 {
                        for mu in 0..3 {
                            for nu in 0..=mu {
                                let mut plus = a.clone();
                                let mut minus = a.clone();
                                plus[p][(mu, nu)] += h;
                                minus[p][(mu, nu)] -= h;
                                if mu != nu {
                                    plus[p][(nu, mu)] += h;
                                    minus[p][(nu, mu)] -= h;
                                }
                                let fd = (synthetic(&plus, &metric, &ca, cb, fraction, cutoff).0
                                    - synthetic(&minus, &metric, &ca, cb, fraction, cutoff).0)
                                    / (2.0 * h);
                                assert!((fd - abar[(mu * (mu + 1) / 2 + nu, p)]).abs() < 2e-9);
                            }
                        }
                    }
                    for p in 0..2 {
                        for r in 0..=p {
                            let mut plus = metric.clone();
                            let mut minus = metric.clone();
                            plus[(p, r)] += h;
                            minus[(p, r)] -= h;
                            if p != r {
                                plus[(r, p)] += h;
                                minus[(r, p)] -= h;
                            }
                            let fd = (synthetic(&a, &plus, &ca, cb, fraction, cutoff).0
                                - synthetic(&a, &minus, &ca, cb, fraction, cutoff).0)
                                / (2.0 * h);
                            let expected = mbar[(p, r)] * if p == r { 1.0 } else { 2.0 };
                            assert!(
                                (fd - expected).abs() < 2e-9,
                                "metric cutoff={cutoff}: {fd} vs {expected}"
                            );
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn uks_rijk_fixed_orbitals_spin_limits_and_molecular_derivatives() {
    let molecule = Molecule::new(
        "2
OH fixed coefficients
O .1 -.2 .1
H .3 .1 1.07
",
    )
    .basis("def2-svp")
    .multi(2);
    for representation in [
        RhfBasisRepresentation::Spherical,
        RhfBasisRepresentation::Cartesian,
    ] {
        let provider =
            |m: &Molecule| InCoreRiJk::new(m, "def2-universal-jkfit", representation).unwrap();
        let ri = provider(&molecule);
        let n = ri.number_of_aos();
        let ca = Array2::from_shape_fn((n, 2), |(mu, i)| ((3 * mu + i + 1) as f64).sin() * 0.1);
        let cb = Array2::from_shape_fn((n, 1), |(mu, _)| ((5 * mu + 2) as f64).cos() * 0.1);
        let pa = ca.dot(&ca.t());
        let pb = cb.dot(&cb.t());
        for fraction in [0.0, 0.25, 1.0] {
            let g = ri
                .unrestricted_gradient(&molecule, &pa, &pb, &ca, &cb, &[0, 1], &[0], fraction)
                .unwrap();
            let swapped = ri
                .unrestricted_gradient(&molecule, &pb, &pa, &cb, &ca, &[0], &[0, 1], fraction)
                .unwrap();
            assert!(g
                .total
                .iter()
                .flatten()
                .zip(swapped.total.iter().flatten())
                .all(|(a, b)| (a - b).abs() < 1e-11));
            let closed = ri
                .unrestricted_gradient(&molecule, &pa, &pa, &ca, &ca, &[0, 1], &[0, 1], fraction)
                .unwrap();
            let restricted = ri
                .restricted_gradient(&molecule, &(&pa * 2.0), &ca, &[0, 1], fraction)
                .unwrap();
            assert!(closed
                .total
                .iter()
                .flatten()
                .zip(restricted.total.iter().flatten())
                .all(|(a, b)| (a - b).abs() < 1e-11));
            let rotated = ca.dot(&array![[0.6, -0.8], [0.8, 0.6]]);
            let rotation = ri
                .unrestricted_gradient(&molecule, &pa, &pb, &rotated, &cb, &[0, 1], &[0], fraction)
                .unwrap();
            assert!(g
                .total
                .iter()
                .flatten()
                .zip(rotation.total.iter().flatten())
                .all(|(a, b)| (a - b).abs() < 1e-11));
            for atom in 0..2 {
                for axis in 0..3 {
                    let energy = |offset| {
                        let mut m = molecule.clone();
                        m.atom[atom].coord[axis] += offset;
                        let r = provider(&m);
                        let (_, j) = r.build_coulomb(&(&pa + &pb)).unwrap();
                        let ka = r.build_exchange(&ca, &[0, 1]).unwrap();
                        let kb = r.build_exchange(&cb, &[0]).unwrap();
                        j - 0.5 * fraction * ((&pa * ka).sum() + (&pb * kb).sum())
                    };
                    let h = 1e-4;
                    let fd = (energy(h) - energy(-h)) / (2.0 * h);
                    assert!(
                        (fd - g.total[atom][axis]).abs() < 2e-7,
                        "{representation:?} fraction={fraction} {atom}/{axis}: {fd} vs {}",
                        g.total[atom][axis]
                    );
                }
            }
        }
        let empty_c = Array2::zeros((n, 0));
        let empty_p = Array2::zeros((n, n));
        let one = ri
            .unrestricted_gradient(&molecule, &pb, &empty_p, &cb, &empty_c, &[0], &[], 1.0)
            .unwrap();
        assert!(one.total.iter().flatten().all(|v| v.abs() < 1e-11));
        assert!(ri
            .unrestricted_gradient(&molecule, &(&pa * 2.0), &pb, &ca, &cb, &[0, 1], &[0], 0.0)
            .is_err());
        assert!(ri
            .unrestricted_gradient(&molecule, &pa, &pb, &ca, &cb, &[0, 0], &[0], 0.25)
            .is_err());
    }
}
