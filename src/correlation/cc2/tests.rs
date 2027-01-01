//! Independent, frozen-core MRCC targets. Asymmetry prevents a spatial
//! irrep from dropping out of the Krylov space by construction.
use super::closed_shell_cc2;
use super::equations::Model;
use super::{Cc2Options, Cc2Spin};
use crate::hamiltonian::hartree_fock::hessian::Reference;
use crate::hamiltonian::hartree_fock::{RhfBasisRepresentation, RhfOptions, RhfResult};
use crate::molecule::Molecule;
use crate::numeric::memory::MemoryBudget;
use ndarray::Array2;

const WATER: &str = "3
water
O  0.0000  0.0000  0.1173
H  0.0910  0.7700 -0.4692
H  0.0000 -0.7572 -0.4785
";

/// Spherical RHF at a fixed, non-stationary geometry, with SCF noise
/// below the displacement error of the reference stencils.
fn water(basis: &str) -> (Molecule, RhfResult, RhfOptions) {
    reference(WATER, basis)
}

/// Reference shared by the independent MRCC comparison fixtures.
fn reference(xyz: &str, basis: &str) -> (Molecule, RhfResult, RhfOptions) {
    let mut m = Molecule::new(xyz).charge(0).multi(1).basis(basis);
    let hf = RhfOptions {
        basis_representation: RhfBasisRepresentation::Spherical,
        energy_tolerance: 1e-12,
        density_tolerance: 1e-10,
        orbital_gradient_tolerance: 1e-10,
        eri_screening_tolerance: 1e-14,
        verbosity: 0,
        ..Default::default()
    };
    let reference = m.hartree_fock_closed_shell(&hf).unwrap();
    assert!(reference.converged);
    (m, reference, hf)
}
/// Conventional active-space model for contraction-level checks.
fn model(mol: &Molecule, r: &RhfResult, o: &RhfOptions, spin: Cc2Spin) -> Model {
    let hf = Reference::restricted(mol, r, o).unwrap();
    let g = super::driver::exact(&hf, 1, MemoryBudget::from_megabytes(512).unwrap()).unwrap();
    Model::new(
        &r.orbital_energies[1..],
        r.occupied_orbitals - 1,
        &g,
        Some(&Array2::eye(g.ncols())),
        Some(spin),
        1e-9,
        super::Theory::Cc2,
    )
    .unwrap()
}

#[test]
fn mrcc_water() {
    let (mol, r, o) = water("sto-3g");
    for (spin, ref_e) in [
        (
            Cc2Spin::Singlet,
            [-74.537564239129, -74.455604584581, -74.399333039656],
        ),
        (
            Cc2Spin::Triplet,
            [-74.604347675469, -74.509888082162, -74.498684734466],
        ),
    ] {
        let opt = Cc2Options {
            roots: 3,
            spin,
            tolerance: 1e-10,
            frozen_occupied_orbitals: 1,
            state: Some(1),
            ..Default::default()
        };
        let result = closed_shell_cc2(&mol, &r, &o, &opt).unwrap();
        let total = result.ground_state_energy;
        assert!((total + 75.000566526381).abs() < 1e-7);
        assert!((result.total_energy - ref_e[1]).abs() < 1e-7);
        assert_eq!(result.roots.len(), 3);
        for (root, target) in result.roots.iter().zip(ref_e) {
            assert!((total + root.excitation_energy - target).abs() < 1e-7);
        }
    }
}

#[test]
fn zero_frequency_singlet_action_differentiates_ground_residual() {
    let (mol, r, o) = water("sto-3g");
    let mut m = model(&mol, &r, &o, Cc2Spin::Singlet);
    let q = m.space.m();
    let x: Vec<_> = (0..q).map(|i| (i as f64 + 1.).sin()).collect();
    let t = |h: f64| {
        x.iter()
            .enumerate()
            .map(|(i, a)| 0.04 * (i as f64).cos() + h * a)
            .collect::<Vec<_>>()
    };
    let h = 1e-5;
    m.ground(&t(h)).unwrap();
    let p = m.plan.data[m.cluster.unwrap().1].clone();
    m.ground(&t(-h)).unwrap();
    let n = m.plan.data[m.cluster.unwrap().1].clone();
    m.ground(&t(0.)).unwrap();
    m.fold(&x, 0.).unwrap();
    for ((a, b), y) in p.iter().zip(&n).zip(&m.plan.data[m.root.unwrap().residual]) {
        let s = (a - b) / (2. * h);
        assert!(
            (s - y).abs() < 1e-8,
            "omega derivative {s} differs from sigma {y}"
        );
    }
}

/// MRCC density-fitted CC2, dfbasis_scf=none, dfbasis_cor=cc-pVDZ-RI.
/// Test the actual cc-pVDZ shell transformation and the broken-symmetry
/// geometry in both channels, including two closely spaced triplet roots.
#[test]
fn mrcc_ri_water() {
    let (mol, r, o) = water("cc-pvdz");
    for (spin, ref_e) in [
        (
            Cc2Spin::Singlet,
            [-75.935734753269, -75.860442237981, -75.837954754576],
        ),
        (
            Cc2Spin::Triplet,
            [-75.960788409896, -75.875544906665, -75.871609507140],
        ),
    ] {
        let opt = Cc2Options {
            roots: 3,
            spin,
            tolerance: 1e-9,
            auxiliary_basis: Some("cc-pvdz-rifit".into()),
            frozen_occupied_orbitals: 1,
            ..Default::default()
        };
        let sol = closed_shell_cc2(&mol, &r, &o, &opt).unwrap();
        let total = sol.ground_state_energy;
        println!(
            "{spin:?} E_HF {:.12} E0 {total:.12} rank {:?} it {} {} {:?}",
            r.total_energy,
            sol.fitting_rank,
            sol.iterations,
            sol.response_iterations,
            sol.roots
                .iter()
                .map(|r| r.excitation_energy + total)
                .collect::<Vec<_>>()
        );
        assert!((total + 76.229296030850).abs() < 1e-7);
        assert_eq!(sol.roots.len(), 3);
        for (root, target) in sol.roots.iter().zip(ref_e) {
            assert!((total + root.excitation_energy - target).abs() < 1e-7);
        }
    }
}

/// A fictitious scalar L = E_c+w+lambda·Omega+mu·(sigma-wr)+nu r·r.
/// Compare gradients and Hessian products for all leaf tensors against
/// differences of the original equations at *unconverged* amplitudes.
/// Perturb only diagonal F here, but compare the full matrix adjoints.
#[test]
fn differentiated_contractions() {
    use super::plan::{axpy, dot, Op, Panels, FIXED, R, T};
    let (mol, hf, o) = water("sto-3g");
    for spin in [Cc2Spin::Singlet, Cc2Spin::Triplet] {
        let mut m = model(&mol, &hf, &o, spin);
        let q = m.space.m();
        let signal = |n: usize, phase: f64| {
            (0..n)
                .map(|k| (1.7 * k as f64 + phase).sin() * 0.122)
                .collect::<Vec<_>>()
        };
        m.ground(&signal(q, 1.)).unwrap();
        m.fold(&signal(q, 2.), 0.41).unwrap();
        let a = m.root.unwrap();
        let p = &mut m.plan;
        let mut seed = p.empty();
        seed[a.total] = vec![1.];
        seed[m.cluster.unwrap().1] = signal(q, 3.);
        seed[a.residual] = signal(q, 4.);
        seed[a.norm] = vec![-0.113];
        let mut d = p.empty();
        for (j, op) in p.ops.iter().enumerate() {
            if matches!(op, Op::Leaf) {
                d[j] = signal(p.data[j].len(), j as f64 * 1.423);
            }
        }
        for (j, n) in [(m.input.vv, m.space.v), (m.input.oo, m.space.o)] {
            for (i, x) in d[j].iter_mut().enumerate() {
                if i / n != i % n {
                    *x = 0.;
                }
            }
        }
        let contract =
            |u: &Panels, v: &Panels| u.iter().zip(v).map(|(x, y)| dot(x, y)).sum::<f64>();
        let bar = p.reverse(seed.clone(), None).unwrap();
        let dx = p.forward(d.clone()).unwrap();
        let bv = p.reverse(p.empty(), Some((&dx, &bar))).unwrap();
        assert!((contract(&bar, &d) - contract(&seed, &dx)).abs() < 1e-12);
        let orig = p.data.clone();
        let mut eval = |h: f64| {
            p.data.clone_from(&orig);
            for (v, w) in p.data.iter_mut().zip(&d) {
                axpy(v, h, w);
            }
            p.run(0..p.ops.len(), R | T | FIXED).unwrap();
            (
                contract(&p.data, &seed),
                p.reverse(seed.clone(), None).unwrap(),
            )
        };
        let h = 2e-5;
        let (plus, pg) = eval(h);
        let (minus, mg) = eval(-h);
        assert!(((plus - minus) / (2. * h) - contract(&bar, &d)).abs() < 3e-9);
        for (j, op) in p.ops.iter().enumerate() {
            if matches!(op, Op::Leaf) {
                for (i, (&x, &y)) in pg[j].iter().zip(&mg[j]).enumerate() {
                    let fd = (x - y) / (2. * h);
                    let actual = bv[j].get(i).copied().unwrap_or(0.);
                    assert!(
                        (fd - actual).abs() < 3e-9,
                        "{spin:?} panel {j} element {i} {fd} vs {actual}"
                    );
                }
            }
        }
    }
}

/// A perturbation to orbital gaps and conventional integrals, isolated
/// from the AO/SCF part. Every displaced point re-solves the nonlinear
/// amplitudes and the full eigenproblem independently of the adjoint.
#[test]
fn stationary_energy_derivatives() {
    use super::driver;
    use super::response::Stationary;
    use super::solve;
    let (mol, r, o) = water("sto-3g");
    let hf = Reference::restricted(&mol, &r, &o).unwrap();
    let g = driver::exact(&hf, 1, MemoryBudget::from_megabytes(512).unwrap()).unwrap();
    let dg = Array2::from_shape_fn(g.dim(), |(i, j)| ((i + j * 2 + i * j) as f64).cos() * 0.023);
    let dg = &dg + &dg.t();
    let df = Array2::from_shape_fn(
        (7, 7),
        |(i, j)| if i == j { 0.25 * (i as f64).sin() } else { 0. },
    );
    for (spin, state) in [
        (Cc2Spin::Singlet, None),
        (Cc2Spin::Singlet, Some(0)),
        (Cc2Spin::Triplet, Some(1)),
    ] {
        let opt = Cc2Options {
            roots: 3,
            state,
            spin,
            frozen_occupied_orbitals: 1,
            tolerance: 1e-12,
            ..Default::default()
        };
        let mut sol = driver::solve(&mol, &r, &o, &opt, &hf, super::Theory::Cc2).unwrap();
        let mut stat = Stationary::new(&mut sol.model, &sol.result, &opt, 1).unwrap();
        let w = stat.weights(&sol.model, false);
        let first = (&df * &w.fock).sum() + (&dg * &w.left).sum();
        let mut second = Array2::zeros((1, 1));
        stat.direction(&sol.model, &df, &dg, None, &mut second)
            .unwrap();
        let energy = |h: f64| {
            let eps: Vec<_> = (1..7)
                .map(|i| r.orbital_energies[i] + h * df[(i, i)])
                .collect();
            let mut m = Model::new(
                &eps,
                4,
                &(&g + &(&dg * h)),
                Some(&Array2::eye(g.ncols())),
                Some(spin),
                1e-9,
                super::Theory::Cc2,
            )
            .unwrap();
            solve::amplitudes(&mut m, &opt).unwrap();
            let (roots, _) = solve::spectrum(&mut m, &opt).unwrap();
            m.plan.data[m.energy][0] + state.map_or(0., |i| roots[i].excitation_energy)
        };
        let h = 0.0007;
        let [a, b, c, d, e] = [-2., -1., 0., 1., 2.].map(|i| energy(h * i));
        let g_fd = (a - 8. * b + 8. * d - e) / (12. * h);
        let h_fd = (-a + 16. * b - 30. * c + 16. * d - e) / (12. * h * h);
        assert!(
            (first - g_fd).abs() < 2e-8,
            "{spin:?} {state:?} first {first} fd {g_fd}"
        );
        assert!(
            (second[(0, 0)] - h_fd).abs() < 3e-6,
            "{spin:?} {state:?} second {second} fd {h_fd}"
        );
    }
}

/// MRCC four displacements (step h=0.003 bohr) plus the origin.
/// The test velocity below is in atom-major order. Tabulated slopes
/// and curvatures use 5-point energy stencils, with no Behemoth orbitals
/// or response densities entering the reference calculation.
fn directional_mrcc(ri: bool, targets: [[f64; 2]; 3]) {
    let basis = if ri { "cc-pvdz" } else { "sto-3g" };
    let (mut mol, r, o) = water(basis);
    let d = ndarray::arr1(&[0.18, -0.23, 0.42, -0.15, 0.61, -0.22, -0.03, -0.38, -0.20]);
    for ((spin, state), [g0, h0]) in [
        (Cc2Spin::Singlet, None),
        (Cc2Spin::Singlet, Some(0)),
        (Cc2Spin::Triplet, Some(0)),
    ]
    .into_iter()
    .zip(targets)
    {
        let opt = Cc2Options {
            roots: if state.is_none() { 0 } else { 3 },
            state,
            spin,
            frozen_occupied_orbitals: 1,
            auxiliary_basis: ri.then(|| "cc-pvdz-rifit".to_string()),
            tolerance: 1e-10,
            ..Default::default()
        };
        let g = super::closed_shell_cc2_gradient(&mut mol, &r, &o, &opt).unwrap();
        let h = super::closed_shell_cc2_hessian(&mut mol, &r, &o, &opt).unwrap();
        let force = g
            .gradient
            .iter()
            .flatten()
            .zip(&d)
            .map(|(x, y)| x * y)
            .sum::<f64>();
        let curv = d.dot(&h.hessian.dot(&d));
        let err = g
            .gradient
            .iter()
            .flatten()
            .zip(h.gradient.gradient.iter().flatten())
            .map(|(x, y)| (x - y).abs())
            .fold(0., f64::max);
        println!("CC2/MRCC {basis} {spin:?} {state:?} g={force:.11} ({:.2e}) H={curv:.11} ({:.2e}) g consistency {err:.2e} ASR {:.2e} Z {:.2e} CPHF {:.2e} L {:.2e} R {:.2e}",force-g0,curv-h0,h.translation_residual,g.z_residual,h.cphf_residual,g.adjoint_residual,h.tangent_residual);
        assert!((force - g0).abs() < 2e-6);
        assert!((curv - h0).abs() < 8e-6);
        assert!(err < 2e-8);
        assert!(h.translation_residual < 1e-7);
        assert!(h.dipole_derivatives.iter().all(|z| z.is_finite()));
    }
}

#[test]
fn mrcc_water_derivatives() {
    directional_mrcc(
        false,
        [
            [-0.07276768130400531, 0.8402040464524683],
            [-0.4792339795827161, 0.7253422480259898],
            [-0.4494931781932918, 0.8391883417962837],
        ],
    )
}

#[test]
#[ignore = "cc-pVDZ full ground, singlet and triplet Hessians. Run in release mode"]
fn mrcc_ri_water_derivatives() {
    directional_mrcc(
        true,
        [
            [0.006025464583577407, 0.6567449717551797],
            [-0.1419897414148213, 0.5651967320829954],
            [-0.15187784219566286, 0.565862693656948],
        ],
    )
}

/// Differentiate every gradient component and relaxed dipole component
/// independently on the same energy branch. Central differences use
/// coordinates in bohr and dipole moments in atomic units. In particular
/// this checks off-diagonal Cartesian elements that a single curvature
/// can miss, and the sign of the mixed field derivative.
#[test]
#[ignore = "216 displaced CC2 gradients with RHF and RI metric response. Run in release mode"]
fn all_cartesian_and_field_derivatives() {
    use crate::hamiltonian::tddft::root_following::RootFollowing;
    use crate::properties::dipolemoment::ab_initio_dipole_moment;
    let (mol, r, o) = water("sto-3g");
    let step = 1.0e-4;
    for ri in [false, true] {
        for (spin, state, frozen) in [
            (Cc2Spin::Singlet, None, 0),
            (Cc2Spin::Singlet, Some(0), 1),
            (Cc2Spin::Triplet, Some(1), 1),
        ] {
            let opt = Cc2Options {
                roots: if state.is_none() { 0 } else { 3 },
                state,
                spin,
                frozen_occupied_orbitals: frozen,
                auxiliary_basis: ri.then(|| "cc-pvdz-rifit".to_string()),
                root_following: state.map(|_| RootFollowing::shared()),
                tolerance: 1e-11,
                ..Default::default()
            };
            let h = super::closed_shell_cc2_hessian(&mut mol.clone(), &r, &o, &opt).unwrap();
            let (mut ge, mut he, mut de) = (0.0_f64, 0.0_f64, 0.0_f64);
            let (mut coarse, mut fine) = (0.0_f64, 0.0_f64);
            for k in 0..mol.atom.len() * 3 {
                let displaced = |s: f64| {
                    let mut m = mol.clone();
                    m.xyz[k / 3][k % 3] += step * s;
                    m.atom[k / 3].coord = m.xyz[k / 3];
                    let rhf = m.hartree_fock_closed_shell(&o).unwrap();
                    let g = super::closed_shell_cc2_gradient(&mut m, &rhf, &o, &opt).unwrap();
                    assert_eq!(g.energy.state, state);
                    let p = &g.relaxed_density * 0.5;
                    let mu = ab_initio_dipole_moment(&mut m, o.basis_representation, &p, &p)
                        .unwrap()
                        .mu_total;
                    (g.energy.total_energy, g.gradient, mu)
                };
                let (ep, gp, mp) = displaced(1.);
                let (em, gm, mm) = displaced(-1.);
                let (e2p, g2p, m2p) = displaced(2.);
                let (e2m, g2m, m2m) = displaced(-2.);
                // Retain both two-point differences in the diagnostics.
                // Richardson extrapolation removes the leading h^2 term
                // for this rather strongly curved excited-state surface.
                let diff = |a: f64, b: f64, c: f64, d: f64| (8. * (a - b) - (c - d)) / (12. * step);
                ge = ge.max((diff(ep, em, e2p, e2m) - h.gradient.gradient[k / 3][k % 3]).abs());
                for (j, (&a, &b)) in gp.iter().flatten().zip(gm.iter().flatten()).enumerate() {
                    he = he.max(
                        (diff(a, b, g2p[j / 3][j % 3], g2m[j / 3][j % 3]) - h.hessian[(k, j)])
                            .abs(),
                    );
                }
                for j in 0..3 {
                    let z = h.dipole_derivatives[(k, j)];
                    coarse = coarse.max(((m2p[j] - m2m[j]) / (4. * step) - z).abs());
                    fine = fine.max(((mp[j] - mm[j]) / (2. * step) - z).abs());
                    de = de.max((diff(mp[j], mm[j], m2p[j], m2m[j]) - z).abs());
                }
            }
            println!(
                "CC2 dipole differences (2h, h, extrapolated) {coarse:.4e} {fine:.4e} {de:.4e}"
            );
            println!("CC2 Cartesian RI={ri} {spin:?} {state:?} frozen={frozen} max gradient {ge:.3e} Hessian {he:.3e} dipole {de:.3e}");
            assert!(
                ge < 5e-7 && he < 3e-6 && de < 3e-6,
                "{ge:.3e} {he:.3e} {de:.3e}"
            );
        }
    }
}

/// Check exclusions before a nonphysical answer can leave the driver.
/// The small test system has 8 active singles after freezing oxygen 1s.
#[test]
fn rejects_invalid_or_unconverged_models() {
    let (m, r, o) = water("sto-3g");
    for opt in [
        Cc2Options {
            roots: 1,
            state: Some(1),
            ..Default::default()
        },
        Cc2Options {
            roots: 9,
            frozen_occupied_orbitals: 1,
            ..Default::default()
        },
        Cc2Options {
            frozen_occupied_orbitals: r.occupied_orbitals,
            ..Default::default()
        },
        Cc2Options {
            max_iterations: 1,
            ..Default::default()
        },
        Cc2Options {
            tolerance: f64::NAN,
            ..Default::default()
        },
        Cc2Options {
            pole_tolerance: 0.99,
            ..Default::default()
        },
        Cc2Options {
            auxiliary_basis: Some("".into()),
            ..Default::default()
        },
    ] {
        assert!(closed_shell_cc2(&m, &r, &o, &opt).is_err(), "{opt:?}");
    }
}

/// A divergent pair denominator is a physical failure. A preconditioner
/// regularization must never alter this equation, even for zero numerators.
#[test]
fn pole_and_memory_checks() {
    let mut rhs = vec![0.25];
    let err = super::plan::resolve(&mut rhs, &[0.5], 1., 1e-10).unwrap_err();
    assert!(err.to_string().contains("pole"));
    let (m, r, o) = water("cc-pvdz");
    let opt = Cc2Options {
        roots: 2,
        max_memory_mb: 1,
        ..Default::default()
    };
    let err = closed_shell_cc2(&m, &r, &o, &opt).unwrap_err();
    assert!(err.to_string().contains("storage estimate"), "{err}");
}

/// An isolated state may cease to be isolated just beyond the requested
/// window. Inject a vanishing adjacent gap to exercise the derivative
/// refusal without relying on a particular diagonalizer's tie breaking.
#[test]
fn unresolved_boundary_root_stops_response() {
    let (m, r, o) = water("sto-3g");
    let hf = Reference::restricted(&m, &r, &o).unwrap();
    let opt = Cc2Options {
        roots: 1,
        state: Some(0),
        ..Default::default()
    };
    let mut sol = super::driver::solve(&m, &r, &o, &opt, &hf, super::Theory::Cc2).unwrap();
    assert_eq!(sol.result.roots.len(), 1);
    assert!(sol.result.state_gap.unwrap() > 1e-5);
    sol.result.state_gap = Some(1e-12);
    let error = super::response::Stationary::new(&mut sol.model, &sol.result, &opt, 0)
        .err()
        .unwrap();
    assert!(error.to_string().contains("isolated root"), "{error}");
}

/// Larger asymmetric, pyramidal H2CO has two frozen 1s orbitals.
/// MRCC 26.1.1 uses conventional RHF, dfbasis_cor=cc-pVDZ-RI, no
/// spatial symmetry, and 5-point energy differences at h=0.003 bohr.
/// Slopes and curvatures below include all ground-state contributions.
#[test]
#[ignore = "RI-CC2/cc-pVDZ formaldehyde S0, S1 and T1. Run in release mode"]
fn mrcc_ri_formaldehyde() {
    let xyz = "4
H2CO
C 0 0 0
O 0 0 1.214
H 0.941 0.186 -0.56
H -0.927 0.163 -0.567
";
    let (mut m, r, o) = reference(xyz, "cc-pvdz");
    let d = ndarray::arr1(&[
        0.11, -0.1, -0.4, -0.07, 0.12, 0.48, 0.14, 0.08, -0.11, -0.18, -0.1, 0.03,
    ]);
    for (spin, state, energies, ds) in [
        (
            Cc2Spin::Singlet,
            None,
            [-114.045486177020, -113.899797956561, -113.850646867250],
            [-0.00835283650, 0.63407099936],
        ),
        (
            Cc2Spin::Singlet,
            Some(0),
            [-114.045486177020, -113.899797956561, -113.850646867250],
            [-0.13193370167, 0.64986877575],
        ),
        (
            Cc2Spin::Triplet,
            Some(0),
            [-114.067202942672, -113.971143524666, -113.918192065393],
            [-0.12989899772, 0.66023994226],
        ),
    ] {
        let opt = Cc2Options {
            roots: 3,
            spin,
            state,
            tolerance: 1e-10,
            frozen_occupied_orbitals: 2,
            auxiliary_basis: Some("cc-pvdz-rifit".into()),
            ..Default::default()
        };
        let h = super::closed_shell_cc2_hessian(&mut m, &r, &o, &opt).unwrap();
        let g = super::closed_shell_cc2_gradient(&mut m, &r, &o, &opt).unwrap();
        let e = &h.gradient.energy;
        let totals: Vec<_> = e
            .roots
            .iter()
            .map(|x| e.ground_state_energy + x.excitation_energy)
            .collect();
        let slope = g
            .gradient
            .iter()
            .flatten()
            .zip(&d)
            .map(|(x, y)| x * y)
            .sum::<f64>();
        let curvature = d.dot(&h.hessian.dot(&d));
        let err = g
            .gradient
            .iter()
            .flatten()
            .zip(h.gradient.gradient.iter().flatten())
            .map(|(x, y)| (x - y).abs())
            .fold(0., f64::max);
        println!("H2CO RI-CC2 {spin:?} {state:?} E0 {:.12} roots {totals:?} slope {slope:.11} curvature {curvature:.11} consistency {err:.3e} ASR {:.3e} adjoint {:.3e} tangent {:.3e}",e.ground_state_energy,h.translation_residual,g.adjoint_residual,h.tangent_residual);
        assert!((e.ground_state_energy + 114.194212347780).abs() < 2e-7);
        for (total, target) in totals.iter().zip(energies) {
            assert!((total - target).abs() < 2e-7, "{total} vs {target}");
        }
        assert!((slope - ds[0]).abs() < 2e-6);
        assert!((curvature - ds[1]).abs() < 8e-6);
        assert!(err < 2e-8 && h.translation_residual < 1e-7);
    }
}

/// Deliberately exchange the first two labels of an AO-metric reference.
/// The energy ordering at the current geometry is unchanged. The solver
/// must follow the second state's singles vector and use *that* state's
/// energy and stationary gradient. A one-state search must refuse it.
#[test]
fn cc2_gradient_follows_character_instead_of_index() {
    use crate::hamiltonian::tddft::root_following::RootFollowing;
    use crate::hamiltonian::tddft::state_overlap::ResponseWavefunction;
    use ndarray::s;
    let (mut m, r, o) = water("sto-3g");
    let opt = Cc2Options {
        roots: 2,
        state: Some(1),
        frozen_occupied_orbitals: 1,
        ..Default::default()
    };
    let exact = super::closed_shell_cc2_gradient(&mut m, &r, &o, &opt).unwrap();
    let anchor = || {
        let hf = Reference::restricted(&m, &r, &o).unwrap();
        let c = hf.spins[0].c;
        let occ = r.occupied_orbitals;
        let vectors = exact
            .energy
            .roots
            .iter()
            .rev()
            .map(|root| {
                vec![
                    Array2::from_shape_vec((occ - 1, c.ncols() - occ), root.singles.clone())
                        .unwrap(),
                ]
            })
            .collect();
        let frame = ResponseWavefunction::new(
            vec![c.slice(s![.., 1..occ]).to_owned()],
            vec![c.slice(s![.., occ..]).to_owned()],
            vectors,
            &m,
            true,
        );
        let tracker = RootFollowing::shared();
        tracker.lock().unwrap().select(frame, 0).unwrap();
        tracker
    };
    let following = Cc2Options {
        state: Some(0),
        root_following: Some(anchor()),
        ..opt.clone()
    };
    let narrow = Cc2Options {
        roots: 1,
        root_following: Some(anchor()),
        ..following.clone()
    };
    let found = super::closed_shell_cc2_gradient(&mut m, &r, &o, &following).unwrap();
    assert_eq!(found.energy.state, Some(1));
    assert!((exact.energy.total_energy - found.energy.total_energy).abs() < 2e-10);
    for (x, y) in exact
        .gradient
        .iter()
        .flatten()
        .zip(found.gradient.iter().flatten())
    {
        assert!((x - y).abs() < 2e-8);
    }
    let err = closed_shell_cc2(&m, &r, &o, &narrow).unwrap_err();
    assert!(
        err.to_string().contains("outside the search window"),
        "{err}"
    );
}

/// Check the full operator on arbitrary input, including directions
/// outside the spin-adapted doubles subspace. This catches distributing
/// spin coefficients on only one side of the ADC off-diagonal blocks.
#[test]
fn adc2_unfolded_action_is_hermitian() {
    use crate::correlation::cc2::{self, plan::dot, Theory};
    use crate::hamiltonian::hartree_fock::hessian::Reference;
    let (mol, hf, o) = water("sto-3g");
    let rhf = Reference::restricted(&mol, &hf, &o).unwrap();
    use crate::correlation::adc2::{Adc2Scaling, Adc2Spin};
    for ri in [false, true] {
        for scaling in [Adc2Scaling::Standard, Adc2Scaling::Scs, Adc2Scaling::Sos] {
            for spin in [Adc2Spin::Singlet, Adc2Spin::Triplet] {
                let opt = Cc2Options {
                    roots: 3,
                    spin,
                    state: Some(0),
                    frozen_occupied_orbitals: 1,
                    auxiliary_basis: ri.then(|| "cc-pvdz-rifit".into()),
                    ..Default::default()
                };
                let mut m = cc2::driver::solve(&mol, &hf, &o, &opt, &rhf, Theory::Adc2(scaling))
                    .unwrap()
                    .model;
                let q = m.space.m();
                let make = |a: f64| {
                    (0..q + q * q)
                        .map(|i| (a * (1 + i) as f64).sin())
                        .collect::<Vec<_>>()
                };
                let (x, y) = (make(1.71), make(0.82));
                let ax = m.apply(&x).unwrap();
                let ay = m.apply(&y).unwrap();
                assert!((dot(&x, &ay) - dot(&ax, &y)).abs() < 2e-11);
            }
        }
    }
}

/// The same non-diagonal active Fock variation (Eh) must give the same
/// directional curvature with GMRES and the reusable bordered LU. Choose
/// 77 equations so a single column uses GMRES and a full water Hessian
/// uses LU. This exercises the response to off-diagonal gap changes.
#[test]
#[cfg(any(feature = "openblas", feature = "openblas-src", feature = "intel-mkl"))]
fn adc2_iterative_and_direct_response_agree() {
    use super::{driver, equations::pair, response::Stationary, Theory};
    use crate::correlation::adc2::Adc2Scaling;
    let (mol, hf, o) = water("cc-pvdz");
    let rhf = Reference::restricted(&mol, &hf, &o).unwrap();
    let opt = Cc2Options {
        roots: 2,
        spin: Cc2Spin::Singlet,
        state: Some(0),
        frozen_occupied_orbitals: 1,
        auxiliary_basis: Some("cc-pvdz-rifit".into()),
        tolerance: 1e-10,
        ..Default::default()
    };
    let sol = driver::solve(&mol, &hf, &o, &opt, &rhf, Theory::Adc2(Adc2Scaling::Scs)).unwrap();
    let mut m = sol.model;
    let n = m.space.n();
    assert_eq!(m.space.m() + 1, 77);
    let df = Array2::from_shape_fn((n + 1, n + 1), |(i, j)| {
        0.02 * (1.71 * (1 + pair(i, j)) as f64).sin()
    });
    let da = Array2::zeros((pair(n, 0), m.space.k));
    let mut curvature = |columns| {
        let mut st = Stationary::new(&mut m, &sol.result, &opt, columns).unwrap();
        let mut h = Array2::zeros((1, 1));
        st.direction(&m, &df, &da, Some(&da), &mut h).unwrap();
        assert!(st.tangent_residual < 1e-9);
        h[(0, 0)]
    };
    let gmres = curvature(1);
    let direct = curvature(12);
    println!("ADC(2) GMRES vs LU curvature {gmres:.12} {direct:.12} Eh");
    assert!(direct.abs() > 1e-7 && (gmres - direct).abs() < 1e-9);
}
