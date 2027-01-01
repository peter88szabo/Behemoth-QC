//! Small-system checks against independent total energies and derivatives.
use super::equations::Model;
use super::spin::Space;
use super::EomSpin;
use crate::correlation::cc2::plan::{axpy, dot};
use crate::correlation::ccsd::{closed_shell_ccsd, CcsdOptions};
use crate::hamiltonian::hartree_fock::hessian::Reference;
use crate::hamiltonian::hartree_fock::{RhfBasisRepresentation, RhfOptions, RhfResult};
use crate::molecule::Molecule;
use crate::numeric::memory::MemoryBudget;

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
        max_memory_mb: 10240,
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

/// Turn the two fitted factors into a small dense pair matrix *only here*.
/// Equality of both Jacobian actions tests spin, exchange and transpose
/// conventions independently of the Davidson root selection.
#[test]
fn ri_dense_product_and_transpose() {
    use crate::correlation::ccsd::{closed_shell_ccsd_factors, CcsdLadder};
    use crate::integrals::ri_auxiliary_basis::RiAuxiliaryBasis;
    let (mol, r, o) = water("sto-3g");
    let hf = Reference::restricted(&mol, &r, &o).unwrap();
    let aux =
        RiAuxiliaryBasis::load_correlation(&mol, "cc-pvdz-rifit", o.basis_representation).unwrap();
    let (fit, factors) = super::ri::prepare(&mol, &hf, aux).unwrap();
    let cc = closed_shell_ccsd_factors(
        &r,
        &factors,
        &CcsdOptions {
            ladder: CcsdLadder::Direct,
            frozen_occupied_orbitals: 1,
            energy_threshold: 1e-13,
            amplitude_threshold: 1e-11,
            max_iterations: 120,
            verbosity: 0,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(cc.converged);
    let occ = cc.active_occupied_orbitals;
    let virt = cc.active_virtual_orbitals;
    let map = crate::correlation::cc2::driver::pairs(1, 1 + occ + virt);
    let (x, y) = fit.legs(&map).unwrap();
    let g = x.dot(&y.t());
    let mut dense = Model::record(occ, virt);
    assert!(dense.evaluate(&cc, &hf.spins[0].fock, &g).unwrap() < 1e-9);
    for spin in [EomSpin::Singlet, EomSpin::Triplet] {
        let s = Space {
            o: occ,
            v: virt,
            spin,
        };
        let mut fitted = Model::record_source(occ, virt, Some(spin), Some(x.ncols()));
        fitted.schedule = Some(super::compact::Schedule::new(
            &mut fitted,
            super::compact::Task::Spectrum(spin),
        ));
        assert!(
            fitted
                .evaluate_legs(&cc, &hf.spins[0].fock, &x, Some(&y))
                .unwrap()
                < 1e-9
        );
        let v: Vec<_> = (0..s.len()).map(|i| (1.9 * i as f64 + 0.2).sin()).collect();
        for tr in [false, true] {
            let a = dense.apply(s, &v, tr).unwrap();
            let b = fitted.apply(s, &v, tr).unwrap();
            let max = a
                .iter()
                .zip(b)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            assert!(max < 2e-11, "{spin:?} transpose={tr} error {max:.3e}");
        }
    }
}

/// Check an integral-direct RHF reference without a stored AO tensor.
/// This path has to work for analytical gradients as well as a
/// vertical spectrum. Fitting the correlation must leave the SCF untouched.
#[test]
fn ri_direct_scf_no_retained_ao_tensor() {
    let (mut mol, r, o) = water("sto-3g");
    let opt = EomOptions {
        auxiliary_basis: Some("cc-pvdz-rifit".into()),
        state: Some(0),
        roots: 2,
        frozen_occupied_orbitals: 1,
        tolerance: 1e-10,
        ..Default::default()
    };
    let expected = closed_shell_eom_ccsd(&mol, &r, &o, &opt).unwrap();
    let direct = RhfOptions {
        // Match the CLI. The library default McMurchie-Davidson
        // engine always builds packed integrals, even with this flag.
        eri_algorithm: crate::hamiltonian::hartree_fock::RhfEriAlgorithm::HybridObaraSaika,
        use_integral_direct_fock: true,
        rijk_start_for_direct: false,
        retain_ao_eri_tensor: false,
        ..o
    };
    let rhf = mol.hartree_fock_closed_shell(&direct).unwrap();
    assert!(rhf.converged);
    assert!(rhf.packed_ao_electron_repulsion_integrals.is_none());
    assert!(rhf.ao_electron_repulsion_integrals.is_empty());
    let g = super::closed_shell_eom_ccsd_gradient(&mut mol, &rhf, &direct, &opt).unwrap();
    assert!(g.energy.fitting_rank.unwrap() > 0);
    assert!((g.energy.total_energy - expected.total_energy).abs() < 2e-9);
    assert!(g.gradient.iter().flatten().all(|v| v.is_finite()));
    let mut invalid = opt.clone();
    invalid.perturbative_triples = true;
    assert!(invalid.validate(8).is_err());
    invalid.perturbative_triples = false;
    invalid.algorithm = super::EomAlgorithm::Legacy;
    assert!(invalid.validate(8).is_err());
}

#[test]
fn residual_tangent_and_transpose() {
    let (mol, r, o) = water("sto-3g");
    let hf = Reference::restricted(&mol, &r, &o).unwrap();
    let g =
        crate::correlation::cc2::driver::exact(&hf, 1, MemoryBudget::from_megabytes(512).unwrap())
            .unwrap();
    let cc = closed_shell_ccsd(
        &r,
        &CcsdOptions {
            frozen_occupied_orbitals: 1,
            energy_threshold: 1e-13,
            amplitude_threshold: 1e-11,
            max_iterations: 120,
            verbosity: 0,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(cc.converged);
    assert!((cc.total_energy + 75.014811118475).abs() < 2e-7);
    let mut m = Model::record(cc.active_occupied_orbitals, cc.active_virtual_orbitals);
    let err = m.evaluate(&cc, &hf.spins[0].fock, &g).unwrap();
    assert!(err < 1e-9, "max|Ω| = {err}");
    for spin in [EomSpin::Singlet, EomSpin::Triplet] {
        let s = Space {
            o: cc.active_occupied_orbitals,
            v: cc.active_virtual_orbitals,
            spin,
        };
        let u: Vec<_> = (0..s.len()).map(|i| (4.5 * i as f64).cos()).collect();
        let v: Vec<_> = (0..s.len()).map(|i| (1.9 * i as f64 + 0.2).sin()).collect();
        let av = m.apply(s, &v, false).unwrap();
        let atu = m.apply(s, &u, true).unwrap();
        assert!((dot(&u, &av) - dot(&atu, &v)).abs() < 1e-10);
        // Check the two compact products on arbitrary vectors, which
        // are more sensitive to lost pair signs than converged roots.
        let mut compact = Model::build(s.o, s.v, Some(spin));
        compact.schedule = Some(super::compact::Schedule::new(
            &mut compact,
            super::compact::Task::Spectrum(spin),
        ));
        assert!(compact.evaluate(&cc, &hf.spins[0].fock, &g).unwrap() < 1e-9);
        for (x, tr, reference) in [(&v, false, &av), (&u, true, &atu)] {
            let actual = compact.apply(s, x, tr).unwrap();
            assert!(actual
                .iter()
                .zip(reference)
                .all(|(a, b)| (a - b).abs() < 2e-12));
        }
        // Compare both pruned Krylov products with independent full
        // five-block sweeps. Nuclear derivatives use the latter.
        let mut seed = m.plan.empty();
        m.t.write(&mut seed, s.expand(&v, false));
        let jv = m.plan.forward(seed).unwrap();
        let full = s.project(m.omega.read(&jv), true);
        assert!(full.iter().zip(&av).all(|(x, y)| (x - y).abs() < 2e-12));
        let mut seed = m.plan.empty();
        m.omega.write(&mut seed, s.expand(&u, true));
        let jtu = m.plan.reverse(seed, None).unwrap();
        let full = s.project(m.t.read(&jtu), false);
        assert!(full.iter().zip(&atu).all(|(x, y)| (x - y).abs() < 2e-12));
        let h = 2e-6;
        let base = m.t.read(&m.plan.data).map(|p| p.to_vec());
        let mut sample = |h: f64| {
            m.t.write(&mut m.plan.data, base.clone());
            for (id, x) in m.t.0.into_iter().zip(s.expand(&v, false)) {
                axpy(&mut m.plan.data[id], h, &x)
            }
            m.plan.run(0..m.plan.ops.len(), 1).unwrap();
            s.project(m.omega.read(&m.plan.data), true)
        };
        let mut d = sample(h);
        axpy(&mut d, -1., &sample(-h));
        sample(0.);
        for (x, y) in d.iter().zip(av) {
            assert!((0.5 * x / h - y).abs() < 1e-9);
        }
    }
}

use super::{closed_shell_eom_ccsd, EomOptions};

const FORMALDEHYDE: &str = "4
formaldehyde
C 0.0000 0.0000 0.0000
O 0.0000 0.0000 1.2140
H 0.9410 0.1860 -0.5600
H -0.9270 0.1630 -0.5670
";

/// Frozen-core, spherical MRCC LR-CCSD, no point group or fitting.
/// Total energies in Eh in the order S0, S1–3, T1–3.
fn check_spectrum(xyz: &str, basis: &str, frozen: usize, target: [f64; 7]) {
    let (mol, r, o) = reference(xyz, basis);
    for (spin, offset) in [(EomSpin::Singlet, 1), (EomSpin::Triplet, 4)] {
        let opt = EomOptions {
            state: Some(1),
            roots: 3,
            spin,
            frozen_occupied_orbitals: frozen,
            max_memory_mb: 10240,
            tolerance: 1e-10,
            ..Default::default()
        };
        let result = closed_shell_eom_ccsd(&mol, &r, &o, &opt).unwrap();
        assert_eq!(result.roots.len(), 3);
        eprintln!(
            "{basis} {spin:?} S0 = {:.12} selected = {:.12}, max|Ω| = {:.3e}",
            result.ground_state_energy, result.total_energy, result.amplitude_residual
        );
        assert!((result.ground_state_energy - target[0]).abs() < 2e-7);
        assert_eq!(
            result.total_energy,
            result.ground_state_energy + result.roots[1].excitation_energy
        );
        for (i, x) in result.roots.iter().enumerate() {
            let actual = result.ground_state_energy + x.excitation_energy;
            eprintln!(
                " {spin:?} {} {actual:.12} MRCC {:.12} residual {:.3e}",
                i + 1,
                target[i + offset],
                x.residual_norm
            );
            assert!((actual - target[i + offset]).abs() < 2e-7);
            assert!(x.residual_norm <= opt.tolerance && x.singles_weight <= 1. + 1e-12);
        }
    }
}

#[test]
fn mrcc_water() {
    check_spectrum(
        WATER,
        "sto-3g",
        1,
        [
            -75.014811118475,
            -74.56914468654,
            -74.48500490652,
            -74.424679392718,
            -74.628023611548,
            -74.524153918857,
            -74.521513727454,
        ],
    );
}

#[test]
#[ignore = "larger independent reference, run in release mode"]
fn mrcc_cc_pvdz() {
    check_spectrum(
        WATER,
        "cc-pvdz",
        1,
        [
            -76.238005045525,
            -75.941170174963,
            -75.86628612882,
            -75.843351126345,
            -75.966273081643,
            -75.88158637094,
            -75.877516671478,
        ],
    );
    check_spectrum(
        FORMALDEHYDE,
        "cc-pvdz",
        2,
        [
            // MRCC 26.1.1 with seven singlet excitations and six triplets.
            // Smaller search windows miss S2 and T3. Sort by energy
            // in each spin sector, independently confirmed with PySCF.
            -114.204204897893,
            -114.060396264224,
            -113.887363977098,
            -113.864498901682,
            -114.079084944909,
            -113.991484096879,
            -113.909212260049,
        ],
    );
}

#[test]
fn left_right_pair_and_recorded_product() {
    let (mol, r, o) = water("sto-3g");
    let hf = Reference::restricted(&mol, &r, &o).unwrap();
    for spin in [EomSpin::Singlet, EomSpin::Triplet] {
        let opt = EomOptions {
            algorithm: super::EomAlgorithm::Legacy,
            state: Some(0),
            roots: 1,
            spin,
            frozen_occupied_orbitals: 1,
            max_memory_mb: 10240,
            tolerance: 1e-10,
            ..Default::default()
        };
        let mut sol = super::driver::solve(&mol, &r, &o, &opt, &hf, false).unwrap();
        let m = &mut sol.model;
        let x = sol.right.as_ref().unwrap();
        let w = sol.result.roots[0].excitation_energy;
        let (l, err) =
            super::jacobian::left(m, sol.space, &sol.eps, x, w, sol.result.state_gap, 1e-11)
                .unwrap();
        assert!(err < 1e-9);
        assert!((dot(&l, x) - 1.).abs() < 1e-12);
        let eq = super::jacobian::Excitation::append(m, sol.space, x).unwrap();
        let mut v = eq.project(sol.space, &m.plan.data);
        axpy(&mut v, -w, x);
        assert!(dot(&v, &v).sqrt() < 1e-10);
        let mut seed = m.plan.empty();
        eq.sigma.write(&mut seed, sol.space.expand(&l, true));
        let out = m.plan.reverse(seed, None).unwrap();
        let mut back = sol.space.project(eq.r.read(&out), false);
        axpy(&mut back, -w, &l);
        assert!(dot(&back, &back).sqrt() < 1e-9);
    }
}

/// The test velocity below is in atom-major order. Tabulated slopes
/// and curvatures use 5-point energy stencils, with no Behemoth orbitals
/// or response densities entering the reference calculation.
fn directional_mrcc(xyz: &str, basis: &str, frozen: usize, d: &[f64], targets: [[f64; 2]; 3]) {
    let (mut mol, r, o) = reference(xyz, basis);
    let d = ndarray::arr1(d);
    for ((spin, state), [g0, h0]) in [
        (EomSpin::Singlet, None),
        (EomSpin::Singlet, Some(0)),
        (EomSpin::Triplet, Some(0)),
    ]
    .into_iter()
    .zip(targets)
    {
        let opt = EomOptions {
            roots: if state.is_none() { 0 } else { 1 },
            state,
            spin,
            frozen_occupied_orbitals: frozen,
            max_memory_mb: 10240,
            tolerance: 1e-10,
            ..Default::default()
        };
        let g = super::closed_shell_eom_ccsd_gradient(&mut mol, &r, &o, &opt).unwrap();
        let slope = |g: &super::EomGradient| {
            g.gradient
                .iter()
                .flatten()
                .zip(&d)
                .map(|(x, y)| x * y)
                .sum::<f64>()
        };
        let force = slope(&g);
        // The directional second derivative is obtained from gradients
        // evaluated on both sides of the reference geometry, in bohr.
        let displaced = |step: f64| {
            let mut m = mol.clone();
            for (i, &v) in d.iter().enumerate() {
                m.xyz[i / 3][i % 3] += step * v;
                m.atom[i / 3].coord = m.xyz[i / 3];
            }
            let rhf = m.hartree_fock_closed_shell(&o).unwrap();
            assert!(rhf.converged);
            slope(&super::closed_shell_eom_ccsd_gradient(&mut m, &rhf, &o, &opt).unwrap())
        };
        let h = 1e-4;
        let curv = (displaced(h) - displaced(-h)) / (2. * h);
        println!(
            "EOM-CCSD/MRCC {basis} {spin:?} {state:?} slope {force:.11} FD curvature {curv:.11}"
        );
        assert!((force - g0).abs() < 2e-6);
        assert!((curv - h0).abs() < 8e-6);
    }
}
#[test]
fn mrcc_water_derivatives() {
    directional_mrcc(
        WATER,
        "sto-3g",
        1,
        &[0.18, -0.23, 0.42, -0.15, 0.61, -0.22, -0.03, -0.38, -0.2],
        [
            [-0.09129941219556927, 0.8174075828056477],
            [-0.5134624197234119, 0.665382388594556],
            [-0.47688216877696094, 0.8074801664187597],
        ],
    );
}

#[test]
#[ignore = "spherical cc-pVDZ curvature reference, run in release mode"]
fn mrcc_water_vdz_derivatives() {
    directional_mrcc(
        WATER,
        "cc-pvdz",
        1,
        &[0.18, -0.23, 0.42, -0.15, 0.61, -0.22, -0.03, -0.38, -0.2],
        [
            [0.007291073889822048, 0.6582452974789197],
            [-0.1432710123027271, 0.547268732783887],
            [-0.15125745969592053, 0.5565805811297903],
        ],
    );
}

#[test]
#[ignore = "larger cc-pVDZ curvature reference, run in release mode"]
fn mrcc_formaldehyde_vdz_derivatives() {
    directional_mrcc(
        FORMALDEHYDE,
        "cc-pvdz",
        2,
        &[
            0.11, -0.1, -0.4, -0.07, 0.12, 0.48, 0.14, 0.08, -0.11, -0.18, -0.1, 0.03,
        ],
        [
            [0.0070316398073089195, 0.6595031219407903],
            [-0.11886846983304937, 0.679553369493575],
            [-0.11457866177858969, 0.6883127405985676],
        ],
    );
}

/// Compare every Cartesian component with a four-point stencil of
/// independently solved energies, refitting the Coulomb metric at each
/// displacement. Include a higher triplet and the ground state.
#[test]
#[ignore = "108 displaced density-fitted EOM energies. Run in release mode"]
fn ri_all_cartesian_gradients() {
    check_cartesian_gradients(Some("cc-pvdz-rifit"))
}

#[test]
#[ignore = "108 displaced EOM energies. Run in release mode"]
fn all_cartesian_gradients() {
    check_cartesian_gradients(None)
}

/// At this nonsymmetric geometry all requested roots are isolated.
fn check_cartesian_gradients(aux: Option<&str>) {
    let (mol, r, o) = water("sto-3g");
    let step = 1.0e-4;
    for (spin, state, frozen) in [
        (EomSpin::Singlet, None, 0),
        (EomSpin::Singlet, Some(0), 1),
        (EomSpin::Triplet, Some(1), 1),
    ] {
        let opt = EomOptions {
            auxiliary_basis: aux.map(str::to_owned),
            roots: if state.is_none() { 0 } else { 3 },
            state,
            spin,
            frozen_occupied_orbitals: frozen,
            tolerance: 1e-11,
            ..Default::default()
        };
        let g = super::closed_shell_eom_ccsd_gradient(&mut mol.clone(), &r, &o, &opt).unwrap();
        let mut ge = 0.0_f64;
        for (k, v) in g.gradient.iter().flatten().enumerate() {
            let energy = |t: f64| {
                let mut m = mol.clone();
                m.xyz[k / 3][k % 3] += step * t;
                m.atom[k / 3].coord = m.xyz[k / 3];
                let rhf = m.hartree_fock_closed_shell(&o).unwrap();
                assert!(rhf.converged);
                closed_shell_eom_ccsd(&m, &rhf, &o, &opt)
                    .unwrap()
                    .total_energy
            };
            let fd = (8. * (energy(1.) - energy(-1.)) - (energy(2.) - energy(-2.))) / (12. * step);
            ge = ge.max((fd - v).abs());
        }
        println!("EOM-CCSD {spin:?} {state:?} frozen={frozen} max gradient {ge:.3e}");
        assert!(ge < 5e-7, "{ge:.3e}");
    }
}

/// The ground CCSD Z-vector, both shifted eigenvector equations and the
/// complete derivative of the triples denominator enter the same gradient.
/// A mixed internal displacement exercises occupied and virtual rotations.
#[test]
fn star_gradient() {
    let (mol, r, o) = water("sto-3g");
    let d = [0.18, -0.23, 0.42, -0.15, 0.61, -0.22, -0.03, -0.38, -0.2];
    let h = 2e-4;
    for spin in [EomSpin::Singlet, EomSpin::Triplet] {
        let opt = EomOptions {
            state: Some(0),
            roots: 1,
            spin,
            perturbative_triples: true,
            frozen_occupied_orbitals: 1,
            tolerance: 1e-10,
            ..Default::default()
        };
        let g = super::closed_shell_eom_ccsd_gradient(&mut mol.clone(), &r, &o, &opt).unwrap();
        let grad: f64 = g.gradient.iter().flatten().zip(d).map(|(x, y)| x * y).sum();
        let energy = |t: f64| {
            let mut m = mol.clone();
            for k in 0..d.len() {
                m.xyz[k / 3][k % 3] += t * d[k];
                m.atom[k / 3].coord = m.xyz[k / 3];
            }
            let hf = m.hartree_fock_closed_shell(&o).unwrap();
            closed_shell_eom_ccsd(&m, &hf, &o, &opt)
                .unwrap()
                .total_energy
        };
        let fd = (energy(h) - energy(-h)) / (2. * h);
        let de = g.energy.roots[0].triples_correction.unwrap();
        eprintln!(
            "EOM-CCSD* {spin:?} Δ={de:.12} E={:.12} g={grad:.11} FD={fd:.11} error={:.2e}",
            g.energy.total_energy,
            grad - fd
        );
        assert!(de.abs() > 1e-6);
        assert!((grad - fd).abs() < 2e-7);
    }
}

/// A full four-virtual panel costs almost 79 MB at the test geometry.
/// The asymptotic working set must fit well before any data allocation.
/// The bound permits different contraction orders but rules out the
/// earlier large sequence of T-dependent all-virtual intermediates.
#[test]
fn formaldehyde_memory_plan_without_allocations() {
    for o in [6, 8] {
        let v = 56;
        let model = Model::record(o, v);
        let s = Space {
            o,
            v,
            spin: EomSpin::Singlet,
        };
        let peak = 4 * model.elements as u128 + super::star::workspace(s, true);
        assert!(8 * peak < 12_000_000_000);
        assert_eq!(model.plan.elements(), 0);
    }
}

/// Check the exact adjoint of packing (ac|bd) in the two different
/// index groupings. General nonsymmetric weights expose missing diagonal
/// factors. The large case exercises the parallel kernels.
#[test]
fn packed_virtual_integral_adjoint() {
    use super::{packed::Virtuals, tensor::Builder};
    use ndarray::Array2;
    for v in [1, 2, 5, 24] {
        let o = 2;
        let mut b = Builder::new(o, v);
        let p = Virtuals::record(&mut b);
        let n = (o + v) * (o + v + 1) / 2;
        let g = Array2::from_shape_fn((n, n), |(i, j)| {
            ((i.min(j) * 3 + i.max(j) * 79) as f64).sin()
        });
        p.write(&mut b.plan.data, &g);
        let w = b
            .sizes
            .iter()
            .enumerate()
            .map(|(i, &s)| {
                (0..s)
                    .map(|k| ((41 * i + 17 * k) as f64).cos())
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        let mut dg = Array2::zeros((n, n));
        p.pullback(&w, &mut dg);
        let lhs = b
            .plan
            .data
            .iter()
            .zip(&w)
            .map(|(x, y)| dot(x, y))
            .sum::<f64>();
        let rhs = dot(g.as_slice().unwrap(), dg.as_slice().unwrap());
        assert!(
            (lhs - rhs).abs() < 1e-10 * (1. + lhs.abs()),
            "v={v} {lhs} {rhs}"
        );
        assert_eq!(dg, dg.t());
    }
}

/// Verify each transformation and its additive transpose with unrelated
/// right and left inputs. Include large panels and singleton pair sectors.
#[test]
fn pair_maps_are_adjoint() {
    use crate::correlation::cc2::plan::PairMap;
    let check = |map: PairMap, n: usize| {
        let x = (0..n).map(|i| (0.33 * i as f64).cos()).collect::<Vec<_>>();
        let w = (0..map.output(n))
            .map(|i| (0.51 * i as f64).sin())
            .collect::<Vec<_>>();
        let (mut y, mut dx) = (vec![], vec![]);
        for _ in 0..2 {
            map.apply(&mut y, &x, false);
            map.apply(&mut dx, &w, true);
        }
        assert_eq!(y.len(), w.len());
        assert_eq!(dx.len(), x.len());
        assert!((dot(&w, &y) - dot(&x, &dx)).abs() < 2e-9, "{map:?}");
    };
    for n in [1, 2, 7, 26] {
        let holes = 9;
        check(PairMap::Shear { n, holes }, n * (n + 1) / 2 * n * holes);
        for odd in [false, true] {
            let pairs = n * (n + 1 - 2 * usize::from(odd)) / 2;
            if pairs == 0 {
                continue;
            }
            for expand in [true, false] {
                check(
                    PairMap::Parity { n, odd, expand },
                    220 * if expand { pairs } else { n * n },
                );
            }
        }
    }
}

/// Exact trans-glyoxal/aug-cc-pVDZ dimensions from the failed S1 job.
/// Exercise both admission paths, without allocating even one orbital
/// tensor. Both memory estimates cover analytical gradients.
#[test]
fn trans_glyoxal_memory_plan_without_allocations() {
    let s = Space {
        o: 11,
        v: 95,
        spin: EomSpin::Singlet,
    };
    let packed = crate::numeric::memory::packed_eri_bytes(110).unwrap() as u128;
    for compact in [false, true] {
        let mut m = Model::build(s.o, s.v, compact.then_some(s.spin));
        if compact {
            m.schedule = Some(super::compact::Schedule::new(
                &mut m,
                super::compact::Task::ExcitedDerivative,
            ));
            assert!(m.inputs.eri[15].is_none());
            assert_eq!(m.sizes.len(), m.plan.ops.len());
        }
        let energy = 8 * super::driver::workspace(s, 3, &m, 110, None) + packed;
        let gradient = 8 * super::derivatives::workspace(s, &m, 110, 118) + packed;
        eprintln!("glyoxal compact={compact} energy={energy} gradient={gradient} bytes excluding small reference arrays");
        assert_eq!(m.plan.elements(), 0);
        if compact {
            assert!(energy < 11_000_000_000);
            assert!(gradient < 14_000_000_000);
        } else {
            assert!(energy > 26_000_000_000);
            assert!(gradient > 47_000_000_000);
        }
    }
}

/// Compare every tensor component on a nonstationary, nonsymmetric
/// water geometry, including the relaxed density. This also probes
/// the alternate shear order used by the legacy solver when o > v.
#[test]
fn compact_and_legacy_surfaces_agree() {
    use super::{closed_shell_eom_ccsd_gradient, EomAlgorithm};
    let (mol, r, o) = water("sto-3g");
    for (spin, state, frozen) in [
        (EomSpin::Singlet, None, 1),
        (EomSpin::Singlet, Some(0), 1),
        (EomSpin::Triplet, Some(0), 1),
        (EomSpin::Singlet, Some(0), 0),
        (EomSpin::Triplet, Some(0), 0),
    ] {
        let run = |algorithm| {
            let opt = EomOptions {
                algorithm,
                spin,
                state,
                roots: usize::from(state.is_some()),
                frozen_occupied_orbitals: frozen,
                tolerance: 1e-10,
                ..Default::default()
            };
            closed_shell_eom_ccsd_gradient(&mut mol.clone(), &r, &o, &opt).unwrap()
        };
        let x = run(EomAlgorithm::Legacy);
        let y = run(EomAlgorithm::Compact);
        let de = (x.energy.total_energy - y.energy.total_energy).abs();
        let dg = x
            .gradient
            .iter()
            .flatten()
            .zip(y.gradient.iter().flatten())
            .map(|(x, y)| (x - y).abs())
            .fold(0., f64::max);
        let max = |a: &ndarray::Array2<f64>| a.iter().map(|x| x.abs()).fold(0., f64::max);
        let dd = max(&(&x.relaxed_density - &y.relaxed_density));
        eprintln!(
            "{spin:?} {state:?} frozen={frozen} max differences E={de:.3e} g={dg:.3e} D={dd:.3e}"
        );
        assert!(de < 1e-11 && dg < 1e-9 && dd < 1e-9);
    }
}

/// A two-electron singlet has no occupied spin triples. Its CCSD* total
/// gradient and energy must coincide with the parent for both spins.
#[test]
fn two_electrons_have_no_triples() {
    let (mol, r, o) = reference(
        "2
hydrogen
H 0 0 0
H 0 0 0.74
",
        "sto-3g",
    );
    for spin in [EomSpin::Singlet, EomSpin::Triplet] {
        let mut opt = EomOptions {
            state: Some(0),
            spin,
            tolerance: 1e-10,
            ..Default::default()
        };
        let bare = super::closed_shell_eom_ccsd_gradient(&mut mol.clone(), &r, &o, &opt).unwrap();
        opt.perturbative_triples = true;
        let star = super::closed_shell_eom_ccsd_gradient(&mut mol.clone(), &r, &o, &opt).unwrap();
        assert_eq!(star.energy.roots[0].triples_correction, Some(0.));
        assert!((bare.energy.total_energy - star.energy.total_energy).abs() < 1e-12);
        assert!(bare
            .gradient
            .iter()
            .flatten()
            .zip(star.gradient.iter().flatten())
            .all(|(x, y)| (x - y).abs() < 1e-10));
    }
}

/// A low memory cap and an unresolved state must be rejected before
/// the eigenvector response is attempted. A rejected calculation may
/// not silently return the CCSD ground state.
#[test]
fn invalid_response_requests_are_rejected() {
    let (mol, r, o) = water("sto-3g");
    let low = EomOptions {
        state: Some(0),
        max_memory_mb: 1,
        ..Default::default()
    };
    let bad_root = EomOptions {
        state: Some(1),
        ..Default::default()
    };
    let too_many = EomOptions {
        roots: 11,
        ..Default::default()
    };
    let all_frozen = EomOptions {
        frozen_occupied_orbitals: 5,
        ..Default::default()
    };
    let no_convergence = EomOptions {
        max_iterations: 1,
        ..Default::default()
    };
    for opt in [low, bad_root, too_many, all_frozen, no_convergence] {
        assert!(
            closed_shell_eom_ccsd(&mol, &r, &o, &opt).is_err(),
            "{opt:?}"
        );
    }
    let s = Space {
        o: 4,
        v: 2,
        spin: EomSpin::Singlet,
    };
    let msg = super::jacobian::left(&Model::record(4, 2), s, &[], &[], 0.1, Some(1e-9), 1e-10)
        .unwrap_err();
    assert!(msg.to_string().contains("isolated state"));
}

/// All components of the relaxed EOM-CCSD* nuclear gradients. The
/// total-energy stencil uses entirely new molecular orbitals, right
/// and left vectors and triples denominators at every geometry.
#[test]
#[ignore = "36 displaced EOM-CCSD* energies, use release mode"]
fn star_cartesian_gradients() {
    let (mol, r, o) = water("sto-3g");
    for (spin, state, frozen) in [(EomSpin::Singlet, 0, 1), (EomSpin::Triplet, 1, 0)] {
        let opt = EomOptions {
            state: Some(state),
            roots: state + 1,
            spin,
            tolerance: 1e-11,
            frozen_occupied_orbitals: frozen,
            perturbative_triples: true,
            root_following: Some(
                crate::hamiltonian::tddft::root_following::RootFollowing::shared(),
            ),
            ..Default::default()
        };
        let star = super::closed_shell_eom_ccsd_gradient(&mut mol.clone(), &r, &o, &opt).unwrap();
        let delta = 1e-4;
        let mut error = 0f64;
        for (i, &g) in star.gradient.iter().flatten().enumerate() {
            let energy = |h: f64| {
                let mut m = mol.clone();
                m.xyz[i / 3][i % 3] += h;
                m.atom[i / 3].coord = m.xyz[i / 3];
                let r = m.hartree_fock_closed_shell(&o).unwrap();
                let e = closed_shell_eom_ccsd(&m, &r, &o, &opt).unwrap();
                assert_eq!(e.state, Some(state));
                e.total_energy
            };
            let fd = (energy(delta) - energy(-delta)) / (2. * delta);
            error = error.max((g - fd).abs());
        }
        eprintln!(
            "EOM-CCSD* {spin:?} root {} frozen={frozen} Cartesian error {error:.4e}",
            state + 1
        );
        assert!(error < 3e-7);
    }
}

/// Independent published EOM-EE-CCSD* force components, in Eh/bohr
/// for bond lengths and Eh/radian for a single O-C-H angle. See Zhao
/// and Matthews, DOI 10.1021/acs.jctc.4c00752, Tables S1 and S2. Coordinates
/// converted from the CC3 geometry (bohr) in the supplementary data
/// of Loos et al., DOI 10.1021/acs.jctc.8b01205.s001. Vary one C-H
/// bond at a time. Varying both would introduce a factor of two.
#[test]
#[ignore = "independent aug-cc-pVDZ gradient, use release mode"]
fn zhao_matthews_formaldehyde_gradient() {
    let (mut mol, r, o) = reference(
        "4
planar formaldehyde in angstrom
C 0 0 -0.602985080828
O 0 0 0.605393985452
H 0 0.934673129076 -1.182174761140
H 0 -0.934673129076 -1.182174761140
",
        "aug-cc-pvdz",
    );
    // Independent symmetry labels at this geometry identify the first
    // A2 and first excited A1 as roots 1 and 4 in C1 energy order.
    for (state, table, expected) in [
        (0, "S2", [-0.1451971305, -0.0070565848, 0.0041958678]),
        (3, "S1", [0.0019829533, -0.0184671846, 0.0212501446]),
    ] {
        let opt = EomOptions {
            state: Some(state),
            roots: state + 1,
            spin: EomSpin::Singlet,
            tolerance: 1e-10,
            frozen_occupied_orbitals: 2,
            perturbative_triples: true,
            max_memory_mb: 10240,
            ..Default::default()
        };
        let result = super::closed_shell_eom_ccsd_gradient(&mut mol, &r, &o, &opt).unwrap();
        let g = result.gradient;
        let (y, z) = (mol.xyz[2][1], mol.xyz[2][2] - mol.xyz[0][2]);
        let bond = (y * g[2][1] + z * g[2][2]) / y.hypot(z);
        let angle = z * g[2][1] - y * g[2][2];
        eprintln!(
            "EOM-CCSD* Zhao Table {table} CO={:.10} CH={bond:.10} OCH={angle:.10}",
            g[1][2]
        );
        assert!((g[1][2] - expected[0]).abs() < 4e-7);
        assert!((bond - expected[1]).abs() < 2e-7);
        assert!((angle - expected[2]).abs() < 2e-7);
        assert!(g.iter().all(|atom| atom[0].abs() < 1e-9));
        assert!((g[2][1] + g[3][1]).abs() < 1e-9 && (g[2][2] - g[3][2]).abs() < 1e-9);
    }
}

/// Cross-check the public gradient stencil with total energies on a
/// mixed nuclear displacement. Both a diagonal and a cross term enter.
/// Use the same frozen space at every point in each spin channel.
#[test]
fn fd_hessian_matches_energy_curvature() {
    use super::closed_shell_eom_ccsd_fd_hessian;
    let (mol, _, hf) = water("sto-3g");
    let original = mol.xyz.clone();
    let step = 0.0025;
    for (spin, fit) in [
        (EomSpin::Singlet, None),
        (EomSpin::Triplet, Some("cc-pvdz-rifit".to_owned())),
    ] {
        let opt = EomOptions {
            roots: 2,
            state: Some(0),
            spin,
            frozen_occupied_orbitals: 1,
            auxiliary_basis: fit,
            tolerance: 1e-11,
            ..Default::default()
        };
        for bad in [0.0, -0.01, f64::NAN] {
            assert!(closed_shell_eom_ccsd_fd_hessian(&mol, &hf, &opt, bad).is_err());
        }
        let h = closed_shell_eom_ccsd_fd_hessian(&mol, &hf, &opt, step).unwrap();
        assert_eq!(h.dim(), (9, 9));
        assert_eq!(h, h.t());
        assert_eq!(mol.xyz, original);
        let energy = |offset: f64| {
            let mut m = mol.clone();
            m.xyz[0][2] += offset * 0.6;
            m.xyz[1][1] -= offset * 0.8;
            m.atom[0].coord = m.xyz[0];
            m.atom[1].coord = m.xyz[1];
            let r = m.hartree_fock_closed_shell(&hf).unwrap();
            assert!(r.converged);
            closed_shell_eom_ccsd(&m, &r, &hf, &opt)
                .unwrap()
                .total_energy
        };
        let observed = 0.36 * h[(2, 2)] + 0.64 * h[(4, 4)] - 0.96 * h[(2, 4)];
        let expected = (energy(step) - 2.0 * energy(0.0) + energy(-step)) / step.powi(2);
        assert!(expected.abs() > 0.001, "degenerate test displacement");
        assert!(
            (observed - expected).abs() < 3e-5,
            "{spin:?} finite-difference Hessian {observed}, energy curvature {expected}"
        );
    }
}
