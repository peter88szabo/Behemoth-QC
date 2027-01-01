//! Independent conventional and fitted vertical energies in hartree.
//! No external program is invoked by these regressions.
use super::*;
use crate::hamiltonian::hartree_fock::{RhfBasisRepresentation, RhfOptions, RhfResult};
use crate::molecule::Molecule;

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
const MODELS: [Adc2Scaling; 3] = [Adc2Scaling::Standard, Adc2Scaling::Scs, Adc2Scaling::Sos];

/// Build spin-specific options with the O 1s orbital frozen. The
/// @adc2 input uses one-based labels whereas this API is zero-based.
fn options(scaling: Adc2Scaling, ri: bool, spin: Adc2Spin, state: Option<usize>) -> Adc2Options {
    Adc2Options {
        scaling,
        response: Adc2ResponseOptions {
            roots: 3,
            spin,
            state,
            frozen_occupied_orbitals: 1,
            auxiliary_basis: ri.then(|| "cc-pvdz-rifit".into()),
            tolerance: 1e-10,
            ..Default::default()
        },
    }
}

/// Conventional ADC(2) reference from PySCF 2.12.1 EE-ADC(2). UADC on
/// the same restricted orbitals provides both singlet and triplet roots.
/// RI energies from MRCC 26.1.1 with dfbasis_scf=none, dfbasis_cor=cc-pVDZ-RI.
/// Columns are ground total, S1 to S3, T1 to T3 (excitations).
/// Both references use the exact bohr coordinates produced by the XYZ
/// reader (1.8897259886 bohr per angstrom). This matters at 1e-9 Eh.
#[test]
fn independent_water_spectra() {
    let (mol, hf, o) = water("cc-pvdz");
    for (ri, scaling, target) in [
        (
            false,
            Adc2Scaling::Standard,
            [
                -76.228431518917,
                0.293333507964,
                0.368303658926,
                0.390445350967,
                0.268000718722,
                0.353141001344,
                0.357246562329,
            ],
        ),
        (
            true,
            Adc2Scaling::Standard,
            [
                -76.228416062209,
                0.292694170719,
                0.368014139636,
                0.390078405098,
                0.267787436929,
                0.353018098542,
                0.357036327711,
            ],
        ),
        (
            true,
            Adc2Scaling::Scs,
            [
                -76.224787476276,
                0.296582274503,
                0.371540666093,
                0.394230937767,
                0.272519336849,
                0.357429138711,
                0.361634334681,
            ],
        ),
        (
            true,
            Adc2Scaling::Sos,
            [
                -76.222973183304,
                0.298516055244,
                0.373278084550,
                0.396289615728,
                0.274880251523,
                0.359620696181,
                0.363883652693,
            ],
        ),
    ] {
        for (spin, offset) in [(Adc2Spin::Singlet, 1), (Adc2Spin::Triplet, 4)] {
            let opt = options(scaling, ri, spin, Some(0));
            let result = closed_shell_adc2(&mol, &hf, &o, &opt).unwrap();
            let delta = (result.ground_state_energy - target[0]).abs();
            let largest = result
                .roots
                .iter()
                .enumerate()
                .map(|(i, r)| (r.excitation_energy - target[i + offset]).abs())
                .fold(0., f64::max);
            println!("water {ri} {scaling:?} {spin:?} E0 {:.12} error {delta:.3e} max excitation error {largest:.3e} Eh",result.ground_state_energy);
            assert_eq!(result.iterations, 0);
            assert_eq!(result.fitting_rank.is_some(), ri);
            assert_eq!(result.roots.len(), 3);
            assert!(result
                .roots
                .iter()
                .all(|r| r.residual_norm <= opt.response.tolerance));
            assert!(delta < 5e-9 && largest < 5e-9, "{result:?}");
        }
    }
}

/// Independent five-point differences of *total* energies along d.
/// Conventional PySCF UADC on RHF orbitals uses h=0.003 bohr. Fitted
/// MRCC with symm=off uses h=0.006 bohr. Geometries are matched in bohr.
/// Each entry is [slope, curvature] for ground, singlet 1 and triplet 1.
/// Tolerances allow for the rounding of the 12-place printed energies.
#[test]
fn independent_water_nuclear_response() {
    let targets = [
        (
            false,
            Adc2Scaling::Standard,
            [
                [0.007476965185, 0.660164853285],
                [-0.140392159024, 0.566018305411],
                [-0.150101771698, 0.566473335400],
            ],
        ),
        (
            true,
            Adc2Scaling::Standard,
            [
                [0.007483317861, 0.660159306282],
                [-0.139880651971, 0.566694967791],
                [-0.149984109666, 0.566598865209],
            ],
        ),
        (
            true,
            Adc2Scaling::Scs,
            [
                [0.005810586806, 0.657936227573],
                [-0.141657801861, 0.555697467696],
                [-0.151455453778, 0.558191107229],
            ],
        ),
        (
            true,
            Adc2Scaling::Sos,
            [
                [0.004974221346, 0.656824636787],
                [-0.142597495292, 0.549967090667],
                [-0.152229129889, 0.553840111419],
            ],
        ),
    ];
    let (mut mol, hf, o) = water("cc-pvdz");
    let d = ndarray::arr1(&[0.18, -0.23, 0.42, -0.15, 0.61, -0.22, -0.03, -0.38, -0.2]);
    for (ri, scaling, reference) in targets {
        for ((spin, state), [gx, hxx]) in [
            (Adc2Spin::Singlet, None),
            (Adc2Spin::Singlet, Some(0)),
            (Adc2Spin::Triplet, Some(0)),
        ]
        .into_iter()
        .zip(reference)
        {
            let mut opt = options(scaling, ri, spin, state);
            if state.is_none() {
                opt.response.roots = 0;
            }
            let g = closed_shell_adc2_gradient(&mut mol, &hf, &o, &opt).unwrap();
            let h = closed_shell_adc2_hessian(&mut mol, &hf, &o, &opt).unwrap();
            let g1 = g
                .gradient
                .iter()
                .flatten()
                .zip(&d)
                .map(|(x, y)| x * y)
                .sum::<f64>();
            let h2 = d.dot(&h.hessian.dot(&d));
            let delta = g
                .gradient
                .iter()
                .flatten()
                .zip(h.gradient.gradient.iter().flatten())
                .map(|(x, y)| (x - y).abs())
                .fold(0., f64::max);
            println!("direction RI={ri} {scaling:?} {spin:?} {state:?} slope {g1:.11} ({:.2e}) curvature {h2:.11} ({:.2e}) ASR {:.2e} adjoint {:.2e} Z {:.2e} CPHF {:.2e} tangent {:.2e}",g1-gx,h2-hxx,h.translation_residual,g.adjoint_residual,g.z_residual,h.cphf_residual,h.tangent_residual);
            assert!((g1 - gx).abs() < 1e-7 && (h2 - hxx).abs() < 1e-6);
            assert!(delta < 2e-8 && h.translation_residual < 1e-7);
            assert!(h.dipole_derivatives.iter().all(|v| v.is_finite()));
            if !ri {
                // Independent mixed energy differences with PySCF EE-ADC(2).
                // The nuclei are displaced in the nuclear direction d,
                // using h_R = 0.006 bohr and h_F = 0.0007 au. Each field
                // point uses a new RHF determinant. The minus sign in
                // d(mu)/dR = -d²E/(dR dF) includes the nuclear term.
                let reference = match (spin, state) {
                    (_, None) => [-0.212204830545, 0.157511428286, -0.164531842589],
                    (Adc2Spin::Singlet, Some(0)) => {
                        [0.005589957092, -1.466989918889, -0.364657679549]
                    }
                    (Adc2Spin::Triplet, Some(0)) => {
                        [0.000237880074, -1.420066512611, -0.326959713296]
                    }
                    _ => unreachable!(),
                };
                let slope = d.dot(&h.dipole_derivatives);
                let error = slope
                    .iter()
                    .zip(reference)
                    .map(|(x, y)| (x - y).abs())
                    .fold(0., f64::max);
                println!(
                    "ADC(2) mixed field {spin:?} {state:?} slope {slope} max error {error:.3e}"
                );
                assert!(error < 3e-5, "mixed energy derivative error {error:.3e} au");
            }
        }
    }
}

/// Every column of the unprojected Hessian and dipole response is
/// checked using independent nuclear displacements. Use a higher
/// triplet as well as a singlet and all-electron ground states.
#[test]
#[ignore = "648 displaced gradients covering the six ADC(2) models. Run in release mode"]
fn all_cartesian_and_field_derivatives() {
    use crate::hamiltonian::tddft::root_following::RootFollowing;
    use crate::properties::dipolemoment::ab_initio_dipole_moment;
    let (mol, r, o) = water("sto-3g");
    let step = 1.0e-4;
    for scaling in MODELS {
        for ri in [false, true] {
            for (spin, state, frozen) in [
                (Adc2Spin::Singlet, None, 0),
                (Adc2Spin::Singlet, Some(0), 1),
                (Adc2Spin::Triplet, Some(1), 1),
            ] {
                let mut opt = options(scaling, ri, spin, state);
                opt.response.roots = if state.is_none() { 0 } else { 3 };
                opt.response.frozen_occupied_orbitals = frozen;
                opt.response.root_following = state.map(|_| RootFollowing::shared());
                opt.response.tolerance = 1e-11;
                let h = super::closed_shell_adc2_hessian(&mut mol.clone(), &r, &o, &opt).unwrap();
                let (mut ge, mut he, mut de) = (0.0_f64, 0.0_f64, 0.0_f64);
                let (mut coarse, mut fine) = (0.0_f64, 0.0_f64);
                for k in 0..mol.atom.len() * 3 {
                    let displaced = |s: f64| {
                        let mut m = mol.clone();
                        m.xyz[k / 3][k % 3] += step * s;
                        m.atom[k / 3].coord = m.xyz[k / 3];
                        let rhf = m.hartree_fock_closed_shell(&o).unwrap();
                        let g = super::closed_shell_adc2_gradient(&mut m, &rhf, &o, &opt).unwrap();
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
                    let diff =
                        |a: f64, b: f64, c: f64, d: f64| (8. * (a - b) - (c - d)) / (12. * step);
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
                println!("ADC(2) dipole differences (2h, h, extrapolated) {coarse:.4e} {fine:.4e} {de:.4e}");
                println!("ADC(2) Cartesian {scaling:?} RI={ri} {spin:?} {state:?} frozen={frozen} max gradient {ge:.3e} Hessian {he:.3e} dipole {de:.3e}");
                assert!(
                    ge < 5e-7 && he < 3e-6 && de < 3e-6,
                    "{ge:.3e} {he:.3e} {de:.3e}"
                );
            }
        }
    }
}

/// A second independent molecule checks four roots in each spin
/// channel with C and O 1s frozen. The conventional values use
/// PySCF EE-ADC(2) on restricted orbitals as above. Fitted values
/// use MRCC with the same cc-pVDZ correlation auxiliary basis.
#[test]
#[ignore = "eight cc-pVDZ response spectra, run in release mode"]
fn independent_formaldehyde_spectra() {
    let (mol, hf, o) = reference(
        "4
H2CO
C  0.0000  0.0000  0.0000
O  0.0000  0.0000  1.2140
H  0.9410  0.1860 -0.5600
H -0.9270  0.1630 -0.5670
",
        "cc-pvdz",
    );
    let targets = [
        [
            -114.188501067406,
            0.142840559573,
            0.290085500391,
            0.337625580082,
            0.354375881080,
            0.121889520781,
            0.219642957658,
            0.272943494867,
            0.305835705477,
        ],
        [
            -114.183520075639,
            0.145930860462,
            0.304862693633,
            0.340202406122,
            0.362241672179,
            0.127304804841,
            0.216395874270,
            0.287635175294,
            0.311311854477,
        ],
        [
            -114.181029579765,
            0.147451573912,
            0.312242381910,
            0.341448071460,
            0.365131794573,
            0.129997794894,
            0.214627913785,
            0.294951992031,
            0.314041662205,
        ],
    ];
    let conventional = [
        -114.188491608980,
        0.142962135940,
        0.290227600558,
        0.337682378230,
        0.354495534116,
        0.121956176042,
        0.219682995139,
        0.273078656074,
        0.305876942031,
    ];
    let fitted = MODELS.into_iter().zip(targets).map(|(s, t)| (true, s, t));
    for (ri, scaling, target) in
        std::iter::once((false, Adc2Scaling::Standard, conventional)).chain(fitted)
    {
        for (spin, start) in [(Adc2Spin::Singlet, 1), (Adc2Spin::Triplet, 5)] {
            let mut opt = options(scaling, ri, spin, Some(1));
            opt.response.roots = 4;
            opt.response.frozen_occupied_orbitals = 2;
            let en = closed_shell_adc2(&mol, &hf, &o, &opt).unwrap();
            let de = (en.ground_state_energy - target[0]).abs();
            let dw = en
                .roots
                .iter()
                .enumerate()
                .map(|(i, r)| (r.excitation_energy - target[start + i]).abs())
                .fold(0., f64::max);
            println!(
                "H2CO RI={ri} {scaling:?} {spin:?} E0 error {de:.3e} max excitation error {dw:.3e} Eh"
            );
            assert!(dw < 1e-8 && de < 1e-8 && en.roots.len() == 4);
        }
    }
}

/// One occupied and one virtual orbital exercise the singleton CIS
/// projection. The same-spin doubles space is empty. In particular
/// this channel must still give a well-defined triplet.
#[test]
fn minimal_pair_and_surface_guards() {
    let (mut mol, r, o) = reference(
        "2
H2
H 0 0 -0.37
H 0 0 0.37
",
        "sto-3g",
    );
    for spin in [Adc2Spin::Singlet, Adc2Spin::Triplet] {
        let mut opt = options(Adc2Scaling::Standard, false, spin, Some(0));
        opt.response.frozen_occupied_orbitals = 0;
        opt.response.roots = 1;
        let h = closed_shell_adc2_hessian(&mut mol, &r, &o, &opt).unwrap();
        assert_eq!(h.gradient.energy.state, Some(0));
        // The H2 triplet can be repulsive. Compare the curvature with
        // the change of force instead of assuming a restoring mode.
        let step = 1e-4;
        let displaced = |dz: f64| {
            let mut m = mol.clone();
            m.xyz[0][2] += dz;
            m.atom[0].coord = m.xyz[0];
            let hf = m.hartree_fock_closed_shell(&o).unwrap();
            closed_shell_adc2_gradient(&mut m, &hf, &o, &opt)
                .unwrap()
                .gradient[0][2]
        };
        let curvature = (displaced(step) - displaced(-step)) / (2. * step);
        assert!((h.hessian[(2, 2)] - curvature).abs() < 1e-6);
        assert!(h.translation_residual < 1e-8);
        assert!(h.dipole_derivatives.iter().all(|z| z.abs() < 1e-8));
        opt.response.roots = 2;
        assert!(closed_shell_adc2(&mol, &r, &o, &opt).is_err());
    }
    let (mut m, r, o) = water("cc-pvdz");
    let mut opt = options(Adc2Scaling::Sos, true, Adc2Spin::Singlet, Some(0));
    opt.response.max_memory_mb = 1;
    let err = closed_shell_adc2_hessian(&mut m, &r, &o, &opt).unwrap_err();
    assert!(err.to_string().contains("storage estimate"), "{err}");
    opt.response.max_memory_mb = 1024;
    opt.response.max_iterations = 1;
    assert!(closed_shell_adc2(&m, &r, &o, &opt).is_err());
    opt.response.max_iterations = 80;
    opt.response.state = Some(3);
    assert!(closed_shell_adc2(&m, &r, &o, &opt).is_err());
}

/// A spectrum requested together with the ground derivative must use
/// MP2 for both the gradient and the Hessian. This also stresses
/// truncation of the excited-state graph before its response solve.
#[test]
fn ground_derivatives_do_not_depend_on_the_spectrum() {
    let (mut mol, r, o) = water("sto-3g");
    for ri in [false, true] {
        let mut opt = options(Adc2Scaling::Scs, ri, Adc2Spin::Triplet, None);
        let h = closed_shell_adc2_hessian(&mut mol, &r, &o, &opt).unwrap();
        assert_eq!(h.gradient.energy.roots.len(), 3);
        opt.response.roots = 0;
        let g = closed_shell_adc2_hessian(&mut mol, &r, &o, &opt).unwrap();
        assert!(g.gradient.energy.roots.is_empty());
        assert!((h.gradient.energy.total_energy - g.gradient.energy.total_energy).abs() < 1e-12);
        assert!((&g.hessian - &h.hessian).iter().all(|d| d.abs() < 1e-10));
        assert!((&g.dipole_derivatives - &h.dipole_derivatives)
            .iter()
            .all(|d| d.abs() < 1e-10));
    }
}

/// The helium 2p manifold lies across the upper boundary of a two-root
/// window. Its distinct components may be printed in a spectrum. They
/// have no unique scalar Hessian, regardless of the eigensolver basis.
#[test]
fn helium_degenerate_boundary_is_not_a_scalar_surface() {
    let (mut mol, hf, o) = reference(
        "1
He
He 0 0 0
",
        "cc-pvdz",
    );
    let mut opt = options(Adc2Scaling::Standard, false, Adc2Spin::Singlet, Some(1));
    opt.response.frozen_occupied_orbitals = 0;
    opt.response.roots = 2;
    let e = closed_shell_adc2(&mol, &hf, &o, &opt).unwrap();
    assert_eq!(e.roots.len(), 2);
    assert!(e.state_gap.unwrap() < 1e-10);
    let error = closed_shell_adc2_hessian(&mut mol, &hf, &o, &opt).unwrap_err();
    assert!(error.to_string().contains("isolated root"), "{error}");
}
