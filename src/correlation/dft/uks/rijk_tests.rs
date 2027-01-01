//! Stationary molecular UKS RI-JK gradient regressions.
use super::gradient::prepare_gga_gradient;
use super::*;
use crate::correlation::dft::functionals::{GgaFunctional, Pbe};
use crate::correlation::dft::rks::{DftTwoElectronMode, RksOptions};
use crate::correlation::dft::{GridPruning, MolecularGridOptions};
use crate::correlation::rijk::RiJkOptions;
use crate::hamiltonian::hartree_fock::{RhfBasisRepresentation, RhfInitialGuess};
use crate::molecule::Molecule;

const OH: &str = "2
OH doublet
O 0 0 0
H 0 0 .97
";

#[cfg(feature = "libxc")]
#[test]
fn uks_rijk_preliminary_grid_reconverges_full_response_gradient() {
    use super::gradient::{
        prepare_gga_gradient_with_preliminary_grid, uks_gga_gradient_from_result,
    };
    use crate::correlation::dft::functionals::LibxcHybridGga;
    let o = options();
    let mut m = Molecule::new(OH).basis("def2-svp").multi(2);
    let f = LibxcHybridGga::new("hyb_gga_xc_pbeh").unwrap();
    let reference = gradient(&mut m, &o, f.clone(), "PBE0", 0.25);
    assert!(reference.uks.preliminary_scf.is_none());
    let start = std::time::Instant::now();
    let (uks, prepared) =
        prepare_gga_gradient_with_preliminary_grid(&mut m, &o, f.clone(), "PBE0", 0.25, 35, 110)
            .unwrap();
    let elapsed = start.elapsed().as_secs_f64();
    let preliminary = uks.preliminary_scf.as_ref().unwrap();
    assert!(preliminary.total_seconds > preliminary.scf_seconds);
    assert!(preliminary.scf_seconds >= preliminary.xc_seconds);
    assert!(preliminary.iterations > 1);
    assert!(preliminary.grid_points < uks.grid_points);
    assert!(uks.timings.initial_guess_seconds >= preliminary.total_seconds);
    assert!(uks.timings.total_seconds >= preliminary.total_seconds + uks.timings.scf_seconds);
    assert!(uks.timings.total_seconds <= elapsed);
    assert_eq!(uks.grid_points, reference.uks.grid_points);
    assert_eq!(prepared.grid.len(), reference.uks.grid_points);
    assert!(uks
        .gradient_reference
        .spin_residuals
        .iter()
        .all(|r| *r < o.orbital_gradient_tolerance));
    let result = uks_gga_gradient_from_result(&mut m, uks, &o, &f, prepared).unwrap();
    assert!((result.uks.total_energy - reference.uks.total_energy).abs() < 5e-10);
    let max_delta = result
        .gradient
        .iter()
        .flatten()
        .zip(reference.gradient.iter().flatten())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        max_delta < 3e-7,
        "preliminary-grid gradient difference {max_delta:e}"
    );
    for axis in 0..3 {
        assert!(result.gradient.iter().map(|g| g[axis]).sum::<f64>().abs() < 1e-8);
    }
}

#[cfg(feature = "libxc")]
#[test]
fn uks_rijk_mgga_preliminary_grid_reconverges_full_response_gradient() {
    use super::gradient::{
        prepare_mgga_gradient, uks_mgga_gradient_from_result,
    };
    use crate::correlation::dft::functionals::LibxcAssembledMgga;
    let o = options();
    let mut m = Molecule::new(OH).basis("def2-svp").multi(2);
    let f = LibxcAssembledMgga::parse("mgga_x_r2scan+mgga_c_r2scan").unwrap();
    let mut control = o.clone();
    control.uks_mgga_preliminary_grid = false;
    let reference = unrestricted_kohn_sham_mgga_gradient(&mut m, &control, f.clone(), "r2SCAN").unwrap();
    assert!(reference.uks.preliminary_scf.is_none());
    let (uks, prepared) =
        prepare_mgga_gradient(&mut m, &o, f.clone(), "r2SCAN", 0.0)
            .unwrap();
    let preliminary = uks.preliminary_scf.as_ref().unwrap();
    assert!(preliminary.xc_seconds > 0.0);
    assert!(preliminary.jk_seconds > 0.0);
    assert!(preliminary.total_seconds > preliminary.scf_seconds);
    assert!(preliminary.iterations > 1);
    assert!(preliminary.grid_points < uks.grid_points);
    assert_eq!(uks.grid_points, reference.uks.grid_points);
    assert_eq!(prepared.grid.len(), reference.uks.grid_points);
    assert!(uks
        .gradient_reference
        .spin_residuals
        .iter()
        .all(|r| *r < o.orbital_gradient_tolerance));
    let result = uks_mgga_gradient_from_result(&mut m, uks, &o, &f, prepared).unwrap();
    assert!((result.uks.total_energy - reference.uks.total_energy).abs() < 5e-10);
    let max_delta = result
        .gradient
        .iter()
        .flatten()
        .zip(reference.gradient.iter().flatten())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        max_delta < 3e-7,
        "meta-GGA preliminary-grid gradient difference {max_delta:e}"
    );
}

#[test]
fn uks_rijk_preliminary_grid_rejects_invalid_final_contract() {
    use super::gradient::prepare_gga_gradient_with_preliminary_grid as prepare;
    let mut m = Molecule::new(OH).basis("def2-svp").multi(2);
    let mut o = options();
    o.grid_response = false;
    assert!(prepare(&mut m, &o, Pbe, "PBE", 0.0, 35, 110).is_err());
    o.grid_response = true;
    o.density_damping = 0.2;
    assert!(prepare(&mut m, &o, Pbe, "PBE", 0.0, 35, 110).is_err());
    o.density_damping = 0.0;
    assert!(prepare(&mut m, &o, Pbe, "PBE", 0.0, 99, 590).is_err());
    assert!(prepare(&mut m, &o, Pbe, "PBE", 0.0, 35, 111).is_err());
}

#[test]
fn uks_rijk_bootstrap_xc_preserves_fractional_guess_density() {
    use crate::correlation::dft::gga_xc_integrator::PreparedGgaXcIntegrator;
    use crate::correlation::dft::molecular_grid::MolecularGrid;
    use crate::correlation::dft::rks::RksTimings;
    use crate::molecule_integrals::PackedAoEri;
    use ndarray::Array2;

    let molecule = Molecule::new(OH).basis("def2-svp").multi(2);
    let grid = MolecularGrid::build(
        &molecule,
        &MolecularGridOptions {
            radial_points: 30,
            angular_points: 110,
            pruning: GridPruning::None,
            ..MolecularGridOptions::default()
        },
    )
    .unwrap();
    let xc = PreparedGgaXcIntegrator::new_unrestricted(
        &molecule,
        RhfBasisRepresentation::Spherical,
        grid,
        Pbe,
        256,
    )
    .unwrap();
    let nao = xc.number_of_aos();
    let coefficients = Array2::from_shape_fn((nao, 2), |(mu, i)| {
        0.07 * ((mu * 7 + i * 3 + 1) as f64).sin()
    });
    let projector = coefficients.dot(&coefficients.t());
    let alpha = &projector * 0.7;
    let beta = &projector * 0.3;
    let expected = xc.integrate_unrestricted(&alpha, &beta).unwrap();
    let core = Array2::zeros((nao, nao));
    let eris = PackedAoEri::zeros(nao);
    let build = |use_factors| {
        super::scf::build_uks(
            &molecule,
            &alpha,
            &beta,
            &core,
            Some(crate::correlation::dft::direct_fock::ExactTwoElectron::Stored(&eris)),
            None,
            &xc,
            Some((&coefficients, 2, &coefficients, 2)),
            use_factors,
            0.0,
            &mut RksTimings::default(),
        )
        .unwrap()
    };
    let guarded = build(false);
    assert!((guarded.xc_energy - expected.xc_energy).abs() < 2e-12);
    for (actual, reference) in [
        (&guarded.alpha_xc_matrix, &expected.alpha_xc_matrix),
        (&guarded.beta_xc_matrix, &expected.beta_xc_matrix),
    ] {
        assert!(actual
            .iter()
            .zip(reference)
            .all(|(a, b)| (a - b).abs() < 2e-12));
    }
    // The deliberately mismatched factors must actually distinguish this
    // fixture from a unit-occupation density; otherwise the guard is untested.
    assert!((build(true).xc_energy - expected.xc_energy).abs() > 1e-6);
}

#[cfg(feature = "libxc")]
#[test]
#[ignore = "SCF/grid diagnostic, not an acceptance test"]
fn uks_rijk_diagnose_stationarity_and_grid() {
    fn scan<F: GgaFunctional + 'static>(f: F, name: &str, ax: f64) {
        for (radial, angular, watchdog) in [(50, 194, 3), (50, 194, 50), (75, 302, 3), (99, 590, 3)]
        {
            let mut o = options();
            o.grid.radial_points = radial;
            o.grid.angular_points = angular;
            o.diis_watchdog_cycles = watchdog;
            let mut m = Molecule::new(OH).basis("def2-svp").multi(2);
            let base = prepare_gga_gradient(&mut m, &o, f.clone(), name, ax);
            match base {
                Err(e) => {
                    eprintln!("DIAGNOSTIC {name} {radial}/{angular} watchdog={watchdog}: {e}")
                }
                Ok((r, _)) => {
                    let g = gradient(&mut m, &o, f.clone(), name, ax);
                    let mut energies = Vec::new();
                    for offset in [1e-4, -1e-4] {
                        let mut moved = m.clone();
                        moved.atom[1].coord[2] += offset;
                        match prepare_gga_gradient(&mut moved, &o, f.clone(), name, ax) {
                            Ok((out, _)) => energies.push(out.total_energy),
                            Err(e) => eprintln!("DISPLACED {name}: {e}"),
                        }
                    }
                    eprintln!("DIAGNOSTIC {name} {radial}/{angular} watchdog={watchdog}: energy={} residual={:?} analytic={} FD={:?} components one={} jk={} xc={} pulay={} nuc={}",
                        r.total_energy, r.gradient_reference.spin_residuals, g.gradient[1][2],
                        (energies.len() == 2).then(|| (energies[0] - energies[1]) / 2e-4),
                        g.one_electron_gradient[1][2], g.two_electron_gradient[1][2], g.xc_gradient[1][2], g.pulay_gradient[1][2], g.nuclear_repulsion_gradient[1][2]);
                }
            }
        }
    }
    scan(Pbe, "PBE-legacy", 0.0);
    scan(
        crate::correlation::dft::functionals::LibxcAssembledGga::parse("gga_x_pbe+gga_c_pbe")
            .unwrap(),
        "PBE",
        0.0,
    );
    scan(
        crate::correlation::dft::functionals::LibxcHybridGga::new("hyb_gga_xc_pbeh").unwrap(),
        "PBE0",
        0.25,
    );
}

fn options() -> RksOptions {
    RksOptions {
        two_electron_mode: DftTwoElectronMode::Rijk(RiJkOptions::default()),
        basis_representation: RhfBasisRepresentation::Spherical,
        initial_guess: RhfInitialGuess::CoreHamiltonian,
        max_memory_mb: 1024,
        energy_tolerance: 1e-11,
        density_tolerance: 1e-10,
        orbital_gradient_tolerance: 1e-9,
        max_iterations: 250,
        grid_response: true,
        verbosity: 0,
        grid: MolecularGridOptions {
            radial_points: 99,
            angular_points: 590,
            pruning: GridPruning::None,
            weight_cutoff: 0.0,
            ..MolecularGridOptions::default()
        },
        ..RksOptions::default()
    }
}

fn gradient<F: GgaFunctional + 'static>(
    m: &mut Molecule,
    o: &RksOptions,
    f: F,
    name: &str,
    ax: f64,
) -> UksGradientResult {
    if ax == 0.0 {
        unrestricted_kohn_sham_gga_gradient(m, o, f, name).unwrap()
    } else {
        unrestricted_kohn_sham_hybrid_gga_gradient(m, o, f, name, ax).unwrap()
    }
}

fn check_gga<F: GgaFunctional + 'static>(
    mut m: Molecule,
    o: RksOptions,
    f: F,
    name: &str,
    ax: f64,
) -> UksGradientResult {
    let result = gradient(&mut m, &o, f.clone(), name, ax);
    let timing = result.rijk_gradient_timings.as_ref().unwrap();
    assert_eq!(timing.setup_seconds, 0.0, "reuse the SCF fitting domain");
    assert!(result
        .uks
        .gradient_reference
        .spin_residuals
        .iter()
        .all(|r| *r < o.orbital_gradient_tolerance));
    if ax > 0.0 {
        assert!(timing.occupied_transform_seconds > 0.0);
    } else {
        assert_eq!(timing.occupied_transform_seconds, 0.0);
    }
    for atom in 0..m.atom.len() {
        for axis in 0..3 {
            for h in [2e-4, 1e-4] {
                let energy = |offset| {
                    let mut displaced = m.clone();
                    displaced.atom[atom].coord[axis] += offset;
                    displaced.xyz[atom][axis] += offset;
                    continued_energy(&mut displaced, &o, f.clone(), name, ax, &result.uks)
                };
                let fd = (energy(h) - energy(-h)) / (2.0 * h);
                let error = (fd - result.gradient[atom][axis]).abs();
                eprintln!("UKS RI-{name} {atom}/{axis} h={h}: analytical={:.10e} FD={fd:.10e} error={error:.3e}", result.gradient[atom][axis]);
                assert!(error < 2e-6, "{name} analytical/FD error {error:e}");
            }
        }
    }
    if result.embedding.is_none() {
        for axis in 0..3 {
            let sum: f64 = result.gradient.iter().map(|g| g[axis]).sum();
            assert!(sum.abs() < 1e-8, "translational force {sum:e}");
        }
    }
    result
}

fn continued_energy<F: GgaFunctional + 'static>(
    m: &mut Molecule,
    o: &RksOptions,
    f: F,
    name: &str,
    ax: f64,
    reference: &UksResult,
) -> f64 {
    continued_reference(m, o, f, name, ax, reference).total_energy
}

fn continued_reference<F: GgaFunctional + 'static>(
    m: &mut Molecule,
    o: &RksOptions,
    f: F,
    name: &str,
    ax: f64,
    reference: &UksResult,
) -> UksResult {
    let mut o = o.clone();
    o.use_open_shell_root_following = true;
    super::scf::run_uks_prepared_with_guess(
        m,
        &o,
        name,
        ax,
        true,
        Some((
            &reference.alpha_molecular_orbitals,
            &reference.beta_molecular_orbitals,
        )),
        |m, grid, memory| {
            Ok(Box::new(
                crate::correlation::dft::gga_xc_integrator::PreparedGgaXcIntegrator::new_unrestricted(
                    m,
                    o.basis_representation,
                    grid,
                    f.clone(),
                    memory,
                )?,
            ))
        },
    )
    .unwrap()
    .0
}

#[test]
fn uks_rijk_pbe_oh_all_components_match_finite_differences() {
    check_gga(
        Molecule::new(OH).basis("def2-svp").multi(2),
        options(),
        Pbe,
        "PBE-legacy",
        0.0,
    );
}

#[cfg(feature = "libxc")]
#[test]
fn uks_rijk_pbe0_oh_all_components_match_finite_differences() {
    let f = crate::correlation::dft::functionals::LibxcHybridGga::new("hyb_gga_xc_pbeh").unwrap();
    let mut o = options();
    o.basis_representation = RhfBasisRepresentation::Cartesian;
    check_gga(
        Molecule::new(OH).basis("def2-svp").multi(2),
        o,
        f,
        "PBE0",
        0.25,
    );
}

#[cfg(feature = "libxc")]
#[test]
fn uks_rijk_closed_shell_gradient_and_energy_reduce_to_rks() {
    use crate::correlation::dft::functionals::LibxcHybridGga;
    use crate::correlation::dft::rks::restricted_kohn_sham_hybrid_gga_gradient;
    let mut m =
        Molecule::new("3
water
O .1 -.2 .1
H .1 .6 -.4
H -.1 -.7 -.6
").basis("sto-3g");
    let o = options();
    let f = LibxcHybridGga::new("hyb_gga_xc_pbeh").unwrap();
    let u = gradient(&mut m, &o, f.clone(), "PBE0", 0.25);
    let r = restricted_kohn_sham_hybrid_gga_gradient(&mut m, &o, f, "PBE0", 0.25).unwrap();
    assert!((u.uks.total_energy - r.rks.total_energy).abs() < 1e-9);
    assert!(u
        .gradient
        .iter()
        .flatten()
        .zip(r.gradient.iter().flatten())
        .all(|(a, b)| (a - b).abs() < 1e-7));
    assert!(u.uks.spin_squared.abs() < 1e-9);
}

#[test]
fn uks_rijk_reference_validation_and_full_grid_response_contract() {
    let mut m = Molecule::new(OH).basis("sto-3g").multi(2);
    let mut o = options();
    o.grid_response = false;
    let error = unrestricted_kohn_sham_gga_gradient(&mut m, &o, Pbe, "PBE").unwrap_err();
    assert!(error.to_string().contains("grid_response"));
    o.grid_response = true;
    let r = gradient(&mut m, &o, Pbe, "PBE", 0.0).uks;
    r.gradient_reference.validate(&m, &o, &r).unwrap();
    let mut moved = m.clone();
    moved.atom[0].coord[0] += 0.001;
    assert!(r.gradient_reference.validate(&moved, &o, &r).is_err());
    let mut wrong = r.clone();
    wrong.exact_exchange_fraction = 0.25;
    assert!(wrong.gradient_reference.validate(&m, &o, &wrong).is_err());
    let mut wrong = r.clone();
    wrong.alpha_kohn_sham_matrix[(0, 1)] += 0.01;
    assert!(wrong.gradient_reference.validate(&m, &o, &wrong).is_err());
    let mut wrong = o.clone();
    wrong.two_electron_mode = DftTwoElectronMode::Exact;
    assert!(r.gradient_reference.validate(&m, &wrong, &r).is_err());
    let mut wrong = o.clone();
    wrong.two_electron_mode = DftTwoElectronMode::Rijk(RiJkOptions {
        auxiliary_basis_name: "def2-universal-jfit".into(),
    });
    assert!(r.gradient_reference.validate(&m, &wrong, &r).is_err());
    let mut rotated = r.clone();
    for mu in 0..rotated.alpha_molecular_orbitals.nrows() {
        let a = r.alpha_molecular_orbitals[(mu, 0)];
        let b = r.alpha_molecular_orbitals[(mu, 1)];
        rotated.alpha_molecular_orbitals[(mu, 0)] = 0.6 * a + 0.8 * b;
        rotated.alpha_molecular_orbitals[(mu, 1)] = -0.8 * a + 0.6 * b;
    }
    rotated
        .gradient_reference
        .validate(&m, &o, &rotated)
        .unwrap();
    let w = super::gradient_reference::stationary_weighted_density(&r).unwrap();
    let wr = super::gradient_reference::stationary_weighted_density(&rotated).unwrap();
    assert!((&w - wr).iter().all(|v| v.abs() < 1e-11));
}

#[cfg(feature = "libxc")]
#[test]
fn uks_rijk_triplet_and_empty_beta_gradients() {
    let f = crate::correlation::dft::functionals::LibxcHybridGga::new("hyb_gga_xc_pbeh").unwrap();
    check_gga(
        Molecule::new("2
O2 triplet
O 0 0 0
O 0 0 1.21
")
            .basis("def2-svp")
            .multi(3),
        options(),
        f.clone(),
        "PBE0-O2",
        0.25,
    );
    let r = check_gga(
        Molecule::new("2
H2+
H .1 -.2 .1
H .2 .1 1.1
")
            .basis("def2-svp")
            .charge(1)
            .multi(2),
        options(),
        f,
        "PBE0-H2+",
        0.25,
    );
    assert_eq!(r.uks.beta_electrons, 0);
}

#[cfg(feature = "libxc")]
#[test]
fn uks_rijk_nonplanar_b3lyp_gradient() {
    let f = crate::correlation::dft::functionals::LibxcHybridGga::new("hyb_gga_xc_b3lyp5").unwrap();
    check_gga(
        Molecule::new(
            "4
Nonplanar CH3
C .02 -.03 .1
H 1.07 .02 .01
H -.5 .92 -.03
H -.54 -.91 .03
",
        )
        .basis("def2-svp")
        .multi(2),
        options(),
        f,
        "B3LYP5",
        0.2,
    );
}

#[cfg(feature = "libxc")]
#[test]
fn uks_rijk_embedded_pbe_pbe0_qm_and_mm_finite_differences() {
    use crate::embedding::{LengthUnit, PointCharge, PointChargeEnvironment};
    fn check<F: GgaFunctional + 'static>(f: F, name: &str, ax: f64) {
        let mut m = Molecule::new(OH).basis("def2-svp").multi(2);
        let field = PointChargeEnvironment::from_text(
            "2
0.4 4.2 1.3 .7
-0.3 -3.1 1.8 3.6
",
            LengthUnit::Bohr,
        )
        .unwrap();
        m.method.coulomb_embedding = Some(field.clone());
        let o = options();
        let r = check_gga(m.clone(), o.clone(), f.clone(), name, ax);
        for (site, axis) in [(0, 0), (1, 2)] {
            for h in [2e-4, 1e-4] {
                let energy = |offset| {
                    let mut moved = m.clone();
                    let mut charges = field.charges().to_vec();
                    let mut position = charges[site].position_bohr();
                    position[axis] += offset;
                    charges[site] =
                        PointCharge::new(charges[site].charge(), position, LengthUnit::Bohr)
                            .unwrap();
                    moved.method.coulomb_embedding = Some(PointChargeEnvironment::new(charges));
                    continued_energy(&mut moved, &o, f.clone(), name, ax, &r.uks)
                };
                let fd = (energy(h) - energy(-h)) / (2.0 * h);
                let analytic = r.embedding.as_ref().unwrap().point_charge_gradient[site][axis];
                assert!(
                    (fd - analytic).abs() < 2e-6,
                    "{name} MM {site}/{axis}: {fd} vs {analytic}"
                );
            }
        }
        for axis in 0..3 {
            let sum: f64 = r
                .gradient
                .iter()
                .chain(&r.embedding.as_ref().unwrap().point_charge_gradient)
                .map(|v| v[axis])
                .sum();
            assert!(sum.abs() < 1e-8);
        }
    }
    check(Pbe, "embedded-PBE", 0.0);
    check(
        crate::correlation::dft::functionals::LibxcHybridGga::new("hyb_gga_xc_pbeh").unwrap(),
        "embedded-PBE0",
        0.25,
    );
}

#[cfg(feature = "libxc")]
#[test]
fn uks_rijk_tau_and_hybrid_tau_mgga_finite_differences() {
    use crate::correlation::dft::functionals::{
        LibxcAssembledMgga, LibxcHybridMgga, MggaFunctional,
    };
    fn check<F: MggaFunctional + 'static>(f: F, name: &str, ax: f64) {
        let mut m = Molecule::new(OH).basis("def2-svp").multi(2);
        let mut o = options();
        o.use_open_shell_root_following = true;
        let r = if ax == 0.0 {
            unrestricted_kohn_sham_mgga_gradient(&mut m, &o, f.clone(), name).unwrap()
        } else {
            unrestricted_kohn_sham_hybrid_mgga_gradient(&mut m, &o, f.clone(), name, ax).unwrap()
        };
        assert_eq!(r.rijk_gradient_timings.as_ref().unwrap().setup_seconds, 0.0);
        for (atom, axis) in [(0, 0), (1, 2)] {
            for h in [2e-4, 1e-4] {
                let energy = |offset| {
                    let mut moved = m.clone();
                    moved.atom[atom].coord[axis] += offset;
                    let f = f.clone();
                    super::scf::run_uks_prepared_with_guess(&mut moved, &o, name, ax, true,
                    Some((&r.uks.alpha_molecular_orbitals, &r.uks.beta_molecular_orbitals)),
                    |m, grid, memory| Ok(Box::new(crate::correlation::dft::mgga_xc_integrator::PreparedMggaXcIntegrator::new(
                        m, o.basis_representation, grid, f.clone(), memory)?))).unwrap().0.total_energy
                };
                let fd = (energy(h) - energy(-h)) / (2.0 * h);
                let error = (fd - r.gradient[atom][axis]).abs();
                eprintln!("UKS RI-{name} {atom}/{axis} h={h} error={error:e}");
                assert!(error < 2e-6);
            }
        }
    }
    check(
        LibxcAssembledMgga::parse("mgga_x_r2scan+mgga_c_r2scan").unwrap(),
        "r2SCAN",
        0.0,
    );
    check(
        LibxcHybridMgga::new("hyb_mgga_xc_tpssh").unwrap(),
        "TPSSh",
        0.1,
    );
}

#[cfg(feature = "libxc")]
#[test]
fn uks_rijk_r2scan_tight_adaptive_gradient_matches_finite_differences() {
    check_r2scan_fixed_pruning_gradient(GridPruning::TightAdaptive);
}

#[cfg(feature = "libxc")]
#[test]
fn uks_rijk_r2scan_core_pruned_gradient_matches_finite_differences() {
    check_r2scan_fixed_pruning_gradient(GridPruning::CorePruned);
}

#[cfg(feature = "libxc")]
#[test]
fn uks_rijk_r2scan_multizone_gradient_matches_finite_differences() {
    check_r2scan_fixed_pruning_gradient(GridPruning::Multizone);
}

#[cfg(feature = "libxc")]
#[test]
fn uks_rijk_r2scan_multizone_light_gradient_matches_finite_differences() {
    check_r2scan_fixed_pruning_gradient(GridPruning::MultizoneLight);
}

#[cfg(feature = "libxc")]
#[test]
fn uks_rijk_r2scan_multizone_loose_gradient_matches_finite_differences() {
    check_r2scan_fixed_pruning_gradient(GridPruning::MultizoneLoose);
}

#[cfg(feature = "libxc")]
fn check_r2scan_fixed_pruning_gradient(pruning: GridPruning) {
    use crate::correlation::dft::functionals::LibxcAssembledMgga;
    use crate::correlation::dft::mgga_xc_integrator::PreparedMggaXcIntegrator;

    // Off-axis OH exercises nonzero Cartesian force components without an
    // exactly grid-axis-aligned, degenerate open-shell starting subspace.
    let mut molecule = Molecule::new("2
OH off-axis
O .12 -.07 .18
H .42 .33 1.01060219118
")
        .basis("def2-svp").multi(2);
    let mut options = options();
    options.grid.pruning = pruning;
    // Multizone's cold core-Hamiltonian + root-following start can stall on
    // the nearly degenerate OH pi manifold. Exercise the normal production
    // preliminary-grid guess for that reference, without relaxing any SCF
    // tolerance. Track its converged root for the displaced energy checks.
    options.use_open_shell_root_following = !matches!(pruning,
        GridPruning::Multizone | GridPruning::MultizoneLight | GridPruning::MultizoneLoose);
    let functional = LibxcAssembledMgga::parse("mgga_x_r2scan+mgga_c_r2scan").unwrap();
    let result = unrestricted_kohn_sham_mgga_gradient(
        &mut molecule, &options, functional.clone(), "r2SCAN",
    ).unwrap();
    assert!(result.grid_response_fused);
    assert_eq!(result.rijk_gradient_timings.as_ref().unwrap().setup_seconds, 0.0);
    options.use_open_shell_root_following = true;
    for (atom, axis) in [(0, 0), (1, 2)] {
        for step in [2e-4, 1e-4] {
            let energy = |offset| {
                let mut moved = molecule.clone();
                moved.atom[atom].coord[axis] += offset;
                moved.xyz[atom][axis] += offset;
                let functional = functional.clone();
                super::scf::run_uks_prepared_with_guess(
                    &mut moved, &options, "r2SCAN", 0.0, true,
                    Some((&result.uks.alpha_molecular_orbitals, &result.uks.beta_molecular_orbitals)),
                    |m, grid, memory| Ok(Box::new(PreparedMggaXcIntegrator::new(
                        m, options.basis_representation, grid, functional.clone(), memory,
                    )?)),
                ).unwrap().0.total_energy
            };
            let finite_difference = (energy(step) - energy(-step)) / (2.0 * step);
            let error = (finite_difference - result.gradient[atom][axis]).abs();
            eprintln!("{pruning:?} r2SCAN atom={atom} axis={axis} step={step:e} gradient_error={error:e}");
            assert!(error < 2e-7, "{pruning:?} full-response gradient error {error:e}");
        }
    }
    for axis in 0..3 {
        assert!(result.gradient.iter().map(|g| g[axis]).sum::<f64>().abs() < 1e-9);
    }
}

#[cfg(feature = "libxc")]
#[test]
fn uks_rijk_lda_finite_differences() {
    use crate::correlation::dft::functionals::LibxcAssembledLda;
    let mut m = Molecule::new(OH).basis("def2-svp").multi(2);
    let mut o = options();
    o.use_open_shell_root_following = true;
    let r = unrestricted_kohn_sham_lda_gradient(&mut m, &o).unwrap();
    for h in [2e-4, 1e-4] {
        let energy = |offset| {
            let mut moved = m.clone();
            moved.atom[1].coord[2] += offset;
            let f = LibxcAssembledLda::parse("lda_x+lda_c_vwn").unwrap();
            super::scf::run_uks_prepared_with_guess(
                &mut moved,
                &o,
                "SVWN5",
                0.0,
                true,
                Some((
                    &r.uks.alpha_molecular_orbitals,
                    &r.uks.beta_molecular_orbitals,
                )),
                |m, grid, memory| {
                    Ok(Box::new(
                        crate::correlation::dft::xc_integrator::PreparedXcIntegrator::new(
                            m,
                            o.basis_representation,
                            grid,
                            f.clone(),
                            memory,
                        )?,
                    ))
                },
            )
            .unwrap()
            .0
            .total_energy
        };
        let fd = (energy(h) - energy(-h)) / (2.0 * h);
        assert!((fd - r.gradient[1][2]).abs() < 2e-6);
    }
}

#[cfg(feature = "libxc")]
#[test]
fn uks_rijk_pbeh3c_corrections_added_once() {
    use crate::correlation::dft::functionals::Pbeh3cGga;
    use crate::dispersion::{dft_d3::D3Config, gcp::GcpConfig};
    let mut o = options();
    o.molecular_corrections.d3 = Some(D3Config::d3_bj("pbeh3c").with_three_body(true));
    o.molecular_corrections.gcp = Some(GcpConfig::new("pbeh3c", ""));
    let m = Molecule::new(OH).basis("def2-msvp-pbeh3c").multi(2);
    let r = check_gga(
        m,
        o,
        Pbeh3cGga::new().unwrap(),
        "PBEh-3c",
        Pbeh3cGga::EXACT_EXCHANGE_FRACTION,
    );
    assert!(r.uks.molecular_corrections.d3_enabled && r.uks.molecular_corrections.gcp_enabled);
    assert_eq!(
        r.molecular_correction_gradient,
        r.uks.molecular_corrections.gradient
    );
}

#[test]
fn uks_rijk_gradient_consistent_on_one_four_eight_threads() {
    let mut m = Molecule::new(OH).basis("sto-3g").multi(2);
    let mut o = options();
    o.use_open_shell_root_following = true;
    let base = gradient(&mut m, &o, Pbe, "PBE", 0.0);
    for threads in [1, 4, 8] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        let r = pool.install(|| {
            let mut m = m.clone();
            let (r, prepared) = super::scf::run_uks_prepared_with_guess(
                &mut m,
                &o,
                "PBE",
                0.0,
                true,
                Some((
                    &base.uks.alpha_molecular_orbitals,
                    &base.uks.beta_molecular_orbitals,
                )),
                |m, grid, memory| {
                    Ok(Box::new(
                        crate::correlation::dft::gga_xc_integrator::PreparedGgaXcIntegrator::new_unrestricted(
                            m,
                            o.basis_representation,
                            grid,
                            Pbe,
                            memory,
                        )?,
                    ))
                },
            )
            .unwrap();
            super::gradient::uks_gga_gradient_from_result(&mut m, r, &o, &Pbe, prepared).unwrap()
        });
        assert!((base.uks.total_energy - r.uks.total_energy).abs() < 1e-9);
        assert!(
            base.gradient
                .iter()
                .flatten()
                .zip(r.gradient.iter().flatten())
                .all(|(a, b)| (a - b).abs() < 1e-7),
            "{threads} threads"
        );
    }
}

#[cfg(feature = "libxc")]
#[test]
#[ignore = "Full 51-component, two-step validation of the 17-atom benchmark"]
fn uks_rijk_target_all_51_components() {
    let mut o = options();
    o.max_memory_mb = 16384;
    o.max_iterations = 300;
    o.initial_guess = RhfInitialGuess::default();
    // Geometry-adaptive pruning may change discrete angular orders across a
    // finite displacement. Use a fixed unpruned topology for derivative tests.
    let m = Molecule::new(include_str!(
        "../../../../validation/fixtures/isoprene_oh_o2_doublet.xyz"
    ))
    .basis("def2-svp")
    .multi(2);
    let f = crate::correlation::dft::functionals::LibxcHybridGga::new("hyb_gga_xc_pbeh").unwrap();
    let r = check_gga(m.clone(), o, f, "PBE0-target", 0.25);
    let mut m = m;
    m.flatten_atom_orbital_info_for_hamiltonian();
    let mapping = crate::properties::ao_to_atom_mapping(&m, r.uks.basis_representation);
    let mut spin = vec![0.0; m.atom.len()];
    let spin_density = &r.uks.alpha_density - &r.uks.beta_density;
    for (mu, atom) in mapping.into_iter().enumerate() {
        spin[atom] += (0..r.uks.density.nrows())
            .map(|nu| spin_density[(mu, nu)] * r.uks.overlap[(mu, nu)])
            .sum::<f64>();
    }
    println!(
        "UKS_RIJK_TARGET {}",
        serde_json::json!({
            "energy_hartree": r.uks.total_energy, "gradient": r.gradient,
            "spin_square": r.uks.spin_squared, "mulliken_spin": spin,
            "iterations": r.uks.iterations, "spin_residuals": r.uks.gradient_reference.spin_residuals,
            "aos": r.uks.density.nrows(), "grid_points": r.uks.grid_points,
            "metric_rank": r.rijk_gradient_timings.as_ref().unwrap().metric_rank,
            "auxiliaries": r.rijk_gradient_timings.as_ref().unwrap().auxiliary_functions,
            "gradient_seconds": r.gradient_seconds, "energy_gradient_seconds": r.wall_time_seconds,
            "coordinates_bohr": m.atom.iter().map(|a| a.coord).collect::<Vec<_>>(),
        })
    );
}

#[cfg(feature = "libxc")]
#[test]
#[ignore = "Eight-core Isoprene-OH/def2-TZVP optimization acceptance check"]
fn uks_rijk_isoprene_oh_tzvp_xc_optimization_finite_differences() {
    let mut o = options();
    o.max_memory_mb = 16384;
    o.max_iterations = 300;
    o.initial_guess = RhfInitialGuess::default();
    let mut m = Molecule::new(include_str!(
        "../../../../validation/fixtures/isoprene_oh.xyz"
    ))
    .basis("def2-tzvp")
    .multi(2);
    let f = crate::correlation::dft::functionals::LibxcHybridGga::new("hyb_gga_xc_pbeh").unwrap();
    let r = gradient(&mut m, &o, f.clone(), "PBE0-TZVP", 0.25);
    assert!(r.grid_response_fused);
    let mut max_error = 0.0_f64;
    for (atom, axis) in [(3, 0), (10, 2), (14, 2)] {
        for h in [2e-4, 1e-4] {
            let displaced_energy = |offset| {
                let mut displaced = m.clone();
                displaced.atom[atom].coord[axis] += offset;
                displaced.xyz[atom][axis] += offset;
                continued_energy(&mut displaced, &o, f.clone(), "PBE0-TZVP", 0.25, &r.uks)
            };
            let fd = (displaced_energy(h) - displaced_energy(-h)) / (2.0 * h);
            let error = (fd - r.gradient[atom][axis]).abs();
            eprintln!("UKS_TZVP_FD atom={} axis={} step={h:e} analytical={:.12e} finite_difference={fd:.12e} error={error:e}",
                atom+1, axis, r.gradient[atom][axis]);
            max_error = max_error.max(error);
            assert!(error < 2e-6, "Isoprene-OH/TZVP gradient error {error:e}");
        }
    }
    for axis in 0..3 {
        assert!(r.gradient.iter().map(|g| g[axis]).sum::<f64>().abs() < 1e-9);
    }
    eprintln!("UKS_TZVP_FD_MAX {max_error:e}");
}

#[cfg(feature = "libxc")]
#[test]
#[ignore = "Target adaptive-grid discontinuity diagnostic"]
fn uks_rijk_target_grid_diagnostic() {
    let mut o = options();
    o.max_memory_mb = 16384;
    o.max_iterations = 300;
    o.initial_guess = RhfInitialGuess::default();
    let m = Molecule::new(include_str!(
        "../../../../validation/fixtures/isoprene_oh_o2_doublet.xyz"
    ))
    .basis("def2-svp")
    .multi(2);
    let f = crate::correlation::dft::functionals::LibxcHybridGga::new("hyb_gga_xc_pbeh").unwrap();
    for grid in [
        MolecularGridOptions::default(),
        MolecularGridOptions {
            pruning: GridPruning::None,
            ..MolecularGridOptions::default()
        },
    ] {
        o.grid = grid;
        let r = gradient(&mut m.clone(), &o, f.clone(), "PBE0-grid", 0.25);
        eprintln!(
            "TARGET_GRID {:?} E={:.12} S2={} N={} G={:.12}",
            o.grid.pruning,
            r.uks.total_energy,
            r.uks.spin_squared,
            r.uks.grid_points,
            r.gradient[0][0]
        );
        for h in [2e-4, 1e-4, 2e-5, 1e-5] {
            let mut energies = [0.0; 2];
            for (i, offset) in [h, -h].into_iter().enumerate() {
                let mut displaced = m.clone();
                displaced.atom[0].coord[0] += offset;
                displaced.xyz[0][0] += offset;
                let d =
                    continued_reference(&mut displaced, &o, f.clone(), "PBE0-grid", 0.25, &r.uks);
                eprintln!(
                    "TARGET_DISPLACED h={offset} E={:.12} S2={} N={} residual={:?}",
                    d.total_energy,
                    d.spin_squared,
                    d.grid_points,
                    d.gradient_reference.spin_residuals
                );
                energies[i] = d.total_energy;
            }
            let fd = (energies[0] - energies[1]) / (2.0 * h);
            eprintln!(
                "TARGET_FD h={h} G={fd:.12} error={:.6e}",
                (fd - r.gradient[0][0]).abs()
            );
        }
    }
}
