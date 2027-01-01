//! End-to-end regression tests for the restricted LDA SCF driver.

use crate::correlation::dft::functionals::Pbe;
use crate::correlation::dft::{
    restricted_kohn_sham_hybrid_gga, restricted_kohn_sham_lda, DftTwoElectronMode, GridPruning,
    MolecularGridOptions, RksOptions,
};
use crate::correlation::rijk::RiJkOptions;
use crate::molecule::Molecule;

const WATER: &str = "3
water
O 0.00000 0.00000 0.12008
H 0.00000 0.71604 -0.48061
H 0.00000 -0.71604 -0.48061
";

#[test]
fn rijk_pbe_gradient_matches_relaxed_finite_differences() {
    use super::{restricted_kohn_sham_gga, restricted_kohn_sham_gga_gradient,
        restricted_kohn_sham_gga_gradient_from_result};
    use crate::hamiltonian::hartree_fock::{RhfBasisRepresentation, RhfInitialGuess};
    for (xyz, representation, probes) in [
        ("3
Distorted water
O .12 -.07 .18
H .04 .77 -.43
H -.08 -.68 -.57
",
            RhfBasisRepresentation::Spherical, vec![(0, 0), (1, 1), (2, 2)]),
        ("2
Tilted HCl
Cl .13 -.17 .09
H .27 .11 1.36
",
            RhfBasisRepresentation::Cartesian, vec![(0, 2), (1, 0)]),
    ] {
        let options = RksOptions {
            basis_representation: representation,
            two_electron_mode: DftTwoElectronMode::Rijk(RiJkOptions::default()),
            initial_guess: RhfInitialGuess::CoreHamiltonian,
            energy_tolerance: 1e-12, density_tolerance: 1e-11,
            orbital_gradient_tolerance: 1e-11, max_iterations: 150,
            grid_response: true, verbosity: 0,
            grid: MolecularGridOptions { radial_points: 50, angular_points: 194,
                pruning: GridPruning::None, weight_cutoff: 0.0,
                ..MolecularGridOptions::default() },
            ..RksOptions::default()
        };
        let mut molecule = Molecule::new(xyz).basis("def2-svp");
        let result = restricted_kohn_sham_gga_gradient(&mut molecule, &options, Pbe, "PBE").unwrap();
        let t = result.rijk_gradient_timings.as_ref().unwrap();
        assert_eq!(t.setup_seconds, 0.0);
        assert_eq!(t.occupied_transform_seconds, 0.0);
        assert_eq!(result.eri_gradient_shell_quartets_evaluated, 0);
        for (atom, axis) in probes {
            let h = 2e-4;
            let energy = |offset| {
                let mut displaced = molecule.clone();
                displaced.atom[atom].coord[axis] += offset;
                restricted_kohn_sham_gga(&mut displaced, &options, Pbe, "PBE").unwrap().total_energy
            };
            let fd = (energy(h) - energy(-h)) / (2.0*h);
            let error = (fd - result.gradient[atom][axis]).abs();
            eprintln!("RI-PBE {representation:?} atom={atom} axis={axis}: analytic={:.12e} FD={fd:.12e} error={error:.3e}", result.gradient[atom][axis]);
            assert!(error < 2e-6);
        }
        for axis in 0..3 {
            assert!(result.gradient.iter().map(|g| g[axis]).sum::<f64>().abs() < 1e-8);
        }
        let rebuilt = restricted_kohn_sham_gga_gradient_from_result(
            &mut molecule, result.rks.clone(), &options, Pbe,
        ).unwrap();
        assert!(rebuilt.rijk_gradient_timings.unwrap().setup_seconds > 0.0);
        assert!(rebuilt.gradient.iter().flatten().zip(result.gradient.iter().flatten())
            .all(|(a,b)| (a-b).abs() < 1e-10));
        let mut wrong = options.clone();
        wrong.two_electron_mode = DftTwoElectronMode::Exact;
        assert!(restricted_kohn_sham_gga_gradient_from_result(
            &mut molecule, result.rks, &wrong, Pbe,
        ).is_err());
    }
}

fn unpruned_options() -> RksOptions {
    let mut options = RksOptions::default();
    options.grid.pruning = GridPruning::None;
    options
}

#[test]
fn water_svwn5_sto3g_matches_the_matched_reference() {
    // This calculation exercises the entire production path: normalized AO
    // evaluation, atom-centred quadrature, Becke partitioning, SVWN5 values and
    // potentials, pure Coulomb construction, DIIS, and generalized eigenvectors.
    let mut molecule = Molecule::new(WATER)
        .name("dft_water_svwn5_test")
        .charge(0)
        .multi(1)
        .basis("sto-3g");
    let options = RksOptions {
        grid: MolecularGridOptions {
            radial_points: 75,
            angular_points: 302,
            pruning: GridPruning::None,
            weight_cutoff: 0.0,
            ..MolecularGridOptions::default()
        },
        verbosity: 0,
        ..unpruned_options()
    };

    let result = molecule
        .density_functional_closed_shell(&options)
        .expect("the closed-shell water RKS calculation must converge");

    // This fixed all-electron reference uses the documented geometry, STO-3G,
    // unpruned 75 by 302 quadrature, original Becke partition, and SVWN5.
    // The tolerance allows harmless grid-ordering and SCF-accumulation noise.
    const REFERENCE_TOTAL_ENERGY: f64 = -74.725_018_846_282;
    assert!(result.converged);
    assert!((result.total_energy - REFERENCE_TOTAL_ENERGY).abs() < 5.0e-7);
    assert!((result.integrated_electron_count - 10.0).abs() < 5.0e-7);
    assert!(result.iterations <= 12);
    assert_eq!(result.orbital_energies.len(), 7);
    assert_eq!(result.density.dim(), (7, 7));
    assert_eq!(result.history.len(), result.iterations);

    // Evaluate the equivalent Kohn-Sham trace expression independently from
    // the component formula used by the SCF driver. Agreement catches a hidden
    // factor of two in J, Vxc, or the restricted density convention.
    let density_trace = |operator: &ndarray::Array2<f64>| {
        result
            .density
            .iter()
            .zip(operator.iter())
            .map(|(&density, &matrix)| density * matrix)
            .sum::<f64>()
    };
    let core_trace = density_trace(&result.core_hamiltonian);
    let kohn_sham_trace = density_trace(&result.kohn_sham_matrix);
    let xc_potential_trace = density_trace(&result.xc_matrix);
    let trace_energy =
        0.5 * (core_trace + kohn_sham_trace) + result.xc_energy - 0.5 * xc_potential_trace;
    assert!((trace_energy - result.electronic_energy).abs() < 2.0e-12);
}

#[test]
fn water_pbe_sto3g_matches_the_matched_reference() {
    // This is the generalized-gradient counterpart of the SVWN5 test above:
    // it exercises AO position derivatives, the density gradient invariant,
    // the PBE exchange and correlation kernels, and the modified GGA V_xc
    // contraction (mat + mat^T with the diagonal doubled), all together in
    // one converged SCF.
    let mut molecule = Molecule::new(WATER)
        .name("dft_water_pbe_test")
        .charge(0)
        .multi(1)
        .basis("sto-3g");
    let options = RksOptions {
        grid: MolecularGridOptions {
            radial_points: 75,
            angular_points: 302,
            pruning: GridPruning::None,
            weight_cutoff: 0.0,
            ..MolecularGridOptions::default()
        },
        verbosity: 0,
        ..unpruned_options()
    };

    let result = molecule
        .density_functional_closed_shell_pbe(&options)
        .expect("the closed-shell water PBE calculation must converge");

    // PySCF 2.12.1 RKS with xc='PBE,PBE', an explicit unpruned 75x302
    // Treutler-Ahlrichs/original-Becke grid matching Behemoth's own
    // documented quadrature choice, same geometry and STO-3G basis:
    // -75.218368874325 Hartree. That recipe was first checked against the
    // SVWN5 reference above (LDA,VWN5 on the identical grid), reproducing it
    // to 2.2e-7 Hartree, before being reused here for PBE.
    const REFERENCE_TOTAL_ENERGY: f64 = -75.218_368_874_325;
    assert!(result.converged);
    assert!((result.total_energy - REFERENCE_TOTAL_ENERGY).abs() < 5.0e-7);
    assert!((result.integrated_electron_count - 10.0).abs() < 5.0e-7);
    assert_eq!(result.orbital_energies.len(), 7);
    assert_eq!(result.density.dim(), (7, 7));

    let density_trace = |operator: &ndarray::Array2<f64>| {
        result
            .density
            .iter()
            .zip(operator.iter())
            .map(|(&density, &matrix)| density * matrix)
            .sum::<f64>()
    };
    let core_trace = density_trace(&result.core_hamiltonian);
    let kohn_sham_trace = density_trace(&result.kohn_sham_matrix);
    let xc_potential_trace = density_trace(&result.xc_matrix);
    let trace_energy =
        0.5 * (core_trace + kohn_sham_trace) + result.xc_energy - 0.5 * xc_potential_trace;
    assert!((trace_energy - result.electronic_energy).abs() < 2.0e-12);
}

#[cfg(feature = "libxc")]
#[test]
fn water_r2scan_def2svp_matches_the_matched_pyscf_reference() {
    let mut molecule = Molecule::new(WATER)
        .name("dft_water_r2scan_test")
        .charge(0)
        .multi(1)
        .basis("def2-svp");
    let options = RksOptions {
        verbosity: 0,
        ..unpruned_options()
    };
    let result = molecule
        .density_functional_closed_shell_libxc(&options, "mgga_x_r2scan+mgga_c_r2scan")
        .expect("the closed-shell water r2SCAN calculation must converge");

    // PySCF 2.12.1, explicit MGGA_X_R2SCAN,MGGA_C_R2SCAN components,
    // def2-SVP spherical AOs, the same geometry and Angstrom conversion, and
    // an unpruned 75x302 Treutler-Ahlrichs/original-Becke grid with PySCF's
    // separate density-based grid pruning disabled.
    const PYSCF_TOTAL_ENERGY: f64 = -76.315_184_205_397;
    assert!(result.converged);
    assert!((result.total_energy - PYSCF_TOTAL_ENERGY).abs() < 5.0e-9);
    assert!((result.integrated_electron_count - 10.0).abs() < 5.0e-7);
    assert_eq!(result.density.dim(), (24, 24));

    // The generalized-KS tau operator must obey the same stationary trace
    // identity as the LDA/GGA matrix builders.
    let trace = |operator: &ndarray::Array2<f64>| {
        result
            .density
            .iter()
            .zip(operator.iter())
            .map(|(&density, &matrix)| density * matrix)
            .sum::<f64>()
    };
    let trace_energy = 0.5 * (trace(&result.core_hamiltonian) + trace(&result.kohn_sham_matrix))
        + result.xc_energy
        - 0.5 * trace(&result.xc_matrix);
    assert!((trace_energy - result.electronic_energy).abs() < 2.0e-11);
}

#[cfg(feature = "libxc")]
#[test]
fn water_tau_mgga_gradients_match_the_matched_pyscf_references() {
    let options = RksOptions {
        grid_response: false, // Match the fixed-grid reference below.
        energy_tolerance: 1.0e-10,
        density_tolerance: 1.0e-8,
        verbosity: 0,
        ..unpruned_options()
    };
    // PySCF 2.12.1 RKS, spherical def2-SVP, matched unpruned
    // Treutler/original-Becke 75x302 grid, and grid_response=False.
    for (specification, oxygen_z, hydrogen_y, hydrogen_z) in [
        (
            "mgga_x_r2scan+mgga_c_r2scan",
            -3.554_517_083_215e-2,
            -3.190_373_913_073e-2,
            1.784_700_519_259e-2,
        ),
        (
            "mgga_x_tpss+mgga_c_tpss",
            -4.621_954_865_190e-2,
            -3.828_047_916_689e-2,
            2.310_746_213_348e-2,
        ),
        (
            "mgga_x_m06_l+mgga_c_m06_l",
            -3.248_944_284_059e-2,
            -2.935_241_924_088e-2,
            1.633_562_486_382e-2,
        ),
    ] {
        let mut molecule = Molecule::new(WATER).charge(0).multi(1).basis("def2-svp");
        let result = molecule
            .density_functional_closed_shell_libxc_gradient(&options, specification)
            .unwrap();
        assert!(result.rks.converged);
        assert!((result.gradient[0][2] - oxygen_z).abs() < 1.0e-7);
        assert!((result.gradient[1][1] - hydrogen_y).abs() < 1.0e-7);
        assert!((result.gradient[1][2] - hydrogen_z).abs() < 1.0e-7);
    }
}

#[cfg(feature = "libxc")]
#[test]
fn water_global_hybrid_energies_and_gradients_match_pyscf() {
    let options = RksOptions {
        grid_response: false, // Match the fixed-grid reference below.
        energy_tolerance: 1.0e-10,
        density_tolerance: 1.0e-8,
        verbosity: 0,
        ..unpruned_options()
    };
    // PySCF 2.12.1 with the same geometry, spherical def2-SVP basis,
    // explicit LibXC functional IDs, matched 75x302 grid, and
    // grid_response=False.
    for (specification, energy, oxygen_z, hydrogen_y, hydrogen_z, fraction) in [
        (
            "hyb_gga_xc_pbeh",
            -76.274_261_365_608,
            -3.238_786_189_930e-2,
            -3.060_009_219_796e-2,
            1.619_356_192_461e-2,
            0.25,
        ),
        (
            "hyb_gga_xc_b3lyp",
            -76.355_774_698_927,
            -3.676_648_951_969e-2,
            -3.359_590_556_802e-2,
            1.838_237_703_245e-2,
            0.20,
        ),
    ] {
        let mut molecule = Molecule::new(WATER).charge(0).multi(1).basis("def2-svp");
        let result = molecule
            .density_functional_closed_shell_libxc_gradient(&options, specification)
            .unwrap();
        assert!(result.rks.converged);
        assert!((result.rks.total_energy - energy).abs() < 5.0e-9);
        assert!((result.rks.exact_exchange_fraction - fraction).abs() < 1.0e-14);
        assert!((result.gradient[0][2] - oxygen_z).abs() < 1.0e-7);
        assert!((result.gradient[1][1] - hydrogen_y).abs() < 1.0e-7);
        assert!((result.gradient[1][2] - hydrogen_z).abs() < 1.0e-7);
    }
}

#[cfg(feature = "libxc")]
#[test]
fn water_tpssh_energy_and_gradient_match_pyscf() {
    let options = RksOptions {
        grid_response: false, // Match the fixed-grid reference below.
        energy_tolerance: 1.0e-10,
        density_tolerance: 1.0e-8,
        verbosity: 0,
        ..unpruned_options()
    };
    let mut molecule = Molecule::new(WATER).charge(0).multi(1).basis("def2-svp");
    let result = molecule
        .density_functional_closed_shell_libxc_gradient(&options, "hyb_mgga_xc_tpssh")
        .unwrap();

    // PySCF 2.12.1 RKS/HYB_MGGA_XC_TPSSH, spherical def2-SVP, matched
    // unpruned 75x302 Treutler/original-Becke grid, grid_response=False.
    assert!(result.rks.converged);
    assert!((result.rks.total_energy + 76.350_599_152_757).abs() < 5.0e-9);
    assert!((result.rks.exact_exchange_fraction - 0.10).abs() < 1.0e-14);
    assert!((result.gradient[0][2] + 4.012_464_055_008e-2).abs() < 1.0e-7);
    assert!((result.gradient[1][1] + 3.515_450_722_152e-2).abs() < 1.0e-7);
    assert!((result.gradient[1][2] - 2.006_031_189_904e-2).abs() < 1.0e-7);
}

#[cfg(feature = "libxc")]
#[test]
fn libxc_and_legacy_lda_match_through_the_full_scf() {
    use crate::correlation::dft::functionals::LdaFunctionalChoice;

    fn run(functional: LdaFunctionalChoice) -> super::RksResult {
        let mut molecule = Molecule::new(WATER)
            .name("dft_water_lda_parity_test")
            .charge(0)
            .multi(1)
            .basis("sto-3g");
        let options = RksOptions {
            grid: MolecularGridOptions {
                radial_points: 50,
                angular_points: 110,
                pruning: GridPruning::None,
                weight_cutoff: 0.0,
                ..MolecularGridOptions::default()
            },
            functional,
            verbosity: 0,
            ..unpruned_options()
        };
        molecule
            .density_functional_closed_shell(&options)
            .expect("the LDA parity calculation must converge")
    }

    for (production, legacy, label) in [
        (
            LdaFunctionalChoice::Svwn5,
            LdaFunctionalChoice::Svwn5Legacy,
            "SVWN5",
        ),
        (
            LdaFunctionalChoice::SlaterPw92,
            LdaFunctionalChoice::SlaterPw92Legacy,
            "SPW92",
        ),
    ] {
        let libxc = run(production);
        let native = run(legacy);
        let energy_difference = (libxc.total_energy - native.total_energy).abs();
        assert!(
            energy_difference < 2.0e-6,
            "{label} total energies differ by {energy_difference:.3e} Hartree"
        );
        let xc_energy_difference = (libxc.xc_energy - native.xc_energy).abs();
        assert!(
            xc_energy_difference < 2.0e-6,
            "{label} XC energies differ by {xc_energy_difference:.3e} Hartree"
        );
        let matrix_difference = (&libxc.xc_matrix - &native.xc_matrix)
            .iter()
            .fold(0.0_f64, |worst, value| worst.max(value.abs()));
        assert!(
            matrix_difference < 2.0e-6,
            "{label} XC matrices differ by up to {matrix_difference:.3e}"
        );
    }
}

#[test]
fn rijk_lda_converges_to_the_exact_water_reference() {
    let options = RksOptions {
        verbosity: 0,
        ..unpruned_options()
    };
    let mut exact_molecule = Molecule::new(WATER).basis("def2-svp");
    let exact = restricted_kohn_sham_lda(&mut exact_molecule, &options).unwrap();

    let rijk_options = RksOptions {
        two_electron_mode: DftTwoElectronMode::Rijk(RiJkOptions::default()),
        ..options
    };
    let mut rijk_molecule = Molecule::new(WATER).basis("def2-svp");
    let rijk = restricted_kohn_sham_lda(&mut rijk_molecule, &rijk_options).unwrap();

    assert!(rijk.converged);
    let error = (rijk.total_energy - exact.total_energy).abs();
    assert!(
        error < 2.0e-3,
        "RI-JK LDA total energy error = {error:e} Hartree"
    );
}

#[test]
fn rijk_hybrid_gga_converges_to_the_exact_water_reference() {
    let options = RksOptions {
        verbosity: 0,
        ..unpruned_options()
    };
    let mut exact_molecule = Molecule::new(WATER).basis("def2-svp");
    let exact =
        restricted_kohn_sham_hybrid_gga(&mut exact_molecule, &options, Pbe, "test-hybrid", 0.25)
            .unwrap();

    let rijk_options = RksOptions {
        two_electron_mode: DftTwoElectronMode::Rijk(RiJkOptions::default()),
        ..options
    };
    let mut rijk_molecule = Molecule::new(WATER).basis("def2-svp");
    let rijk = restricted_kohn_sham_hybrid_gga(
        &mut rijk_molecule,
        &rijk_options,
        Pbe,
        "test-hybrid",
        0.25,
    )
    .unwrap();

    assert!(rijk.converged);
    let error = (rijk.total_energy - exact.total_energy).abs();
    assert!(
        error < 2.0e-3,
        "RI-JK hybrid GGA total energy error = {error:e} Hartree"
    );
}

#[test]
fn direct_minimisation_rescues_a_starved_scf() {
    // Starving DIIS of iterations is the cleanest way to exercise the fallback
    // without needing a genuinely pathological molecule: the SCF gives up, the
    // fallback takes its orbitals and minimises the energy directly. The answer
    // must agree with a normally converged run, because both are looking for
    // the same stationary point by different routes.
    use super::restricted_kohn_sham_gga;

    let base = RksOptions {
        energy_tolerance: 1.0e-11,
        density_tolerance: 1.0e-9,
        orbital_gradient_tolerance: 1.0e-8,
        verbosity: 0,
        ..RksOptions::default()
    };

    let mut converged_molecule = Molecule::new(WATER).basis("sto-3g");
    let converged = restricted_kohn_sham_gga(
        &mut converged_molecule,
        &RksOptions { max_iterations: 100, ..base.clone() },
        Pbe,
        "PBE",
    )
    .expect("the ordinary SCF converges");

    let mut starved_molecule = Molecule::new(WATER).basis("sto-3g");
    let rescued = restricted_kohn_sham_gga(
        &mut starved_molecule,
        &RksOptions { max_iterations: 3, ..base },
        Pbe,
        "PBE",
    )
    .expect("the starved SCF is rescued by direct minimisation");

    let difference = (rescued.total_energy - converged.total_energy).abs();
    assert!(
        difference < 1.0e-8,
        "direct minimisation gave {} against the converged SCF {}, difference {difference:.3e}",
        rescued.total_energy,
        converged.total_energy
    );

    // The failed solve is followed by actual SCF updates at the requested
    // tolerances. The energy and all denominators must describe that build.
    let last = rescued.history.last().unwrap();
    assert!(rescued.iterations > 3 && rescued.iterations == rescued.history.len());
    assert_eq!(last.iteration, rescued.iterations);
    assert_eq!(last.total_energy, rescued.total_energy);
    assert!(last.energy_change < 1.0e-11);
    assert!(last.density_rms < 1.0e-9);
    assert!(last.commutator_rms < 1.0e-8);
    let c = &rescued.molecular_orbitals;
    let f_mo = c.t().dot(&rescued.kohn_sham_matrix.dot(c));
    for (i, &eps) in rescued.orbital_energies.iter().enumerate() {
        assert!((f_mo[(i, i)] - eps).abs() < 1e-10);
        assert!((eps - converged.orbital_energies[i]).abs() < 1e-7);
    }
    assert!(rescued.orbital_energies.windows(2).all(|w| w[0] <= w[1] + 1e-12));
}

/// Options that converge normally, differing only in the iteration budget.
fn starvable_options(max_iterations: usize) -> RksOptions {
    RksOptions {
        energy_tolerance: 1.0e-11,
        density_tolerance: 1.0e-9,
        orbital_gradient_tolerance: 1.0e-8,
        max_iterations,
        verbosity: 0,
        ..RksOptions::default()
    }
}

#[test]
fn the_fallback_can_be_switched_off() {
    // With the fallback disabled a starved SCF must fail exactly as it did
    // before, and with its own message rather than a minimisation diagnostic.
    // Anyone investigating why an SCF will not converge needs that failure to
    // stay a failure.
    let mut molecule = Molecule::new(WATER).basis("sto-3g");
    let error = restricted_kohn_sham_lda(
        &mut molecule,
        &RksOptions {
            scf_direct_minimisation_fallback: false,
            ..starvable_options(3)
        },
    )
    .expect_err("a starved SCF with the fallback off must fail");

    let message = error.to_string();
    assert!(
        message.contains("did not converge"),
        "expected the original SCF failure, got: {message}"
    );
    assert!(
        !message.contains("direct minimisation"),
        "the fallback must not run when switched off, got: {message}"
    );
}

#[test]
fn direct_minimisation_rescues_a_starved_lda_scf() {
    // The LDA driver shares the rescue path with GGA and meta-GGA; this checks
    // the wiring, not the minimiser, which has its own tests.
    let mut converged_molecule = Molecule::new(WATER).basis("sto-3g");
    let converged = restricted_kohn_sham_lda(&mut converged_molecule, &starvable_options(100))
        .expect("the ordinary SCF converges");

    let mut starved_molecule = Molecule::new(WATER).basis("sto-3g");
    let rescued = restricted_kohn_sham_lda(&mut starved_molecule, &starvable_options(3))
        .expect("the starved SCF is rescued");

    let difference = (rescued.total_energy - converged.total_energy).abs();
    assert!(
        difference < 1.0e-8,
        "rescued {} against converged {}, difference {difference:.3e}",
        rescued.total_energy,
        converged.total_energy
    );
}
