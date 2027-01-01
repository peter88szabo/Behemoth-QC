use super::{
    restricted_hartree_fock, restricted_open_shell_hartree_fock, unrestricted_hartree_fock,
    HartreeFockTwoElectronMode, RhfBasisRepresentation, RhfEriAlgorithm, RhfInitialGuess,
    RhfOptions, RhfScfAccelerator,
};
use crate::correlation::rijk::RiJkOptions;
use crate::molecule::Molecule;

#[test]
fn default_scf_uses_native_sad_and_ten_diis_vectors() {
    let rhf = RhfOptions::default();
    let rks = crate::correlation::dft::RksOptions::default();
    let nao = crate::integrals::nao_engine::scf::NaoRhfOptions::default();
    assert_eq!(
        rhf.initial_guess,
        RhfInitialGuess::SuperpositionAtomicDensity
    );
    assert_eq!(
        rks.initial_guess,
        RhfInitialGuess::SuperpositionAtomicDensity
    );
    assert_eq!(rhf.diis_subspace, 10);
    assert_eq!(rks.diis_subspace, 10);
    assert_eq!(nao.scf.diis_subspace, 10);
}

#[test]
fn h2_sto3g_matches_the_standard_rhf_reference() {
    // A separation of 0.740848 Angstrom is 1.4 bohr to the precision needed by
    // this regression. The reference is the conventional H2 STO-3G minimum
    // basis RHF result at that separation.
    let mut molecule = Molecule::new(
        "2
H2 at 1.4 bohr
H 0.000000 0.000000 0.000000
H 0.000000 0.000000 0.740848
",
    )
    .charge(0)
    .multi(1)
    .basis("sto-3g");

    let result = restricted_hartree_fock(&mut molecule, &RhfOptions::default()).unwrap();

    assert!(result.converged);
    assert!((result.total_energy - (-1.116_714_325)).abs() < 2.0e-6);
    assert_eq!(result.occupied_orbitals, 1);
    assert_eq!(result.density.dim(), (2, 2));
    assert_eq!(result.fock.dim(), (2, 2));
    assert!((molecule.energy - result.total_energy).abs() < 1.0e-14);
    assert_eq!(molecule.moocc, vec![2, 0]);
}

#[test]
fn converged_h2_density_contains_two_electrons() {
    let mut molecule = Molecule::new(
        "2
H2
H 0.000000 0.000000 0.000000
H 0.000000 0.000000 0.740848
",
    )
    .basis("sto-3g");
    let result = molecule
        .hartree_fock_closed_shell(&RhfOptions::default())
        .unwrap();

    // In a nonorthogonal AO basis the electron count is the trace of P S.
    let electron_count = result
        .density
        .dot(&result.overlap)
        .diag()
        .iter()
        .sum::<f64>();
    assert!((electron_count - 2.0).abs() < 1.0e-10);

    // Canonical generalized eigenvectors satisfy C transpose S C equals I.
    let metric = result
        .molecular_orbitals
        .t()
        .dot(&result.overlap)
        .dot(&result.molecular_orbitals);
    for row in 0..metric.nrows() {
        for column in 0..metric.ncols() {
            let expected = if row == column { 1.0 } else { 0.0 };
            assert!((metric[(row, column)] - expected).abs() < 1.0e-10);
        }
    }
}

#[test]
fn every_rhf_initial_guess_reaches_the_same_water_solution() {
    let geometry = "3
water
O 0.00000 0.00000 0.12008
H 0.00000 0.71604 -0.48061
H 0.00000 -0.71604 -0.48061
";
    let guesses = [
        RhfInitialGuess::CoreHamiltonian,
        RhfInitialGuess::DiagonalAtomicDensity,
        RhfInitialGuess::SuperpositionAtomicDensity,
        RhfInitialGuess::MinimalBasisProjection,
        RhfInitialGuess::Huckel,
        RhfInitialGuess::Gfn1Xtb,
    ];
    let mut reference_energy: Option<f64> = None;
    for guess in guesses {
        let mut molecule = Molecule::new(geometry).basis("sto-3g");
        let result = restricted_hartree_fock(
            &mut molecule,
            &RhfOptions {
                initial_guess: guess,
                verbosity: 0,
                ..RhfOptions::default()
            },
        )
        .unwrap_or_else(|error| panic!("{} guess failed: {error}", guess.name()));
        if let Some(reference) = reference_energy {
            assert!(
                (result.total_energy - reference).abs() < 1.0e-9,
                "{} guess converged to {} instead of {reference}",
                guess.name(),
                result.total_energy
            );
        } else {
            reference_energy = Some(result.total_energy);
        }
    }
}

#[test]
fn broyden_density_mixing_converges_water_to_the_diis_solution() {
    let geometry = "3
water
O 0.00000 0.00000 0.12008
H 0.00000 0.71604 -0.48061
H 0.00000 -0.71604 -0.48061
";
    let mut diis_molecule = Molecule::new(geometry).basis("sto-3g");
    let mut broyden_molecule = Molecule::new(geometry).basis("sto-3g");
    let diis = restricted_hartree_fock(
        &mut diis_molecule,
        &RhfOptions {
            verbosity: 0,
            ..RhfOptions::default()
        },
    )
    .unwrap();
    let broyden = restricted_hartree_fock(
        &mut broyden_molecule,
        &RhfOptions {
            scf_accelerator: RhfScfAccelerator::Broyden,
            verbosity: 0,
            ..RhfOptions::default()
        },
    )
    .unwrap();
    assert!((broyden.total_energy - diis.total_energy).abs() < 1.0e-9);
}

#[test]
fn closed_shell_driver_rejects_an_open_shell_request() {
    let mut hydrogen = Molecule::new(
        "1
H atom
H 0.0 0.0 0.0
",
    )
    .multi(2)
    .basis("sto-3g");
    let error = restricted_hartree_fock(&mut hydrogen, &RhfOptions::default()).unwrap_err();
    assert!(error.to_string().contains("multiplicity 1"));
}

#[test]
fn obara_saika_and_mcmurchie_give_the_same_water_rhf_result() {
    let geometry = "3
water
O 0.00000 0.00000 0.12008
H 0.00000 0.71604 -0.48061
H 0.00000 -0.71604 -0.48061
";
    let mut mcmurchie_molecule = Molecule::new(geometry).basis("sto-3g");
    let mut obara_saika_molecule = Molecule::new(geometry).basis("sto-3g");

    let mcmurchie = restricted_hartree_fock(
        &mut mcmurchie_molecule,
        &RhfOptions {
            verbosity: 0,
            ..RhfOptions::default()
        },
    )
    .unwrap();
    let obara_saika = restricted_hartree_fock(
        &mut obara_saika_molecule,
        &RhfOptions {
            eri_algorithm: RhfEriAlgorithm::ObaraSaika,
            verbosity: 0,
            ..RhfOptions::default()
        },
    )
    .unwrap();

    assert_eq!(mcmurchie.iterations, obara_saika.iterations);
    assert!((mcmurchie.total_energy - obara_saika.total_energy).abs() < 1.0e-11);
    for (&reference, &value) in mcmurchie
        .orbital_energies
        .iter()
        .zip(&obara_saika.orbital_energies)
    {
        assert!((reference - value).abs() < 1.0e-10);
    }
}

#[test]
fn spherical_mcmurchie_fallback_matches_hybrid_os_for_water_def2_svp() {
    let geometry = "3
water
O 0.00000 0.00000 0.12008
H 0.00000 0.71604 -0.48061
H 0.00000 -0.71604 -0.48061
";
    let run = |algorithm| {
        let mut molecule = Molecule::new(geometry).basis("def2-svp");
        restricted_hartree_fock(
            &mut molecule,
            &RhfOptions {
                basis_representation: RhfBasisRepresentation::Spherical,
                eri_algorithm: algorithm,
                energy_tolerance: 1.0e-10,
                density_tolerance: 1.0e-8,
                verbosity: 0,
                ..RhfOptions::default()
            },
        )
        .unwrap()
    };
    let mcmurchie = run(RhfEriAlgorithm::McMurchieDavidson);
    let hybrid = run(RhfEriAlgorithm::HybridObaraSaika);
    assert_eq!(mcmurchie.density.dim(), (24, 24));
    assert!((mcmurchie.total_energy - hybrid.total_energy).abs() < 1.0e-10);
}

#[test]
fn integral_direct_os_matches_the_unscreened_tensor_contraction() {
    let geometry = "3
water
O 0.00000 0.00000 0.12008
H 0.00000 0.71604 -0.48061
H 0.00000 -0.71604 -0.48061
";
    let mut direct_molecule = Molecule::new(geometry).basis("sto-3g");
    let mut tensor_molecule = Molecule::new(geometry).basis("sto-3g");

    let direct = restricted_hartree_fock(
        &mut direct_molecule,
        &RhfOptions {
            eri_algorithm: RhfEriAlgorithm::ObaraSaika,
            use_integral_direct_fock: true,
            // Same start as the stored run, so the two can be compared
            // iteration by iteration (the RI-JK start has its own test).
            rijk_start_for_direct: false,
            retain_ao_eri_tensor: false,
            eri_screening_tolerance: 0.0,
            verbosity: 0,
            ..RhfOptions::default()
        },
    )
    .unwrap();
    let tensor = restricted_hartree_fock(
        &mut tensor_molecule,
        &RhfOptions {
            eri_algorithm: RhfEriAlgorithm::ObaraSaika,
            use_integral_direct_fock: false,
            retain_ao_eri_tensor: true,
            eri_screening_tolerance: 0.0,
            verbosity: 0,
            ..RhfOptions::default()
        },
    )
    .unwrap();

    assert!(!direct.has_ao_eri_tensor());
    assert!(tensor.has_ao_eri_tensor());
    assert_eq!(direct.iterations, tensor.iterations);
    assert!((direct.total_energy - tensor.total_energy).abs() < 1.0e-12);
    for (&direct_value, &tensor_value) in direct.fock.iter().zip(tensor.fock.iter()) {
        assert!((direct_value - tensor_value).abs() < 1.0e-12);
    }
}

#[test]
fn hybrid_os_matches_pure_os_for_water_sto3g() {
    let geometry = "3
water
O 0.00000 0.00000 0.12008
H 0.00000 0.71604 -0.48061
H 0.00000 -0.71604 -0.48061
";
    let mut pure_os_molecule = Molecule::new(geometry).basis("sto-3g");
    let mut hybrid_molecule = Molecule::new(geometry).basis("sto-3g");

    let pure_os = restricted_hartree_fock(
        &mut pure_os_molecule,
        &RhfOptions {
            eri_algorithm: RhfEriAlgorithm::ObaraSaika,
            eri_screening_tolerance: 0.0,
            verbosity: 0,
            ..RhfOptions::default()
        },
    )
    .unwrap();
    let hybrid = restricted_hartree_fock(
        &mut hybrid_molecule,
        &RhfOptions {
            eri_algorithm: RhfEriAlgorithm::HybridObaraSaika,
            eri_screening_tolerance: 0.0,
            verbosity: 0,
            ..RhfOptions::default()
        },
    )
    .unwrap();

    assert_eq!(pure_os.iterations, hybrid.iterations);
    assert!((pure_os.total_energy - hybrid.total_energy).abs() < 1.0e-11);
    for (&reference, &value) in pure_os.fock.iter().zip(hybrid.fock.iter()) {
        assert!((reference - value).abs() < 1.0e-11);
    }
}

#[test]
fn hybrid_integral_direct_fock_matches_hybrid_tensor_contraction() {
    let geometry = "3
water
O 0.00000 0.00000 0.12008
H 0.00000 0.71604 -0.48061
H 0.00000 -0.71604 -0.48061
";
    let mut direct_molecule = Molecule::new(geometry).basis("sto-3g");
    let mut tensor_molecule = Molecule::new(geometry).basis("sto-3g");

    let direct = restricted_hartree_fock(
        &mut direct_molecule,
        &RhfOptions {
            eri_algorithm: RhfEriAlgorithm::HybridObaraSaika,
            use_integral_direct_fock: true,
            rijk_start_for_direct: false,
            eri_screening_tolerance: 0.0,
            verbosity: 0,
            ..RhfOptions::default()
        },
    )
    .unwrap();
    let tensor = restricted_hartree_fock(
        &mut tensor_molecule,
        &RhfOptions {
            eri_algorithm: RhfEriAlgorithm::HybridObaraSaika,
            use_integral_direct_fock: false,
            eri_screening_tolerance: 0.0,
            verbosity: 0,
            ..RhfOptions::default()
        },
    )
    .unwrap();

    assert_eq!(direct.iterations, tensor.iterations);
    assert!((direct.total_energy - tensor.total_energy).abs() < 1.0e-12);
    for (&direct_value, &tensor_value) in direct.fock.iter().zip(tensor.fock.iter()) {
        assert!((direct_value - tensor_value).abs() < 1.0e-12);
    }
}

#[test]
fn rijk_rhf_converges_to_the_exact_water_reference() {
    let geometry = "3
water
O 0.00000 0.00000 0.12008
H 0.00000 0.71604 -0.48061
H 0.00000 -0.71604 -0.48061
";
    let mut exact_molecule = Molecule::new(geometry).basis("def2-svp");
    let exact = restricted_hartree_fock(
        &mut exact_molecule,
        &RhfOptions {
            eri_algorithm: RhfEriAlgorithm::HybridObaraSaika,
            verbosity: 0,
            ..RhfOptions::default()
        },
    )
    .unwrap();

    let mut rijk_molecule = Molecule::new(geometry).basis("def2-svp");
    let rijk = restricted_hartree_fock(
        &mut rijk_molecule,
        &RhfOptions {
            eri_algorithm: RhfEriAlgorithm::HybridObaraSaika,
            two_electron_mode: HartreeFockTwoElectronMode::Rijk(RiJkOptions::default()),
            verbosity: 0,
            ..RhfOptions::default()
        },
    )
    .unwrap();

    assert!(rijk.converged);
    let error = (rijk.total_energy - exact.total_energy).abs();
    assert!(
        error < 2.0e-3,
        "RI-JK RHF total energy error = {error:e} Hartree"
    );
}

#[test]
fn rijk_uhf_converges_to_the_exact_radical_reference() {
    let geometry = "2
hydroxyl
O 0.000000 0.000000 0.000000
H 0.000000 0.000000 0.970000
";
    let mut exact_molecule = Molecule::new(geometry).basis("def2-svp").multi(2);
    let exact = unrestricted_hartree_fock(
        &mut exact_molecule,
        &RhfOptions {
            eri_algorithm: RhfEriAlgorithm::HybridObaraSaika,
            verbosity: 0,
            ..RhfOptions::default()
        },
    )
    .unwrap();

    let mut rijk_molecule = Molecule::new(geometry).basis("def2-svp").multi(2);
    let rijk = unrestricted_hartree_fock(
        &mut rijk_molecule,
        &RhfOptions {
            eri_algorithm: RhfEriAlgorithm::HybridObaraSaika,
            two_electron_mode: HartreeFockTwoElectronMode::Rijk(RiJkOptions::default()),
            verbosity: 0,
            ..RhfOptions::default()
        },
    )
    .unwrap();

    assert!(rijk.converged);
    let error = (rijk.total_energy - exact.total_energy).abs();
    assert!(
        error < 2.0e-3,
        "RI-JK UHF total energy error = {error:e} Hartree"
    );
}

#[test]
fn rijk_rohf_converges_to_the_exact_radical_reference() {
    let geometry = "2
hydroxyl
O 0.000000 0.000000 0.000000
H 0.000000 0.000000 0.970000
";
    let mut exact_molecule = Molecule::new(geometry).basis("def2-svp").multi(2);
    let exact = restricted_open_shell_hartree_fock(
        &mut exact_molecule,
        &RhfOptions {
            eri_algorithm: RhfEriAlgorithm::HybridObaraSaika,
            verbosity: 0,
            ..RhfOptions::default()
        },
    )
    .unwrap();

    let mut rijk_molecule = Molecule::new(geometry).basis("def2-svp").multi(2);
    let rijk = restricted_open_shell_hartree_fock(
        &mut rijk_molecule,
        &RhfOptions {
            eri_algorithm: RhfEriAlgorithm::HybridObaraSaika,
            two_electron_mode: HartreeFockTwoElectronMode::Rijk(RiJkOptions::default()),
            verbosity: 0,
            ..RhfOptions::default()
        },
    )
    .unwrap();

    assert!(rijk.converged);
    let error = (rijk.total_energy - exact.total_energy).abs();
    assert!(
        error < 2.0e-3,
        "RI-JK ROHF total energy error = {error:e} Hartree"
    );
}

/// Options that converge normally, differing only in the iteration budget.
fn starvable_rhf_options(max_iterations: usize) -> RhfOptions {
    RhfOptions {
        max_iterations,
        energy_tolerance: 1.0e-12,
        density_tolerance: 1.0e-11,
        orbital_gradient_tolerance: 1.0e-10,
        verbosity: 0,
        ..RhfOptions::default()
    }
}

const FALLBACK_WATER: &str = "3
water
O 0.00000 0.00000 0.12008
H 0.00000 0.71604 -0.48061
H 0.00000 -0.71604 -0.48061
";

#[test]
fn a_non_convergent_rhf_is_an_error_when_the_fallback_is_off() {
    // Regression guard. The shared restricted-SCF driver used to raise on
    // non-convergence; it now *returns* the failed state so a caller with a
    // fallback can use the orbitals it reached. When that change was made this
    // call site was missed, and a starved RHF quietly stored its wavefunction
    // and reported a total energy for an SCF that never converged. Nothing in
    // the library suite noticed, because no test asked an RHF to fail.
    let mut molecule = Molecule::new(FALLBACK_WATER).basis("sto-3g");
    let error = molecule
        .hartree_fock_closed_shell(&RhfOptions {
            scf_direct_minimisation_fallback: false,
            ..starvable_rhf_options(2)
        })
        .expect_err("a two-iteration RHF with the fallback off must not report success");
    assert!(
        error.to_string().contains("did not converge"),
        "expected a non-convergence error, got: {error}"
    );
}

#[test]
fn direct_minimisation_rescues_a_starved_rhf() {
    // Hartree-Fock is the one-spin-channel case of the same engine the
    // Kohn-Sham drivers use. Starving DIIS forces the fallback; it must land on
    // the same solution a normal run finds.
    let mut converged_molecule = Molecule::new(FALLBACK_WATER).basis("sto-3g");
    let converged = converged_molecule
        .hartree_fock_closed_shell(&starvable_rhf_options(100))
        .expect("the ordinary SCF converges");

    let mut starved_molecule = Molecule::new(FALLBACK_WATER).basis("sto-3g");
    let rescued = starved_molecule
        .hartree_fock_closed_shell(&starvable_rhf_options(2))
        .expect("the starved SCF is rescued by direct minimisation");

    let difference = (rescued.total_energy - converged.total_energy).abs();
    assert!(
        difference < 1.0e-8,
        "rescued {} against converged {}, difference {difference:.3e}",
        rescued.total_energy,
        converged.total_energy
    );
    // The failed solve is followed by actual SCF updates at the requested
    // tolerances. The energy and all denominators must describe that build.
    let last = rescued.history.last().unwrap();
    assert!(rescued.iterations > 2 && rescued.iterations == rescued.history.len());
    assert_eq!(last.iteration, rescued.iterations);
    assert_eq!(last.total_energy, rescued.total_energy);
    assert!(last.energy_change < 1.0e-12);
    assert!(last.density_rms < 1.0e-11);
    assert!(last.commutator_rms < 1.0e-10);
    let c = &rescued.molecular_orbitals;
    let f_mo = c.t().dot(&rescued.fock.dot(c));
    for (i, &eps) in rescued.orbital_energies.iter().enumerate() {
        assert!((f_mo[(i, i)] - eps).abs() < 1e-10);
        assert!((eps - converged.orbital_energies[i]).abs() < 1e-7);
    }
    assert!(rescued.orbital_energies.windows(2).all(|w| w[0] <= w[1] + 1e-12));
}

#[test]
fn direct_minimisation_rescues_a_starved_uhf() {
    // Two spin channels through the same engine RHF and the Kohn-Sham drivers
    // use. Starving DIIS forces the fallback; the rescued run must land on the
    // solution a normal run finds, and must stay a genuine doublet.
    let geometry = "2
hydroxyl
O 0.000000 0.000000 0.000000
H 0.000000 0.000000 0.970000
";

    let mut converged_molecule = Molecule::new(geometry).basis("sto-3g").multi(2);
    let converged = unrestricted_hartree_fock(
        &mut converged_molecule,
        &starvable_rhf_options(100),
    )
    .expect("the ordinary UHF converges");

    let mut starved_molecule = Molecule::new(geometry).basis("sto-3g").multi(2);
    let rescued = unrestricted_hartree_fock(&mut starved_molecule, &starvable_rhf_options(2))
        .expect("the starved UHF is rescued by direct minimisation");

    let difference = (rescued.total_energy - converged.total_energy).abs();
    assert!(
        difference < 1.0e-8,
        "rescued {} against converged {}, difference {difference:.3e}",
        rescued.total_energy,
        converged.total_energy
    );
    assert!(
        (rescued.spin_squared - converged.spin_squared).abs() < 1.0e-6,
        "the rescue changed <S^2>: {} against {}",
        rescued.spin_squared,
        converged.spin_squared
    );
}

#[test]
fn a_non_convergent_uhf_is_an_error_when_the_fallback_is_off() {
    let geometry = "2
hydroxyl
O 0.000000 0.000000 0.000000
H 0.000000 0.000000 0.970000
";
    let mut molecule = Molecule::new(geometry).basis("sto-3g").multi(2);
    let error = unrestricted_hartree_fock(
        &mut molecule,
        &RhfOptions {
            scf_direct_minimisation_fallback: false,
            ..starvable_rhf_options(2)
        },
    )
    .expect_err("a two-iteration UHF with the fallback off must not report success");
    assert!(
        error.to_string().contains("did not converge"),
        "expected a non-convergence error, got: {error}"
    );
}

#[test]
fn direct_minimisation_rescues_a_starved_rohf() {
    // Restricted open shell is the coupled case: one set of spatial orbitals,
    // two spin populations. Starving DIIS forces the fallback, and the rescued
    // run must land on the solution a normal run finds -- with the same spin
    // diagnostic, since a rescue that quietly broke spin symmetry would be a
    // different state, not the same answer by another route.
    let geometry = "2
hydroxyl
O 0.000000 0.000000 0.000000
H 0.000000 0.000000 0.970000
";

    let mut converged_molecule = Molecule::new(geometry).basis("sto-3g").multi(2);
    let converged = restricted_open_shell_hartree_fock(
        &mut converged_molecule,
        &starvable_rhf_options(100),
    )
    .expect("the ordinary ROHF converges");

    let mut starved_molecule = Molecule::new(geometry).basis("sto-3g").multi(2);
    let rescued =
        restricted_open_shell_hartree_fock(&mut starved_molecule, &starvable_rhf_options(2))
            .expect("the starved ROHF is rescued by direct minimisation");

    let difference = (rescued.total_energy - converged.total_energy).abs();
    assert!(
        difference < 1.0e-8,
        "rescued {} against converged {}, difference {difference:.3e}",
        rescued.total_energy,
        converged.total_energy
    );
    assert_eq!(
        (rescued.closed_orbitals, rescued.open_orbitals),
        (converged.closed_orbitals, converged.open_orbitals)
    );
}

#[test]
fn a_non_convergent_rohf_is_an_error_when_the_fallback_is_off() {
    let geometry = "2
hydroxyl
O 0.000000 0.000000 0.000000
H 0.000000 0.000000 0.970000
";
    let mut molecule = Molecule::new(geometry).basis("sto-3g").multi(2);
    let error = restricted_open_shell_hartree_fock(
        &mut molecule,
        &RhfOptions {
            scf_direct_minimisation_fallback: false,
            ..starvable_rhf_options(2)
        },
    )
    .expect_err("a two-iteration ROHF with the fallback off must not report success");
    assert!(
        error.to_string().contains("did not converge"),
        "expected a non-convergence error, got: {error}"
    );
}

/// A direct run first converges with RI-JK and then finishes with exact
/// incremental direct builds; it must land on the stored-integral solution.
#[test]
fn rijk_started_direct_scf_reaches_the_stored_integral_solution() {
    let geometry = "3
water
O 0.00000 0.00000 0.12008
H 0.00000 0.71604 -0.48061
H 0.00000 -0.71604 -0.48061
";
    let run = |direct: bool| {
        let mut molecule = Molecule::new(geometry).basis("cc-pvdz");
        restricted_hartree_fock(
            &mut molecule,
            &RhfOptions {
                eri_algorithm: RhfEriAlgorithm::HybridObaraSaika,
                use_integral_direct_fock: direct,
                energy_tolerance: 1.0e-11,
                density_tolerance: 1.0e-9,
                verbosity: 0,
                ..RhfOptions::default()
            },
        )
        .unwrap()
    };
    let direct = run(true);
    let stored = run(false);
    assert!(
        (direct.total_energy - stored.total_energy).abs() < 1.0e-10,
        "direct {} stored {}",
        direct.total_energy,
        stored.total_energy
    );
    for (&a, &b) in direct.fock.iter().zip(stored.fock.iter()) {
        assert!((a - b).abs() < 1.0e-7);
    }
    assert!(direct.iterations < stored.iterations);
}
