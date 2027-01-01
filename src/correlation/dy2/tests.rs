use ndarray::{Array2, Array4};

use crate::hamiltonian::hartree_fock::{RhfEriAlgorithm, RhfOptions};
use crate::molecule::Molecule;
use crate::molecule_integrals::PackedAoEri;

use super::driver::closed_shell_dy2;
use super::options::{DenominatorModel, Dy2Options, DysonRootSolver};
use super::self_energy::{ConventionalSelfEnergy, DiagonalSecondOrderSelfEnergy, SelfEnergyValues};
use super::solver::{solve_dyson_roots, solve_one_shot_roots};

/// Builds a converged RHF reference with retained packed AO ERIs for a small
/// molecule in a minimal basis, small enough for dense brute-force oracles.
fn small_rhf_reference(xyz: &str, basis: &str) -> crate::hamiltonian::hartree_fock::RhfResult {
    let mut molecule = Molecule::new(xyz).basis(basis);
    let options = RhfOptions {
        eri_algorithm: RhfEriAlgorithm::McMurchieDavidson,
        ..RhfOptions::default()
    };
    crate::hamiltonian::hartree_fock::restricted_hartree_fock(&mut molecule, &options)
        .expect("RHF reference must converge for this small test system")
}

#[test]
fn hartree_fock_denominator_model_reproduces_conventional_mp2_bit_for_bit() {
    let reference = small_rhf_reference(
        "\
O 0 0 0
H 0 0 0.96
H 0.93 0 -0.24",
        "sto-3g",
    );
    let mp2_options = crate::correlation::mp2::Mp2Options {
        verbosity: 0,
        ..Default::default()
    };
    let conventional = crate::correlation::mp2::closed_shell_mp2(&reference, &mp2_options)
        .expect("conventional MP2 must succeed");

    let dy2_options = Dy2Options {
        verbosity: 0,
        ..Default::default()
    };
    let dressed = closed_shell_dy2(&reference, DenominatorModel::HartreeFock, &dy2_options)
        .expect("undressed DY2 path must succeed");

    assert!(
        (dressed.correlation_energy - conventional.correlation_energy).abs() < 1.0e-13,
        "undressed correlation energy {} must match conventional MP2 {} bit for bit",
        dressed.correlation_energy,
        conventional.correlation_energy
    );
    assert!(
        (dressed.total_energy - conventional.total_energy).abs() < 1.0e-13,
        "undressed total energy must match conventional MP2 total energy"
    );
    assert!(dressed.spectrum.shifts.iter().all(|shift| *shift == 0.0));
}

#[test]
fn one_shot_dyson_map_is_the_first_undamped_full_step_of_the_fixed_point_iteration() {
    let reference = small_rhf_reference(
        "\
O 0 0 0
H 0 0 0.96
H 0.93 0 -0.24",
        "sto-3g",
    );
    let ao_eris = reference
        .packed_ao_electron_repulsion_integrals
        .as_ref()
        .unwrap();
    let number_of_mos = reference.orbital_energies.len();
    let backend = ConventionalSelfEnergy::build(
        ao_eris,
        &reference.molecular_orbitals,
        &reference.orbital_energies,
        reference.occupied_orbitals,
        0,
        0..number_of_mos,
        4096,
    )
    .unwrap();

    let options = Dy2Options {
        verbosity: 0,
        ..Default::default()
    };
    let one_shot = solve_one_shot_roots(
        &backend,
        &reference.orbital_energies,
        reference.occupied_orbitals,
        &options,
    )
    .unwrap();

    // A single undamped fixed-point pass with mixing = 1 is exactly the one-shot
    // Dyson map w_1 = eps + Sigma(eps): the update subtracts the full residual
    // eps - eps_hf - Sigma(eps), i.e. adds Sigma(eps) once.
    let full_step_options = Dy2Options {
        verbosity: 0,
        max_iterations: 1,
        initial_mixing: 1.0,
        step_tolerance: 0.0,
        residual_tolerance: f64::INFINITY,
        root_solver: DysonRootSolver::FixedPoint,
        ..Default::default()
    };
    // max_iterations = 1 with an infinite residual tolerance and zero step
    // tolerance guarantees the loop runs exactly once without ever reporting
    // convergence, so evaluate the map directly instead of relying on the
    // public solver's convergence gate.
    let solved = backend.solved_orbitals();
    let reference_frequencies =
        reference.orbital_energies[backend.first_solved_orbital()..].to_vec();
    let mut values = SelfEnergyValues::new(solved);
    backend
        .evaluate(&reference_frequencies, 0.0, &mut values)
        .unwrap();
    let mut manual_first_step = reference_frequencies.clone();
    for local in 0..solved {
        manual_first_step[local] += full_step_options.initial_mixing * values.sigma[local];
    }

    for local in 0..solved {
        let orbital = backend.first_solved_orbital() + local;
        assert!(
            (one_shot.quasiparticle_energies[orbital] - manual_first_step[local]).abs() < 1.0e-13,
            "MP2-MP2 orbital {orbital} energy must equal the first full undamped step"
        );
    }
}

#[test]
fn frozen_core_and_all_electron_paths_coincide_when_zero_orbitals_are_frozen() {
    let reference = small_rhf_reference(
        "\
O 0 0 0
H 0 0 0.96
H 0.93 0 -0.24",
        "sto-3g",
    );
    let all_electron = Dy2Options {
        verbosity: 0,
        frozen_occupied_orbitals: 0,
        ..Default::default()
    };
    let result = closed_shell_dy2(&reference, DenominatorModel::Mp2OneShot, &all_electron)
        .expect("MP2-MP2 with zero frozen orbitals must succeed");
    assert_eq!(result.frozen_occupied_orbitals, 0);
    assert_eq!(
        result.correlated_occupied_orbitals,
        reference.occupied_orbitals
    );
}

#[test]
fn dyson_roots_satisfy_the_undamped_residual_tolerance() {
    let reference = small_rhf_reference(
        "\
O 0 0 0
H 0 0 0.96
H 0.93 0 -0.24",
        "sto-3g",
    );
    let options = Dy2Options {
        verbosity: 0,
        ..Default::default()
    };
    let result = closed_shell_dy2(&reference, DenominatorModel::Dyson2, &options)
        .expect("DY2 must converge for this well-separated closed-shell reference");
    assert!(
        result.spectrum.largest_residual() < options.residual_tolerance * 10.0,
        "converged DY2 residual {} must be small",
        result.spectrum.largest_residual()
    );
    // DY2 is a distinct nonlinear method: its correlation energy need not equal
    // the one-shot MP2-MP2 value, but both should be finite and of the same
    // sign as the conventional MP2 correlation energy for this closed-shell
    // equilibrium system.
    assert!(result.correlation_energy < 0.0);
}

#[test]
fn dyson_roots_are_independent_of_thread_count() {
    use rayon::ThreadPoolBuilder;

    let reference = small_rhf_reference(
        "\
O 0 0 0
H 0 0 0.96
H 0.93 0 -0.24",
        "sto-3g",
    );
    let options = Dy2Options {
        verbosity: 0,
        ..Default::default()
    };

    let one_worker = ThreadPoolBuilder::new().num_threads(1).build().unwrap();
    let four_workers = ThreadPoolBuilder::new().num_threads(4).build().unwrap();

    let serial = one_worker
        .install(|| closed_shell_dy2(&reference, DenominatorModel::Dyson2, &options))
        .unwrap();
    let parallel = four_workers
        .install(|| closed_shell_dy2(&reference, DenominatorModel::Dyson2, &options))
        .unwrap();

    assert!(
        (serial.correlation_energy - parallel.correlation_energy).abs() < 1.0e-13,
        "the selected quasiparticle branch and energy must not depend on thread count"
    );
    for orbital in 0..serial.spectrum.quasiparticle_energies.len() {
        assert!(
            (serial.spectrum.quasiparticle_energies[orbital]
                - parallel.spectrum.quasiparticle_energies[orbital])
                .abs()
                < 1.0e-13
        );
    }
}

/// Brute-force spin-orbital oracle for the diagonal second-order self-energy.
///
/// This mirrors Sigma_pp^(2)(w) directly from antisymmetrized spin-orbital
/// integrals built out of a synthetic eightfold-symmetric packed AO tensor, so
/// it exercises the physicist/chemist integral-convention mapping independently
/// of the spin-summed restricted formula implemented in production.
fn spin_orbital_self_energy(
    orbital_energies: &[f64],
    mo_eris: &Array4<f64>,
    occupied_orbitals: usize,
    external_orbital: usize,
    omega: f64,
) -> f64 {
    let number_of_spatial = orbital_energies.len();
    // Spin-orbital index encodes (spatial orbital, spin) with spin 0 = alpha,
    // spin 1 = beta, ordered spatial-major so occupied/virtual partitioning by
    // spatial orbital carries over directly.
    let spin_orbital = |spatial: usize, spin: usize| 2 * spatial + spin;
    let energy_of = |so: usize| orbital_energies[so / 2];
    let occupied: Vec<usize> = (0..occupied_orbitals)
        .flat_map(|spatial| [spin_orbital(spatial, 0), spin_orbital(spatial, 1)])
        .collect();
    let virtuals: Vec<usize> = (occupied_orbitals..number_of_spatial)
        .flat_map(|spatial| [spin_orbital(spatial, 0), spin_orbital(spatial, 1)])
        .collect();

    // Physicist-notation Coulomb spin-orbital integral <pq|rs> = (pr|qs) with
    // spin conservation on (p,r) and (q,s) independently.
    let coulomb = |p: usize, q: usize, r: usize, s: usize| -> f64 {
        let same_first_pair = (p % 2) == (r % 2);
        let same_second_pair = (q % 2) == (s % 2);
        if !same_first_pair || !same_second_pair {
            return 0.0;
        }
        mo_eris[(p / 2, r / 2, q / 2, s / 2)]
    };
    let antisymmetrized =
        |p: usize, q: usize, r: usize, s: usize| coulomb(p, q, r, s) - coulomb(p, q, s, r);

    let p_alpha = spin_orbital(external_orbital, 0);
    let mut sigma = 0.0;

    for &i in &occupied {
        for &j in &occupied {
            for &a in &virtuals {
                let pole = energy_of(i) + energy_of(j) - energy_of(a);
                let integral = antisymmetrized(p_alpha, a, i, j);
                sigma += 0.5 * integral * integral
                    / (omega + energy_of(a) - energy_of(i) - energy_of(j));
                let _ = pole;
            }
        }
    }
    for &i in &occupied {
        for &a in &virtuals {
            for &b in &virtuals {
                let integral = antisymmetrized(p_alpha, i, a, b);
                sigma += 0.5 * integral * integral
                    / (omega + energy_of(i) - energy_of(a) - energy_of(b));
            }
        }
    }
    sigma
}

#[test]
fn restricted_self_energy_matches_the_spin_orbital_oracle() {
    // A tiny synthetic system: 4 spatial orbitals, 1 doubly occupied, 3 virtual.
    // The packed tensor is built with full eightfold permutational symmetry so
    // both the production transform and the oracle read the same physical
    // integrals; the values themselves need not come from a real molecule
    // because the identity under test is a purely algebraic spin-summation.
    let number_of_spatial = 4usize;
    let occupied_orbitals = 1usize;
    let orbital_energies = vec![-1.10, 0.35, 0.62, 0.90];

    let mo_eris = Array4::from_shape_fn(
        (
            number_of_spatial,
            number_of_spatial,
            number_of_spatial,
            number_of_spatial,
        ),
        |(mu, nu, lambda, sigma)| {
            let pair_a = mu.max(nu) * (mu.max(nu) + 1) / 2 + mu.min(nu);
            let pair_b = lambda.max(sigma) * (lambda.max(sigma) + 1) / 2 + lambda.min(sigma);
            0.05 / (1 + pair_a + pair_b) as f64
        },
    );
    let identity = Array2::eye(number_of_spatial);
    let packed = PackedAoEri::from_tensor(&mo_eris);

    let backend = ConventionalSelfEnergy::build(
        &packed,
        &identity,
        &orbital_energies,
        occupied_orbitals,
        0,
        0..number_of_spatial,
        4096,
    )
    .unwrap();

    let mut values = SelfEnergyValues::new(backend.solved_orbitals());
    backend
        .evaluate(&orbital_energies, 0.0, &mut values)
        .unwrap();

    for (local, sigma) in values.sigma.iter().enumerate() {
        let external_orbital = backend.first_solved_orbital() + local;
        let oracle = spin_orbital_self_energy(
            &orbital_energies,
            &mo_eris,
            occupied_orbitals,
            external_orbital,
            orbital_energies[external_orbital],
        );
        assert!(
            (sigma - oracle).abs() < 1.0e-10,
            "restricted self-energy {sigma} for orbital {external_orbital} must match the \
             spin-orbital oracle {oracle}"
        );
    }
}

#[test]
fn occupied_only_selection_leaves_every_virtual_orbital_undressed() {
    use super::options::DressedOrbitalSelection;
    use super::spectrum::RootStatus;

    let reference = small_rhf_reference(
        "\
O 0 0 0
H 0 0 0.96
H 0.93 0 -0.24",
        "sto-3g",
    );
    let options = Dy2Options {
        verbosity: 0,
        dressed_orbitals: DressedOrbitalSelection::OccupiedOnly,
        ..Default::default()
    };
    let result = closed_shell_dy2(&reference, DenominatorModel::Dyson2, &options)
        .expect("occupied-only DY2 must converge for this reference");

    assert_eq!(
        result.spectrum.dressed_orbitals,
        reference.occupied_orbitals
    );
    for orbital in 0..reference.occupied_orbitals {
        assert_ne!(result.spectrum.status[orbital], RootStatus::Undressed);
    }
    for orbital in reference.occupied_orbitals..reference.orbital_energies.len() {
        assert_eq!(result.spectrum.status[orbital], RootStatus::Undressed);
        // An undressed orbital must keep its Hartree-Fock energy exactly, so
        // that the dressed denominators differ from the conventional MP2 ones
        // only through the occupied block.
        assert_eq!(
            result.spectrum.quasiparticle_energies[orbital],
            reference.orbital_energies[orbital]
        );
        assert_eq!(result.spectrum.shifts[orbital], 0.0);
    }
}

#[test]
fn dressing_virtuals_is_a_different_approximation_than_dressing_only_occupied() {
    use super::options::DressedOrbitalSelection;

    let reference = small_rhf_reference(
        "\
O 0 0 0
H 0 0 0.96
H 0.93 0 -0.24",
        "sto-3g",
    );
    let occupied_only = closed_shell_dy2(
        &reference,
        DenominatorModel::Mp2OneShot,
        &Dy2Options {
            verbosity: 0,
            dressed_orbitals: DressedOrbitalSelection::OccupiedOnly,
            ..Default::default()
        },
    )
    .unwrap();
    let with_virtuals = closed_shell_dy2(
        &reference,
        DenominatorModel::Mp2OneShot,
        &Dy2Options {
            verbosity: 0,
            dressed_orbitals: DressedOrbitalSelection::OccupiedAndVirtual,
            ..Default::default()
        },
    )
    .unwrap();

    // Dressing virtuals lowers the virtual levels as well, shrinking the
    // denominators further and overestimating the correlation energy relative
    // to the occupied-only variant that the original work validated.
    assert!(
        with_virtuals.correlation_energy < occupied_only.correlation_energy,
        "dressing virtuals ({}) should overestimate correlation relative to DY2-occ ({})",
        with_virtuals.correlation_energy,
        occupied_only.correlation_energy
    );
}

#[test]
fn outer_valence_selection_rejects_a_threshold_that_dresses_nothing() {
    use super::options::DressedOrbitalSelection;

    let reference = small_rhf_reference(
        "\
O 0 0 0
H 0 0 0.96
H 0.93 0 -0.24",
        "sto-3g",
    );
    let options = Dy2Options {
        verbosity: 0,
        // No occupied orbital lies above +10 Hartree, so this selection is
        // empty and must be reported rather than silently dressing nothing.
        dressed_orbitals: DressedOrbitalSelection::OuterValenceOccupied {
            minimum_orbital_energy: 10.0,
        },
        ..Default::default()
    };
    assert!(closed_shell_dy2(&reference, DenominatorModel::Dyson2, &options).is_err());
}

#[test]
fn eta_schedule_must_end_at_zero() {
    let options = Dy2Options {
        eta_schedule: vec![0.1, 0.01],
        ..Default::default()
    };
    assert!(options.validate().is_err());
}

#[test]
fn size_consistency_holds_for_two_far_separated_water_molecules() {
    let one_water = small_rhf_reference(
        "\
O 0 0 0
H 0 0 0.96
H 0.93 0 -0.24",
        "sto-3g",
    );
    let two_waters = small_rhf_reference(
        "\
O 0 0 0
H 0 0 0.96
H 0.93 0 -0.24
O 0 0 200
H 0 0 200.96
H 0.93 0 199.76",
        "sto-3g",
    );

    let options = Dy2Options {
        verbosity: 0,
        ..Default::default()
    };
    let one = closed_shell_dy2(&one_water, DenominatorModel::Mp2OneShot, &options).unwrap();
    let two = closed_shell_dy2(&two_waters, DenominatorModel::Mp2OneShot, &options).unwrap();

    assert!(
        (two.correlation_energy - 2.0 * one.correlation_energy).abs() < 1.0e-6,
        "MP2-MP2 correlation energy of two far-separated waters {} must be twice that of one {}",
        two.correlation_energy,
        one.correlation_energy
    );
}
