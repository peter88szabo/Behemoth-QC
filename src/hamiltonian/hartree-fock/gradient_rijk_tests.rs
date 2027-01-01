//! Relaxed-energy finite differences and reference-model safety tests.
use super::*;
use crate::correlation::rijk::RiJkOptions;
use crate::hamiltonian::hartree_fock::{restricted_hartree_fock, RhfInitialGuess};

#[test]
fn rijk_one_electron_parallel_matches_serial_contraction() {
    use crate::integrals::one_electron_derivative_contraction::contract_one_electron_derivatives;
    for (xyz, basis) in [
        ("2
HCl
Cl .13 -.17 .09
H .27 .11 1.36
", "def2-svp"),
        ("3
water f shells
O .12 -.07 .18
H .04 .77 -.43
H -.08 -.68 -.57
", "def2-tzvp"),
    ] {
        let mut molecule = Molecule::new(xyz).basis(basis);
        molecule.flatten_atom_orbital_info_for_hamiltonian();
        let n = molecule.ao_data_flat.len();
        let d = Array2::from_shape_fn((n, n), |(i, j)| ((i + j * i + j + 1) as f64).sin() * 0.03);
        // The correlated-gradient contraction retains its serial AO loops.
        let expected = contract_one_electron_derivatives(&molecule, &d, &Array2::zeros((n, n)))
            .unwrap().core_gradient;
        let mut previous = None;
        for threads in [1, 4, 8] {
            let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
            let actual = pool.install(|| build_one_electron_gradient(&molecule, &d)).unwrap().gradient;
            assert!(actual.iter().flatten().zip(expected.iter().flatten())
                .all(|(a, b)| (a - b).abs() < 1e-11));
            if let Some(previous) = previous { assert_eq!(actual, previous); }
            previous = Some(actual);
        }
    }
}

fn options(representation: RhfBasisRepresentation) -> RhfOptions {
    RhfOptions {
        basis_representation: representation,
        eri_algorithm: RhfEriAlgorithm::HybridObaraSaika,
        two_electron_mode: HartreeFockTwoElectronMode::Rijk(RiJkOptions::default()),
        initial_guess: RhfInitialGuess::CoreHamiltonian,
        energy_tolerance: 1.0e-12,
        density_tolerance: 1.0e-11,
        orbital_gradient_tolerance: 1.0e-11,
        max_iterations: 150,
        verbosity: 0,
        ..RhfOptions::default()
    }
}

fn finite_difference_case(xyz: &str, representation: RhfBasisRepresentation, steps: &[f64]) {
    let opts = options(representation);
    let mut molecule = Molecule::new(xyz).basis("def2-svp");
    let result = restricted_hartree_fock_gradient(&mut molecule, &opts).unwrap();
    assert_eq!(
        result.rijk_gradient_timings.as_ref().unwrap().setup_seconds,
        0.0
    );
    assert_eq!(result.eri_gradient_shell_quartets_evaluated, 0);
    for &step in steps {
        let mut maximum = 0.0_f64;
        let mut squares = 0.0;
        for atom in 0..molecule.atom.len() {
            for axis in 0..3 {
                let energy = |offset: f64| {
                    let mut displaced = molecule.clone();
                    displaced.atom[atom].coord[axis] += offset;
                    restricted_hartree_fock(&mut displaced, &opts)
                        .unwrap()
                        .total_energy
                };
                let fd = (energy(step) - energy(-step)) / (2.0 * step);
                let error = fd - result.gradient[atom][axis];
                maximum = maximum.max(error.abs());
                squares += error * error;
            }
        }
        let rms = (squares / (3 * molecule.atom.len()) as f64).sqrt();
        eprintln!(
            "RI-JK relaxed FD atoms={} {representation:?} h={step:e}: max={maximum:e}, RMS={rms:e}",
            molecule.atom.len()
        );
        assert!(
            maximum <= 1.0e-6 && rms <= 1.0e-7,
            "RI-JK relaxed finite difference: max {maximum:e}, RMS {rms:e}"
        );
    }
    for axis in 0..3 {
        let translation = result.gradient.iter().map(|g| g[axis]).sum::<f64>();
        assert!(translation.abs() < 1.0e-8, "net gradient {translation:e}");
    }
    let rebuilt =
        restricted_hartree_fock_gradient_from_result(&mut molecule, result.rhf.clone(), &opts)
            .unwrap();
    assert!(
        rebuilt
            .rijk_gradient_timings
            .as_ref()
            .unwrap()
            .setup_seconds
            > 0.0
    );
    assert!(result
        .gradient
        .iter()
        .flatten()
        .zip(rebuilt.gradient.iter().flatten())
        .all(|(a, b)| (a - b).abs() < 1.0e-10));
}

#[test]
fn rijk_rhf_h2_relaxed_gradient() {
    finite_difference_case(
        "2
H2 tilted
H 0.1 0.0 -0.1
H 0.25 -0.12 0.71
",
        RhfBasisRepresentation::Spherical,
        &[3.0e-4],
    );
}

const WATER: &str = "3
Distorted water
O 0.01 -0.02 0.03
H 0.82 0.13 0.59
H -0.70 -0.18 0.65
";

#[test]
fn rijk_rhf_water_spherical_relaxed_gradient_steps() {
    finite_difference_case(
        WATER,
        RhfBasisRepresentation::Spherical,
        &[1.0e-3, 3.0e-4, 1.0e-4],
    );
}

#[test]
fn rijk_rhf_water_cartesian_relaxed_gradient() {
    finite_difference_case(WATER, RhfBasisRepresentation::Cartesian, &[3.0e-4]);
}

#[test]
fn rijk_rhf_hcl_relaxed_gradient() {
    finite_difference_case(
        "2
Tilted HCl
Cl 0.0 0.0 0.0
H 0.21 -0.16 1.28
",
        RhfBasisRepresentation::Spherical,
        &[3.0e-4],
    );
}

#[test]
fn rijk_rhf_nonplanar_methane_relaxed_gradient() {
    finite_difference_case("5
Distorted methane
C 0.01 -0.02 0.0
H 0.65 0.62 0.64
H -0.61 -0.64 0.68
H -0.63 0.64 -0.62
H 0.63 -0.66 -0.67
", RhfBasisRepresentation::Spherical, &[3.0e-4]);
}

#[test]
fn rijk_rhf_gradient_rejects_wrong_reference_model_and_geometry() {
    let opts = options(RhfBasisRepresentation::Spherical);
    let mut molecule = Molecule::new(WATER).basis("def2-svp");
    let rhf = restricted_hartree_fock(&mut molecule, &opts).unwrap();
    let mut wrong = opts.clone();
    wrong.two_electron_mode = HartreeFockTwoElectronMode::Exact;
    assert!(
        restricted_hartree_fock_gradient_from_result(&mut molecule, rhf.clone(), &wrong)
            .unwrap_err()
            .to_string()
            .contains("model")
    );
    let mut unconverged = rhf.clone();
    unconverged.converged = false;
    assert!(
        restricted_hartree_fock_gradient_from_result(&mut molecule, unconverged, &opts)
            .unwrap_err()
            .to_string()
            .contains("converged")
    );
    let mut nonstationary = rhf.clone();
    nonstationary.fock[(0, 0)] += 0.01;
    assert!(
        restricted_hartree_fock_gradient_from_result(&mut molecule, nonstationary, &opts)
            .unwrap_err()
            .to_string()
            .contains("stationary")
    );
    molecule.atom[0].coord[0] += 0.001;
    assert!(
        restricted_hartree_fock_gradient_from_result(&mut molecule, rhf, &opts)
            .unwrap_err()
            .to_string()
            .contains("geometry")
    );
}

#[test]
fn rijk_rhf_gradient_parallel_matches_serial() {
    let opts = options(RhfBasisRepresentation::Spherical);
    let run = |threads| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                let mut molecule = Molecule::new(WATER).basis("def2-svp");
                restricted_hartree_fock_gradient(&mut molecule, &opts).unwrap()
            })
    };
    let serial = run(1);
    for threads in [4, 8] {
        let parallel = run(threads);
        assert!((parallel.rhf.total_energy - serial.rhf.total_energy).abs() < 1.0e-9);
        let difference = parallel
            .gradient
            .iter()
            .flatten()
            .zip(serial.gradient.iter().flatten())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            difference < 1.0e-8,
            "{threads}-thread gradient difference={difference:e}"
        );
    }
}
