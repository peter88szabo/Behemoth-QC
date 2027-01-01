//! Fitted GGA gradients using LibXC, including validation of reused references.
use super::{
    restricted_kohn_sham_gga, restricted_kohn_sham_gga_gradient,
    restricted_kohn_sham_gga_gradient_from_result, DftTwoElectronMode, RksOptions,
};
use crate::correlation::dft::{functionals::LibxcGgaPair, GridPruning, MolecularGridOptions};
use crate::correlation::rijk::RiJkOptions;
use crate::hamiltonian::hartree_fock::{RhfBasisRepresentation, RhfInitialGuess};
use crate::molecule::Molecule;

fn check_hybrid_gradient(spec: &str, xyz: &str, basis: &str, representation: RhfBasisRepresentation) {
    use super::{restricted_kohn_sham_hybrid_gga, restricted_kohn_sham_hybrid_gga_gradient};
    use crate::correlation::dft::functionals::LibxcHybridGga;
    let mut molecule = Molecule::new(xyz).basis(basis);
    let options = RksOptions {
        basis_representation: representation,
        two_electron_mode: DftTwoElectronMode::Rijk(RiJkOptions::default()),
        initial_guess: RhfInitialGuess::CoreHamiltonian,
        // TZVP/JKFIT roundoff stalls near 3e-10 in the orbital residual.
        // These tolerances stay well below the finite-difference error budget.
        energy_tolerance: 1e-11,
        density_tolerance: 1e-9,
        orbital_gradient_tolerance: 1e-9,
        max_iterations: 150,
        grid_response: true,
        verbosity: 0,
        grid: MolecularGridOptions {
            radial_points: 50, angular_points: 194,
            pruning: GridPruning::None, weight_cutoff: 0.0,
            ..MolecularGridOptions::default()
        },
        ..RksOptions::default()
    };
    let functional = LibxcHybridGga::new(spec).unwrap();
    let fraction = functional.exact_exchange_fraction();
    let result = restricted_kohn_sham_hybrid_gga_gradient(
        &mut molecule, &options, functional.clone(), spec, fraction,
    ).unwrap();
    let timings = result.rijk_gradient_timings.as_ref().unwrap();
    assert_eq!(timings.setup_seconds, 0.0, "combined driver must reuse RI setup");
    assert!(timings.occupied_transform_seconds > 0.0);
    for (atom, axis) in [(0, 0), (1, 2)] {
        for h in [2e-4, 1e-4] {
            let energy = |offset| {
                let mut displaced = molecule.clone();
                displaced.atom[atom].coord[axis] += offset;
                restricted_kohn_sham_hybrid_gga(
                    &mut displaced, &options, functional.clone(), spec, fraction,
                ).unwrap().total_energy
            };
            let fd = (energy(h) - energy(-h)) / (2.0 * h);
            let error = (fd - result.gradient[atom][axis]).abs();
            eprintln!("RI-{spec}/{basis} atom={atom} axis={axis} h={h}: error={error:.3e}");
            assert!(error < 2e-6, "hybrid analytical/finite-difference error {error:e}");
        }
    }
    for axis in 0..3 {
        let total: f64 = result.gradient.iter().map(|g| g[axis]).sum();
        assert!(total.abs() < 1e-8, "nonzero translational force {total:e}");
    }
    let rebuilt = restricted_kohn_sham_gga_gradient_from_result(
        &mut molecule, result.rks.clone(), &options, functional.clone(),
    ).unwrap();
    for (a, b) in result.gradient.iter().zip(&rebuilt.gradient) {
        for axis in 0..3 { assert!((a[axis] - b[axis]).abs() < 1e-10); }
    }
    let mut wrong = result.rks;
    wrong.exact_exchange_fraction = 0.0;
    assert!(restricted_kohn_sham_gga_gradient_from_result(
        &mut molecule, wrong, &options, functional,
    ).is_err());
}

#[test]
fn rijk_pbe0_gradient_matches_finite_differences() {
    check_hybrid_gradient("hyb_gga_xc_pbeh",
        "3
Distorted water
O .12 -.07 .18
H .04 .77 -.43
H -.08 -.68 -.57
",
        "def2-svp", RhfBasisRepresentation::Spherical);
}

#[test]
fn rijk_b3lyp_gradient_matches_cartesian_finite_differences() {
    check_hybrid_gradient("hyb_gga_xc_b3lyp", "2
HCl
Cl .1 -.2 .3
H .3 .1 1.6
",
        "def2-svp", RhfBasisRepresentation::Cartesian);
}

#[test]
fn rijk_pbe0_tzvp_gradient_matches_finite_differences() {
    check_hybrid_gradient("hyb_gga_xc_pbeh", "2
HCl
Cl .1 -.2 .3
H .3 .1 1.6
",
        "def2-tzvp", RhfBasisRepresentation::Spherical);
}

#[test]
fn rijk_b3lyp5_gradient_matches_nonplanar_finite_differences() {
    check_hybrid_gradient("hyb_gga_xc_b3lyp5",
        "5
Distorted methane
C .04 -.02 .03
H .65 .63 .65
H -.66 -.65 .65
H -.65 .64 -.62
H .63 -.64 -.65
",
        "def2-svp", RhfBasisRepresentation::Spherical);
}

#[test]
fn rijk_libxc_blyp_gradient_matches_relaxed_finite_differences() {
    let mut molecule =
        Molecule::new("3
Distorted water
O .12 -.07 .18
H .04 .77 -.43
H -.08 -.68 -.57
")
            .basis("def2-svp");
    let options = RksOptions {
        basis_representation: RhfBasisRepresentation::Spherical,
        two_electron_mode: DftTwoElectronMode::Rijk(RiJkOptions::default()),
        initial_guess: RhfInitialGuess::CoreHamiltonian,
        energy_tolerance: 1e-12,
        density_tolerance: 1e-11,
        orbital_gradient_tolerance: 1e-11,
        max_iterations: 150,
        grid_response: true,
        verbosity: 0,
        grid: MolecularGridOptions {
            radial_points: 50,
            angular_points: 194,
            pruning: GridPruning::None,
            weight_cutoff: 0.0,
            ..MolecularGridOptions::default()
        },
        ..RksOptions::default()
    };
    let functional = LibxcGgaPair::new("gga_x_b88", "gga_c_lyp").unwrap();
    let result =
        restricted_kohn_sham_gga_gradient(&mut molecule, &options, functional.clone(), "BLYP")
            .unwrap();
    for (atom, axis) in [(0, 0), (1, 1)] {
        let h = 2e-4;
        let energy = |offset| {
            let mut displaced = molecule.clone();
            displaced.atom[atom].coord[axis] += offset;
            restricted_kohn_sham_gga(&mut displaced, &options, functional.clone(), "BLYP")
                .unwrap()
                .total_energy
        };
        let fd = (energy(h) - energy(-h)) / (2.0 * h);
        let error = (fd - result.gradient[atom][axis]).abs();
        eprintln!("RI-BLYP atom={atom} axis={axis}: error={error:.3e}");
        assert!(error < 2e-6);
    }
    let mut displaced = molecule.clone();
    displaced.atom[0].coord[2] += 0.001;
    assert!(restricted_kohn_sham_gga_gradient_from_result(
        &mut displaced,
        result.rks.clone(),
        &options,
        functional.clone()
    )
    .is_err());
    let mut wrong = options.clone();
    wrong.two_electron_mode = DftTwoElectronMode::Rijk(RiJkOptions {
        auxiliary_basis_name: "def2-universal-jfit".into(),
    });
    assert!(restricted_kohn_sham_gga_gradient_from_result(
        &mut molecule,
        result.rks,
        &wrong,
        functional
    )
    .is_err());
}
