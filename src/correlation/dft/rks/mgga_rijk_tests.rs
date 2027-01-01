//! Analytical derivatives of the fitted tau-meta-GGA energy.
use super::{
    restricted_kohn_sham_mgga, restricted_kohn_sham_mgga_gradient,
    restricted_kohn_sham_mgga_gradient_from_result, DftTwoElectronMode, RksOptions,
};
use crate::correlation::dft::{functionals::LibxcAssembledMgga, GridPruning, MolecularGridOptions};
use crate::correlation::rijk::RiJkOptions;
use crate::hamiltonian::hartree_fock::{RhfBasisRepresentation, RhfInitialGuess};
use crate::molecule::Molecule;

fn check(spec: &str, xyz: &str, basis: &str, representation: RhfBasisRepresentation) {
    let mut molecule = Molecule::new(xyz).basis(basis);
    let functional = LibxcAssembledMgga::parse(spec).unwrap();
    let options = RksOptions {
        basis_representation: representation,
        two_electron_mode: DftTwoElectronMode::Rijk(RiJkOptions::default()),
        initial_guess: RhfInitialGuess::CoreHamiltonian,
        energy_tolerance: 1e-11, density_tolerance: 1e-9,
        orbital_gradient_tolerance: 1e-9, max_iterations: 150,
        grid_response: true, verbosity: 0,
        grid: MolecularGridOptions {
            radial_points: 50, angular_points: 194,
            pruning: GridPruning::None, weight_cutoff: 0.0,
            ..MolecularGridOptions::default()
        },
        ..RksOptions::default()
    };
    let result = restricted_kohn_sham_mgga_gradient(
        &mut molecule, &options, functional.clone(), spec,
    ).unwrap();
    assert_eq!(result.rijk_gradient_timings.as_ref().unwrap().setup_seconds, 0.0);
    assert_eq!(result.rks.exact_exchange_fraction, 0.0);
    for (atom, axis) in [(0, 0), (1, 2)] {
        for h in [2e-4, 1e-4] {
            let energy = |offset| {
                let mut displaced = molecule.clone();
                displaced.atom[atom].coord[axis] += offset;
                restricted_kohn_sham_mgga(&mut displaced, &options, functional.clone(), spec)
                    .unwrap().total_energy
            };
            let fd = (energy(h) - energy(-h)) / (2.0*h);
            let error = (fd - result.gradient[atom][axis]).abs();
            eprintln!("RI-tau {spec}/{basis} atom={atom} axis={axis} h={h}: error={error:e}");
            assert!(error < 2e-6, "analytical/finite-difference error {error:e}");
        }
    }
    for axis in 0..3 {
        assert!(result.gradient.iter().map(|g| g[axis]).sum::<f64>().abs() < 1e-8);
    }
    let rebuilt = restricted_kohn_sham_mgga_gradient_from_result(
        &mut molecule, result.rks.clone(), &options, functional.clone(),
    ).unwrap();
    assert!(rebuilt.rijk_gradient_timings.as_ref().unwrap().setup_seconds > 0.0);
    assert!(rebuilt.gradient.iter().flatten().zip(result.gradient.iter().flatten())
        .all(|(a,b)| (a-b).abs() < 1e-10));
    let mut wrong = molecule.clone(); wrong.atom[0].coord[1] += 0.001;
    assert!(restricted_kohn_sham_mgga_gradient_from_result(
        &mut wrong, result.rks.clone(), &options, functional.clone(),
    ).is_err());
    let mut wrong_options = options.clone();
    wrong_options.two_electron_mode = DftTwoElectronMode::Exact;
    assert!(restricted_kohn_sham_mgga_gradient_from_result(
        &mut molecule, result.rks, &wrong_options, functional,
    ).is_err());
}

#[test]
fn rijk_mgga_r2scan_water_gradient_finite_differences() {
    check("mgga_x_r2scan+mgga_c_r2scan",
        "3
Distorted water
O .12 -.07 .18
H .04 .77 -.43
H -.08 -.68 -.57
",
        "def2-svp", RhfBasisRepresentation::Spherical);
}

#[test]
fn rijk_mgga_r2scan_tzvp_hcl_gradient_finite_differences() {
    check("mgga_x_r2scan+mgga_c_r2scan", "2
HCl
Cl .1 -.2 .3
H .3 .1 1.6
",
        "def2-tzvp", RhfBasisRepresentation::Spherical);
}

#[test]
fn rijk_mgga_tpss_cartesian_gradient_finite_differences() {
    check("mgga_x_tpss+mgga_c_tpss",
        "3
Distorted water
O .12 -.07 .18
H .04 .77 -.43
H -.08 -.68 -.57
",
        "def2-svp", RhfBasisRepresentation::Cartesian);
}
