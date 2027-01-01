//! Fixed-density energy, spin and model-boundary regressions.
use super::{hf_density, GridPruning, MolecularGridOptions};
use crate::hamiltonian::hartree_fock::{RhfInitialGuess, RhfOptions};
use crate::molecule::Molecule;

/// A small molecule with multiple occupied orbitals tests exchange factors.
fn water() -> Molecule {
    Molecule::new(
        "3
water
O 0 0 0
H 0 -.757 .587
H 0 .757 .587
",
    )
    .basis("sto-3g")
    .charge(0)
    .multi(1)
}

/// Tight HF convergence isolates spin/functional errors from SCF noise.
fn options() -> (RhfOptions, MolecularGridOptions) {
    let o = RhfOptions {
        max_memory_mb: 512,
        verbosity: 0,
        energy_tolerance: 1e-12,
        density_tolerance: 1e-10,
        orbital_gradient_tolerance: 1e-9,
        initial_guess: RhfInitialGuess::CoreHamiltonian,
        ..Default::default()
    };
    let grid = MolecularGridOptions {
        radial_points: 45,
        angular_points: 194,
        pruning: GridPruning::None,
        ..Default::default()
    };
    (o, grid)
}

#[test]
fn hf_density_spin_reduction_and_reference_is_independent_of_dfa() {
    let (o, grid) = options();
    let mut previous: Option<ndarray::Array2<f64>> = None;
    for spec in [
        "lda_x+lda_c_vwn",
        "gga_x_pbe+gga_c_pbe",
        "hyb_gga_xc_pbeh",
        "mgga_x_r2scan+mgga_c_r2scan",
        "hyb_mgga_xc_tpssh",
    ] {
        let (r, e) = hf_density::restricted(&mut water(), &o, spec, &grid).unwrap();
        let (_, u) = hf_density::unrestricted(&mut water(), &o, spec, &grid).unwrap();
        assert!(
            (e.total - u.total).abs() < 2e-8,
            "{spec}: {} {}",
            e.total,
            u.total
        );
        assert!((e.integrated_electrons - 10.0).abs() < 2e-4);
        if let Some(p) = previous.as_ref() {
            assert!((&r.density - p).iter().all(|v| v.abs() < 1e-12));
        }
        previous = Some(r.density);
        assert!(
            (e.hf_reference - (e.one_electron + e.coulomb + e.hf_exchange + e.nuclear_repulsion))
                .abs()
                < 1e-9
        );
    }
}

#[test]
fn hf_density_one_electron_coulomb_exchange_cancel() {
    let (o, grid) = options();
    let mut h = Molecule::new(
        "1
H
H 0 0 0
",
    )
    .basis("sto-3g")
    .charge(0)
    .multi(2);
    let (_, e) = hf_density::unrestricted(&mut h, &o, "hyb_gga_xc_pbeh", &grid).unwrap();
    assert!((e.coulomb + e.hf_exchange).abs() < 1e-12);
    assert_eq!(e.exact_exchange_fraction, 0.25);
    assert!(
        (e.total - (e.one_electron + e.coulomb + 0.25 * e.hf_exchange + e.semilocal_xc)).abs()
            < 1e-12
    );
}

#[test]
fn hf_density_rejects_partial_energy_recipes_before_scf() {
    for spec in [
        "hyb_gga_xc_b2plyp",
        "hyb_gga_xc_b2gp_plyp",
        "hyb_gga_xc_cam_b3lyp",
        "hyb_gga_xc_wb97x_v",
        "gga_xc_vv10",
        "gga_xc_b97_d",
        "gga_xc_b97_3c",
        "gga_xc_oblyp_d",
        "gga_xc_opwlyp_d",
        "gga_xc_opbe_d",
    ] {
        assert!(
            hf_density::validate_functional(spec).is_err(),
            "accepted {spec}"
        );
    }
}
