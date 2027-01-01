//! A standalone derivative must see the Hamiltonian and quadrature whose
//! density made the energy stationary. Small LiH keeps both core and valence
//! orbitals while making a complete re-solve at each displacement cheap.

use crate::correlation::dft::functionals::{
    GgaFunctional, GgaOutput, LdaFunctionalChoice, Pbe, PbeExchange,
};
use crate::correlation::dft::*;
use crate::correlation::rijk::RiJkOptions;
use crate::embedding::{LengthUnit, PointChargeEnvironment};
use crate::hamiltonian::hartree_fock::RhfBasisRepresentation;
use crate::molecule::Molecule;

/// Use Å in the input and bohr for subsequent displacements. The full grid
/// response makes dE/dR comparable with a difference of discretized energies.
fn lih() -> (Molecule, RksOptions) {
    (
        Molecule::new(
            "\
Li 0 0 0
H 0 0 1.6",
        )
        .charge(0)
        .multi(1)
        .basis("sto-3g"),
        RksOptions {
            verbosity: 0,
            max_memory_mb: 512,
            grid_response: true,
            #[cfg(not(feature = "libxc"))]
            functional: LdaFunctionalChoice::Svwn5Legacy,
            grid: MolecularGridOptions {
                radial_points: 32,
                angular_points: 86,
                pruning: GridPruning::None,
                ..Default::default()
            },
            ..Default::default()
        },
    )
}

/// Check an error at the intended boundary, including the case of unsupported
/// method pairs which might otherwise fail much later for unrelated reasons.
fn refused<T>(result: anyhow::Result<T>, reason: &str) {
    let error = result
        .err()
        .expect("mismatched derivative request succeeded");
    assert!(error.to_string().contains(reason), "{error:#}");
}

#[test]
fn gradient_reference_rejects_changed_geometry_and_fitting_basis() {
    let (mut m, mut o) = lih();
    o.two_electron_mode = DftTwoElectronMode::Rijk(RiJkOptions::default());
    let r = restricted_kohn_sham_lda(&mut m, &o).unwrap();
    assert!(r.converged);
    let request = |m: &mut Molecule, o: &RksOptions| {
        restricted_kohn_sham_lda_gradient_from_result(m, r.clone(), o)
    };
    let mut displaced = m.clone();
    displaced.atom[1].coord[2] += 0.04;
    refused(request(&mut displaced, &o), "geometry");
    let mut other = o.clone();
    other.functional = LdaFunctionalChoice::SlaterPw92Legacy;
    refused(request(&mut m, &other), "functional");
    other = o.clone();
    other.two_electron_mode = DftTwoElectronMode::Exact;
    refused(request(&mut m, &other), "two-electron model");
    other.two_electron_mode = DftTwoElectronMode::Rijk(RiJkOptions {
        auxiliary_basis_name: "def2-universal-jfit".into(),
    });
    refused(request(&mut m, &other), "fitting basis");
    let mut altered = r.clone();
    altered.exact_exchange_fraction = 0.25;
    refused(
        restricted_kohn_sham_lda_gradient_from_result(&mut m, altered, &o),
        "exact exchange",
    );
}

#[test]
fn lda_rebuilt_derivative_matches_combined_and_energy_difference() {
    // Includes both the default kernel and the native implementation.
    for fitted in [false, true] {
        let (mut m, mut o) = lih();
        if fitted {
            o.two_electron_mode = DftTwoElectronMode::Rijk(RiJkOptions::default());
        } else {
            o.functional = LdaFunctionalChoice::Svwn5Legacy;
        }
        let combined = restricted_kohn_sham_lda_gradient(&mut m, &o).unwrap();
        let rebuilt =
            restricted_kohn_sham_lda_gradient_from_result(&mut m, combined.rks, &o).unwrap();
        assert_eq!(rebuilt.rijk_gradient_timings.is_some(), fitted);
        for (a, b) in combined
            .gradient
            .iter()
            .flatten()
            .zip(rebuilt.gradient.iter().flatten())
        {
            assert!((a - b).abs() < 1e-10);
        }
        let energy = |h: f64| {
            let mut d = m.clone();
            d.atom[1].coord[2] += h;
            let r = restricted_kohn_sham_lda(&mut d, &o).unwrap();
            assert!(r.converged);
            r.total_energy
        };
        let h = 2.0e-4;
        let fd = (energy(h) - energy(-h)) / (2.0 * h);
        let g = rebuilt.gradient[1][2];
        assert!(
            (g - fd).abs() < 1e-6,
            "fitted {fitted}, analytical {g}, difference {fd} Eh/bohr"
        );
    }
}

#[test]
fn pure_gga_checks_kernel_molecule_and_grid_independently_of_display_label() {
    let (mut m, o) = lih();
    let r = restricted_kohn_sham_gga(&mut m, &o, Pbe, "arbitrary display label").unwrap();
    assert!(r.converged);
    let request = |m: &mut Molecule, o: &RksOptions| {
        restricted_kohn_sham_gga_gradient_from_result(m, r.clone(), o, Pbe)
    };
    let mut operational = o.clone();
    operational.max_memory_mb = 640;
    let valid = request(&mut m, &operational).unwrap();
    let combined = restricted_kohn_sham_gga_gradient(&mut m, &o, Pbe, "PBE").unwrap();
    for (a, b) in combined
        .gradient
        .iter()
        .flatten()
        .zip(valid.gradient.iter().flatten())
    {
        assert!((a - b).abs() < 1e-10);
    }
    refused(
        restricted_kohn_sham_gga_gradient_from_result(&mut m, r.clone(), &o, PbeExchange),
        "functional",
    );
    refused(
        restricted_kohn_sham_lda_gradient_from_result(&mut m, r.clone(), &o),
        "functional",
    );
    let mut field = m.clone();
    field.method.elec_field[2] = 0.005;
    refused(request(&mut field, &o), "external field");
    let mut charges = m.clone();
    charges.method.coulomb_embedding = Some(
        PointChargeEnvironment::from_text(
            "1
0.1 3.0 -2 1",
            LengthUnit::Bohr,
        )
        .unwrap(),
    );
    refused(request(&mut charges, &o), "external field");
    let mut basis = m.clone();
    basis.atom[0].basis.shells[0].exponents[0] *= 1.01;
    refused(request(&mut basis, &o), "basis");
    refused(request(&mut m.clone().charge(2), &o), "charge");
    refused(request(&mut m.clone().multi(3), &o), "multiplicity");
    let mut ao = o.clone();
    ao.basis_representation = RhfBasisRepresentation::Cartesian;
    refused(request(&mut m, &ao), "AO representation");
    let mut corrections = o.clone();
    corrections.molecular_corrections.chg = true;
    refused(request(&mut m, &corrections), "corrections");

    let changes: [fn(&mut MolecularGridOptions); 5] = [
        |g| g.radial_points = 26,
        |g| g.angular_points = 110,
        |g| g.radius_adjustment = BeckeRadiusAdjustment::None,
        |g| g.pruning = GridPruning::TightAdaptive,
        |g| g.weight_cutoff += 1.0e-12,
    ];
    for change in changes {
        let mut other = o.clone();
        change(&mut other.grid);
        refused(request(&mut m, &other), "grid settings");
    }
}

#[test]
fn same_grid_settings_can_hide_different_frozen_shell_orders() {
    let (mut m, mut o) = lih();
    o.grid.pruning = GridPruning::Adaptive {
        tolerance: 1e-5,
        minimum_angular_points: 14,
    };
    let r = {
        let _scope = TrajectoryGridFreeze::engage();
        let mut seed = m.clone();
        seed.atom[1].coord[2] += 10.0;
        MolecularGrid::build(&seed, &o.grid).unwrap();
        let r = restricted_kohn_sham_lda(&mut m, &o).unwrap();
        restricted_kohn_sham_lda_gradient_from_result(&mut m, r.clone(), &o).unwrap();
        r
    };
    refused(
        restricted_kohn_sham_lda_gradient_from_result(&mut m, r, &o),
        "angular grid",
    );
}

/// A custom stateful kernel without a parameter identity can still use the
/// combined driver, which holds the actual functional throughout the SCF.
#[derive(Clone)]
struct CustomPbe(f64);
impl GgaFunctional for CustomPbe {
    fn name(&self) -> &'static str {
        "PBE-GGA"
    }
    fn evaluate(&self, a: f64, b: f64, aa: f64, ab: f64, bb: f64) -> GgaOutput {
        let mut v = Pbe.evaluate(a, b, aa, ab, bb);
        // Add cρ with c in hartree. Both spin derivatives shift by c.
        v.energy_density += self.0 * (a + b);
        v.potential_alpha += self.0;
        v.potential_beta += self.0;
        v
    }
}

#[test]
fn unknown_kernel_parameters_require_the_combined_driver() {
    let (mut m, o) = lih();
    let combined = restricted_kohn_sham_gga_gradient(&mut m, &o, CustomPbe(0.001), "PBE").unwrap();
    refused(
        restricted_kohn_sham_gga_gradient_from_result(&mut m, combined.rks, &o, CustomPbe(0.002)),
        "gradient_parameters",
    );
}

#[cfg(feature = "libxc")]
#[test]
fn libxc_equal_names_do_not_hide_different_kernel_parameters() {
    use super::super::scf::restricted_kohn_sham_range_separated_gga;
    use crate::correlation::dft::functionals::{LibxcGga, LibxcHybridGga};
    let (mut m, o) = lih();
    let a = LibxcGga::with_ext_params("gga_x_pbe", &[("_kappa", 0.804)]).unwrap();
    let b = LibxcGga::with_ext_params("gga_x_pbe", &[("_kappa", 0.810)]).unwrap();
    assert_eq!(a.name(), b.name());
    let r = restricted_kohn_sham_gga(&mut m, &o, a.clone(), "same").unwrap();
    refused(
        restricted_kohn_sham_gga_gradient_from_result(&mut m, r.clone(), &o, b),
        "functional",
    );
    restricted_kohn_sham_gga_gradient_from_result(&mut m, r, &o, a).unwrap();

    let a = LibxcHybridGga::lc_wpbe_with_omega(0.3).unwrap();
    let b = LibxcHybridGga::lc_wpbe_with_omega(0.4).unwrap();
    assert_eq!(a.name(), b.name());
    let r = restricted_kohn_sham_range_separated_gga(
        &mut m,
        &o,
        a.clone(),
        "same",
        a.range_separation().unwrap(),
    )
    .unwrap();
    refused(
        restricted_kohn_sham_gga_gradient_from_result(&mut m, r, &o, b),
        "functional",
    );
}

#[cfg(feature = "libxc")]
#[test]
fn meta_gga_rejects_another_pure_kernel() {
    use crate::correlation::dft::functionals::LibxcAssembledMgga;
    let (mut m, o) = lih();
    let a = LibxcAssembledMgga::parse("mgga_x_tpss+mgga_c_tpss").unwrap();
    let b = LibxcAssembledMgga::parse("mgga_x_scan+mgga_c_scan").unwrap();
    let r = restricted_kohn_sham_mgga_gradient(&mut m, &o, a.clone(), "same").unwrap();
    refused(
        restricted_kohn_sham_mgga_gradient_from_result(&mut m, r.rks.clone(), &o, b),
        "functional",
    );
    let rebuilt = restricted_kohn_sham_mgga_gradient_from_result(&mut m, r.rks, &o, a).unwrap();
    assert!((r.gradient[1][2] - rebuilt.gradient[1][2]).abs() < 1e-10);
}
