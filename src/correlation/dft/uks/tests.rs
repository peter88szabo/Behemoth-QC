use crate::correlation::dft::functionals::LdaFunctionalChoice;
use crate::correlation::dft::functionals::Pbe;
#[cfg(feature = "libxc")]
use crate::correlation::dft::functionals::{LibxcAssembledGga, LibxcAssembledMgga, LibxcHybridGga};
use crate::correlation::dft::GridPruning;
use crate::correlation::dft::{
    restricted_kohn_sham_hybrid_gga_gradient, restricted_kohn_sham_mgga,
    restricted_kohn_sham_mgga_gradient, unrestricted_kohn_sham_gga,
    unrestricted_kohn_sham_gga_gradient, unrestricted_kohn_sham_hybrid_gga,
    unrestricted_kohn_sham_hybrid_gga_gradient, unrestricted_kohn_sham_mgga,
    unrestricted_kohn_sham_mgga_gradient, DftTwoElectronMode, RksOptions,
};
use crate::correlation::rijk::RiJkOptions;
use crate::molecule::Molecule;

const WATER: &str = "3
water
O 0.00000 0.00000 0.12008
H 0.00000 0.71604 -0.48061
H 0.00000 -0.71604 -0.48061
";
const OH: &str = "2
OH doublet
O 0.0 0.0 0.0
H 0.0 0.0 0.9697
";

fn unpruned_options() -> RksOptions {
    let mut options = RksOptions::default();
    options.grid.pruning = GridPruning::None;
    options
}

fn gradient_options() -> RksOptions {
    RksOptions {
        energy_tolerance: 1.0e-11,
        density_tolerance: 2.0e-9,
        verbosity: 0,
        ..unpruned_options()
    }
}

#[test]
fn uks_root_following_is_opt_in_for_ground_state_calculations() {
    assert!(!RksOptions::default().use_open_shell_root_following);
}

fn displaced_oh(atom: usize, axis: usize, displacement: f64) -> Molecule {
    let mut molecule = Molecule::new(OH).charge(0).multi(2).basis("sto-3g");
    molecule.atom[atom].coord[axis] += displacement;
    molecule.xyz[atom][axis] += displacement;
    molecule
}

fn displaced_oh_def2_svp(atom: usize, axis: usize, displacement: f64) -> Molecule {
    let mut molecule = Molecule::new(OH).charge(0).multi(2).basis("def2-svp");
    molecule.atom[atom].coord[axis] += displacement;
    molecule.xyz[atom][axis] += displacement;
    molecule
}

#[cfg(feature = "libxc")]
#[test]
fn singlet_uks_reduces_to_rks() {
    let options = RksOptions {
        verbosity: 0,
        ..unpruned_options()
    };
    let mut restricted_molecule = Molecule::new(WATER).charge(0).multi(1).basis("sto-3g");
    let restricted = restricted_molecule
        .density_functional_closed_shell(&options)
        .unwrap();
    let mut unrestricted_molecule = Molecule::new(WATER).charge(0).multi(1).basis("sto-3g");
    let unrestricted = unrestricted_molecule
        .density_functional_unrestricted(&options)
        .unwrap();
    assert!((unrestricted.total_energy - restricted.total_energy).abs() < 2.0e-8);
    assert!((unrestricted.xc_energy - restricted.xc_energy).abs() < 2.0e-8);
    assert!((unrestricted.spin_squared).abs() < 2.0e-8);
    assert_eq!(unrestricted.alpha_electrons, 5);
    assert_eq!(unrestricted.beta_electrons, 5);
}

#[cfg(feature = "libxc")]
#[test]
fn singlet_uks_mgga_reduces_to_rks() {
    let options = RksOptions {
        energy_tolerance: 1.0e-10,
        density_tolerance: 1.0e-8,
        verbosity: 0,
        ..unpruned_options()
    };
    let functional = LibxcAssembledMgga::parse("mgga_x_r2scan+mgga_c_r2scan").unwrap();
    let mut restricted_molecule = Molecule::new(WATER).charge(0).multi(1).basis("sto-3g");
    let restricted = restricted_kohn_sham_mgga(
        &mut restricted_molecule,
        &options,
        functional.clone(),
        "r2SCAN",
    )
    .unwrap();
    let mut unrestricted_molecule = Molecule::new(WATER).charge(0).multi(1).basis("sto-3g");
    let unrestricted =
        unrestricted_kohn_sham_mgga(&mut unrestricted_molecule, &options, functional, "r2SCAN")
            .unwrap();

    assert!(
        (unrestricted.total_energy - restricted.total_energy).abs() < 2.0e-8,
        "meta-GGA UKS={} RKS={}",
        unrestricted.total_energy,
        restricted.total_energy
    );
    assert!(
        (unrestricted.xc_energy - restricted.xc_energy).abs() < 5.0e-7,
        "meta-GGA UKS XC={} RKS XC={}",
        unrestricted.xc_energy,
        restricted.xc_energy
    );
    assert!(unrestricted.spin_squared.abs() < 2.0e-8);
}

#[cfg(feature = "libxc")]
#[test]
fn singlet_uks_mgga_gradient_reduces_to_rks() {
    let options = RksOptions {
        energy_tolerance: 1.0e-10,
        density_tolerance: 1.0e-8,
        verbosity: 0,
        ..unpruned_options()
    };
    let functional = LibxcAssembledMgga::parse("mgga_x_r2scan+mgga_c_r2scan").unwrap();
    let mut restricted_molecule = Molecule::new(WATER).charge(0).multi(1).basis("sto-3g");
    let restricted = restricted_kohn_sham_mgga_gradient(
        &mut restricted_molecule,
        &options,
        functional.clone(),
        "r2SCAN",
    )
    .unwrap();
    let mut unrestricted_molecule = Molecule::new(WATER).charge(0).multi(1).basis("sto-3g");
    let unrestricted = unrestricted_kohn_sham_mgga_gradient(
        &mut unrestricted_molecule,
        &options,
        functional,
        "r2SCAN",
    )
    .unwrap();

    for atom in 0..restricted.gradient.len() {
        for axis in 0..3 {
            assert!(
                (unrestricted.gradient[atom][axis] - restricted.gradient[atom][axis]).abs()
                    < 5.0e-7,
                "atom={atom} axis={axis}: UKS={} RKS={}",
                unrestricted.gradient[atom][axis],
                restricted.gradient[atom][axis]
            );
        }
    }
}

#[cfg(feature = "libxc")]
#[test]
fn singlet_hybrid_uks_energy_and_gradient_reduce_to_rks() {
    let options = RksOptions {
        energy_tolerance: 1.0e-10,
        density_tolerance: 1.0e-8,
        verbosity: 0,
        ..unpruned_options()
    };
    let functional = LibxcHybridGga::new("hyb_gga_xc_pbeh").unwrap();
    let exact_exchange_fraction = functional.exact_exchange_fraction();
    let mut restricted_molecule = Molecule::new(WATER).charge(0).multi(1).basis("sto-3g");
    let restricted = restricted_kohn_sham_hybrid_gga_gradient(
        &mut restricted_molecule,
        &options,
        functional.clone(),
        "PBE0",
        exact_exchange_fraction,
    )
    .unwrap();
    let mut unrestricted_molecule = Molecule::new(WATER).charge(0).multi(1).basis("sto-3g");
    let unrestricted = unrestricted_kohn_sham_hybrid_gga_gradient(
        &mut unrestricted_molecule,
        &options,
        functional,
        "PBE0",
        exact_exchange_fraction,
    )
    .unwrap();

    assert!((unrestricted.uks.total_energy - restricted.rks.total_energy).abs() < 2.0e-8);
    assert!((unrestricted.uks.exact_exchange_fraction - 0.25).abs() < 1.0e-14);
    assert!(unrestricted.uks.spin_squared.abs() < 2.0e-8);
    for atom in 0..restricted.gradient.len() {
        for axis in 0..3 {
            assert!(
                (unrestricted.gradient[atom][axis] - restricted.gradient[atom][axis]).abs()
                    < 5.0e-7,
                "atom={atom} axis={axis}: UKS={} RKS={}",
                unrestricted.gradient[atom][axis],
                restricted.gradient[atom][axis]
            );
        }
    }
}

#[cfg(feature = "libxc")]
#[test]
fn oh_doublet_uks_pbe0_energy_and_gradient_match_pyscf_and_finite_difference() {
    let options = gradient_options();
    let functional = LibxcHybridGga::new("hyb_gga_xc_pbeh").unwrap();
    let exact_exchange_fraction = functional.exact_exchange_fraction();
    let mut reference = displaced_oh_def2_svp(1, 2, 0.0);
    let analytic = unrestricted_kohn_sham_hybrid_gga_gradient(
        &mut reference,
        &options,
        functional.clone(),
        "PBE0",
        exact_exchange_fraction,
    )
    .unwrap();
    // PySCF 2.12.1 UKS/PBE0, spherical def2-SVP, matched unpruned
    // Treutler/original-Becke 75x302 grid, and grid_response=False.
    const PYSCF_TOTAL_ENERGY: f64 = -75.587_647_770_622;
    const PYSCF_O_Z_GRADIENT: f64 = 6.577_745_386_029e-3;
    const PYSCF_H_Z_GRADIENT: f64 = -6.577_969_777_943e-3;
    assert!((analytic.uks.total_energy - PYSCF_TOTAL_ENERGY).abs() < 1.0e-7);
    assert!((analytic.gradient[0][2] - PYSCF_O_Z_GRADIENT).abs() < 5.0e-7);
    assert!((analytic.gradient[1][2] - PYSCF_H_Z_GRADIENT).abs() < 5.0e-7);

    let step = 1.0e-4;
    let plus = unrestricted_kohn_sham_hybrid_gga(
        &mut displaced_oh_def2_svp(1, 2, step),
        &options,
        functional.clone(),
        "PBE0",
        exact_exchange_fraction,
    )
    .unwrap()
    .total_energy;
    let minus = unrestricted_kohn_sham_hybrid_gga(
        &mut displaced_oh_def2_svp(1, 2, -step),
        &options,
        functional,
        "PBE0",
        exact_exchange_fraction,
    )
    .unwrap()
    .total_energy;
    let finite_difference = (plus - minus) / (2.0 * step);
    assert!(
        (analytic.gradient[1][2] - finite_difference).abs() < 5.0e-5,
        "analytic={} finite_difference={}",
        analytic.gradient[1][2],
        finite_difference
    );
}

#[cfg(feature = "libxc")]
#[test]
fn oh_doublet_uks_tpssh_energy_and_gradient_match_pyscf_and_finite_difference() {
    // The stored reference holds the integration grid fixed. Displaced
    // molecules below have moving grids and need the full derivative.
    let mut options = RksOptions {
        grid_response: false,
        ..gradient_options()
    };
    let mut reference = displaced_oh_def2_svp(1, 2, 0.0);
    let analytic = reference
        .density_functional_unrestricted_libxc_gradient(&options, "hyb_mgga_xc_tpssh")
        .unwrap();
    // PySCF 2.12.1 UKS/HYB_MGGA_XC_TPSSH, spherical def2-SVP, matched
    // unpruned 75x302 Treutler/original-Becke grid, grid_response=False.
    assert!(analytic.uks.converged);
    assert!((analytic.uks.total_energy + 75.666_391_458_622).abs() < 1.0e-7);
    assert!((analytic.uks.exact_exchange_fraction - 0.10).abs() < 1.0e-14);
    assert!((analytic.gradient[0][2] - 1.327_972_665_224e-2).abs() < 5.0e-7);
    assert!((analytic.gradient[1][2] + 1.327_979_391_800e-2).abs() < 5.0e-7);

    // Start both displacements on the same OH π branch. The two SCFs
    // relax independently. A change of orientation on the finite grid
    // can otherwise dominate the small energy difference.
    options.grid_response = true;
    options.initial_alpha_density = Some(analytic.uks.alpha_density.clone());
    options.initial_beta_density = Some(analytic.uks.beta_density.clone());
    let analytic = reference
        .density_functional_unrestricted_libxc_gradient(&options, "hyb_mgga_xc_tpssh")
        .unwrap();
    let step = 1.0e-4;
    let plus = displaced_oh_def2_svp(1, 2, step)
        .density_functional_unrestricted_libxc(&options, "hyb_mgga_xc_tpssh")
        .unwrap()
        .total_energy;
    let minus = displaced_oh_def2_svp(1, 2, -step)
        .density_functional_unrestricted_libxc(&options, "hyb_mgga_xc_tpssh")
        .unwrap()
        .total_energy;
    let finite_difference = (plus - minus) / (2.0 * step);
    assert!(
        (analytic.gradient[1][2] - finite_difference).abs() < 5.0e-5,
        "analytic={} finite_difference={}",
        analytic.gradient[1][2],
        finite_difference
    );
}

/// Integer Aufbau occupations exchange the two beta π orbitals in this
/// basis. The small spin commutators and nearly constant energy of the
/// two-cycle do not make its order-one projector change acceptable.
#[cfg(feature = "libxc")]
#[test]
fn oh_doublet_svwn5_does_not_accept_the_aufbau_two_cycle() {
    let options = RksOptions {
        functional: LdaFunctionalChoice::Svwn5,
        verbosity: 0,
        max_iterations: 15,
        scf_direct_minimisation_fallback: false,
        ..unpruned_options()
    };
    let mut radical = displaced_oh(1, 2, 0.0);
    let error = radical.density_functional_unrestricted(&options).unwrap_err();
    assert!(error.to_string().contains("UKS did not converge"), "{error:#}");
}

/// Follow one π orientation explicitly. Its occupied beta orbital lies
/// above the empty partner. This is a stationary state at fixed occupation.
#[cfg(feature = "libxc")]
#[test]
fn oh_doublet_uks_svwn5_is_spin_resolved_and_converges() {
    let options = RksOptions {
        functional: LdaFunctionalChoice::Svwn5,
        use_open_shell_root_following: true,
        verbosity: 0,
        ..unpruned_options()
    };
    let mut molecule = Molecule::new(OH).charge(0).multi(2).basis("sto-3g");
    let result = molecule.density_functional_unrestricted(&options).unwrap();
    assert!(result.converged);
    assert_eq!((result.alpha_electrons, result.beta_electrons), (5, 4));
    assert!((result.integrated_alpha_electrons - 5.0).abs() < 2.0e-5);
    assert!((result.integrated_beta_electrons - 4.0).abs() < 2.0e-5);
    assert!(result.spin_squared >= result.target_spin_squared);
    check_stationary_uks(&result, &options);
    // PySCF 2.12.1 UKS, LDA_X+LDA_C_VWN, C2v occupations A1(3,3),
    // B1(1,1), B2(1,0) on the unpruned Treutler/original-Becke grid.
    let gap = result.beta_orbital_energies[4] - result.beta_orbital_energies[3];
    assert!((gap - (-0.005_034_467_154_477)).abs() < 5e-7, "beta gap {gap:e} Eh");
    const PYSCF_TOTAL_ENERGY: f64 = -74.073_904_643_789_405;
    assert!((result.total_energy - PYSCF_TOTAL_ENERGY).abs() < 5.0e-7);
}

#[cfg(feature = "libxc")]
#[test]
fn oh_doublet_uks_pbe_is_spin_resolved_and_converges() {
    let options = RksOptions {
        verbosity: 0,
        ..unpruned_options()
    };
    let functional = LibxcAssembledGga::parse("gga_x_pbe+gga_c_pbe").unwrap();
    let mut molecule = Molecule::new(OH).charge(0).multi(2).basis("sto-3g");
    let result = unrestricted_kohn_sham_gga(&mut molecule, &options, functional, "PBE").unwrap();
    assert!(result.converged);
    assert_eq!((result.alpha_electrons, result.beta_electrons), (5, 4));
    assert!((result.integrated_alpha_electrons - 5.0).abs() < 2.0e-5);
    assert!((result.integrated_beta_electrons - 4.0).abs() < 2.0e-5);
    assert!(result.spin_squared >= result.target_spin_squared);
    // PySCF 2.12.1 UKS, PBE,PBE, with the same matched grid recipe.
    const PYSCF_TOTAL_ENERGY: f64 = -74.572_194_168_085_730;
    assert!((result.total_energy - PYSCF_TOTAL_ENERGY).abs() < 5.0e-7);
}

#[cfg(feature = "libxc")]
#[test]
fn oh_doublet_uks_tau_mggas_match_pyscf() {
    let options = RksOptions {
        grid_response: false, // Match the fixed-grid reference below.
        energy_tolerance: 1.0e-10,
        density_tolerance: 1.0e-8,
        verbosity: 0,
        ..unpruned_options()
    };
    // PySCF 2.12.1 UKS with spherical def2-SVP and the unpruned Treutler /
    // original Becke 75×302 grid, hydrogen radius 0.35 Å, grid_response=False.
    // C2v A1(3,3), B1(1,1), B2(1,0) selects a Cartesian π orientation.
    // An arbitrary rotation of the open shell changes the finite-grid energy
    // and force. Match the first-step convention without loosening the test.
    for (name, specification, pyscf_energy, pyscf_o_z, pyscf_h_z) in [
        (
            "r2SCAN",
            "mgga_x_r2scan+mgga_c_r2scan",
            -75.629_681_331_293,
            8.083_908_089_23e-3,
            -8.518_581_356_92e-3,
        ),
        (
            "TPSS",
            "mgga_x_tpss+mgga_c_tpss",
            -75.672_743_532_690,
            1.803_819_311_129e-2,
            -1.803_857_841_381e-2,
        ),
        (
            "M06-L",
            "mgga_x_m06_l+mgga_c_m06_l",
            -75.659_320_770_823,
            5.653_751_412_18e-3,
            -5.627_062_413_64e-3,
        ),
    ] {
        let functional = LibxcAssembledMgga::parse(specification).unwrap();
        let mut molecule = Molecule::new(OH).charge(0).multi(2).basis("def2-svp");
        let result =
            unrestricted_kohn_sham_mgga_gradient(&mut molecule, &options, functional, name)
                .unwrap();
        assert!(result.uks.converged);
        assert_eq!(
            (result.uks.alpha_electrons, result.uks.beta_electrons),
            (5, 4)
        );
        assert!((result.uks.integrated_alpha_electrons - 5.0).abs() < 2.0e-5);
        assert!((result.uks.integrated_beta_electrons - 4.0).abs() < 2.0e-5);
        check_stationary_uks(&result.uks, &options);
        let energy_tolerance = 1.0e-8;
        assert!(
            (result.uks.total_energy - pyscf_energy).abs() < energy_tolerance,
            "{name}: Behemoth={} PySCF={pyscf_energy}",
            result.uks.total_energy
        );
        let gradient_tolerance = 1.0e-7;
        assert!(
            (result.gradient[0][2] - pyscf_o_z).abs() < gradient_tolerance,
            "{name} O z: Behemoth={} PySCF={pyscf_o_z}",
            result.gradient[0][2]
        );
        assert!(
            (result.gradient[1][2] - pyscf_h_z).abs() < gradient_tolerance,
            "{name} H z: Behemoth={} PySCF={pyscf_h_z}",
            result.gradient[1][2]
        );
    }
}

#[cfg(feature = "libxc")]
#[test]
fn oh_doublet_uks_lda_gradient_matches_energy_finite_difference() {
    // Differentiate the same stationary, fixed-occupation SVWN5 state at
    // all three geometries. The separate two-cycle test covers Aufbau.
    let options = RksOptions {
        functional: LdaFunctionalChoice::Svwn5,
        use_open_shell_root_following: true,
        ..gradient_options()
    };
    let mut reference = displaced_oh(1, 2, 0.0);
    let analytic = reference
        .density_functional_unrestricted_gradient(&options)
        .unwrap();
    // PySCF 2.12.1 UKS, LDA_X+LDA_C_VWN, identical grid and
    // grid_response=False.
    const PYSCF_H_Z_GRADIENT: f64 = -0.092_693_062_418_613;
    assert!((analytic.gradient[1][2] - PYSCF_H_Z_GRADIENT).abs() < 5.0e-7);
    let step = 1.0e-4;
    let plus = displaced_oh(1, 2, step)
        .density_functional_unrestricted(&options)
        .unwrap()
        .total_energy;
    let minus = displaced_oh(1, 2, -step)
        .density_functional_unrestricted(&options)
        .unwrap()
        .total_energy;
    let finite_difference = (plus - minus) / (2.0 * step);
    // Displacing and rebuilding the grid includes the Becke-weight response
    // that the analytical gradient intentionally omits.
    assert!(
        (analytic.gradient[1][2] - finite_difference).abs() < 5.0e-5,
        "analytic={} finite_difference={}",
        analytic.gradient[1][2],
        finite_difference
    );
}

#[cfg(feature = "libxc")]
#[test]
fn oh_doublet_uks_pbe_gradient_matches_energy_finite_difference() {
    let options = gradient_options();
    let functional = LibxcAssembledGga::parse("gga_x_pbe+gga_c_pbe").unwrap();
    let mut reference = displaced_oh(1, 2, 0.0);
    let analytic =
        unrestricted_kohn_sham_gga_gradient(&mut reference, &options, functional.clone(), "PBE")
            .unwrap();
    // PySCF 2.12.1 UKS, PBE,PBE, identical grid and grid_response=False.
    const PYSCF_H_Z_GRADIENT: f64 = -0.096_869_590_125_099;
    assert!((analytic.gradient[1][2] - PYSCF_H_Z_GRADIENT).abs() < 5.0e-7);
    let step = 1.0e-4;
    let plus = unrestricted_kohn_sham_gga(
        &mut displaced_oh(1, 2, step),
        &options,
        functional.clone(),
        "PBE",
    )
    .unwrap()
    .total_energy;
    let minus =
        unrestricted_kohn_sham_gga(&mut displaced_oh(1, 2, -step), &options, functional, "PBE")
            .unwrap()
            .total_energy;
    let finite_difference = (plus - minus) / (2.0 * step);
    // Displacing and rebuilding the grid includes the Becke-weight response
    // that the analytical gradient intentionally omits.
    assert!(
        (analytic.gradient[1][2] - finite_difference).abs() < 5.0e-5,
        "analytic={} finite_difference={}",
        analytic.gradient[1][2],
        finite_difference
    );
}

#[test]
fn rijk_uks_hybrid_gga_converges_to_the_exact_radical_reference() {
    let options = RksOptions {
        verbosity: 0,
        ..unpruned_options()
    };
    let mut exact_molecule = Molecule::new(OH).charge(0).multi(2).basis("def2-svp");
    let exact =
        unrestricted_kohn_sham_hybrid_gga(&mut exact_molecule, &options, Pbe, "test-hybrid", 0.25)
            .unwrap();

    let rijk_options = RksOptions {
        two_electron_mode: DftTwoElectronMode::Rijk(RiJkOptions::default()),
        ..options
    };
    let mut rijk_molecule = Molecule::new(OH).charge(0).multi(2).basis("def2-svp");
    let rijk = unrestricted_kohn_sham_hybrid_gga(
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
        "RI-JK UKS hybrid GGA total energy error = {error:e} Hartree"
    );
}

#[cfg(feature = "libxc")]
#[test]
fn direct_minimisation_rescues_a_starved_uks() {
    // The last of the four drivers onto the shared fallback engine. Starving
    // DIIS forces the rescue; unlike the Hartree-Fock drivers, UKS re-enters
    // its own loop from the minimum rather than restarting, so the result is
    // assembled by the one branch that knows how.
    let base = RksOptions {
        verbosity: 0,
        ..unpruned_options()
    };
    let functional = || LibxcAssembledGga::parse("gga_x_pbe+gga_c_pbe").unwrap();

    let mut converged_molecule = Molecule::new(OH).charge(0).multi(2).basis("sto-3g");
    let converged = unrestricted_kohn_sham_gga(
        &mut converged_molecule,
        &RksOptions { max_iterations: 100, ..base.clone() },
        functional(),
        "PBE",
    )
    .expect("the ordinary UKS converges");

    let mut starved_molecule = Molecule::new(OH).charge(0).multi(2).basis("sto-3g");
    let rescued = unrestricted_kohn_sham_gga(
        &mut starved_molecule,
        &RksOptions { max_iterations: 3, ..base.clone() },
        functional(),
        "PBE",
    )
    .expect("the starved UKS is rescued by direct minimisation");

    let difference = (rescued.total_energy - converged.total_energy).abs();
    assert!(
        difference < 1.0e-7,
        "rescued {} against converged {}, difference {difference:.3e}",
        rescued.total_energy,
        converged.total_energy
    );
    assert_eq!(
        (rescued.alpha_electrons, rescued.beta_electrons),
        (converged.alpha_electrons, converged.beta_electrons)
    );
    check_stationary_uks(&converged, &base);
    check_stationary_uks(&rescued, &base);
    assert_eq!(rescued.history.last().unwrap().rescues, 1);
    assert!(rescued.iterations > 3);
}

/// Check the returned wavefunction independently of the stopping logic.
/// C is S-orthonormal, so Cᵀ(FPS − SPF)C and the Löwdin commutator have
/// the same Frobenius norm. Each spin density obeys PSP = P. Energies,
/// spin residuals and the diagonal of the physical CᵀFC are in Hartree.
fn check_stationary_uks(result: &super::UksResult, options: &RksOptions) {
    let last = result.history.last().unwrap();
    assert!(last.determinant);
    assert!(last.energy_change < options.energy_tolerance);
    assert!(last.density_rms < options.density_tolerance);
    assert_eq!(result.iterations, result.history.len());
    for (index, step) in result.history.iter().enumerate() {
        assert_eq!(step.iteration, index + 1);
        let fresh = index == 0 || step.rescues > result.history[index - 1].rescues;
        assert_eq!(step.energy_change.is_infinite(), fresh);
    }
    assert_eq!(
        result.fock_builds,
        result.iterations + last.rescues + 1 + result.minimisation_evaluations
    );
    let s = &result.overlap;
    for (spin, p, c, f, energies) in [
        (0, &result.alpha_density, &result.alpha_molecular_orbitals,
            &result.alpha_kohn_sham_matrix, &result.alpha_orbital_energies),
        (1, &result.beta_density, &result.beta_molecular_orbitals,
            &result.beta_kohn_sham_matrix, &result.beta_orbital_energies),
    ] {
        let residual = c.t().dot(&(f.dot(p).dot(s) - s.dot(p).dot(f))).dot(c);
        let rms = (residual.iter().map(|x| x * x).sum::<f64>() / residual.len() as f64).sqrt();
        assert!(rms < options.orbital_gradient_tolerance, "spin {spin}, RMS {rms:e}");
        assert!((rms - last.spin_residuals[spin]).abs() < 1e-12);
        assert!((p.dot(s).dot(p) - p).iter().all(|v| v.abs() < 1e-12));
        let mo = c.t().dot(&f.dot(c));
        assert!(energies.iter().zip(mo.diag()).all(|(e, v)| (e - v).abs() < 1e-11));
    }
}

/// A maximum-overlap state may be a stationary saddle. A deliberately
/// starved solve must report the failure before an unconstrained ground
/// state minimisation can replace that occupation.
#[test]
fn minimisation_cannot_replace_an_explicitly_followed_uks_state() {
    let options = RksOptions {
        verbosity: 0,
        max_iterations: 1,
        scf_direct_minimisation_fallback: true,
        use_open_shell_root_following: true,
        ..unpruned_options()
    };
    let mut radical = Molecule::new(OH).charge(0).multi(2).basis("sto-3g");
    let error = unrestricted_kohn_sham_gga(&mut radical, &options, Pbe, "PBE").unwrap_err();
    assert!(error.to_string().contains("cannot preserve a followed UKS occupation"), "{error:#}");
}

/// A tiny damped step has a tiny ΔE and ΔP even at the initial guess.
/// No gradient or energy calculation may return it as a stationary state.
#[test]
fn nearly_frozen_density_cannot_bypass_the_spin_threshold() {
    let options = RksOptions {
        verbosity: 0,
        max_iterations: 3,
        scf_direct_minimisation_fallback: false,
        density_damping: 1.0 - 1e-13,
        ..unpruned_options()
    };
    let mut radical = Molecule::new(WATER).charge(1).multi(2).basis("sto-3g");
    let error = unrestricted_kohn_sham_gga(&mut radical, &options, Pbe, "PBE").unwrap_err();
    assert!(error.to_string().contains("UKS did not converge"), "{error:#}");
}

/// An exact UKS gradient and a rescue from two *mixed* updates must both
/// satisfy the user's tighter orbital tolerance and publish pure spin densities.
#[test]
fn uks_energy_rescue_and_exact_gradient_meet_the_same_spin_thresholds() {
    let water_ion = || Molecule::new(WATER).charge(1).multi(2).basis("sto-3g");
    let options = RksOptions {
        verbosity: 0,
        orbital_gradient_tolerance: 1e-11,
        ..unpruned_options()
    };
    let gradient = unrestricted_kohn_sham_gga_gradient(&mut water_ion(), &options, Pbe, "PBE")
        .unwrap();
    check_stationary_uks(&gradient.uks, &options);
    let starved = RksOptions { max_iterations: 2, density_damping: 0.5, ..options };
    let rescued = unrestricted_kohn_sham_gga(&mut water_ion(), &starved, Pbe, "PBE").unwrap();
    check_stationary_uks(&rescued, &starved);
    assert!(rescued.history[..2].iter().all(|s| !s.determinant && s.rescues == 0));
    assert!(rescued.history[2..].iter().all(|s| s.determinant && s.rescues == 1));
    assert!(rescued.minimisation_evaluations > 0);
    assert!((gradient.uks.total_energy - rescued.total_energy).abs() < 1e-10);
}

/// The shift changes the path of the SCF but not its result.
#[test]
fn level_shift_acts_on_uks_and_leaves_the_solution_unchanged() {
    let run = |level_shift: f64| {
        let mut molecule = displaced_oh_def2_svp(0, 0, 0.0);
        let options = RksOptions { level_shift, ..gradient_options() };
        unrestricted_kohn_sham_gga(&mut molecule, &options, Pbe, "PBE").unwrap()
    };
    let (plain, shifted) = (run(0.0), run(0.5));
    assert_ne!(plain.iterations, shifted.iterations);
    assert!((plain.total_energy - shifted.total_energy).abs() < 1e-8);
    for (a, b) in plain.alpha_orbital_energies.iter().zip(&shifted.alpha_orbital_energies) {
        assert!((a - b).abs() < 1e-5, "{a} {b}");
    }
}
