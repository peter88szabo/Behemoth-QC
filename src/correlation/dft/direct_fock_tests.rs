//! Direct (incremental) against stored four-centre integrals for RKS and UKS.
use super::direct_fock::{DirectDftFock, ExactTwoElectron};
use super::rks::scf::build_packed_eris;
use super::{GridPruning, MolecularGridOptions, RksOptions};
use crate::molecule::Molecule;
use ndarray::Array2;

const WATER: &str = "3
water
O 0 0 0.12008
H 0 0.71604 -0.48061
H 0 -0.71604 -0.48061
";
const OH: &str = "2
OH doublet
O 0 0 0
H 0 0 0.97
";

/// LDA, GGA, global-hybrid GGA, meta-GGA and hybrid meta-GGA.
const FUNCTIONALS: [&str; 5] = [
    "lda_x+lda_c_pw",
    "gga_x_pbe+gga_c_pbe",
    "hyb_gga_xc_pbeh",
    "mgga_x_tpss+mgga_c_tpss",
    "hyb_mgga_xc_tpssh",
];

fn options(direct: bool, start: bool) -> RksOptions {
    RksOptions {
        use_integral_direct_fock: direct,
        rijk_start_for_direct: start,
        // On this coarse grid the LDA residual of water stagnates between 1e-9
        // and 1e-8 Eh, with stored integrals as well.
        orbital_gradient_tolerance: 1.0e-8,
        grid: MolecularGridOptions {
            radial_points: 30,
            angular_points: 110,
            pruning: GridPruning::None,
            ..Default::default()
        },
        verbosity: 0,
        ..Default::default()
    }
}

fn largest_difference(a: &Array2<f64>, b: &Array2<f64>) -> f64 {
    a.iter().zip(b).fold(0.0, |m, (x, y)| f64::max(m, (x - y).abs()))
}

/// J and K separately, for every fraction, in a spherical basis with d and f
/// functions, on one thread (serial engine) and on several (parallel engine).
#[test]
fn direct_matrices_equal_contracted_integrals() {
    let mut molecule = Molecule::new(OH).basis("def2-tzvp").multi(2);
    let options = options(true, false);
    molecule.flatten_atom_orbital_info_for_hamiltonian();
    let eris = build_packed_eris(&mut molecule, &options, true).unwrap();
    let n = eris.number_of_aos();
    let symmetric = |seed: f64| {
        Array2::from_shape_fn((n, n), |(i, j)| {
            let (i, j) = (i.min(j) as f64, i.max(j) as f64);
            0.3 * (seed * (i + 1.0) + 0.7 * j * seed).sin()
        })
    };
    let (alpha, beta) = (symmetric(1.3), symmetric(2.1));
    for threads in [1, 3] {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
        pool.install(|| {
            for fraction in [0.0, 0.25, 1.0] {
                // A fresh provider: its state belongs to one fraction.
                let provider = DirectDftFock::prepare(&mut molecule, &options).unwrap();
                let direct = ExactTwoElectron::Direct(&provider);
                let stored = ExactTwoElectron::Stored(&eris);
                // The second density goes through the incremental branch.
                for density in [&alpha, &beta] {
                    let expected = stored.restricted(density, fraction).unwrap();
                    let actual = direct.restricted(density, fraction).unwrap();
                    assert!(largest_difference(&actual, &expected) < 1e-9, "a={fraction}");
                }
                assert_eq!(provider.build_counts(), (1, 1));
                let expected = stored.coulomb(&alpha).unwrap();
                let actual = direct.coulomb(&alpha).unwrap();
                assert!(largest_difference(&actual.matrix, &expected.matrix) < 1e-9);
                assert!((actual.energy - expected.energy).abs() < 1e-7);

                let provider = DirectDftFock::prepare(&mut molecule, &options).unwrap();
                let direct = ExactTwoElectron::Direct(&provider);
                for (a, b) in [(&alpha, &beta), (&beta, &alpha)] {
                    let expected = stored.unrestricted(a, b, fraction).unwrap();
                    let actual = direct.unrestricted(a, b, fraction).unwrap();
                    assert!(largest_difference(&actual.0, &expected.0) < 1e-9, "a={fraction}");
                    assert!(largest_difference(&actual.1, &expected.1) < 1e-9, "a={fraction}");
                }
            }
        });
    }
}

#[test]
fn restricted_direct_scf_matches_stored_integrals() {
    for functional in FUNCTIONALS {
        let run = |o: &RksOptions| {
            Molecule::new(WATER)
                .basis("def2-svp")
                .density_functional_closed_shell_libxc(o, functional)
                .unwrap()
        };
        let stored = run(&options(false, false));
        assert!(stored.packed_ao_electron_repulsion_integrals.is_some());
        for start in [false, true] {
            let direct = run(&options(true, start));
            assert!(direct.packed_ao_electron_repulsion_integrals.is_none());
            for (name, a, b) in [
                ("total", direct.total_energy, stored.total_energy),
                ("Coulomb", direct.coulomb_energy, stored.coulomb_energy),
                ("exchange", direct.exact_exchange_energy, stored.exact_exchange_energy),
            ] {
                let tolerance = if name == "total" { 2e-9 } else { 2e-6 };
                assert!((a - b).abs() < tolerance, "{functional} start={start} {name}: {a} {b}");
            }
            assert!(
                largest_difference(&direct.kohn_sham_matrix, &stored.kohn_sham_matrix) < 1e-6,
                "{functional} start={start}"
            );
            if start {
                // Two or three exact builds must be enough, and only exact
                // energies may appear in the history.
                assert!(direct.iterations <= 4, "{functional}: {} exact builds", direct.iterations);
                // Fitting errors enter the energy to second order only, so the
                // first direct iteration is already almost converged. (The
                // iteration count itself need not fall for so small a molecule.)
                let first = direct.history[0].total_energy;
                assert!((first - stored.total_energy).abs() < 1e-6, "{functional}: start unused");
                assert!((stored.history[0].total_energy - stored.total_energy).abs() > 1e-3);
            }
        }
    }
}

#[test]
fn unrestricted_direct_scf_matches_stored_integrals() {
    for functional in FUNCTIONALS {
        let run = |o: &RksOptions| {
            Molecule::new(OH)
                .basis("def2-svp")
                .multi(2)
                .density_functional_unrestricted_libxc(o, functional)
                .unwrap()
        };
        let stored = run(&options(false, false));
        for start in [false, true] {
            let direct = run(&options(true, start));
            assert!(direct.packed_ao_electron_repulsion_integrals.is_none());
            assert!(
                (direct.total_energy - stored.total_energy).abs() < 2e-9,
                "{functional} start={start}: {} {}", direct.total_energy, stored.total_energy
            );
            assert!(!start || direct.iterations <= 4, "{functional}: {}", direct.iterations);
            assert!((direct.spin_squared - stored.spin_squared).abs() < 1e-6);
            assert!((direct.coulomb_energy - stored.coulomb_energy).abs() < 2e-6);
            assert!((direct.exact_exchange_energy - stored.exact_exchange_energy).abs() < 2e-6);
        }
    }
}

/// Forces need no retained integrals, so a direct reference must give them.
#[test]
fn direct_reference_gives_the_stored_gradient() {
    let pbe0 = "hyb_gga_xc_pbeh";
    let restricted = |o: &RksOptions| {
        Molecule::new(WATER)
            .basis("def2-svp")
            .density_functional_closed_shell_libxc_gradient(o, pbe0)
            .unwrap()
            .gradient
    };
    let unrestricted = |o: &RksOptions| {
        Molecule::new(OH)
            .basis("def2-svp")
            .multi(2)
            .density_functional_unrestricted_libxc_gradient(o, pbe0)
            .unwrap()
            .gradient
    };
    let (stored, direct) = (options(false, false), options(true, true));
    for (a, b) in [
        (restricted(&direct), restricted(&stored)),
        (unrestricted(&direct), unrestricted(&stored)),
    ] {
        assert!(a.iter().flatten().zip(b.iter().flatten()).all(|(x, y)| (x - y).abs() < 1e-6), "{a:?}\n{b:?}");
    }
}

/// Too little memory: an error by default, a direct run when permitted, and
/// never a silent change of model for range-separated exchange.
#[test]
fn memory_limit_and_unsupported_functionals() {
    // 43 spherical functions per water: two waters exceed one MiB of ERIs.
    let dimer = "6
dimer
O 0 0 0.12
H 0 0.716 -0.48
H 0 -0.716 -0.48
O 3 0 0.12
H 3 0.716 -0.48
H 3 -0.716 -0.48
";
    let run = |o: &RksOptions, xc: &str| {
        Molecule::new(dimer).basis("def2-svp").density_functional_closed_shell_libxc(o, xc)
    };
    let pbe = "gga_x_pbe+gga_c_pbe";
    let stored = run(&options(false, false), pbe).unwrap();
    let mut short = options(false, false);
    short.max_memory_mb = 1;
    assert!(run(&short, pbe).unwrap_err().to_string().contains("packed ERIs require"));
    short.direct_fock_when_memory_is_short = true;
    let direct = run(&short, pbe).unwrap();
    assert!(direct.packed_ao_electron_repulsion_integrals.is_none());
    assert!((direct.total_energy - stored.total_energy).abs() < 5e-9);
    let error = run(&options(true, false), "hyb_gga_xc_hse06").unwrap_err();
    assert!(error.to_string().contains("range-separated"), "{error:#}");
}
