//! Physical dispatch regressions for method-line and numerical option parsing.

use super::super::optimization::{build_ao_evaluator, build_ao_optimizer_objective};
use super::*;
use behemoth::correlation::gw::{AcfdKernel, DirectRpaRoute};
use std::sync::atomic::{AtomicUsize, Ordering};

const XYZ: &str = "2
neutral H2
H 0 0 0
H 0 0 0.74
";
#[cfg(feature = "libxc")]
const TD: &str = "@tddft
 roots = 3
 root = 2
 integrals = fitted
end
";
#[cfg(feature = "libxc")]
const WINDOW: &str = "@gw
 frontier_orbitals = 4
end
";

/// Exercise the normal file-to-CLI translation on a fresh neutral singlet.
/// Distinct paths isolate tests even when the Rust harness runs in parallel.
fn input(method: &str, task: &str, block: &str) -> Result<Cli> {
    static SERIAL: AtomicUsize = AtomicUsize::new(0);
    let path = std::env::temp_dir().join(format!(
        "behemoth_surface_{}_{}.inp",
        std::process::id(),
        SERIAL.fetch_add(1, Ordering::Relaxed)
    ));
    let scan = if task == "scan" {
        "@scan
 coordinate = bond
 atoms = 1,2
 start = 0.71
 end = 0.78
 points = 3
end
"
    } else {
        ""
    };
    std::fs::write(
        &path,
        format!(
            "method = {method}
basis = cc-pvdz
todo = {task}
nproc = 1
memory = 1000
{block}{scan}charge = 0
multi = 1
xyz = [
H 0 0 0
H 0 0 0.74
]
"
        ),
    )?;
    let result = Cli::from_input_file(path.to_str().unwrap());
    std::fs::remove_file(path)?;
    result
}

/// Use the real optimizer factory, including the same evaluator selection as
/// the scan and MD drivers. A printed label alone cannot validate a force,
/// so a separate test below also evaluates the returned dRPA closure.
fn objective(cli: &Cli) -> String {
    assert_eq!((cli.charge, cli.multiplicity), (0, 1));
    let mol = Molecule::new(XYZ).basis("cc-pvdz");
    build_ao_optimizer_objective(mol, cli).unwrap().0
}

/// Direct CLI input bypasses method-block translation but must obey the
/// same distinction between choosing a method and tuning its numerical work.
fn flags(extra: &[&str]) -> Result<Cli> {
    let common = [
        "--xyz",
        "unused.xyz",
        "--method",
        "hf",
        "--basis",
        "cc-pvdz",
        "--nproc",
        "1",
    ];
    Cli::parse(common.iter().chain(extra).map(|x| x.to_string()).collect())
}

#[test]
#[cfg(feature = "libxc")]
fn frontier_window_preserves_neutral_ground_and_selected_excited_state() {
    for task in ["grad", "opt", "scan", "md"] {
        for (method, base) in [("RKS PBE", ""), ("RKS PBE TDDFT", TD)] {
            let plain = input(method, task, base).unwrap();
            let with = input(method, task, &format!("{base}{WINDOW}")).unwrap();
            assert_eq!(with.gw.frontier_orbitals, 4);
            assert!(!with.gw.any_requested() && !requested(&with));
            let label = objective(&with);
            assert_eq!(objective(&plain), label);
            if base.is_empty() {
                assert!(label.starts_with("RKS PBE"), "{label}");
            } else {
                assert_eq!(with.exact_response.root, 2);
                assert!(label.contains("excited state 2"), "{label}");
            }
        }
    }
}

#[test]
fn acfd_quadrature_and_cutoffs_never_select_a_quasiparticle() {
    for task in ["energy", "grad", "opt", "scan", "md"] {
        for entry in [
            "quadrature_points = 24",
            "quadrature_scale = 1.0",
            "virtual_cutoff = 20",
            "frozen_core = none",
        ] {
            let cli = input(
                "HF dRPA-ACFD",
                task,
                &format!(
                    "@rpa
 {entry}
end
"
                ),
            )
            .unwrap();
            assert!(cli.gw.any_requested() && requested(&cli));
            assert!(!cli.gw.enabled && !cli.gw.contour && cli.gw.rpa_energy_fitted());
            assert!(matches!(
                cli.gw.direct_rpa,
                Some(DirectRpaRoute::AdiabaticConnection)
            ));
            if entry.contains("points") {
                assert_eq!(
                    cli.gw
                        .direct_rpa_options(cli.gw.direct_rpa.unwrap())
                        .quadrature
                        .points,
                    24
                );
            }
            if task != "energy" {
                let options = settings(&cli).unwrap();
                assert_eq!(options.surface, Surface::Rpa);
                assert!(matches!(options.integrals, IntegralChoice::Fitted));
                let label = objective(&cli);
                assert!(
                    label.contains("dRPA@RHF") && label.contains("plasmon formula"),
                    "{label}"
                );
                assert!(!label.contains("cation"));
            }
        }
    }
}

#[test]
fn option_order_changes_neither_the_method_nor_the_self_energy_route() {
    for setting in [
        &["--frontier-orbitals", "4"][..],
        &["--gw-screening-tda"],
        &["--gw-contour"],
        &["--gw-solver", "newton"],
        &["--gw-eta", "0.01"],
        &["--gw-scan-step", "0.01"],
        &["--gw-weight-warning", "0.75"],
        &["--gw-virtual-cutoff", "20"],
        &["--gw-screening-virtual-cutoff", "30"],
        &["--gw-screening-frozen-core", "0"],
        &["--gw-screening-frozen-virtual", "0"],
        &["--bse-spin", "singlet"],
        &["--bse-roots", "3"],
        &["--gw-quadrature-points", "24"],
        &["--gw-quadrature-scale", "1.5"],
    ] {
        let control = flags(setting).unwrap();
        assert!(
            !control.gw.any_requested() && !requested(&control),
            "{setting:?}"
        );
        for args in [
            [setting, &["--gw"]].concat(),
            [&["--gw"][..], setting].concat(),
        ] {
            let cli = flags(&args).unwrap();
            assert!(cli.gw.enabled && requested(&cli));
            assert_eq!(cli.gw.contour, setting[0] == "--gw-contour");
        }
    }
    let cd = flags(&["--gw-quadrature-points", "24", "--gw-contour", "--gw"]).unwrap();
    assert!(cd.gw.enabled && cd.gw.contour && cd.gw.fitted);
    assert_eq!(cd.gw.quadrature.points, 24);
    for args in [
        ["--gw-quadrature-points", "0"],
        ["--gw-quadrature-scale", "NaN"],
        ["--gw-quadrature-scale", "-1"],
    ] {
        assert!(flags(&[&["--drpa-acfd"][..], &args].concat()).is_err());
    }
}

#[test]
fn particle_hole_exchange_is_local_to_the_selected_energy_or_spectrum() {
    for methods in [
        "HF phRPAx G0W0 dRPA-spectrum GalMig",
        "HF GalMig-G0Wc dRPA-spectrum G0W0 phRPAx-plasmon",
    ] {
        let gw = input(methods, "energy", "").unwrap().gw;
        assert!(gw.enabled && gw.galmig && gw.rpa_spectrum);
        assert_eq!(gw.options().g0w0.screening.kernel, ResponseKernel::Direct);
        assert_eq!(gw.galmig_options().screening.kernel, ResponseKernel::Direct);
        assert_eq!(gw.direct_rpa, Some(DirectRpaRoute::Plasmon));
        assert_eq!(gw.rpa_energy_kernel, ResponseKernel::Exchange);
        assert!(!gw.rpa_spectrum_options().exchange);
    }
    for methods in [
        "HF dRPA phRPAx-TDA GalMig-phRPAx",
        "HF GalMig-G0Wx phRPAx-TDA dRPA-plasmon",
    ] {
        let gw = input(methods, "energy", "").unwrap().gw;
        assert!(!gw.enabled && gw.galmig && gw.rpa_spectrum);
        assert_eq!(
            gw.galmig_options().screening.kernel,
            ResponseKernel::Exchange
        );
        assert_eq!(gw.rpa_energy_kernel, ResponseKernel::Direct);
        let spectrum = gw.rpa_spectrum_options();
        assert!(spectrum.exchange && spectrum.tamm_dancoff);
        assert!(!gw.galmig_options().screening.tamm_dancoff);
    }
}

#[test]
fn phrpax_acfd_has_its_own_coupling_quadrature_and_integral_choice() {
    let gw = input("HF phRPAx-ACFD", "energy", "").unwrap().gw;
    assert!(!gw.enabled && !gw.rpa_energy_fitted());
    assert_eq!(gw.direct_rpa, Some(DirectRpaRoute::AdiabaticConnection));
    let defaults = gw.direct_rpa_options(gw.direct_rpa.unwrap());
    assert_eq!(defaults.screening.kernel, ResponseKernel::Exchange);
    assert_eq!(defaults.acfd_kernel, AcfdKernel::Coulomb);
    assert_eq!(defaults.coupling_constant_nodes, 21);

    let block = "@rpa
  kernel = antisymmetrized
  nodes = 13
  integrals = fitted
  spin = both
end
";
    let fitted = input("HF phRPAx-ACFD phRPAx-spectrum", "energy", block)
        .unwrap()
        .gw;
    let options = fitted.direct_rpa_options(fitted.direct_rpa.unwrap());
    assert!(fitted.rpa_energy_fitted());
    assert_eq!(options.acfd_kernel, AcfdKernel::Antisymmetrized);
    assert_eq!(options.coupling_constant_nodes, 13);
    assert_eq!(
        fitted.rpa_spectrum_options().kernels(),
        vec![ResponseKernel::Exchange, ResponseKernel::ExchangeTriplet]
    );
}

#[test]
fn ambiguous_names_and_conflicting_particle_hole_requests_are_rejected() {
    for methods in [
        "HF RPAx",
        "HF RPAx-ACFD",
        "HF phRPAx dRPA",
        "HF phRPAx phRPAx-ACFD",
        "HF phRPAx-spectrum dRPA-spectrum",
        "HF phRPAx-spectrum phRPAx-TDA",
        "HF GalMig GalMig-phRPAx",
    ] {
        assert!(input(methods, "energy", "").is_err(), "{methods}");
    }
    for args in [
        &["--phrpax-acfd", "--acfd-nodes", "0"][..],
        &["--phrpax-acfd", "--acfd-kernel", "unknown"],
        &["--phrpax", "--gw-screening-tda"],
        &["--gw-screening-tda", "--galmig-phrpax"],
    ] {
        assert!(flags(args).is_err(), "{args:?}");
    }
}

#[test]
fn a_derivative_requires_one_supported_surface_but_single_points_can_combine_methods() {
    let sp = input("HF G0W0 dRPA", "energy", "").unwrap();
    assert!(sp.gw.enabled && sp.gw.direct_rpa.is_some());
    assert!(build_ao_evaluator(&sp, "test objective").is_err());
    for task in ["grad", "opt", "scan", "md"] {
        for method in [
            "HF G0W0 dRPA",
            "HF GalMig",
            "HF GalMig-phRPAx",
            "HF phRPAx",
            "HF phRPAx-ACFD",
            "HF phRPAx-spectrum",
            "HF phRPAx-TDA",
            "HF dRPA-spectrum",
            "HF dRPA-ring-series",
        ] {
            let err = input(method, task, "")
                .err()
                .expect("unsupported surface was accepted");
            assert!(
                err.to_string().contains("one electronic surface")
                    || err.to_string().contains("single points only"),
                "{method} {task} {err:#}"
            );
        }
        #[cfg(feature = "libxc")]
        for extra in ["G0W0", "BSE", "dRPA"] {
            let err = input(&format!("RKS PBE TDDFT {extra}"), task, TD)
                .err()
                .unwrap();
            assert!(
                err.to_string().contains("one electronic surface"),
                "{err:#}"
            );
        }
    }
    for method in ["HF G0W0", "HF dRPA"] {
        for task in ["freq", "hessian", "grad freq", "opt freq"] {
            let err = input(method, task, "").err().unwrap();
            assert!(err.to_string().contains("gradient"), "{err:#}");
        }
    }
    let charged = input(
        "HF G0W0",
        "opt",
        "@gw
 state = anion
 ground = rpa
end
",
    )
    .unwrap();
    assert!(objective(&charged).contains("anion"));
    let neutral = input(
        "HF evGW BSE",
        "opt",
        "@bse
 root = 2
end
",
    )
    .unwrap();
    assert!(objective(&neutral).contains("root 2"));
}

#[test]
fn acfd_geometry_uses_identical_neutral_plasmon_energy_and_forces() {
    // Compare the energy and all six derivatives in atomic units for two
    // calls using different quadrature sizes. Neither job solves a QP root.
    let evaluate = |points| {
        let cli = input(
            "HF dRPA-ACFD",
            "grad",
            &format!(
                "@rpa
 quadrature_points = {points}
end
"
            ),
        )
        .unwrap();
        let mut mol = Molecule::new(XYZ).basis("cc-pvdz");
        let (label, mut f) = build_ao_evaluator(&cli, "gradient").unwrap();
        assert!(label.starts_with("dRPA@RHF"));
        let (e, g) = f(&mut mol).unwrap();
        assert!(e.is_finite() && g.len() == 2);
        (e, g)
    };
    let (a, ga) = evaluate(12);
    let (b, gb) = evaluate(24);
    let diff = ga
        .iter()
        .flatten()
        .zip(gb.iter().flatten())
        .map(|(x, y)| (x - y).abs())
        .fold(0., f64::max);
    eprintln!(
        "dRPA H2 E={a:.12} Eh, bond derivative={:.10} Eh/bohr, |dE|={:.3e}, max |dg|={diff:.3e}",
        ga[1][2],
        (a - b).abs()
    );
    assert!((a - b).abs() < 1e-12 && diff < 1e-11);
    assert!(ga
        .iter()
        .flatten()
        .chain(gb.iter().flatten())
        .all(|x| x.is_finite()));
    assert!(ga[1][2].abs() > 1e-6);
}

#[test]
fn bse_solver_is_independent_of_method_spelling() {
    for gw in ["G0W0", "evGW", "qsGW"] {
        for suffix in ["", "-full", "-TDA"] {
            let tda = suffix == "-TDA";
            for method in [
                format!("HF {gw} BSE{suffix}"),
                format!("BSE{suffix}@{gw}@HF"),
                format!("BSE{suffix}@{gw}@MP2"),
            ] {
                let cli = input(&method, "energy", "@gw\n integrals = fitted\nend\n")
                    .unwrap_or_else(|e| panic!("{method}: {e:#}"));
                assert!(cli.gw.bse);
                assert_eq!(cli.gw.bse_tamm_dancoff, tda, "{method}");
                assert_eq!(cli.gw.evgw, gw == "evGW");
                assert_eq!(cli.gw.qsgw, gw == "qsGW");
                assert_eq!(cli.gw.mp2_reference, method.ends_with("@MP2"));
            }
        }
    }
    for flag in ["--bse", "--bse-full", "--bse-rpa", "--bse-tda"] {
        let cli = flags(&["--gw", flag]).unwrap();
        assert_eq!(cli.gw.bse_tamm_dancoff, flag == "--bse-tda");
    }
}

#[cfg(feature = "libxc")]
#[test]
fn cbse_defaults_to_coupled_roots_and_keeps_coupled_screening() {
    for suffix in ["", "-full", "-TDA"] {
        let method = format!("RKS PBE NoRIJK G0W0 cBSE{suffix}");
        let cli = input(&method, "energy", "").unwrap();
        let options = cli.gw.bse_options();
        assert!(options.cbse);
        assert_eq!(options.tamm_dancoff, suffix == "-TDA");
        assert!(!options.gw.g0w0.screening.tamm_dancoff);
    }
}
