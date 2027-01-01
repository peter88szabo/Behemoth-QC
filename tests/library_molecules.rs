//! Library methods with no equivalent general-purpose input-file driver.
//! The reference data are molecular regression checks, in atomic units.
#![cfg(feature = "libxc")]

use behemoth::correlation::dft::{DftTwoElectronMode, RksOptions};
use behemoth::correlation::rijk::RiJkOptions;
use behemoth::forcefield::{opls::*, trappe::*, water::*};
use behemoth::hamiltonian::xtb_hamiltonian::{SpinPol, XtbParams};
use behemoth::moldyn::{MdConfig, MdEnsemble, MdIntegrator, MdThermostat};
use behemoth::molecule::{MethodModel, Molecule};
use behemoth::qmmm::{QmBackend, QmmmPartition, QmmmSystem, SolventModel};
use std::collections::BTreeMap;

/// The energy and all gradient components are compared separately. MD records
/// contain the step count, final positions and velocities instead. The random
/// seed and the five-step horizon are fixed to test the integration path.
#[test]
fn solvent_templates_embedding_and_short_trajectories() {
    let mut reference: BTreeMap<String, Vec<f64>> =
        serde_json::from_str(include_str!("../validation/library/molecules.json")).unwrap();
    assert_eq!(reference.len(), 61);
    let mut compare = |id: &str, total: f64, components: &[f64]| {
        let expected = reference
            .remove(id)
            .unwrap_or_else(|| panic!("no reference for {id}"));
        assert_eq!(expected.len(), 1 + components.len(), "{id}");
        let (energy_tol, component_tol) = if id.starts_with("MD-") {
            (0., 1e-7)
        } else {
            (1e-8, 1e-7)
        };
        assert!(
            (total - expected[0]).abs() <= energy_tol,
            "{id} total {total}, expected {}",
            expected[0]
        );
        for (i, (&value, &target)) in components.iter().zip(&expected[1..]).enumerate() {
            assert!(
                (value - target).abs() <= component_tol,
                "{id} component {i} = {value}, expected {target}"
            );
        }
    };
    let solute = "3
water
O 0.000 0.000 0.000
H 0 0 0.95
H 0.89567 0.0 -0.316663
";
    let mol = Molecule::try_new(solute).unwrap().charge(0).multi(1);
    let params = XtbParams::from_default_gfn1_json_file().unwrap();
    let el = ["O", "H", "H", "O", "H", "H"].map(String::from).to_vec();
    let mut x = mol.xyz.as_flattened().to_vec();
    x.extend([2.9, 0.12, 0.15, 3.54, 0.66, -0.355, 3.25, -0.56, 0.79].map(|v| v / 0.529177210903));
    let top = WaterTopology::consecutive(0, 2, &el).unwrap();
    let mut gradient = vec![0.0; x.len()];
    let wm =
        spcfw_energy_and_gradient(&x, &top, &SpcFwParameters::published(), &mut gradient).unwrap();
    compare("SPC-Fw", wm.total(), &gradient);
    macro_rules! solvent {
        ($id:literal,$names:ident,$retrieve:ident,$top:ident,$eval:ident) => {
            for item in $names {
                let template = $retrieve(item.name).unwrap();
                let mut geometry = vec![];
                let mut labels = vec![];
                // Position the second solvent beyond the first, allowing for the
                // different molecular lengths of all templates. Distances are in bohr.
                let lower = template
                    .geometry
                    .iter()
                    .map(|p| p[0])
                    .fold(f64::INFINITY, f64::min);
                let upper = template
                    .geometry
                    .iter()
                    .map(|p| p[0])
                    .fold(f64::NEG_INFINITY, f64::max);
                for shift in [[0., 0., 0.], [upper - lower + 6.5, 1.1, -1.5]] {
                    for (i, (a, p)) in template.sites.iter().zip(&template.geometry).enumerate() {
                        labels.push(a.element.to_string());
                        for j in 0..3 {
                            geometry.push(p[j] + shift[j] + 0.019 * ((i + 2 * j) as f64).cos());
                        }
                    }
                }
                let topology = $top::consecutive(template, 0, 2, &labels).unwrap();
                let mut g = vec![0.; geometry.len()];
                let e = $eval(&geometry, &topology, &mut g).unwrap().total();
                compare(&format!("{}-{}", $id, item.name), e, &g);
            }
        };
    }
    solvent!(
        "OPLS",
        SOLVENTS,
        solvent_template,
        SolventTopology,
        opls_energy_and_gradient
    );
    solvent!(
        "TraPPE",
        TRAPPE_SOLVENTS,
        trappe_template,
        TrappeTopology,
        trappe_energy_and_gradient
    );
    for (id, fit) in [("GFN1", false), ("PBE0", false), ("PBE0-fit", true)] {
        let sol = SolventModel::consecutive("water", 3, 1, &el).unwrap();
        let partition = QmmmPartition::new(el.clone(), vec![0, 1, 2], sol).unwrap();
        let backend = if id == "GFN1" {
            QmBackend::Gfn1 {
                params: params.clone(),
            }
        } else {
            let mut options = RksOptions {
                verbosity: 0,
                ..RksOptions::default()
            };
            if fit {
                options.two_electron_mode = DftTwoElectronMode::Rijk(RiJkOptions {
                    auxiliary_basis_name: "def2-universal-jkfit".into(),
                });
            }
            QmBackend::Dft {
                options,
                functional: "hyb_gga_xc_pbeh".into(),
            }
        };
        let mut system = QmmmSystem::new(
            partition,
            &x,
            0,
            1,
            (id != "GFN1").then_some("def2-svp"),
            backend,
        )
        .unwrap();
        let val = system.evaluate(&x).unwrap();
        compare(&format!("QMMM-{}", id), val.energy.total(), &val.gradient);
    }
    for (label, spin) in [
        ("rohf", SpinPol::Rohf),
        ("uhf", SpinPol::Uhf),
        ("total-charge", SpinPol::TotalChargeUhf),
    ] {
        let mut nh2 = Molecule::try_new(
            "3
Radical
N 0 0 0
H 0.76 -0.05 0.57
H -0.83 0.04 0.60
",
        )
        .unwrap()
        .charge(0)
        .multi(2);
        let (e, g) = nh2
            .method(MethodModel::XtbGfn1(params.clone()))
            .spinpol(spin)
            .verbosity(0)
            .get_xtb_energy_gradient()
            .unwrap();
        compare(&format!("xtb-{}", label), e.e_total, &g);
    }
    // Create our own directory so the driver cannot overwrite an existing
    // trajectory or leave its output in examples or in a source checkout.
    let folder = std::env::temp_dir().join(format!(
        "behemoth-md-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir(&folder).unwrap();
    for (name, integrator) in [
        ("verlet", MdIntegrator::VelocityVerlet),
        ("rk4", MdIntegrator::Rk4),
        ("symplectic", MdIntegrator::Symplectic { order: 4 }),
        ("predictor", MdIntegrator::PredictorCorrector { order: 4 }),
    ] {
        for thermostat in [false, true] {
            let id = format!("MD-{}-{name}", if thermostat { "NVT" } else { "NVE" });
            let mut sample = mol.clone();
            let settings = MdConfig {
                ensemble: if thermostat {
                    MdEnsemble::Nvt
                } else {
                    MdEnsemble::Nve
                },
                steps: 5,
                timestep_fs: 0.1,
                integrator,
                trajectory_path: folder.join(format!("{id}.xyz")).to_str().unwrap().into(),
                initial_temperature: Some(250.),
                target_temperature: thermostat.then_some(300.),
                thermostat: thermostat.then_some(MdThermostat::Andersen {
                    collision_rate: 0.01,
                }),
                random_seed: Some(171),
                print_interval: 10,
                trajectory_interval: 1,
                spectrum_output: None,
                spectrum_max_freq_cm1: None,
                xtb_md_initial_guess: None,
                xtb_md_scf_diagnostics: false,
                remove_center_of_mass: true,
                periodic_wrap: None,
                constraints: vec![],
                masses_amu: None,
                initial_velocities: None,
                freeze_grid: true,
            };
            let run = sample
                .method(MethodModel::XtbGfn1(params.clone()))
                .spinpol(SpinPol::Rhf)
                .verbosity(0)
                .run_moldyn(settings)
                .unwrap();
            let mut result = run.final_positions;
            result.extend(run.final_velocities);
            compare(&id, run.steps as f64, &result);
        }
    }
    std::fs::remove_dir_all(&folder).unwrap();
    assert!(
        reference.is_empty(),
        "unexercised library methods {:?}",
        reference.keys()
    );
}
