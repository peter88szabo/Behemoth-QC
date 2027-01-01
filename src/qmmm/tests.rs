//! The combined QM/MM gradient is validated the only way that catches a
//! missing or double-counted term: central finite differences of the total
//! energy on every coordinate, QM and water alike, for both backends. An
//! isolated cluster must also carry no net force or torque.

use anyhow::Result;

use super::*;
use super::solvent::SolventModel;
use crate::hamiltonian::xtb_hamiltonian::XtbParams;

const ANGSTROM_TO_BOHR: f64 = 1.0 / 0.529_177_210_903;

/// Propanal (C3H6O) with two waters near the carbonyl, Angstrom.
fn propanal_two_waters() -> (Vec<String>, Vec<f64>) {
    let atoms: &[(&str, [f64; 3])] = &[
        ("C", [-1.2830, -0.1460, 0.0000]),
        ("C", [0.1330, 0.3990, 0.0000]),
        ("C", [1.2350, -0.6610, 0.0000]),
        ("O", [2.4180, -0.3710, 0.0000]),
        ("H", [-1.9860, 0.6920, 0.0000]),
        ("H", [-1.4630, -0.7660, 0.8850]),
        ("H", [-1.4630, -0.7660, -0.8850]),
        ("H", [0.3020, 1.0380, 0.8800]),
        ("H", [0.3020, 1.0380, -0.8800]),
        ("H", [0.9580, -1.7350, 0.0000]),
        // water 1, hydrogen-bonded to the carbonyl oxygen
        ("O", [4.3000, 1.2000, 0.3000]),
        ("H", [3.6000, 0.6000, 0.1000]),
        ("H", [4.9000, 0.9000, 1.0000]),
        // water 2, on the other side
        ("O", [-1.0000, -3.4000, 0.6000]),
        ("H", [-0.4000, -2.7000, 0.4000]),
        ("H", [-1.8000, -3.1000, 0.2000]),
    ];
    let elements = atoms.iter().map(|(e, _)| e.to_string()).collect();
    let x = atoms
        .iter()
        .flat_map(|(_, p)| p.iter().map(|v| v * ANGSTROM_TO_BOHR))
        .collect();
    (elements, x)
}

fn partition(elements: Vec<String>) -> QmmmPartition {
    let water = SolventModel::consecutive("water", 10, 2, &elements).unwrap();
    QmmmPartition::new(elements, (0..10).collect(), water).unwrap()
}

fn finite_difference_check(system: &mut QmmmSystem, x: &[f64], h: f64, tolerance: f64) -> Result<()> {
    let analytic = system.evaluate(x)?.gradient;
    let mut worst = (0usize, 0.0f64, 0.0f64, 0.0f64);
    for k in 0..x.len() {
        let mut plus = x.to_vec();
        plus[k] += h;
        let mut minus = x.to_vec();
        minus[k] -= h;
        let fd = (system.evaluate(&plus)?.energy.total() - system.evaluate(&minus)?.energy.total()) / (2.0 * h);
        let error = (fd - analytic[k]).abs();
        if error > worst.1 {
            worst = (k, error, analytic[k], fd);
        }
    }
    assert!(
        worst.1 < tolerance,
        "coordinate {} (atom {}): analytic {:.8e} vs finite difference {:.8e}, error {:.3e}",
        worst.0, worst.0 / 3, worst.2, worst.3, worst.1
    );
    Ok(())
}

fn assert_no_net_force_or_torque(x: &[f64], gradient: &[f64]) {
    let n = x.len() / 3;
    let mut force = [0.0; 3];
    let mut torque = [0.0; 3];
    for i in 0..n {
        let r = [x[3 * i], x[3 * i + 1], x[3 * i + 2]];
        let f = [-gradient[3 * i], -gradient[3 * i + 1], -gradient[3 * i + 2]];
        for k in 0..3 {
            force[k] += f[k];
        }
        torque[0] += r[1] * f[2] - r[2] * f[1];
        torque[1] += r[2] * f[0] - r[0] * f[2];
        torque[2] += r[0] * f[1] - r[1] * f[0];
    }
    assert!(force.iter().all(|v| v.abs() < 1e-7), "net force {force:?}");
    assert!(torque.iter().all(|v| v.abs() < 1e-6), "net torque {torque:?}");
}

#[test]
fn gfn1_qmmm_gradient_matches_finite_differences_on_every_coordinate() -> Result<()> {
    let (elements, x) = propanal_two_waters();
    let params = XtbParams::from_default_gfn1_json_file()?;
    let mut system = QmmmSystem::new(partition(elements), &x, 0, 1, None, QmBackend::Gfn1 { params })?;
    system.qm_molecule_mut().method.elec_temp = 0.0;
    system.qm_molecule_mut().method.scf_energy_threshold = 1e-12;
    system.qm_molecule_mut().method.scf_charge_threshold = 1e-10;

    let evaluation = system.evaluate(&x)?;
    assert!(evaluation.energy.solvent > 0.0, "distorted waters must carry internal energy");
    assert!(evaluation.energy.cross_lj != 0.0);
    assert_no_net_force_or_torque(&x, &evaluation.gradient);

    finite_difference_check(&mut system, &x, 1.0e-4, 5.0e-7)
}

#[cfg(feature = "libxc")]
#[test]
fn dft_qmmm_gradient_matches_finite_differences_on_every_coordinate() -> Result<()> {
    use crate::correlation::dft::{DftTwoElectronMode, GridPruning, MolecularGridOptions, RksOptions};
    use crate::correlation::rijk::RiJkOptions;

    // Water as the "solute" keeps the DFT part cheap; the machinery is
    // identical to a larger chromophore.
    let atoms: &[(&str, [f64; 3])] = &[
        ("O", [0.0000, 0.0000, 0.1173]),
        ("H", [0.0000, 0.7572, -0.4692]),
        ("H", [0.0000, -0.7572, -0.4692]),
        ("O", [2.9000, 0.3000, 0.2000]),
        ("H", [3.4000, -0.4000, 0.6000]),
        ("H", [3.4000, 1.0000, -0.2000]),
    ];
    let elements: Vec<String> = atoms.iter().map(|(e, _)| e.to_string()).collect();
    let x: Vec<f64> = atoms.iter().flat_map(|(_, p)| p.iter().map(|v| v * ANGSTROM_TO_BOHR)).collect();
    let water = SolventModel::consecutive("water", 3, 1, &elements)?;
    let partition = QmmmPartition::new(elements, vec![0, 1, 2], water)?;
    let options = RksOptions {
        grid: MolecularGridOptions {
            radial_points: 75,
            angular_points: 302,
            pruning: GridPruning::None,
            weight_cutoff: 0.0,
            ..MolecularGridOptions::default()
        },
        two_electron_mode: DftTwoElectronMode::Rijk(RiJkOptions {
            auxiliary_basis_name: "def2-universal-jkfit".into(),
        }),
        energy_tolerance: 1e-11,
        density_tolerance: 1e-9,
        verbosity: 0,
        ..RksOptions::default()
    };
    let mut system = QmmmSystem::new(
        partition,
        &x,
        0,
        1,
        Some("def2-svp"),
        QmBackend::Dft { options, functional: "hyb_gga_xc_pbeh".into() },
    )?;
    let evaluation = system.evaluate(&x)?;
    assert_no_net_force_or_torque(&x, &evaluation.gradient);
    finite_difference_check(&mut system, &x, 2.0e-4, 5.0e-6)
}

#[test]
fn partition_rejects_overlap_and_unassigned_atoms() {
    let (elements, _) = propanal_two_waters();
    let water = SolventModel::consecutive("water", 10, 2, &elements).unwrap();
    assert!(QmmmPartition::new(elements.clone(), (0..11).collect(), water.clone()).is_err());
    assert!(QmmmPartition::new(elements.clone(), (0..9).collect(), water).is_err());
}

#[test]
fn droplet_wall_gradient_matches_finite_differences_including_the_solute_reaction() -> Result<()> {
    let (elements, mut x) = propanal_two_waters();
    // Push water 2 outside a tight wall so the term is active.
    for k in 0..9 {
        x[39 + k] *= 1.6;
    }
    let params = XtbParams::from_default_gfn1_json_file()?;
    let mut system = QmmmSystem::new(partition(elements), &x, 0, 1, None, QmBackend::Gfn1 { params })?
        .with_droplet_wall(DropletWall { radius: 5.0 * ANGSTROM_TO_BOHR, force_constant: 0.01 });
    system.qm_molecule_mut().method.elec_temp = 0.0;
    system.qm_molecule_mut().method.scf_energy_threshold = 1e-12;
    system.qm_molecule_mut().method.scf_charge_threshold = 1e-10;
    let evaluation = system.evaluate(&x)?;
    assert!(evaluation.energy.boundary > 0.0, "the wall must be engaged in this fixture");
    // The wall follows the solute, so the total force still vanishes; torque
    // about the origin does not, since the wall is not central there.
    let n = x.len() / 3;
    let net: Vec<f64> = (0..3).map(|k| (0..n).map(|i| evaluation.gradient[3 * i + k]).sum()).collect();
    assert!(net.iter().all(|v| v.abs() < 1e-7), "net force with wall {net:?}");
    finite_difference_check(&mut system, &x, 1.0e-4, 5.0e-7)
}

#[test]
fn water_placement_is_reproducible_and_respects_the_contact_distance() -> Result<()> {
    let (elements, x) = propanal_two_waters();
    let solute_elements = elements[..10].to_vec();
    let solute_x = x[..30].to_vec();
    let placement = SolventPlacement::liquid_like("water", 12, 7)?;
    let (e1, x1) = place_solvent(&solute_elements, &solute_x, &placement)?;
    let (e2, x2) = place_solvent(&solute_elements, &solute_x, &placement)?;
    assert_eq!(e1, e2);
    assert_eq!(x1, x2, "same seed must give the same configuration");
    assert_eq!(e1.len(), 10 + 36);
    let n = e1.len();
    let min2 = placement.contact_distance * placement.contact_distance;
    for i in 10..n {
        for j in 0..i {
            let same_water = i >= 10 && j >= 10 && (i - 10) / 3 == (j - 10) / 3;
            if same_water {
                continue;
            }
            let d: f64 = (0..3).map(|k| (x1[3 * i + k] - x1[3 * j + k]).powi(2)).sum();
            assert!(d >= min2, "atoms {i} and {j} closer than the contact distance");
        }
    }
    // The placed waters are valid SPC/Fw topology.
    SolventModel::consecutive("water", 10, 12, &e1)?;
    Ok(())
}

/// End to end: build, relax a few cycles, run a short thermostatted
/// trajectory. This is a plumbing test; sampling quality is not asserted.
#[test]
fn propanal_in_water_relaxes_and_runs_dynamics_with_gfn1() -> Result<()> {
    use crate::moldyn::{MdConfig, MdEnsemble, MdIntegrator, MdThermostat};
    use crate::optimizer::minimum_cartesian::CartesianMinimumOptions;

    let (elements, x) = propanal_two_waters();
    let (elements, x) = place_solvent(&elements[..10].to_vec(), &x[..30].to_vec(), &SolventPlacement::liquid_like("water", 4, 3)?)?;
    let water = SolventModel::consecutive("water", 10, 4, &elements)?;
    let partition = QmmmPartition::new(elements.clone(), (0..10).collect(), water)?;
    let params = XtbParams::from_default_gfn1_json_file()?;
    let wall = DropletWall { radius: 7.0 * ANGSTROM_TO_BOHR, force_constant: 0.005 };
    let mut system = QmmmSystem::new(partition, &x, 0, 1, None, QmBackend::Gfn1 { params })?.with_droplet_wall(wall);

    let e0 = system.evaluate(&x)?.energy.total();
    let relaxed = relax(
        &mut system,
        x.clone(),
        CartesianMinimumOptions { max_cycles: 15, verbosity: 0, ..CartesianMinimumOptions::default() },
    )?;
    assert!(relaxed.energy < e0, "relaxation must lower the energy: {} -> {}", e0, relaxed.energy);

    let dir = std::env::temp_dir().join(format!("behemoth-qmmm-md-{}", std::process::id()));
    std::fs::create_dir_all(&dir)?;
    let config = MdConfig {
        ensemble: MdEnsemble::Nvt,
        steps: 20,
        timestep_fs: 0.5,
        integrator: MdIntegrator::VelocityVerlet,
        trajectory_path: dir.join("traj.xyz").to_string_lossy().into_owned(),
        initial_temperature: Some(300.0),
        target_temperature: Some(300.0),
        thermostat: Some(MdThermostat::Langevin { gamma_fs: 0.01 }),
        random_seed: Some(1),
        print_interval: 0,
        trajectory_interval: 1,
        spectrum_output: None,
        spectrum_max_freq_cm1: None,
        xtb_md_initial_guess: None,
        xtb_md_scf_diagnostics: false,
        remove_center_of_mass: false,
        periodic_wrap: None,
        constraints: Vec::new(),
        masses_amu: None,
        initial_velocities: None,
        freeze_grid: true,
    };
    let result = run_dynamics(&mut system, &elements, &relaxed.x, &config)?;
    assert_eq!(result.steps, 20);
    let frames = std::fs::read_to_string(&result.trajectory_path)?.matches("step ").count();
    assert_eq!(frames, 21, "one frame per step plus the initial one");
    std::fs::remove_dir_all(&dir).ok();
    Ok(())
}

/// The same finite-difference check as for water, but with an OPLS-AA solvent:
/// this is what proves the generalized path counts every term exactly once.
/// Methanol exercises what water cannot -- a torsion, scaled 1-4 pairs, and
/// Lennard-Jones sites on carbon and hydrogen rather than on one oxygen.
#[test]
fn gfn1_qmmm_gradient_with_an_opls_solvent_matches_finite_differences() -> Result<()> {
    let (elements, x) = propanal_with_two_methanols();
    let solvent = SolventModel::consecutive("methanol", 10, 2, &elements)?;
    let partition = QmmmPartition::new(elements, (0..10).collect(), solvent)?;
    let mut system = QmmmSystem::new(
        partition,
        &x,
        0,
        1,
        None,
        QmBackend::Gfn1 { params: XtbParams::from_default_gfn1_json_file()? },
    )?;
    let evaluation = system.evaluate(&x)?;
    assert!(
        evaluation.energy.solvent != 0.0,
        "the methanol pair must carry force-field energy"
    );
    // No claim about the sign of the cross term: at hydrogen-bond distance
    // the Lennard-Jones part is on its repulsive side, and the attraction that
    // holds the complex together is electrostatic, inside the embedded QM
    // energy. Only that it is present and finite is asserted here.
    assert!(
        evaluation.energy.cross_lj.is_finite() && evaluation.energy.cross_lj != 0.0,
        "solute--solvent Lennard-Jones must contribute, got {}",
        evaluation.energy.cross_lj
    );
    eprintln!(
        "propanal + 2 methanol: QM {:.6}, solvent {:.6}, cross LJ {:.6} Eh",
        evaluation.energy.qm_embedded, evaluation.energy.solvent, evaluation.energy.cross_lj
    );
    finite_difference_check(&mut system, &x, 1.0e-4, 5.0e-6)?;
    assert_no_net_force_or_torque(&x, &evaluation.gradient);
    Ok(())
}

/// Propanal with two methanol molecules hydrogen-bonded near the carbonyl,
/// Angstrom. Methanol site order follows the template: C, H, H, H, O, H.
fn propanal_with_two_methanols() -> (Vec<String>, Vec<f64>) {
    let atoms: &[(&str, [f64; 3])] = &[
        ("C", [-1.2830, -0.1460, 0.0000]),
        ("C", [0.1330, 0.3990, 0.0000]),
        ("C", [1.2350, -0.6610, 0.0000]),
        ("O", [2.4180, -0.3710, 0.0000]),
        ("H", [-1.9860, 0.6920, 0.0000]),
        ("H", [-1.4630, -0.7660, 0.8850]),
        ("H", [-1.4630, -0.7660, -0.8850]),
        ("H", [0.3020, 1.0380, 0.8800]),
        ("H", [0.3020, 1.0380, -0.8800]),
        ("H", [0.9580, -1.7350, 0.0000]),
        // methanol 1, hydroxyl hydrogen bonded to the carbonyl oxygen at 2.0 A
        ("C", [6.2000, -0.3500, 0.0000]),
        ("H", [6.0000, -1.0500, -0.8000]),
        ("H", [7.1500, 0.1500, -0.1500]),
        ("H", [6.2500, -0.9000, 0.9500]),
        ("O", [5.2000, 0.6000, 0.4000]),
        ("H", [4.3500, 0.2500, 0.2000]),
        // methanol 2, on the far side of the solute
        ("C", [-2.3000, -4.3000, 1.2000]),
        ("H", [-3.0500, -4.0500, 1.9500]),
        ("H", [-2.8000, -4.5500, 0.2600]),
        ("H", [-1.7500, -5.1500, 1.5500]),
        ("O", [-1.4500, -3.2500, 0.8500]),
        ("H", [-0.9500, -3.4500, 0.0500]),
    ];
    let elements = atoms.iter().map(|(e, _)| e.to_string()).collect();
    let x = atoms
        .iter()
        .flat_map(|(_, p)| p.iter().map(|v| v * ANGSTROM_TO_BOHR))
        .collect();
    (elements, x)
}

/// Propanal with two TraPPE-UA methanols. A united-atom solvent exercises the
/// paths an all-atom one cannot: masses that no element table would give, and
/// bond lengths that are constraints rather than energy terms.
fn propanal_with_two_trappe_methanols() -> (Vec<String>, Vec<f64>) {
    // TraPPE methanol is three sites: CH3, O, H, with C-O 1.43 and O-H 0.945
    // at 108.5 degrees. Written as C, O, H in the trajectory.
    let methanol = |origin: [f64; 3]| -> Vec<(&'static str, [f64; 3])> {
        let (r_co, r_oh) = (1.43, 0.945);
        let theta = 108.5_f64.to_radians();
        vec![
            ("C", origin),
            ("O", [origin[0] + r_co, origin[1], origin[2]]),
            (
                "H",
                [
                    origin[0] + r_co - r_oh * theta.cos(),
                    origin[1] + r_oh * theta.sin(),
                    origin[2],
                ],
            ),
        ]
    };
    let mut atoms: Vec<(&str, [f64; 3])> = vec![
        ("C", [-1.2830, -0.1460, 0.0000]),
        ("C", [0.1330, 0.3990, 0.0000]),
        ("C", [1.2350, -0.6610, 0.0000]),
        ("O", [2.4180, -0.3710, 0.0000]),
        ("H", [-1.9860, 0.6920, 0.0000]),
        ("H", [-1.4630, -0.7660, 0.8850]),
        ("H", [-1.4630, -0.7660, -0.8850]),
        ("H", [0.3020, 1.0380, 0.8800]),
        ("H", [0.3020, 1.0380, -0.8800]),
        ("H", [0.9580, -1.7350, 0.0000]),
    ];
    atoms.extend(methanol([4.6000, 1.3000, 0.4000]));
    atoms.extend(methanol([-1.8000, -4.1000, 1.0000]));
    let elements = atoms.iter().map(|(e, _)| e.to_string()).collect();
    let x = atoms
        .iter()
        .flat_map(|(_, p)| p.iter().map(|v| v * ANGSTROM_TO_BOHR))
        .collect();
    (elements, x)
}

#[test]
fn gfn1_qmmm_gradient_with_a_trappe_solvent_matches_finite_differences() -> Result<()> {
    let (elements, x) = propanal_with_two_trappe_methanols();
    let solvent = SolventModel::consecutive("trappe:methanol", 10, 2, &elements)?;
    assert_eq!(solvent.model(), "TraPPE-UA");
    // Four constrained bonds: two per methanol.
    assert_eq!(solvent.constraints().len(), 4);
    // The CH3 site must carry the whole group's mass, not carbon's.
    let masses = solvent.site_masses();
    assert!(
        masses.iter().any(|&(_, m)| (m - 15.035).abs() < 1e-9),
        "a TraPPE CH3 must weigh 15.035, found {masses:?}"
    );
    let partition = QmmmPartition::new(elements, (0..10).collect(), solvent)?;
    let mut system = QmmmSystem::new(
        partition,
        &x,
        0,
        1,
        None,
        QmBackend::Gfn1 { params: XtbParams::from_default_gfn1_json_file()? },
    )?;
    let evaluation = system.evaluate(&x)?;
    assert!(evaluation.energy.cross_lj.is_finite());
    finite_difference_check(&mut system, &x, 1.0e-4, 5.0e-6)?;
    assert_no_net_force_or_torque(&x, &evaluation.gradient);
    Ok(())
}

/// The point of the constraint solver: over a real trajectory, every rigid
/// bond must stay at exactly its published length. A flexible-bond fallback
/// would drift away from it immediately.
#[test]
fn trappe_bonds_stay_rigid_through_qmmm_dynamics() -> Result<()> {
    use crate::moldyn::{MdConfig, MdEnsemble, MdIntegrator, MdThermostat};

    let (elements, x) = propanal_with_two_trappe_methanols();
    let solvent = SolventModel::consecutive("trappe:methanol", 10, 2, &elements)?;
    let constraints = solvent.constraints();
    let partition = QmmmPartition::new(elements.clone(), (0..10).collect(), solvent)?;
    let mut system = QmmmSystem::new(
        partition,
        &x,
        0,
        1,
        None,
        QmBackend::Gfn1 { params: XtbParams::from_default_gfn1_json_file()? },
    )?;
    let trajectory = std::env::temp_dir().join(format!("behemoth-trappe-{}.xyz", std::process::id()));
    let config = MdConfig {
        ensemble: MdEnsemble::Nvt,
        steps: 40,
        timestep_fs: 0.5,
        integrator: MdIntegrator::VelocityVerlet,
        trajectory_path: trajectory.to_string_lossy().into_owned(),
        initial_temperature: Some(300.0),
        target_temperature: Some(300.0),
        thermostat: Some(MdThermostat::Langevin { gamma_fs: 0.01 }),
        random_seed: Some(5),
        print_interval: 0,
        trajectory_interval: 1,
        spectrum_output: None,
        spectrum_max_freq_cm1: None,
        xtb_md_initial_guess: None,
        xtb_md_scf_diagnostics: false,
        remove_center_of_mass: true,
        periodic_wrap: None,
        // Left empty on purpose: the driver fills them in from the solvent
        // model, and this test checks that it does.
        constraints: Vec::new(),
        masses_amu: None,
        initial_velocities: None,
        freeze_grid: true,
    };
    let result = run_dynamics(&mut system, &elements, &x, &config)?;
    std::fs::remove_file(&trajectory).ok();

    let final_x = result.final_positions;
    let mut worst = 0.0f64;
    for (i, j, r0) in &constraints {
        let d = [
            final_x[3 * i] - final_x[3 * j],
            final_x[3 * i + 1] - final_x[3 * j + 1],
            final_x[3 * i + 2] - final_x[3 * j + 2],
        ];
        let r = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
        worst = worst.max((r - r0).abs() / r0);
    }
    assert!(
        worst < 1e-8,
        "after {} steps the worst rigid bond deviates by {:.3e} relative",
        config.steps, worst
    );
    Ok(())
}

/// The whole periodic path at once: Ewald for the solvent electrostatics,
/// minimum-image Lennard-Jones, and the QM region embedded in imaged charges.
/// Finite differences on every coordinate is the only check that catches a
/// term counted twice or a gradient that does not match its own energy.
#[test]
fn gfn1_qmmm_gradient_in_a_periodic_cell_matches_finite_differences() -> Result<()> {
    use crate::forcefield::PeriodicCell;

    let (elements, x, cell) = propanal_with_waters_in_a_box();
    let solvent = SolventModel::consecutive("water", 10, 4, &elements)?;
    let partition = QmmmPartition::new(elements, (0..10).collect(), solvent)?;
    let system = QmmmSystem::new(
        partition,
        &x,
        0,
        1,
        None,
        QmBackend::Gfn1 { params: XtbParams::from_default_gfn1_json_file()? },
    )?;
    let mut system = system.with_periodic_cell(cell)?;

    let evaluation = system.evaluate(&x)?;
    assert!(
        evaluation.energy.ewald != 0.0,
        "a periodic system must carry an Ewald energy, got {}",
        evaluation.energy.ewald
    );
    finite_difference_check(&mut system, &x, 1.0e-4, 5.0e-6)?;
    Ok(())
}

/// A cell and a droplet wall are alternatives, and asking for both is a
/// modelling error rather than something to silently resolve.
#[test]
fn a_periodic_cell_and_a_droplet_wall_are_mutually_exclusive() -> Result<()> {
    use crate::forcefield::PeriodicCell;

    let (elements, x, cell) = propanal_with_waters_in_a_box();
    let solvent = SolventModel::consecutive("water", 10, 4, &elements)?;
    let partition = QmmmPartition::new(elements, (0..10).collect(), solvent)?;
    let system = QmmmSystem::new(
        partition,
        &x,
        0,
        1,
        None,
        QmBackend::Gfn1 { params: XtbParams::from_default_gfn1_json_file()? },
    )?
    .with_droplet_wall(DropletWall { radius: 10.0, force_constant: 0.005 });
    assert!(
        system.with_periodic_cell(cell).is_err(),
        "a walled droplet must refuse a periodic cell"
    );
    let _ = x;
    Ok(())
}

/// Translating everything through a face changes no energy: the definitive
/// check that periodicity is applied consistently in every term, including
/// the imaged embedding charges the QM region sees.
#[test]
fn the_periodic_energy_is_invariant_under_translation() -> Result<()> {
    let (elements, x, cell) = propanal_with_waters_in_a_box();
    let solvent = SolventModel::consecutive("water", 10, 4, &elements)?;
    let partition = QmmmPartition::new(elements.clone(), (0..10).collect(), solvent)?;
    let mut system = QmmmSystem::new(
        partition,
        &x,
        0,
        1,
        None,
        QmBackend::Gfn1 { params: XtbParams::from_default_gfn1_json_file()? },
    )?
    .with_periodic_cell(cell)?;
    let reference = system.evaluate(&x)?.energy.total();
    // A whole-box translation, which is a symmetry of the periodic system.
    let shifted: Vec<f64> = x
        .iter()
        .enumerate()
        .map(|(k, v)| if k % 3 == 0 { v + cell.length() } else { *v })
        .collect();
    let moved = system.evaluate(&shifted)?.energy.total();
    assert!(
        (moved - reference).abs() < 1e-8,
        "a lattice translation changed the energy by {:.3e} Eh",
        moved - reference
    );
    Ok(())
}

/// Propanal with four waters in a cell large enough that half the box still
/// covers the solute comfortably.
fn propanal_with_waters_in_a_box() -> (Vec<String>, Vec<f64>, crate::forcefield::PeriodicCell) {
    let atoms: &[(&str, [f64; 3])] = &[
        ("C", [4.0000, 4.0000, 4.0000]),
        ("C", [5.4200, 4.5400, 4.0000]),
        ("C", [6.5200, 3.4800, 4.0000]),
        ("O", [7.7000, 3.7700, 4.0000]),
        ("H", [3.3000, 4.8400, 4.0000]),
        ("H", [3.8200, 3.3800, 4.8850]),
        ("H", [3.8200, 3.3800, 3.1150]),
        ("H", [5.5900, 5.1800, 4.8800]),
        ("H", [5.5900, 5.1800, 3.1200]),
        ("H", [6.2400, 2.4100, 4.0000]),
        ("O", [9.8000, 5.2000, 4.3000]),
        ("H", [9.1000, 4.6000, 4.1000]),
        ("H", [10.4000, 4.9000, 5.0000]),
        ("O", [1.5000, 1.4000, 6.6000]),
        ("H", [2.1000, 2.1000, 6.4000]),
        ("H", [0.7000, 1.7000, 6.2000]),
        ("O", [4.6000, 9.3000, 1.5000]),
        ("H", [5.2000, 8.7000, 1.9000]),
        ("H", [4.0000, 9.6000, 2.2000]),
        ("O", [8.4000, 1.2000, 9.1000]),
        ("H", [7.8000, 1.9000, 9.3000]),
        ("H", [9.0000, 1.5000, 8.4000]),
    ];
    let elements = atoms.iter().map(|(e, _)| e.to_string()).collect();
    let x: Vec<f64> = atoms
        .iter()
        .flat_map(|(_, p)| p.iter().map(|v| v * ANGSTROM_TO_BOHR))
        .collect();
    let cell = crate::forcefield::PeriodicCell::cubic(13.0 * ANGSTROM_TO_BOHR).unwrap();
    (elements, x, cell)
}

/// A periodic cell must actually reach the solvent's liquid density.
///
/// This is the test that caught the original defect: the cell was filled by
/// random sequential insertion, which jams well short of liquid density and
/// failed outright on a box sized for 12 waters. Nothing in a unit-level
/// gradient check would have found it -- only trying to build a real box does.
#[test]
fn a_periodic_cell_fills_to_liquid_density_without_overlaps() -> Result<()> {
    let (solute_elements, solute_x) = propanal_two_waters();
    // Just the propanal; the helper's waters are not wanted here.
    let solute_elements: Vec<String> = solute_elements[..10].to_vec();
    let solute_x: Vec<f64> = solute_x[..30].to_vec();

    let excluded = crate::qmmm::solute_volume(&solute_elements, &solute_x)?;
    for count in [12usize, 64, 200] {
        let plan = crate::qmmm::plan_box("water", crate::qmmm::BoxRequest::Molecules(count), excluded)?;
        let cell = crate::forcefield::PeriodicCell::cubic(plan.length)?;
        // Centre the solute, as the CLI does, so it does not straddle a face.
        let mut centred = solute_x.clone();
        let n = solute_elements.len();
        let mut centroid = [0.0; 3];
        for i in 0..n {
            for k in 0..3 {
                centroid[k] += solute_x[3 * i + k];
            }
        }
        centroid.iter_mut().for_each(|c| *c /= n as f64);
        for i in 0..n {
            for k in 0..3 {
                centred[3 * i + k] += 0.5 * cell.length() - centroid[k];
            }
        }

        let placement = SolventPlacement::periodic("water", plan, 7)?;
        let (elements, x) = place_solvent(&solute_elements, &centred, &placement)?;
        assert_eq!(
            elements.len(),
            n + 3 * count,
            "the cell for {count} waters came back with {} atoms",
            elements.len()
        );

        // The partition must read straight off the result, or nothing
        // downstream works.
        let solvent = SolventModel::consecutive("water", n, count, &elements)?;
        QmmmPartition::new(elements.clone(), (0..n).collect(), solvent)?;

        // No overlaps under the minimum image. The floor is 1.4 Angstrom:
        // below that even a hydrogen bond is unphysical, while above it a
        // real liquid's close contacts would be flagged.
        let floor = 1.4 * ANGSTROM_TO_BOHR;
        let atoms = elements.len();
        let mut closest = f64::INFINITY;
        for i in 0..atoms {
            for j in (i + 1)..atoms {
                // Atoms of one molecule are bonded; only distinct molecules count.
                let same_molecule = i >= n && j >= n && (i - n) / 3 == (j - n) / 3;
                if same_molecule || (i < n && j < n) {
                    continue;
                }
                let d = cell.minimum_image([
                    x[3 * i] - x[3 * j],
                    x[3 * i + 1] - x[3 * j + 1],
                    x[3 * i + 2] - x[3 * j + 2],
                ]);
                closest = closest.min((d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt());
            }
        }
        assert!(
            closest > floor,
            "{count} waters: two atoms are {:.3} A apart, closer than the {:.2} A floor",
            closest / ANGSTROM_TO_BOHR,
            floor / ANGSTROM_TO_BOHR
        );

        // And every molecule is in there at the real liquid density -- which
        // is the whole point, and what random insertion could not do. Density
        // is counted per free volume, the cell less the solute's own.
        let free = cell.volume() - plan.solute_volume;
        let density = count as f64 / free;
        let bulk = 0.033_43 / ANGSTROM_TO_BOHR.powi(3);
        assert!(
            (density / bulk - 1.0).abs() < 0.05,
            "{count} waters: {:.5} molecules/A^3 of free volume, not water's {:.5}",
            density * ANGSTROM_TO_BOHR.powi(3),
            bulk * ANGSTROM_TO_BOHR.powi(3)
        );
    }
    Ok(())
}

/// A classical droplet -- no QM region at all -- must still be held together,
/// and the wall must still conserve momentum.
///
/// With no solute there is nothing for the sphere to hang from, so it centres
/// on the droplet's own anchor points. That makes the centre a function of the
/// very coordinates the wall acts on, which is exactly the case where a
/// hand-derived gradient goes wrong: the reaction through the moving centre is
/// easy to forget. Finite differences on every coordinate is the check that
/// catches it.
#[test]
fn a_classical_droplet_wall_is_self_centring_and_conserves_momentum() -> Result<()> {
    let (elements, x) = propanal_two_waters();
    // Drop the propanal: this system is three waters and nothing else.
    let mut elements: Vec<String> = elements[10..].to_vec();
    let mut x: Vec<f64> = x[30..].to_vec();
    // A third water, far enough out to engage the wall.
    elements.extend(["O".to_string(), "H".to_string(), "H".to_string()]);
    let far = [7.4, 1.2, 0.3, 8.3, 1.2, 0.3, 7.1, 2.1, 0.3];
    x.extend(far.iter().map(|v| v * ANGSTROM_TO_BOHR));

    let solvent = SolventModel::consecutive("water", 0, 3, &elements)?;
    let partition = QmmmPartition::new(elements, Vec::new(), solvent)?;
    let params = XtbParams::from_default_gfn1_json_file()?;
    let mut system = QmmmSystem::new(partition, &x, 0, 1, None, QmBackend::Gfn1 { params })?
        .with_droplet_wall(DropletWall { radius: 3.0 * ANGSTROM_TO_BOHR, force_constant: 0.02 });

    let evaluation = system.evaluate(&x)?;
    assert_eq!(evaluation.energy.qm_embedded, 0.0, "there is no QM region to contribute");
    assert_eq!(evaluation.energy.cross_lj, 0.0, "and so no solute-solvent cross term");
    assert!(evaluation.energy.boundary > 0.0, "the wall must be engaged in this fixture");

    let n = x.len() / 3;
    let net: Vec<f64> = (0..3).map(|k| (0..n).map(|i| evaluation.gradient[3 * i + k]).sum()).collect();
    assert!(
        net.iter().all(|v| v.abs() < 1e-9),
        "a self-centring wall must exert no net force, got {net:?}"
    );
    finite_difference_check(&mut system, &x, 1.0e-4, 5.0e-7)
}
