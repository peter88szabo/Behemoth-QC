use anyhow::{bail, Result};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use std::fs::File;
use std::io::{BufWriter, Write};

use crate::hamiltonian::xtb_hamiltonian::XtbMdInitialGuessOptions;
use crate::molecule::Molecule;

pub mod scf_guess;
pub mod constraints;
mod gle;
mod randmomentum;
#[cfg(test)]
mod thermostat_tests;
use randmomentum::{gaussian, random_velocities, random_velocity_component};

use crate::rustfft::{num_complex::Complex, RealFftPlanner};

const FS_TO_AU: f64 = 41.341_374_575_8;
const AMU_TO_EMASS: f64 = 1822.888_486_209;
const BOHR_TO_ANG: f64 = 0.529_177_210_9;
const R_GAS_HARTREE: f64 = 8.314_459_8 / 1000.0 / 2625.5;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MdEnsemble {
    Nve,
    Nvt,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MdIntegrator {
    VelocityVerlet,
    Rk4,
    Symplectic { order: usize },
    PredictorCorrector { order: usize },
}

#[derive(Debug, Clone, PartialEq)]
pub enum MdThermostat {
    /// Per-atom collisions with probability `collision_rate * dt` per step.
    Andersen {
        collision_rate: f64,
    },
    /// One Poisson clock redraws *every* momentum, probability
    /// `1 - exp(-dt / collision_time)` per step. Unlike per-atom collisions this
    /// commutes with centre-of-mass removal and constraint projection: a
    /// complete Maxwell draw projected afterwards is still canonical, a partial
    /// redraw is not. Mirrors Smite's `collective=True`.
    AndersenCollective {
        collision_time_fs: f64,
    },
    Berendsen {
        tau_fs: f64,
    },
    NoseHoover {
        chain_length: usize,
        wopt: f64,
        mts: usize,
    },
    Langevin {
        gamma_fs: f64,
    },
    /// Single global Nose--Hoover variable coupled to the total kinetic energy,
    /// `Q = N_f kT tau^2`, Smite's `NoseHoover`. Distinct from the massive
    /// per-degree-of-freedom chain above; both sample the canonical ensemble
    /// but with different dynamics and parameterization.
    NoseHooverGlobal {
        tau_fs: f64,
    },
    /// Colored-noise generalized Langevin thermostat (Ceriotti et al.).
    /// `wopt_fs` is the fitted matrices' reference angular frequency in fs^-1;
    /// matrices are read from the named files (reference `GLE-A`/`GLE-C`
    /// format), `c_matrix` falling back to `kT I` when absent.
    Gle {
        wopt_fs: f64,
        a_matrix: String,
        c_matrix: Option<String>,
    },
}

#[derive(Debug, Clone)]
pub struct MdConfig {
    pub ensemble: MdEnsemble,
    pub steps: usize,
    pub timestep_fs: f64,
    pub integrator: MdIntegrator,
    pub trajectory_path: String,
    pub initial_temperature: Option<f64>,
    pub target_temperature: Option<f64>,
    pub thermostat: Option<MdThermostat>,
    pub random_seed: Option<u64>,
    pub print_interval: usize,
    /// Write a trajectory frame every this many steps; step 0 is always
    /// written. Formatting a frame is a serial cost every step pays, and a
    /// sampling stride of hundreds makes most of them pure waste.
    pub trajectory_interval: usize,
    pub spectrum_output: Option<String>,
    pub spectrum_max_freq_cm1: Option<f64>,
    pub xtb_md_initial_guess: Option<XtbMdInitialGuessOptions>,
    pub xtb_md_scf_diagnostics: bool,
    /// Project out centre-of-mass velocity after every thermostat update and
    /// count three fewer degrees of freedom in every temperature. True is right
    /// for an isolated molecule or cluster; a system under external forces
    /// (walls, restraints, fixed sites) must set it false, since its momentum
    /// is not conserved and its centre of mass is a real degree of freedom.
    pub remove_center_of_mass: bool,
    /// A cubic periodic cell, `(length in bohr, molecules)`: after every
    /// position update each molecule is translated as a unit so its first site
    /// lies in `[0, L)`. Wrapping whole molecules rather than atoms is what
    /// keeps bonded terms free of any minimum-image logic.
    pub periodic_wrap: Option<(f64, Vec<Vec<usize>>)>,
    /// Rigid distance constraints, `(i, j, length in bohr)`. A force field
    /// with fixed bond lengths supplies these; they are enforced with
    /// SHAKE after every position update and RATTLE after every velocity
    /// update, and each one removes a thermal degree of freedom.
    pub constraints: Vec<(usize, usize, f64)>,
    /// Per-atom masses in atomic mass units, overriding whatever the molecule
    /// carries. A united-atom site is not an element -- a TraPPE `CH3` is
    /// 15.035, not carbon's 12.011 -- so its force field must be able to say
    /// so rather than have an element table guess.
    pub masses_amu: Option<Vec<f64>>,
    /// Explicit starting velocities, bohr per atomic time unit, flat `3N`.
    /// When given they are used as they are: no Maxwell draw, no rescaling
    /// and no centre-of-mass projection, so a run continues a checkpoint
    /// exactly. `initial_temperature` is ignored in that case.
    pub initial_velocities: Option<Vec<f64>>,
    /// Freeze geometry-dependent DFT grid pruning at the first geometry for
    /// the whole run (`@mdrun grid_freeze`, on by default): a per-step
    /// rebuild breaks energy conservation
    /// (`correlation::dft::TrajectoryGridFreeze`).
    pub freeze_grid: bool,
}

#[derive(Debug, Clone)]
pub struct MdResult {
    pub steps: usize,
    pub trajectory_path: String,
    /// Final coordinates, bohr, flat `3N`.
    pub final_positions: Vec<f64>,
    /// Final velocities, bohr per atomic time unit, flat `3N`; together with
    /// `final_positions` this is the state a checkpoint needs.
    pub final_velocities: Vec<f64>,
}

#[derive(Debug, Clone)]
pub struct MdScfDiagnostics {
    pub iterations: usize,
    pub initial_guess: String,
    pub fallback_count: usize,
    pub max_charge_step: Option<f64>,
}

#[derive(Debug, Clone)]
pub struct MdForceResult {
    pub energy: f64,
    pub gradient: Vec<f64>,
    pub scf_diagnostics: Option<MdScfDiagnostics>,
}

impl MdForceResult {
    pub fn new(energy: f64, gradient: Vec<f64>) -> Self {
        Self {
            energy,
            gradient,
            scf_diagnostics: None,
        }
    }
}

enum ThermostatState {
    Andersen { collision_rate: f64 },
    AndersenCollective { collision_time_fs: f64 },
    Berendsen { tau_fs: f64 },
    NoseHoover { chain: NoseHooverChain, mts: usize },
    Langevin { gamma_fs: f64 },
    NoseHooverGlobal { tau_fs: f64, xi: f64 },
    Gle(gle::GleThermostat),
}

impl ThermostatState {
    /// Whether this thermostat leaves the total momentum a conserved quantity.
    ///
    /// The stochastic thermostats inject an independent random force on every
    /// atom, so the centre of mass is itself thermalized and carries its full
    /// equipartition share: it is three thermal degrees of freedom like any
    /// other three. The velocity-scaling ones only multiply every velocity by
    /// a common factor, so a centre of mass that starts at rest stays at rest
    /// and contributes nothing thermal -- those three degrees of freedom must
    /// be excluded from the count, or the thermostat holds the system above
    /// its target by a factor 3N/(3N - 3).
    fn conserves_center_of_mass_momentum(&self) -> bool {
        match self {
            ThermostatState::Berendsen { .. }
            | ThermostatState::NoseHoover { .. }
            | ThermostatState::NoseHooverGlobal { .. } => true,
            ThermostatState::Andersen { .. }
            | ThermostatState::AndersenCollective { .. }
            | ThermostatState::Langevin { .. }
            | ThermostatState::Gle(_) => false,
        }
    }

    fn from_config(
        cfg: MdThermostat,
        target_temp: f64,
        ndim: usize,
        dt_fs: f64,
        rng: &mut StdRng,
    ) -> Result<Self> {
        match cfg {
            MdThermostat::Andersen { collision_rate } => Ok(Self::Andersen { collision_rate }),
            MdThermostat::AndersenCollective { collision_time_fs } => {
                if !(collision_time_fs > 0.0) {
                    bail!("andersen collision_time_fs must be positive");
                }
                Ok(Self::AndersenCollective { collision_time_fs })
            }
            MdThermostat::NoseHooverGlobal { tau_fs } => {
                if !(tau_fs > 0.0) {
                    bail!("nose-hoover tau_fs must be positive");
                }
                Ok(Self::NoseHooverGlobal { tau_fs, xi: 0.0 })
            }
            MdThermostat::Gle { wopt_fs, a_matrix, c_matrix } => {
                let kt = R_GAS_HARTREE * target_temp;
                let gle = gle::GleThermostat::new(
                    dt_fs * FS_TO_AU,
                    wopt_fs / FS_TO_AU,
                    kt,
                    ndim,
                    std::path::Path::new(&a_matrix),
                    c_matrix.as_deref().map(std::path::Path::new),
                    rng,
                )?;
                Ok(Self::Gle(gle))
            }
            MdThermostat::Berendsen { tau_fs } => {
                if tau_fs <= 0.0 {
                    bail!("berendsen tau_fs must be positive");
                }
                Ok(Self::Berendsen { tau_fs })
            }
            MdThermostat::NoseHoover {
                chain_length,
                wopt,
                mts,
            } => {
                if chain_length == 0 {
                    bail!("nose-hoover chain_length must be > 0");
                }
                if mts == 0 {
                    bail!("nose-hoover mts must be > 0");
                }
                if wopt <= 0.0 {
                    bail!("nose-hoover wopt must be positive");
                }
                let kt = R_GAS_HARTREE * target_temp;
                let mut chain = NoseHooverChain::new(chain_length, ndim);
                chain.init(wopt, kt, rng)?;
                Ok(Self::NoseHoover { chain, mts })
            }
            MdThermostat::Langevin { gamma_fs } => {
                if gamma_fs <= 0.0 {
                    bail!("langevin gamma_fs must be positive");
                }
                Ok(Self::Langevin { gamma_fs })
            }
        }
    }

    /// `removed_dof` is how many degrees of freedom are not thermal (three
    /// when centre-of-mass motion is projected out each step, zero otherwise);
    /// every temperature or kinetic target inside uses `3N - removed_dof`.
    fn apply(
        &mut self,
        v: &mut [f64],
        masses: &[f64],
        dt_fs: f64,
        target_temp: f64,
        removed_dof: usize,
        rng: &mut StdRng,
    ) -> Result<()> {
        match self {
            ThermostatState::AndersenCollective { collision_time_fs } => {
                let probability = -(-dt_fs / *collision_time_fs).exp_m1();
                if rng.gen::<f64>() < probability {
                    for (i, vi) in v.iter_mut().enumerate() {
                        *vi = random_velocity_component(masses[i / 3], target_temp, rng);
                    }
                }
            }
            ThermostatState::NoseHooverGlobal { tau_fs, xi } => {
                // Smite `NoseHoover.step`: half-kick xi, scale, half-kick xi, with
                // Q = N_f kT tau^2 and the drive 2K - N_f kT.
                let dt = dt_fs * FS_TO_AU;
                let tau = *tau_fs * FS_TO_AU;
                let ndof = v.len().saturating_sub(removed_dof) as f64;
                if ndof <= 0.0 {
                    bail!("nose-hoover: no thermal degrees of freedom");
                }
                let kt = R_GAS_HARTREE * target_temp;
                let q_mass = ndof * kt * tau * tau;
                let mut k = kinetic_energy(v, masses);
                *xi += 0.5 * dt * (2.0 * k - ndof * kt) / q_mass;
                let scale = (-*xi * dt).exp();
                v.iter_mut().for_each(|x| *x *= scale);
                k = kinetic_energy(v, masses);
                *xi += 0.5 * dt * (2.0 * k - ndof * kt) / q_mass;
            }
            ThermostatState::Gle(gle) => gle.step(v, masses, rng)?,
            ThermostatState::Andersen { collision_rate } => {
                let prob = *collision_rate * dt_fs;
                for at in 0..masses.len() {
                    if rng.gen::<f64>() < prob {
                        for k in 0..3 {
                            let idx = 3 * at + k;
                            v[idx] = random_velocity_component(masses[at], target_temp, rng);
                        }
                    }
                }
            }
            ThermostatState::Berendsen { tau_fs } => {
                let t_act = temperature_from_velocities(v, masses, removed_dof);
                if t_act <= 0.0 {
                    return Ok(());
                }
                let scale = 1.0 + dt_fs * (target_temp - t_act) / (t_act * *tau_fs);
                if scale <= 0.0 {
                    bail!("berendsen scaling became non-positive");
                }
                let lambda = scale.sqrt();
                for val in v.iter_mut() {
                    *val *= lambda;
                }
            }
            ThermostatState::NoseHoover { chain, mts } => {
                let dt_au = dt_fs * FS_TO_AU;
                let kt = R_GAS_HARTREE * target_temp;
                chain.step(v, masses, dt_au, *mts, kt)?;
            }
            ThermostatState::Langevin { gamma_fs } => {
                let gamma = *gamma_fs;
                let alpha = (-gamma * dt_fs).exp();
                for (i, vi) in v.iter_mut().enumerate() {
                    let at = i / 3;
                    let sigma =
                        ((1.0 - alpha * alpha) * R_GAS_HARTREE * target_temp / masses[at]).sqrt();
                    *vi = alpha * *vi + sigma * gaussian(rng);
                }
            }
        }
        Ok(())
    }
}

/// Called after every velocity-Verlet step (and once after the initial force
/// at step 0) with the positions applied to the molecule, the velocities
/// (mutable), the masses (a.u.), the timestep (a.u.) and the step number.
/// A hook may adjust the velocities and replace the force for the next step.
pub type MdStepHook<'a> = dyn FnMut(&mut Molecule, &mut [f64], &[f64], f64, usize) -> Result<MdStepAction> + 'a;

/// What a [`MdStepHook`] asks the engine to do after a step.
pub enum MdStepAction {
    Continue,
    /// Continue with this force (and energy) instead of the step's own.
    ReplaceForce(MdForceResult),
    /// End the trajectory here, normally, with this reason printed.
    Stop(String),
}

/// [`run_nve`] with a [`MdStepHook`] (velocity Verlet only).
pub fn run_nve_with_hook<F>(mol: &mut Molecule, config: &MdConfig, mut grad_fn: F, hook: &mut MdStepHook) -> Result<MdResult>
where
    F: FnMut(&mut Molecule) -> Result<MdForceResult>,
{
    run_md_engine(mol, config, config.initial_temperature, None, 0.0, &mut grad_fn, Some(hook))
}

/// [`run_nvt`] with a [`MdStepHook`] (velocity Verlet only).
pub fn run_nvt_with_hook<F>(mol: &mut Molecule, config: &MdConfig, mut grad_fn: F, hook: &mut MdStepHook) -> Result<MdResult>
where
    F: FnMut(&mut Molecule) -> Result<MdForceResult>,
{
    let target = match config.target_temperature {
        Some(t) => t,
        None => bail!("target_temperature is required for NVT"),
    };
    let thermostat_cfg = match config.thermostat.clone() {
        Some(t) => t,
        None => bail!("thermostat is required for NVT"),
    };
    let init_temp = config.initial_temperature.or(Some(target));
    run_md_engine(mol, config, init_temp, Some(thermostat_cfg), target, &mut grad_fn, Some(hook))
}

/// Runs microcanonical (energy-conserving, unthermostatted) dynamics.
///
/// `pub`, not `pub(crate)`: `main.rs` is a separate binary crate from this
/// library, so the AO (HF/MP2/RI-MP2/RKS/UKS) molecular-dynamics frontend in
/// `src/utils/cli/ao_moldyn.rs` needs to call this directly, the same way
/// `Molecule::run_moldyn` already does from inside this crate for xTB.
pub fn run_nve<F>(mol: &mut Molecule, config: &MdConfig, mut grad_fn: F) -> Result<MdResult>
where
    F: FnMut(&mut Molecule) -> Result<MdForceResult>,
{
    run_md_engine(
        mol,
        config,
        config.initial_temperature,
        None,
        0.0,
        &mut grad_fn,
        None,
    )
}

/// Runs canonical (thermostatted) dynamics. See [`run_nve`] on why this is `pub`.
pub fn run_nvt<F>(mol: &mut Molecule, config: &MdConfig, mut grad_fn: F) -> Result<MdResult>
where
    F: FnMut(&mut Molecule) -> Result<MdForceResult>,
{
    let target = match config.target_temperature {
        Some(t) => t,
        None => bail!("target_temperature is required for NVT"),
    };
    let thermostat_cfg = match config.thermostat.clone() {
        Some(t) => t,
        None => bail!("thermostat is required for NVT"),
    };
    let init_temp = config.initial_temperature.or(Some(target));
    run_md_engine(
        mol,
        config,
        init_temp,
        Some(thermostat_cfg),
        target,
        &mut grad_fn,
        None,
    )
}

fn run_md_engine<F>(
    mol: &mut Molecule,
    config: &MdConfig,
    init_temp: Option<f64>,
    thermostat_cfg: Option<MdThermostat>,
    target_temp: f64,
    grad_fn: &mut F,
    mut hook: Option<&mut MdStepHook>,
) -> Result<MdResult>
where
    F: FnMut(&mut Molecule) -> Result<MdForceResult>,
{
    let _grid_freeze = config.freeze_grid.then(crate::correlation::dft::TrajectoryGridFreeze::engage);
    if hook.is_some() && config.integrator != MdIntegrator::VelocityVerlet {
        bail!("this MD step hook is implemented for the velocity-Verlet integrator only");
    }
    if config.timestep_fs <= 0.0 {
        bail!("timestep_fs must be positive");
    }
    let nat = mol.natoms;
    if nat == 0 {
        bail!("cannot run MD on empty molecule");
    }

    let dt = config.timestep_fs * FS_TO_AU;
    // Masses come from the caller when it has a model that knows better than
    // an element table, which is the case for any united-atom force field.
    let masses_amu: Vec<f64> = match &config.masses_amu {
        Some(masses) => {
            if masses.len() != mol.natoms {
                bail!("masses_amu has {} entries but the system has {} atoms", masses.len(), mol.natoms);
            }
            masses.clone()
        }
        None => mol.mass.clone(),
    };
    let masses_au = masses_amu.iter().map(|&m_amu| m_amu * AMU_TO_EMASS).collect::<Vec<_>>();

    let periodic = match &config.periodic_wrap {
        Some((length, molecules)) => {
            Some((constraints::PeriodicWrap::cubic(*length)?, molecules.clone()))
        }
        None => None,
    };
    let constraint_solver = if config.constraints.is_empty() {
        None
    } else {
        Some(constraints::ConstraintSolver::new(
            config
                .constraints
                .iter()
                .map(|&(i, j, distance)| constraints::DistanceConstraint { i, j, distance })
                .collect(),
        )?)
    };

    let mut rng = match config.random_seed {
        Some(seed) => StdRng::seed_from_u64(seed),
        None => StdRng::from_entropy(),
    };
    let mut thermostat = match thermostat_cfg {
        Some(cfg) => Some(ThermostatState::from_config(
            cfg,
            target_temp,
            mol.natoms * 3,
            config.timestep_fs,
            &mut rng,
        )?),
        None => None,
    };
    // Three degrees of freedom are non-thermal whenever the centre-of-mass
    // motion is not being sampled: either because it is projected out every
    // step, or because nothing in the dynamics can thermalize it.
    // Unthermostatted dynamics conserves momentum exactly, and so do the
    // velocity-scaling thermostats.
    //
    // This assumes the forces themselves conserve momentum, which is what
    // `remove_center_of_mass == false` means in practice here: it is set that
    // way by the QM/MM droplet path, whose wall is centred on the solute and
    // applies its reaction force back on the QM atoms, so it exerts no net
    // force. A genuinely external field (fixed embedding charges, say) runs
    // with centre-of-mass removal on and is unaffected by this branch.
    //
    // Getting this wrong is not only a reporting error: Berendsen and
    // Nose--Hoover drive the system to `2K = ndof kT`, so an overcounted ndof
    // holds the system above the requested temperature by 3N/(3N - 3).
    let momentum_is_conserved = thermostat
        .as_ref()
        .map_or(true, ThermostatState::conserves_center_of_mass_momentum);
    // Every rigid bond removes one thermal degree of freedom as surely as
    // centre-of-mass removal removes three; a thermostat that ignored them
    // would hold the system above its target.
    let constrained_dof = constraint_solver.as_ref().map_or(0, |s| s.degrees_of_freedom_removed());
    let removed_dof =
        constrained_dof + if config.remove_center_of_mass || momentum_is_conserved { 3 } else { 0 };
    let mut q = flatten_coords_bohr(mol);
    if let Some(solver) = constraint_solver.as_ref() {
        // A starting geometry that violates its own rigid bonds would make the
        // first step meaningless, so it is projected onto them first.
        solver.project_positions(&mut q, &masses_au)?;
        apply_coords_bohr(mol, &q);
    }
    let mut v = if let Some(velocities) = config.initial_velocities.clone() {
        if velocities.len() != q.len() {
            bail!(
                "initial_velocities has {} components but the system has {}",
                velocities.len(),
                q.len()
            );
        }
        velocities
    } else if let Some(tk) = init_temp {
        let mut velocities = random_velocities(&masses_au, tk, &mut rng);
        remove_center_of_mass_velocity(&mut velocities, &masses_au);
        rescale_velocities_to_temperature(&mut velocities, &masses_au, tk);
        velocities
    } else {
        vec![0.0f64; q.len()]
    };
    if let Some(solver) = constraint_solver.as_ref() {
        // Drawn or restored velocities generally have a component along the
        // rigid bonds; RATTLE removes it before anything is measured.
        solver.rattle(&q, &mut v, &masses_au)?;
    }

    let file = File::create(&config.trajectory_path)?;
    let mut writer = BufWriter::new(file);

    let mut force = grad_fn(mol)?;
    let mut pot = force.energy;
    let mut grad = force.gradient;
    let mut scf_diagnostics = force.scf_diagnostics;
    if let Some(hook) = hook.as_mut() {
        match hook(mol, &mut v, &masses_au, dt, 0)? {
            MdStepAction::Continue => {}
            MdStepAction::ReplaceForce(replaced) => {
                pot = replaced.energy;
                grad = replaced.gradient;
                scf_diagnostics = replaced.scf_diagnostics;
            }
            MdStepAction::Stop(reason) => bail!("the trajectory cannot start: {reason}"),
        }
    }
    let mut kin = kinetic_energy(&v, &masses_au);
    let etot0 = pot + kin;
    print_md_step(
        0,
        kin,
        pot,
        etot0,
        config.print_interval,
        temperature_from_velocities(&v, &masses_au, removed_dof),
        scf_diagnostics.as_ref(),
    );
    write_xyz_frame(&mut writer, mol, 0, config.periodic_wrap.as_ref().map(|(l, _)| *l))?;
    let mut vel_recorder = if config.ensemble == MdEnsemble::Nve {
        let mut recorder = VelocityRecorder::new(v.len(), config.steps + 1);
        recorder.record(&v);
        Some(recorder)
    } else {
        None
    };

    if constraint_solver.is_some() && config.integrator != MdIntegrator::VelocityVerlet {
        bail!(
            "rigid constraints are implemented for the velocity-Verlet integrator only; \
             {:?} would propagate through them silently",
            config.integrator
        );
    }
    match config.integrator {
        MdIntegrator::VelocityVerlet => {
            for step in 1..=config.steps {
                let a = accel_from_grad(&grad, &masses_au);
                let q_old = constraint_solver.as_ref().map(|_| q.clone());
                for i in 0..q.len() {
                    v[i] += 0.5 * a[i] * dt;
                    q[i] += v[i] * dt;
                }
                if let Some(solver) = constraint_solver.as_ref() {
                    // SHAKE returns the positions to the constraint surface and
                    // puts the same impulse into the velocities, so the
                    // constraint force is not lost.
                    solver.shake(q_old.as_ref().unwrap(), &mut q, &mut v, &masses_au, dt)?;
                }
                if let Some((wrap, molecules)) = periodic.as_ref() {
                    // Translating a molecule by a lattice vector changes no
                    // energy and no force; it only keeps the coordinates in the
                    // primary cell so the trajectory stays readable.
                    wrap.wrap_molecules(&mut q, molecules);
                }
                apply_coords_bohr(mol, &q);
                force = grad_fn(mol)?;
                let pot_new = force.energy;
                let grad_new = force.gradient;
                scf_diagnostics = force.scf_diagnostics;
                let a_new = accel_from_grad(&grad_new, &masses_au);
                for i in 0..q.len() {
                    v[i] += 0.5 * a_new[i] * dt;
                }
                if let Some(solver) = constraint_solver.as_ref() {
                    solver.rattle(&q, &mut v, &masses_au)?;
                }
                pot = pot_new;
                grad = grad_new;
                apply_thermostat(
                    &mut thermostat,
                    &mut v,
                    &masses_au,
                    config.timestep_fs,
                    target_temp,
                    removed_dof,
                    &mut rng,
                )?;
                if let Some(solver) = constraint_solver.as_ref() {
                    // A thermostat knows nothing about the constraints and will
                    // put velocity back along the bonds, so RATTLE runs again
                    // after it rather than only after the force update.
                    solver.rattle(&q, &mut v, &masses_au)?;
                }
                let mut stop = None;
                if let Some(hook) = hook.as_mut() {
                    match hook(mol, &mut v, &masses_au, dt, step)? {
                        MdStepAction::Continue => {}
                        MdStepAction::ReplaceForce(replaced) => {
                            pot = replaced.energy;
                            grad = replaced.gradient;
                            scf_diagnostics = replaced.scf_diagnostics;
                        }
                        MdStepAction::Stop(reason) => stop = Some(reason),
                    }
                }
                kin = kinetic_energy(&v, &masses_au);
                if let Some(recorder) = vel_recorder.as_mut() {
                    recorder.record(&v);
                }
                print_md_step(
                    step,
                    kin,
                    pot,
                    etot0,
                    config.print_interval,
                    temperature_from_velocities(&v, &masses_au, removed_dof),
                    scf_diagnostics.as_ref(),
                );
                if step % config.trajectory_interval.max(1) == 0 {
                    write_xyz_frame(&mut writer, mol, step, config.periodic_wrap.as_ref().map(|(l, _)| *l))?;
                }
                if let Some(reason) = stop {
                    println!("MD stopped at step {step}: {reason}");
                    break;
                }
            }
        }
        MdIntegrator::Rk4 => {
            for step in 1..=config.steps {
                let y0 = pack_state(&q, &v);
                let k1 = rk4_rhs(mol, &masses_au, &y0, grad_fn)?;
                let y1 = add_scaled(&y0, &k1, 0.5 * dt);
                let k2 = rk4_rhs(mol, &masses_au, &y1, grad_fn)?;
                let y2 = add_scaled(&y0, &k2, 0.5 * dt);
                let k3 = rk4_rhs(mol, &masses_au, &y2, grad_fn)?;
                let y3 = add_scaled(&y0, &k3, dt);
                let k4 = rk4_rhs(mol, &masses_au, &y3, grad_fn)?;
                let y_next = rk4_combine(&y0, &k1, &k2, &k3, &k4, dt);
                unpack_state(&y_next, &mut q, &mut v);
                apply_coords_bohr(mol, &q);
                force = grad_fn(mol)?;
                let pot_new = force.energy;
                let grad_new = force.gradient;
                scf_diagnostics = force.scf_diagnostics;
                pot = pot_new;
                grad = grad_new;
                apply_thermostat(
                    &mut thermostat,
                    &mut v,
                    &masses_au,
                    config.timestep_fs,
                    target_temp,
                    removed_dof,
                    &mut rng,
                )?;
                kin = kinetic_energy(&v, &masses_au);
                if let Some(recorder) = vel_recorder.as_mut() {
                    recorder.record(&v);
                }
                print_md_step(
                    step,
                    kin,
                    pot,
                    etot0,
                    config.print_interval,
                    temperature_from_velocities(&v, &masses_au, removed_dof),
                    scf_diagnostics.as_ref(),
                );
                if step % config.trajectory_interval.max(1) == 0 {
                    write_xyz_frame(&mut writer, mol, step, config.periodic_wrap.as_ref().map(|(l, _)| *l))?;
                }
            }
        }
        MdIntegrator::Symplectic { order } => {
            let (dd, cc) = symplectic_coeffs(order)?;
            for step in 1..=config.steps {
                for (d, c) in dd.iter().zip(cc.iter()) {
                    let force_step = grad_fn(mol)?;
                    let grad_step = force_step.gradient;
                    let a = accel_from_grad(&grad_step, &masses_au);
                    for i in 0..q.len() {
                        v[i] += d * a[i] * dt;
                        q[i] += c * v[i] * dt;
                    }
                    apply_coords_bohr(mol, &q);
                }
                force = grad_fn(mol)?;
                let pot_new = force.energy;
                let grad_new = force.gradient;
                scf_diagnostics = force.scf_diagnostics;
                pot = pot_new;
                grad = grad_new;
                apply_thermostat(
                    &mut thermostat,
                    &mut v,
                    &masses_au,
                    config.timestep_fs,
                    target_temp,
                    removed_dof,
                    &mut rng,
                )?;
                kin = kinetic_energy(&v, &masses_au);
                if let Some(recorder) = vel_recorder.as_mut() {
                    recorder.record(&v);
                }
                print_md_step(
                    step,
                    kin,
                    pot,
                    etot0,
                    config.print_interval,
                    temperature_from_velocities(&v, &masses_au, removed_dof),
                    scf_diagnostics.as_ref(),
                );
                if step % config.trajectory_interval.max(1) == 0 {
                    write_xyz_frame(&mut writer, mol, step, config.periodic_wrap.as_ref().map(|(l, _)| *l))?;
                }
            }
        }
        MdIntegrator::PredictorCorrector { order } => {
            if order < 2 {
                bail!("predictor-corrector order must be >= 2");
            }
            let (ab, am) = adams_coeffs(order)?;
            let mut f_hist = Vec::with_capacity(order);

            for _ in 0..order {
                let f = rk4_rhs(mol, &masses_au, &pack_state(&q, &v), grad_fn)?;
                f_hist.push(f);
                let (q_next, v_next) = verlet_step(mol, &q, &v, dt, &masses_au, grad_fn)?;
                q = q_next;
                v = v_next;
                apply_coords_bohr(mol, &q);
                apply_thermostat(
                    &mut thermostat,
                    &mut v,
                    &masses_au,
                    config.timestep_fs,
                    target_temp,
                    removed_dof,
                    &mut rng,
                )?;
                if let Some(recorder) = vel_recorder.as_mut() {
                    recorder.record(&v);
                }
            }

            for step in (order + 1)..=config.steps {
                let y0 = pack_state(&q, &v);
                let y_pred = adams_predict(&y0, &f_hist, &ab, dt);
                let f_pred = rk4_rhs(mol, &masses_au, &y_pred, grad_fn)?;
                let y_corr = adams_correct(&y0, &f_hist, &f_pred, &am, dt);
                unpack_state(&y_corr, &mut q, &mut v);
                apply_coords_bohr(mol, &q);

                f_hist.insert(0, f_pred);
                if f_hist.len() > order {
                    f_hist.pop();
                }
                force = grad_fn(mol)?;
                let pot_new = force.energy;
                let grad_new = force.gradient;
                scf_diagnostics = force.scf_diagnostics;
                pot = pot_new;
                grad = grad_new;
                apply_thermostat(
                    &mut thermostat,
                    &mut v,
                    &masses_au,
                    config.timestep_fs,
                    target_temp,
                    removed_dof,
                    &mut rng,
                )?;
                kin = kinetic_energy(&v, &masses_au);
                if let Some(recorder) = vel_recorder.as_mut() {
                    recorder.record(&v);
                }
                print_md_step(
                    step,
                    kin,
                    pot,
                    etot0,
                    config.print_interval,
                    temperature_from_velocities(&v, &masses_au, removed_dof),
                    scf_diagnostics.as_ref(),
                );
                if step % config.trajectory_interval.max(1) == 0 {
                    write_xyz_frame(&mut writer, mol, step, config.periodic_wrap.as_ref().map(|(l, _)| *l))?;
                }
            }
        }
    }

    writer.flush()?;
    if let Some(recorder) = vel_recorder.as_ref() {
        if let Some(output) = &config.spectrum_output {
            recorder.write_spectrum(output, config.timestep_fs, config.spectrum_max_freq_cm1)?;
        }
    }
    Ok(MdResult {
        steps: config.steps,
        trajectory_path: config.trajectory_path.clone(),
        final_positions: q.clone(),
        final_velocities: v.clone(),
    })
}

fn accel_from_grad(grad: &[f64], masses: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0f64; grad.len()];
    for (i, g) in grad.iter().enumerate() {
        let at = i / 3;
        out[i] = -g / masses[at];
    }
    out
}

fn kinetic_energy(v: &[f64], masses: &[f64]) -> f64 {
    let mut ek = 0.0f64;
    for (i, &vi) in v.iter().enumerate() {
        let at = i / 3;
        ek += 0.5 * masses[at] * vi * vi;
    }
    ek
}

fn remove_center_of_mass_velocity(v: &mut [f64], masses: &[f64]) {
    let mtot: f64 = masses.iter().sum();
    if mtot <= 0.0 {
        return;
    }

    let mut vcom = [0.0f64; 3];
    for (at, &mass) in masses.iter().enumerate() {
        for k in 0..3 {
            vcom[k] += mass * v[3 * at + k];
        }
    }
    for x in &mut vcom {
        *x /= mtot;
    }
    for at in 0..masses.len() {
        for k in 0..3 {
            v[3 * at + k] -= vcom[k];
        }
    }
}

fn rescale_velocities_to_temperature(v: &mut [f64], masses: &[f64], target_temp: f64) {
    if target_temp <= 0.0 {
        return;
    }
    let current_temp = temperature_from_velocities(v, masses, 3);
    if current_temp <= 0.0 {
        return;
    }
    let scale = (target_temp / current_temp).sqrt();
    for vi in v {
        *vi *= scale;
    }
}

/// `temperature` is passed in rather than recomputed here: the thermal degree
/// of freedom count depends on the ensemble and thermostat, and the reported
/// temperature must be the same quantity the thermostat is controlling.
/// `ekin` stays the true total kinetic energy so that `E_tot` remains the
/// conserved quantity it is meant to be.
fn print_md_step(
    step: usize,
    ekin: f64,
    epot: f64,
    etot0: f64,
    interval: usize,
    temperature: f64,
    scf: Option<&MdScfDiagnostics>,
) {
    // `usize::MAX` means never: a caller that drives many short segments --
    // the constant-pressure barostat, say -- reports its own progress and
    // would otherwise emit a line per segment saying the same thing twice.
    if interval == usize::MAX {
        return;
    }
    if interval == 0 || step % interval == 0 {
        let etot = ekin + epot;
        let dE = etot - etot0;
        println!(
            "MD step {:>6}  E_kin {:>14.8}  E_pot {:>14.8}  E_tot {:>14.8}  dE {:>14.8}  Temp {:>8.3}",
            step, ekin, epot, etot, dE, temperature
        );
        if let Some(scf) = scf {
            let dq = scf
                .max_charge_step
                .map(|x| format!("{x:.6}"))
                .unwrap_or_else(|| "n/a".to_string());
            println!(
                "  xTB SCF guess {:<34} iterations {:>4}  fallbacks {:>2}  max_dq {}",
                scf.initial_guess, scf.iterations, scf.fallback_count, dq
            );
        }
    }
}

fn apply_thermostat(
    thermostat: &mut Option<ThermostatState>,
    v: &mut [f64],
    masses: &[f64],
    dt_fs: f64,
    target_temp: f64,
    removed_dof: usize,
    rng: &mut StdRng,
) -> Result<()> {
    if let Some(th) = thermostat.as_mut() {
        th.apply(v, masses, dt_fs, target_temp, removed_dof, rng)?;
    }
    if removed_dof >= 3 {
        remove_center_of_mass_velocity(v, masses);
    }
    Ok(())
}

/// Instantaneous temperature over the thermal degrees of freedom.
///
/// When `nfix >= 3` the centre-of-mass motion is excluded from the count, so
/// its kinetic energy is subtracted too. With centre-of-mass removal active
/// that subtraction is a no-op (the momentum is already zero), but a run that
/// only conserves momentum -- unthermostatted dynamics inside a droplet wall,
/// or a restart continuing a checkpoint with drift -- can carry a fixed
/// centre-of-mass momentum that is not heat and must not be reported as such.
fn temperature_from_velocities(v: &[f64], masses: &[f64], nfix: usize) -> f64 {
    let dof = v.len().saturating_sub(nfix) as f64;
    if dof <= 0.0 {
        return 0.0;
    }
    let mut ek = kinetic_energy(v, masses);
    if nfix >= 3 {
        ek -= center_of_mass_kinetic_energy(v, masses);
    }
    if ek <= 0.0 {
        return 0.0;
    }
    2.0 * ek / (dof * R_GAS_HARTREE)
}

/// Kinetic energy of the system as a whole, `|P|^2 / 2M`.
fn center_of_mass_kinetic_energy(v: &[f64], masses: &[f64]) -> f64 {
    let mut p = [0.0f64; 3];
    let mut total_mass = 0.0;
    for (at, &m) in masses.iter().enumerate() {
        total_mass += m;
        for k in 0..3 {
            p[k] += m * v[3 * at + k];
        }
    }
    if total_mass <= 0.0 {
        return 0.0;
    }
    (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]) / (2.0 * total_mass)
}

fn flatten_coords_bohr(mol: &Molecule) -> Vec<f64> {
    mol.xyz.iter().flat_map(|c| c.iter().copied()).collect()
}

fn apply_coords_bohr(mol: &mut Molecule, q: &[f64]) {
    for i in 0..mol.natoms {
        let k = 3 * i;
        let c = [q[k], q[k + 1], q[k + 2]];
        mol.xyz[i] = c;
        mol.atom[i].coord = c;
    }
}

/// One frame of a trajectory.
///
/// A periodic run records its cell on the comment line, in the extended-XYZ
/// `Lattice="..."` convention. The coordinates in such a frame are wrapped
/// into the box, so without the cell they cannot be interpreted: a molecule
/// across a face from the solute looks like it is on the far side of the
/// system. Anything reading the frame afterwards -- the spectra stage above
/// all -- needs the box to undo that, so the frame carries it. `step` stays
/// first so that readers which parse the comment positionally keep working.
fn write_xyz_frame<W: Write>(writer: &mut W, mol: &Molecule, step: usize, cell: Option<f64>) -> Result<()> {
    writeln!(writer, "{}", mol.natoms)?;
    match cell {
        Some(length) => {
            let l = length * BOHR_TO_ANG;
            writeln!(writer, "step {step} Lattice=\"{l:.10} 0.0 0.0 0.0 {l:.10} 0.0 0.0 0.0 {l:.10}\"")?
        }
        None => writeln!(writer, "step {step}")?,
    }
    for (atom, coord) in mol.atom.iter().zip(mol.xyz.iter()) {
        writeln!(
            writer,
            "{:>2} {:>16.8} {:>16.8} {:>16.8}",
            atom.element,
            coord[0] * BOHR_TO_ANG,
            coord[1] * BOHR_TO_ANG,
            coord[2] * BOHR_TO_ANG
        )?;
    }
    Ok(())
}

fn pack_state(q: &[f64], v: &[f64]) -> Vec<f64> {
    let mut out = Vec::with_capacity(q.len() + v.len());
    out.extend_from_slice(q);
    out.extend_from_slice(v);
    out
}

fn unpack_state(y: &[f64], q: &mut [f64], v: &mut [f64]) {
    let n = q.len();
    q.copy_from_slice(&y[..n]);
    v.copy_from_slice(&y[n..]);
}

fn rk4_rhs<F>(mol: &mut Molecule, masses: &[f64], y: &[f64], grad_fn: &mut F) -> Result<Vec<f64>>
where
    F: FnMut(&mut Molecule) -> Result<MdForceResult>,
{
    let n = y.len() / 2;
    let q = &y[..n];
    let v = &y[n..];
    apply_coords_bohr(mol, q);
    let force = grad_fn(mol)?;
    let grad = force.gradient;
    let a = accel_from_grad(&grad, masses);
    let mut out = Vec::with_capacity(2 * n);
    out.extend_from_slice(v);
    out.extend_from_slice(&a);
    Ok(out)
}

fn rk4_combine(y0: &[f64], k1: &[f64], k2: &[f64], k3: &[f64], k4: &[f64], dt: f64) -> Vec<f64> {
    let mut out = vec![0.0f64; y0.len()];
    for i in 0..y0.len() {
        out[i] = y0[i] + dt * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]) / 6.0;
    }
    out
}

fn add_scaled(y: &[f64], k: &[f64], scale: f64) -> Vec<f64> {
    let mut out = vec![0.0f64; y.len()];
    for i in 0..y.len() {
        out[i] = y[i] + scale * k[i];
    }
    out
}

fn symplectic_coeffs(order: usize) -> Result<(Vec<f64>, Vec<f64>)> {
    match order {
        4 => {
            let expon = 1.0 / 3.0;
            let ax = f64::powf(2.0, expon) + f64::powf(0.5, expon);
            let dd = vec![(2.0 + ax) / 3.0, -(1.0 + 2.0 * ax) / 3.0, (2.0 + ax) / 3.0];
            let cc = vec![(2.0 + ax) / 6.0, (1.0 - ax) / 6.0, (1.0 - ax) / 6.0];
            Ok((dd, cc))
        }
        6 => {
            let w1 = -1.177_679_984_178_87;
            let w2 = 0.235_573_213_359_357;
            let w3 = 0.784_513_610_477_56;
            let w4 = 1.0 - 2.0 * (w1 + w2 + w3);
            let wi: [f64; 4] = [w1, w2, w3, w4];
            let dd = vec![wi[2], wi[1], wi[0], wi[3], wi[0], wi[1], wi[2]];
            let cc = vec![
                0.5 * wi[2],
                0.5 * (wi[2] + wi[1]),
                0.5 * (wi[1] + wi[0]),
                0.5 * (wi[0] + wi[3]),
                0.5 * (wi[0] + wi[3]),
                0.5 * (wi[1] + wi[0]),
                0.5 * (wi[2] + wi[1]),
            ];
            Ok((dd, cc))
        }
        8 => {
            let w1 = 0.102_799_849_391_985;
            let w2 = -1.960_610_232_975_49;
            let w3 = 1.938_139_137_622_76;
            let w4 = -0.158_240_635_368_243;
            let w5 = -1.444_852_236_860_48;
            let w6 = 0.253_693_336_566_229;
            let w7 = 0.914_844_246_229_74;
            let w8 = 1.0 - 2.0 * (w1 + w2 + w3 + w4 + w5 + w6 + w7);
            let wi: [f64; 8] = [w1, w2, w3, w4, w5, w6, w7, w8];
            let dd = vec![
                wi[6], wi[5], wi[4], wi[3], wi[2], wi[1], wi[0], wi[7], wi[0], wi[1], wi[2], wi[3],
                wi[4], wi[5], wi[6],
            ];
            let cc = vec![
                0.5 * wi[6],
                0.5 * (wi[6] + wi[5]),
                0.5 * (wi[5] + wi[4]),
                0.5 * (wi[4] + wi[3]),
                0.5 * (wi[3] + wi[2]),
                0.5 * (wi[2] + wi[1]),
                0.5 * (wi[1] + wi[0]),
                0.5 * (wi[0] + wi[7]),
                0.5 * (wi[0] + wi[7]),
                0.5 * (wi[1] + wi[0]),
                0.5 * (wi[2] + wi[1]),
                0.5 * (wi[3] + wi[2]),
                0.5 * (wi[4] + wi[3]),
                0.5 * (wi[5] + wi[4]),
                0.5 * (wi[6] + wi[5]),
            ];
            Ok((dd, cc))
        }
        _ => bail!("symplectic order must be 4, 6, or 8"),
    }
}

fn adams_coeffs(order: usize) -> Result<(Vec<f64>, Vec<f64>)> {
    let mut a = vec![vec![0.0f64; order]; order];
    let mut b = vec![0.0f64; order];
    for i in 0..order {
        for j in 0..order {
            a[i][j] = (j as f64).powi(i as i32);
        }
        b[i] = (-1.0f64).powi(i as i32) / (i as f64 + 1.0);
    }
    let ab = crate::numeric::linalg::gauss_jordan_solve(&mut a[..], &mut b[..])?;

    let mut a = vec![vec![0.0f64; order]; order];
    let mut b = vec![0.0f64; order];
    for i in 0..order {
        for j in 0..order {
            let jf = j as i32;
            a[i][j] = ((jf - 1) as f64).powi(i as i32);
        }
        b[i] = (-1.0f64).powi(i as i32) / (i as f64 + 1.0);
    }
    let am = crate::numeric::linalg::gauss_jordan_solve(&mut a[..], &mut b[..])?;

    let mut ab_coeff = vec![0.0f64; order];
    let mut am_coeff = vec![0.0f64; order];
    for i in 0..order {
        ab_coeff[i] = ab[order - 1 - i];
        am_coeff[i] = am[order - 1 - i];
    }
    Ok((ab_coeff, am_coeff))
}

fn adams_predict(y0: &[f64], f_hist: &[Vec<f64>], coeffs: &[f64], dt: f64) -> Vec<f64> {
    let mut out = y0.to_vec();
    for i in 0..coeffs.len() {
        for k in 0..out.len() {
            out[k] += dt * coeffs[i] * f_hist[i][k];
        }
    }
    out
}

fn adams_correct(
    y0: &[f64],
    f_hist: &[Vec<f64>],
    f_pred: &[f64],
    coeffs: &[f64],
    dt: f64,
) -> Vec<f64> {
    let mut out = y0.to_vec();
    let mut all = Vec::with_capacity(coeffs.len());
    all.push(f_pred);
    for f in f_hist.iter().take(coeffs.len() - 1) {
        all.push(f);
    }
    for i in 0..coeffs.len() {
        for k in 0..out.len() {
            out[k] += dt * coeffs[i] * all[i][k];
        }
    }
    out
}

fn verlet_step<F>(
    mol: &mut Molecule,
    q: &[f64],
    v: &[f64],
    dt: f64,
    masses: &[f64],
    grad_fn: &mut F,
) -> Result<(Vec<f64>, Vec<f64>)>
where
    F: FnMut(&mut Molecule) -> Result<MdForceResult>,
{
    apply_coords_bohr(mol, q);
    let force = grad_fn(mol)?;
    let grad = force.gradient;
    let a = accel_from_grad(&grad, masses);
    let mut q_next = q.to_vec();
    let mut v_next = v.to_vec();
    for i in 0..q.len() {
        v_next[i] += 0.5 * a[i] * dt;
        q_next[i] += v_next[i] * dt;
    }
    apply_coords_bohr(mol, &q_next);
    let force_new = grad_fn(mol)?;
    let grad_new = force_new.gradient;
    let a_new = accel_from_grad(&grad_new, masses);
    for i in 0..q.len() {
        v_next[i] += 0.5 * a_new[i] * dt;
    }
    Ok((q_next, v_next))
}

#[derive(Debug, Clone)]
struct NoseHooverChain {
    nc: usize,
    pi: Vec<Vec<f64>>,
    xi: Vec<Vec<f64>>,
    nhq: f64,
    onq: f64,
    ndim: usize,
}

impl NoseHooverChain {
    fn new(nc: usize, ndim: usize) -> Self {
        Self {
            nc,
            pi: vec![vec![0.0; ndim]; nc],
            xi: vec![vec![0.0; ndim]; nc],
            nhq: 0.0,
            onq: 0.0,
            ndim,
        }
    }

    fn init(&mut self, wopt: f64, kt: f64, rng: &mut StdRng) -> Result<()> {
        if wopt <= 0.0 {
            bail!("nose-hoover wopt must be positive");
        }
        self.nhq = kt / (wopt * wopt);
        if self.nhq <= 0.0 {
            bail!("nose-hoover chain mass must be positive");
        }
        self.onq = 1.0 / self.nhq;
        for i in 0..self.nc {
            for j in 0..self.ndim {
                self.pi[i][j] = (kt.sqrt()) * gaussian(rng);
                self.xi[i][j] = 0.0;
            }
        }
        Ok(())
    }

    fn step(
        &mut self,
        v: &mut [f64],
        masses: &[f64],
        fulldt: f64,
        mts: usize,
        kt: f64,
    ) -> Result<()> {
        let dt = fulldt / mts as f64;
        let dt2 = 0.5 * dt;
        let mut p = Vec::with_capacity(v.len());
        for (i, &vi) in v.iter().enumerate() {
            let at = i / 3;
            p.push(vi * masses[at]);
        }

        for j in 0..self.ndim {
            for _ in 0..mts {
                let mut b = self.onq * self.pi[0][j];
                let mut a = b * dt2;
                self.xi[0][j] += a;
                p[j] *= (-a).exp();

                let mut c = b * self.pi[0][j] - kt;
                for i in (2..self.nc).step_by(2) {
                    b = self.onq * self.pi[i][j];
                    a = b * dt2;
                    self.xi[i][j] += a;
                    if b == 0.0 {
                        self.pi[i - 1][j] += c * dt2;
                    } else {
                        c /= b;
                        self.pi[i - 1][j] = c + (self.pi[i - 1][j] - c) * (-a).exp();
                    }
                    c = b * self.pi[i][j] - kt;
                }
                if self.nc % 2 == 0 {
                    self.pi[self.nc - 1][j] += c * dt2;
                }

                let mass = masses[j / 3];
                let mut c = p[j] * p[j] / mass - kt;
                if self.nc == 1 {
                    self.pi[0][j] += c * dt;
                } else {
                    for i in (1..self.nc).step_by(2) {
                        b = self.onq * self.pi[i][j];
                        a = b * dt;
                        self.xi[i][j] += a;
                        if b == 0.0 {
                            self.pi[i - 1][j] += c * dt;
                        } else {
                            c /= b;
                            self.pi[i - 1][j] = (self.pi[i - 1][j] - c) * (-a).exp() + c;
                        }
                        c = b * self.pi[i][j] - kt;
                    }
                    if self.nc % 2 != 0 {
                        self.pi[self.nc - 1][j] += c * dt;
                    }
                }

                b = self.onq * self.pi[0][j];
                a = b * dt2;
                self.xi[0][j] += a;
                p[j] *= (-a).exp();

                c = b * self.pi[0][j] - kt;
                for i in (2..self.nc).step_by(2) {
                    b = self.onq * self.pi[i][j];
                    a = b * dt2;
                    self.xi[i][j] += a;
                    if b == 0.0 {
                        self.pi[i - 1][j] += c * dt2;
                    } else {
                        c /= b;
                        self.pi[i - 1][j] = c + (self.pi[i - 1][j] - c) * (-a).exp();
                    }
                    c = b * self.pi[i][j] - kt;
                }
                if self.nc % 2 == 0 {
                    self.pi[self.nc - 1][j] += c * dt2;
                }
            }
        }

        for i in 0..v.len() {
            let at = i / 3;
            v[i] = p[i] / masses[at];
        }
        Ok(())
    }
}

const HARTREE_TO_CM1: f64 = 219474.0;
const TWO_PI: f64 = 2.0 * std::f64::consts::PI;

struct VelocityRecorder {
    history: Vec<Vec<f64>>,
}

impl VelocityRecorder {
    fn new(dof: usize, capacity: usize) -> Self {
        let mut history = Vec::with_capacity(dof);
        for _ in 0..dof {
            history.push(Vec::with_capacity(capacity));
        }
        Self { history }
    }

    fn record(&mut self, v: &[f64]) {
        debug_assert_eq!(v.len(), self.history.len());
        for (slot, &val) in self.history.iter_mut().zip(v.iter()) {
            slot.push(val);
        }
    }

    fn len(&self) -> usize {
        self.history.get(0).map(|h| h.len()).unwrap_or(0)
    }

    fn write_spectrum(&self, path: &str, dt_fs: f64, max_freq_cm1: Option<f64>) -> Result<()> {
        let n = self.len();
        if n == 0 {
            return Ok(());
        }

        let mut planner = RealFftPlanner::<f64>::new();
        let fft = planner.plan_fft_forward(n);
        let mut input = fft.make_input_vec();
        let mut output = fft.make_output_vec();
        let mut total_power = vec![0.0; output.len()];
        for trace in &self.history {
            input.copy_from_slice(trace);
            fft.process(&mut input, &mut output);
            for (i, c) in output.iter().enumerate() {
                total_power[i] += c.norm_sqr();
            }
        }

        let freqs = rfftfreq_cm1(n, dt_fs);
        let max_freq = max_freq_cm1.unwrap_or(f64::INFINITY);
        let mut writer = BufWriter::new(File::create(path)?);
        for (frequency, power) in freqs.iter().zip(total_power.iter()) {
            if *frequency > max_freq {
                break;
            }
            writeln!(writer, "{:.8e} {:.8e}", frequency, power)?;
        }
        Ok(())
    }
}

fn rfftfreq_cm1(n: usize, dt_fs: f64) -> Vec<f64> {
    if n == 0 || dt_fs <= 0.0 {
        return Vec::new();
    }
    let len = n / 2 + 1;
    let factor = HARTREE_TO_CM1 / (n as f64 * dt_fs * TWO_PI);
    (0..len).map(|k| k as f64 * factor).collect()
}
