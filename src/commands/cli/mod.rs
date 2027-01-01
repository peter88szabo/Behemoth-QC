pub(crate) mod adiabatic;
mod ao_moldyn;
mod conformer_search;
mod conformer_search_driver;
pub(crate) mod counterpoise;
pub(crate) mod energy_ledger;
pub(crate) mod ghost_atom_checks;
pub(crate) mod exact_response;
pub(crate) mod ac;
pub(crate) mod ac_runner;
pub(crate) mod casscf;
pub(crate) mod casscf_report;
pub(crate) mod casscf_runner;
pub(crate) mod gw;
pub(crate) mod gw_runner;
mod gw_dipole;
pub(crate) mod output_files;
pub(crate) mod gw_geometry;
pub(crate) mod negf_runner;
pub(crate) mod ring_series_report;
pub(crate) mod excited_state_derivatives;
pub(crate) mod photochemistry_driver;
pub(crate) mod spin_flip_runner;
mod eri_engine;
pub(crate) mod direct_scf;
pub(crate) mod embedding;
pub(crate) mod nao;
pub(crate) mod qmmm;
pub(crate) mod solvation;
pub(crate) use eri_engine::EnergyEriEngine;
mod help;
mod driver_correlation;
pub(crate) mod cc2;
pub(crate) mod eom;
pub(crate) mod pt2;
pub(crate) mod double_hybrid;
pub(crate) mod dft_extensions;
pub(crate) mod constrained_dft;
mod input;
#[cfg(test)]
mod core_policy_input_tests;
mod reference_fitting;
mod method_blocks;
mod method_tasks;
mod lowspin_roks;
pub(crate) mod minimum_coordinates;
mod optimization;
mod scan_controls;
mod scan_geometry;
mod scan_vector;
mod scan_driver;
pub(crate) use scan_driver::run_ao_scan;

pub(crate) use ao_moldyn::run_ao_moldyn;
pub(crate) use conformer_search_driver::run_conformer_search_cli;
pub(crate) use lowspin_roks::{
    parse_roks_solver, parse_roks_state_tracking, validate_lowspin_roks_overrides,
    LowspinRoksOverrides,
};
pub(crate) use optimization::{build_ao_optimizer_objective, AoOptimizerObjective};

use anyhow::{bail, Result};
use std::path::PathBuf;
use behemoth::driver::{resolve_capabilities, CalculationRequest, CalculationTask};
pub(crate) use behemoth::driver::{
    ElectronicMethod as MethodChoice, TwoElectronModel as TwoElectronChoice,
};

use crate::advanced::{named_libxc_method, parse_native_xc};

use behemoth::correlation::dft::lowspin_roks::RoksSolver;
use behemoth::correlation::dft::{GridLevel, GridPruning, MolecularGridOptions};
use behemoth::correlation::xtb_correlation_methods::rpa_xtb::{
    RpaAtomicHardnessSource, RpaKernelModel,
};
use behemoth::hamiltonian::hartree_fock::RhfInitialGuess;
use behemoth::hamiltonian::stddft::{StddftKernelParameterization, StddftOrbitalSource};
use behemoth::hamiltonian::xtb_hamiltonian::{
    SpinPol, XtbMdInitialGuessOptions, XtbMdInitialGuessStrategy,
};
use behemoth::moldyn::{MdEnsemble, MdIntegrator};
use behemoth::molecule::ScfMixer;
use behemoth::optimizer::{
    ConformerSearchOptions, TransitionStateInitialHessian, TransitionStateModeTracking,
};
use behemoth::solver::scf_convergence_tier::ScfConvergenceTier;

use help::{print_list_catalog, print_requested_help};
mod optimization_tolerances;
pub(crate) use optimization_tolerances::OptimizationTolerances;
mod options;
pub(crate) mod periodic;
mod parse;
mod validate;
mod value_parsers;


pub(crate) use options::{
    AbInitioScfOverrides, CasciIntegralChoice, CasciSolverChoice, CcsdIntegralChoice, Cli,
    FunctionalChoice,
    HessianMethod, LocalizationChoice, OptimizationCoordinateChoice,
    ScanCoordinateChoice, ScanModeChoice, ThermostatChoice,
};
pub(crate) use validate::reject_incompatible_requests;
pub(crate) use value_parsers::{
    apply_scf_stall_override, composite_default_basis, parse_initial_guess, parse_localization,
    parse_md_ensemble, parse_md_integrator, parse_md_thermostat, parse_method,
    parse_optimization_coordinate, parse_rpa_atomic_hardness_source, parse_rpa_kernel_model,
    parse_scan_coordinate, parse_scan_mode, parse_scf_mixer, parse_spin,
    parse_stda_orbital_source, parse_stddft_damping, parse_ts_initial_hessian,
    parse_ts_mode_tracking, parse_two_electron, parse_xtb_md_initial_guess_strategy, value,
};

pub(crate) mod archive_modes;
pub(crate) mod cartesian;
pub(crate) mod kinetics;
