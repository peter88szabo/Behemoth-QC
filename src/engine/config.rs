//! Calculation settings. Geometry text uses Å. All in-memory electronic
//! energies, coordinates, gradients and force constants use atomic units.

use super::Method;
use crate::correlation::dft::MolecularGridOptions;
use crate::correlation::frozen_core::FrozenCorePolicy;
use crate::hamiltonian::tddft::ExactResponseSolver;
use crate::numeric::memory::DEFAULT_MAX_MEMORY_MB;
use crate::solver::restricted_scf::ScfAcceleratorKind;
use serde::Serialize;

/// Requested property. The frequency route projects translations and rotations
/// before diagonalizing the Cartesian mass-weighted Hessian.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default, Serialize)]
pub enum Task {
    #[default]
    Energy,
    Gradient,
    Hessian,
    Frequencies,
    Optimize,
    TransitionState,
    Irc,
    /// Electronic absorption, relaxed transition and emission.
    Adiabatic,
    /// Franck–Condon and optional Herzberg–Teller bands.
    Vibronic,
    /// Static Placzek activities on the ground surface.
    Raman,
    /// Vibronic bands plus coherent fundamental Raman scattering.
    ResonanceRaman,
}

/// Auto selects a restricted singlet and an unrestricted open shell.
/// GFN1 uses the restricted open-shell model by default for radicals.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default, Serialize)]
pub enum Spin {
    #[default]
    Auto,
    Restricted,
    Unrestricted,
    RestrictedOpenShell,
}

/// Spin adaptation of the particle-hole basis. The unrestricted response
/// uses two coupled spin blocks and has no exact singlet or triplet label.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default, Serialize)]
pub enum SpinChannel {
    #[default]
    Singlet,
    Triplet,
    Unrestricted,
}

/// Vertical response window. State labels are 1-based, with zero reserved for
/// the reference in spectroscopic applications. An optional target selects an
/// excited-state surface for a derivative or geometry optimization.
#[derive(Clone, Debug)]
pub struct Excitations {
    pub roots: usize,
    pub target: Option<usize>,
    pub channel: SpinChannel,
    pub tda: bool,
    pub solver: ExactResponseSolver,
    /// Optional maximum residual norm for the iterative response solver.
    pub tolerance: Option<f64>,
}

impl Default for Excitations {
    fn default() -> Self {
        Self {
            roots: 5,
            target: None,
            channel: SpinChannel::Singlet,
            tda: false,
            solver: ExactResponseSolver::Auto,
            tolerance: None,
        }
    }
}

/// Controls for the mean field and geometry driver. A missing override
/// preserves the numerical driver's own threshold. The job-level SCF fit is
/// independent of the correlation fit and the frozen-orbital selection.
#[derive(Clone, Debug)]
pub struct Control {
    pub threads: usize,
    pub verbosity: u8,
    pub memory_mb: usize,
    pub max_iterations: Option<usize>,
    pub energy_tolerance: Option<f64>,
    pub density_tolerance: Option<f64>,
    pub orbital_tolerance: Option<f64>,
    pub direct: bool,
    pub accelerator: Option<ScfAcceleratorKind>,
    pub diis_subspace: Option<usize>,
    pub damping: Option<f64>,
    pub nonlocal_grid: Option<MolecularGridOptions>,
    pub ri_jk: Option<bool>,
    pub jk_basis: Option<String>,
    /// Correlation basis for RI-MP2, RI-CCSD, or the perturbative component
    /// of a double hybrid. The latter also accepts "exact".
    pub correlation_basis: Option<String>,
    pub frozen_core: FrozenCorePolicy,
    pub grid: MolecularGridOptions,
    pub dispersion: Option<String>,
    pub three_body: bool,
    pub gcp: Option<String>,
    pub numerical_hessian: bool,
    pub displacement_bohr: f64,
    pub optimization_steps: usize,
    /// Maximum number of steps in each direction away from a saddle.
    pub irc_steps: usize,
    /// GFN1 unrestricted spin polarization using a single total charge
    /// per atom. The default UHF model resolves alpha and beta charges.
    pub xtb_total_charge: bool,
    /// Use internal-coordinate BFGS for minima. False selects Cartesian coordinates.
    pub internal_coordinates: bool,
    /// Use Pulay redundant coordinates in the internal minimum solver.
    pub pulay_redundant: bool,
    /// Optimize before evaluating final Hessian or frequencies.
    pub relax: Option<Task>,
    pub gradient_tolerance: Option<f64>,
    pub temperature_k: f64,
    pub pressure_pa: f64,
    /// Zero uses the symmetry number inferred from the final structure.
    /// Positive integers force a particular rotational partition function.
    pub rotational_symmetry: usize,
    /// Grimme qRRHO entropy crossover in cm⁻¹. Zero gives plain RRHO.
    pub qrrho_cutoff_cm1: f64,
    pub thermochemistry: bool,
    pub orbitals: bool,
    pub dipole: bool,
    pub solvent: Option<String>,
}

impl Default for Control {
    fn default() -> Self {
        Self {
            threads: 1,
            verbosity: 1,
            memory_mb: crate::numeric::memory::default_max_memory_mb(),
            max_iterations: None,
            energy_tolerance: None,
            density_tolerance: None,
            orbital_tolerance: None,
            direct: false,
            accelerator: None,
            diis_subspace: None,
            damping: None,
            nonlocal_grid: None,
            ri_jk: None,
            jk_basis: None,
            correlation_basis: None,
            frozen_core: FrozenCorePolicy::default(),
            grid: MolecularGridOptions::default(),
            dispersion: None,
            three_body: false,
            gcp: None,
            numerical_hessian: false,
            displacement_bohr: 5.0e-3,
            optimization_steps: 100,
            irc_steps: 50,
            xtb_total_charge: false,
            internal_coordinates: true,
            pulay_redundant: false,
            relax: None,
            gradient_tolerance: None,
            temperature_k: 298.15,
            pressure_pa: 101325.0,
            rotational_symmetry: 0,
            qrrho_cutoff_cm1: 100.,
            thermochemistry: false,
            orbitals: false,
            dipole: false,
            solvent: None,
        }
    }
}

/// One calculation with no implied files. The library never starts an
/// external program. Use a single basis name for all atoms, or one name per
/// atom in XYZ order. GFN1 and the fixed-basis composites accept an empty list.
#[derive(Clone, Debug)]
pub struct Calculation {
    pub method: Method,
    pub task: Task,
    pub spin: Spin,
    pub charge: isize,
    pub multiplicity: usize,
    pub xyz: String,
    pub basis: Vec<String>,
    pub control: Control,
    pub excitations: Option<Excitations>,
    pub spectroscopy: Option<super::SpectroscopyOptions>,
}

impl Calculation {
    /// Build a neutral, singlet, single-point request. Change fields before
    /// calling validate or run. The parser accepts an XYZ file's contents
    /// or a bare element/x/y/z block.
    pub fn new(method: Method, basis: impl Into<String>, xyz: impl Into<String>) -> Self {
        let basis = basis.into();
        Self {
            method,
            task: Task::Energy,
            spin: Spin::Auto,
            charge: 0,
            multiplicity: 1,
            xyz: xyz.into(),
            basis: if basis.trim().is_empty() {
                Vec::new()
            } else {
                vec![basis]
            },
            control: Control::default(),
            excitations: None,
            spectroscopy: None,
        }
    }

    /// Resolve spin before constructing specialized SCF options.
    pub(super) fn reference(&self) -> Spin {
        match self.spin {
            Spin::Auto if self.multiplicity == 1 => Spin::Restricted,
            Spin::Auto if matches!(self.method, Method::Gfn1Xtb) => Spin::RestrictedOpenShell,
            Spin::Auto => Spin::Unrestricted,
            explicit => explicit,
        }
    }

    /// Use the Coulomb/exchange fit for DFT unless disabled explicitly.
    pub(super) fn fitted(&self) -> bool {
        self.control.ri_jk.unwrap_or_else(|| {
            // A range-separated response needs exact short- and long-range
            // exchange. Respect explicit fits so validation can diagnose them.
            #[cfg(feature = "libxc")]
            if self.excitations.is_some() && self.response_needs_exact_exchange() {
                return false;
            }
            // The open-shell double-hybrid reference uses conventional
            // Coulomb and exchange. Its PT2 part has an independent fit.
            self.method.uses_dft()
                && !self.control.direct
                && !(matches!(self.method, Method::DoubleHybrid(_))
                    && self.reference() == Spin::Unrestricted)
        })
    }
}
