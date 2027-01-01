#[allow(unused_variables)]
#[allow(dead_code)]
use anyhow::{bail, Result};

use crate::hamiltonian::tasi_eht_hamiltonian::{TasiEhtParams, TasiEhtResult};
use crate::hamiltonian::xtb_hamiltonian::{
    gfn1_energy_closed_shell, gfn1_energy_gradient_closed_shell,
    gfn1_energy_gradient_closed_shell_with_restart, gfn1_energy_gradient_rohf,
    gfn1_energy_gradient_rohf_with_restart, gfn1_energy_gradient_spin_separated_charge_uhf,
    gfn1_energy_gradient_spin_separated_charge_uhf_with_restart,
    gfn1_energy_gradient_total_charge_uhf, gfn1_energy_gradient_total_charge_uhf_with_restart,
    gfn1_hessian_fd_with, PointChargeEmbedding, SpinPol, XtbEnergy, XtbMdElectronicHistory, XtbParams,
};
use crate::moldyn::{
    run_nve, run_nvt, MdConfig, MdEnsemble, MdForceResult, MdResult, MdScfDiagnostics,
};
use crate::normalmode::fd_hessian_coloured::{assemble_numerical_hessian, HessianAssembly};
use crate::normalmode::thermofuncs::{
    brot_from_coords, eval_thermo, freqs_au_to_cm1, print_thermo, ThermoResults,
};
use crate::normalmode::{
    coord_labels,
    ir_intensity::{ir_intensities_fd_xtb, reduced_masses_amu, DEFAULT_IR_FD_STEP_Q},
    normal_modes, print_frequencies, print_hessian_matrix,
};
use crate::optimizer::{
    geom_opt_internal_bfgs, GeomOptOptions, GeomOptResult, TasiEhtObjective, XtbGfn1Objective,
};
use crate::utils::atomic_masses::AtomicMasses;
use crate::utils::atomic_numbers::AtomicNumbers;
use crate::utils::eh_params::EHParams;
use crate::utils::orbitaltype::OrbitalType;
use crate::utils::xyzparser::try_parse_xyz;
use ndarray::Array2;

#[derive(Debug, Clone)]
pub struct Primitive {
    pub orbital: OrbitalType, // S, P, D, F...
    pub nshell: u8,
    pub exponents: Vec<f64>,
    pub coefficients: Vec<f64>,
    pub shellsize: isize,
    pub lshells: Vec<[isize; 3]>, // Lx, Ly, Lz quantum numbers, dim=(degeneracy x 3) where degeneracy = shellsize
}

impl Default for Primitive {
    fn default() -> Self {
        Primitive {
            orbital: OrbitalType::S,
            nshell: 1,
            exponents: Vec::new(),
            coefficients: Vec::new(),
            shellsize: 1,
            lshells: vec![[0, 0, 0]], // S shell only
        }
    }
}

#[derive(Debug, Clone)]
pub struct BasisAtomOrbCart {
    pub shells: Vec<Primitive>,
    pub name: String,
}

impl Default for BasisAtomOrbCart {
    fn default() -> Self {
        BasisAtomOrbCart {
            shells: Vec::new(),
            name: "None".to_string(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct NuclearRepulsionParams {
    pub gamma: f64,
    pub beta: f64,
}

impl Default for NuclearRepulsionParams {
    fn default() -> Self {
        NuclearRepulsionParams {
            gamma: 0.0,
            beta: 0.0,
        }
    }
}

#[derive(Debug, Clone)]
pub struct MethodStruct {
    /// Scalar ECP integral/gradient engine, carried through clones and displacements.
    pub ecp_backend: crate::integrals::ecp::EcpBackend,
    pub use_diis: bool,
    pub diis_max: usize,
    pub diis_damping: f64,
    pub diis_error: DiisError,
    pub scf_mixer: ScfMixer,
    pub broyden_beta: f64,
    pub max_scf_cycles: usize,
    pub scf_energy_threshold: f64,
    pub scf_charge_threshold: f64,
    pub scf_damping: f64,
    pub emergency_scf_damping: f64,
    pub elec_temp: f64,
    pub level_shift: f64,
    pub initial_guess: InitialGuess,
    pub elec_field: [f64; 3],
    pub point_charge_embedding: Option<PointChargeEmbedding>,
    /// Ordinary Coulomb embedding for Gaussian HF/DFT, separate from xTB damping.
    pub coulomb_embedding: Option<crate::embedding::PointChargeEnvironment>,
    /// Set when [`Self::coulomb_embedding`] is a polarizable continuum's
    /// reaction field rather than static external charges.
    ///
    /// The distinction only matters to a response calculation, and there it
    /// matters a great deal: static charges do not move when the solute is
    /// excited, a continuum does. See
    /// [`crate::solvation::reaction_field`].
    pub polarizable_continuum: Option<crate::solvation::PolarizableContinuum>,
    /// Rolling history of converged steps, for seeding the next SCF.
    ///
    /// Present only during molecular dynamics. It rides on the molecule
    /// because the per-method evaluators capture their options once and are
    /// then called repeatedly with new geometries; the molecule is the one
    /// thing every such call receives, exactly as [`Self::coulomb_embedding`]
    /// is carried. The SCF both reads and updates it, since only the SCF has
    /// the current overlap the prediction needs.
    ///
    /// See [`crate::moldyn::scf_guess`].
    pub scf_guess_history: Option<crate::moldyn::scf_guess::ScfGuessHistory>,
    /// Transition densities of the previous MD steps, for the start vectors
    /// of an excited-state MD step's TDDFT solve
    /// ([`crate::hamiltonian::tddft::guess_extrapolation`]). Shared, because
    /// the excited-state driver sees the molecule only by reference.
    pub tddft_guess_history: Option<crate::hamiltonian::tddft::guess_extrapolation::SharedTransitionGuessHistory>,
    /// Build exact atom-centered AO multipoles for optional xTB response models.
    /// Ordinary xTB energy and gradient calculations do not need these matrices.
    pub xtb_atom_multipoles: bool,
    /// Retain exact AO dipole matrices for explicitly requested electric properties.
    /// A nonzero electric field enables them independently of this switch.
    pub xtb_dipole_matrices: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DiisError {
    FockCommutator,
    ChargeResidual,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScfMixer {
    Diis,
    Broyden,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InitialGuess {
    H0Diag,
    Grimme,
}

impl Default for MethodStruct {
    fn default() -> Self {
        MethodStruct {
            ecp_backend: crate::integrals::ecp::EcpBackend::Auto,
            use_diis: true,
            diis_max: 6,
            diis_damping: 0.0,
            // Default DIIS error metric across the codebase: stable charge-residual mixing.
            // Individual methods (e.g. xTB) can still opt into Fock-commutator DIIS explicitly.
            diis_error: DiisError::ChargeResidual,
            scf_mixer: ScfMixer::Broyden,
            broyden_beta: 0.4,
            max_scf_cycles: 500,
            scf_energy_threshold: 1.0e-9,
            scf_charge_threshold: 2.0e-5,
            scf_damping: 0.3,
            emergency_scf_damping: 0.15,
            elec_temp: 300.0,
            level_shift: 0.0,
            initial_guess: InitialGuess::H0Diag,
            elec_field: [0.0; 3],
            point_charge_embedding: None,
            coulomb_embedding: None,
            polarizable_continuum: None,
            scf_guess_history: None,
            tddft_guess_history: None,
            xtb_atom_multipoles: false,
            xtb_dipole_matrices: false,
        }
    }
}
#[derive(Debug, Clone)]
pub struct AtomType {
    pub nproton: u8,
    /// Scalar ECP core/operator; atomic identity in `nproton` stays unchanged.
    pub ecp: Option<crate::integrals::ecp::Ecp>,
    pub mass: f64,
    pub nao: usize,                       // number of atomic orbitals basis functions
    pub ionpot: f64,                      // ionization potential
    pub coord: [f64; 3],                  // x,y,z coordinates of the atom
    pub nucrepul: NuclearRepulsionParams, // Parameters for the nuclear repulsive part Hamiltonian
    pub basis: BasisAtomOrbCart,          // basis function on the atom
    pub element: String,                  // name of the atom
    pub ghost: bool,                      // basis functions only: nproton 0, no electrons (`Gh(O)`)
}

impl Default for AtomType {
    fn default() -> Self {
        AtomType {
            nproton: 0,
            ecp: None,
            mass: 0.0,
            nao: 0,
            ionpot: 0.0,
            coord: [0.0; 3],
            nucrepul: NuclearRepulsionParams::default(),
            basis: BasisAtomOrbCart::default(),
            element: "None".to_string(),
            ghost: false,
        }
    }
}

#[derive(Debug, Clone)]
pub struct AODataFlat {
    //Same data as the atom-based, however here is flatten to build Hamiltonian
    pub atomindex: usize,
    pub lquant: [isize; 3], // Lx, Ly, Lz quantum numbers`;
    pub exps: Vec<f64>,
    pub coeffs: Vec<f64>,
    pub center: [f64; 3],
    pub nshell: u8,      //1, 2, 3..... (shell quantum number
    pub orbital: String, //s, p, d, f...l quantum number of the shell
}

impl Default for AODataFlat {
    fn default() -> Self {
        AODataFlat {
            atomindex: 0,
            lquant: [0; 3], // Lx, Ly, Lz quantum numbers`;
            exps: Vec::new(),
            coeffs: Vec::new(),
            center: [0.0; 3],
            nshell: 1,
            orbital: "s".to_string(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct Molecule {
    pub name: String, // name of the species
    pub natoms: usize,
    pub xyz: Vec<[f64; 3]>,
    pub atom: Vec<AtomType>, // AtomType for each atom
    pub charge: isize,       // charge
    pub multi: usize,        // spin multiplicity
    pub mass: Vec<f64>,      // mass vector of atoms in molecule
    pub mocoeff: Vec<f64>,   // molecule orbital coefficients
    pub moenergy: Vec<f64>,  // molecule orbital energies
    pub moocc: Vec<u8>,      // molecule orbital occupancy
    pub energy: f64,         // total energy of the molecule
    pub ao_labels: Vec<String>,
    pub ao_data_flat: Vec<AODataFlat>, // AtomType for each atom
    pub method: MethodStruct,
    pub thermo: Option<crate::normalmode::thermofuncs::ThermoResults>,
    pub polarizability:
        Option<crate::properties::polarizability_finitefield::FiniteFieldPolarizability>,
    pub dipole_ff: Option<crate::properties::dipole_finitefield::FiniteFieldDipole>,
}

#[derive(Debug, Clone)]
pub enum MethodModel {
    XtbGfn1(XtbParams),
    Tasi,
    TasiEht { params: TasiEhtParams, tol: f64 },
    Eht { params: EHParams, tol: f64 },
}

#[derive(Debug, Clone)]
pub struct HessianOutput {
    pub hessian: Array2<f64>,
    elements: Vec<String>,
    coords_bohr: Vec<f64>,
    masses: Vec<f64>,
    name: String,
    multi: usize,
    energy: f64,
    method_model: Option<MethodModel>,
    spinpol: Option<SpinPol>,
    verbosity: u8,
    base_mol: Option<Molecule>,
}

impl HessianOutput {
    pub fn print_hessian(self) -> Self {
        let title = if self.name.is_empty() {
            "Hessian"
        } else {
            &self.name
        };
        let labels = coord_labels(&self.elements);
        print_hessian_matrix(title, &self.hessian, &labels);
        self
    }

    pub fn normal_modes(self) -> Result<NormalModeOutput> {
        let linear = detect_linear(&self.coords_bohr, 1.0e-6);
        let nm = normal_modes(&self.masses, &self.hessian, linear, &self.coords_bohr)?;
        Ok(NormalModeOutput {
            result: nm,
            name: self.name,
            linear,
            masses: self.masses,
            coords_bohr: self.coords_bohr,
            multi: self.multi,
            energy: self.energy,
            method_model: self.method_model,
            spinpol: self.spinpol,
            verbosity: self.verbosity,
            base_mol: self.base_mol,
            thermo: None,
        })
    }

    pub fn normal_modes_with_linear(self, linear: bool) -> Result<NormalModeOutput> {
        let nm = normal_modes(&self.masses, &self.hessian, linear, &self.coords_bohr)?;
        Ok(NormalModeOutput {
            result: nm,
            name: self.name,
            linear,
            masses: self.masses,
            coords_bohr: self.coords_bohr,
            multi: self.multi,
            energy: self.energy,
            method_model: self.method_model,
            spinpol: self.spinpol,
            verbosity: self.verbosity,
            base_mol: self.base_mol,
            thermo: None,
        })
    }
}

#[derive(Debug, Clone)]
pub struct NormalModeOutput {
    pub result: crate::normalmode::NormalModeResult,
    name: String,
    linear: bool,
    masses: Vec<f64>,
    coords_bohr: Vec<f64>,
    multi: usize,
    energy: f64,
    method_model: Option<MethodModel>,
    spinpol: Option<SpinPol>,
    verbosity: u8,
    base_mol: Option<Molecule>,
    pub thermo: Option<ThermoResults>,
}

impl NormalModeOutput {
    pub fn print_frequencies(mut self) -> Result<Self> {
        let name = if self.name.is_empty() {
            "normal_modes"
        } else {
            &self.name
        };
        let reduced_masses = reduced_masses_amu(&self.masses, &self.result.modes)?;
        let ir_intensities = match (&self.method_model, &self.base_mol, self.spinpol) {
            (Some(MethodModel::XtbGfn1(params)), Some(base), Some(spinpol)) => {
                Some(ir_intensities_fd_xtb(
                    base,
                    params,
                    spinpol,
                    &self.coords_bohr,
                    &self.result.modes,
                    DEFAULT_IR_FD_STEP_Q,
                    self.verbosity,
                )?)
            }
            _ => None,
        };
        print_frequencies(
            name,
            &self.result.frequencies_au,
            self.linear,
            Some(&reduced_masses),
            ir_intensities.as_deref(),
        )?;
        let nat = self.masses.len();
        if self.coords_bohr.len() == 3 * nat {
            let mut coords = Vec::with_capacity(nat);
            for i in 0..nat {
                let k = 3 * i;
                coords.push([
                    self.coords_bohr[k],
                    self.coords_bohr[k + 1],
                    self.coords_bohr[k + 2],
                ]);
            }
            let freqs_cm1_all = freqs_au_to_cm1(&self.result.frequencies_au);
            let imag_cutoff = 5.0_f64;
            let neg_count = freqs_cm1_all.iter().filter(|f| **f < -imag_cutoff).count();
            if neg_count == 1 {
                println!(
                    "NOTE: 1 imaginary frequency detected; treating as transition state for thermal properties."
                );
            } else if neg_count > 1 {
                println!(
                    "WARNING: {neg_count} imaginary frequencies detected; geometry may be incomplete. Interpret thermal properties with care."
                );
            }
            // See the identical fix in `main.rs::run_numerical_hessian_and_frequencies`:
            // filtering the converted array by raw sign is not robust against a
            // TR mode's floating-point Eckart residual landing on the positive
            // side, which would let it leak a spurious ~kT into every thermo
            // total. `positive_indices` uses the ~0.01 cm^-1 classification
            // tolerance already computed by `normal_modes_with_projection`.
            let freqs_cm1: Vec<f64> = self
                .result
                .positive_indices
                .iter()
                .map(|&i| freqs_cm1_all[i])
                .collect();
            let brot = brot_from_coords(&coords, &self.masses);
            let sigma = crate::normalmode::thermofuncs::symmetry_number_from_coords(&coords, &self.masses);
            let mass_total: f64 = self.masses.iter().sum();
            let temp = 298.15;
            let pressure = 101_325.0;
            let freq_cutoff = 100.0;
            let thermo = eval_thermo(
                &freqs_cm1,
                &brot,
                sigma,
                mass_total,
                self.multi as f64,
                temp,
                pressure,
                freq_cutoff,
            );
            print_thermo(&thermo, temp, freq_cutoff, Some(self.energy));
            self.thermo = Some(thermo);
        }
        Ok(self)
    }
}

pub struct MethodRunner<'a> {
    mol: &'a mut Molecule,
    model: MethodModel,
    spinpol: SpinPol,
    verbosity: u8,
    /// How a numerical Hessian is assembled; dense unless a caller asks otherwise.
    hessian_assembly: crate::normalmode::fd_hessian_coloured::HessianAssembly,
}

impl<'a> MethodRunner<'a> {
    pub fn set_spinpol(mut self, spinpol: SpinPol) -> Self {
        self.spinpol = spinpol;
        self
    }
    /// Chooses how a numerical Hessian is assembled from gradients.
    pub fn set_hessian_assembly(
        mut self,
        assembly: crate::normalmode::fd_hessian_coloured::HessianAssembly,
    ) -> Self {
        self.hessian_assembly = assembly;
        self
    }

    pub fn spinpol(self, spinpol: SpinPol) -> Self {
        self.set_spinpol(spinpol)
    }

    pub fn set_diis(mut self, enabled: bool) -> Self {
        self.mol.method.use_diis = enabled;
        self
    }

    pub fn set_diis_max(mut self, max_vecs: usize) -> Self {
        self.mol.method.diis_max = max_vecs;
        self
    }

    pub fn set_diis_damping(mut self, damping: f64) -> Self {
        self.mol.method.diis_damping = damping;
        self
    }

    pub fn set_diis_error(mut self, error: DiisError) -> Self {
        self.mol.method.diis_error = error;
        self
    }

    pub fn set_elec_field(mut self, field: [f64; 3]) -> Self {
        self.mol.method.elec_field = field;
        self
    }

    pub fn elec_field(self, field: [f64; 3]) -> Self {
        self.set_elec_field(field)
    }

    pub fn set_scf_mixer(mut self, mixer: ScfMixer) -> Self {
        self.mol.method.scf_mixer = mixer;
        self
    }

    pub fn set_xtb_atom_multipoles(mut self, enabled: bool) -> Self {
        self.mol.method.xtb_atom_multipoles = enabled;
        self
    }

    pub fn set_xtb_dipole_matrices(mut self, enabled: bool) -> Self {
        self.mol.method.xtb_dipole_matrices = enabled;
        self
    }

    pub fn set_broyden_beta(mut self, beta: f64) -> Self {
        self.mol.method.broyden_beta = beta;
        self
    }

    pub fn set_scf_energy_threshold(mut self, threshold: f64) -> Self {
        self.mol.method.scf_energy_threshold = threshold;
        self
    }

    pub fn set_scf_charge_threshold(mut self, threshold: f64) -> Self {
        self.mol.method.scf_charge_threshold = threshold;
        self
    }

    pub fn set_scf_damping(mut self, damping: f64) -> Self {
        self.mol.method.scf_damping = damping;
        self
    }

    pub fn set_emergency_scf_damping(mut self, damping: f64) -> Self {
        self.mol.method.emergency_scf_damping = damping;
        self
    }

    pub fn set_elec_temp(mut self, temp_k: f64) -> Self {
        self.mol.method.elec_temp = temp_k;
        self
    }

    pub fn set_level_shift(mut self, shift: f64) -> Self {
        self.mol.method.level_shift = shift;
        self
    }

    pub fn set_initial_guess(mut self, guess: InitialGuess) -> Self {
        self.mol.method.initial_guess = guess;
        self
    }

    pub fn verbosity(mut self, verbosity: u8) -> Self {
        self.verbosity = verbosity;
        self
    }

    pub fn get_energy(mut self) -> Result<f64> {
        match self.model.clone() {
            MethodModel::XtbGfn1(params) => self.xtb_energy(&params),
            MethodModel::Tasi => {
                let params = TasiEhtParams::from_default_json_file()?;
                let res = self.mol.tasi_eht_energy(&params, 1.0e-10)?;
                Ok(res.e_tot)
            }
            MethodModel::TasiEht { params, tol } => {
                let res = self.mol.tasi_eht_energy(&params, tol)?;
                Ok(res.e_tot)
            }
            MethodModel::Eht { .. } => bail!("EHT energy is not implemented"),
        }
    }

    pub fn get_xtb_energy(mut self) -> Result<XtbEnergy> {
        match self.model.clone() {
            MethodModel::XtbGfn1(params) => self.xtb_energy_detail(&params),
            _ => bail!("get_xtb_energy is only available for XtbGfn1"),
        }
    }

    pub fn get_xtb_energy_gradient(mut self) -> Result<(XtbEnergy, Vec<f64>)> {
        match self.model.clone() {
            MethodModel::XtbGfn1(params) => self.xtb_energy_gradient_detail(&params),
            _ => bail!("get_xtb_energy_gradient is only available for XtbGfn1"),
        }
    }

    pub fn get_tasi_energy(mut self) -> Result<TasiEhtResult> {
        match self.model.clone() {
            MethodModel::Tasi => {
                let params = TasiEhtParams::from_default_json_file()?;
                self.mol.tasi_eht_energy(&params, 1.0e-10)
            }
            MethodModel::TasiEht { params, tol } => self.mol.tasi_eht_energy(&params, tol),
            _ => bail!("get_tasi_energy is only available for TasiEht"),
        }
    }

    pub fn get_tasi_energy_gradient(mut self) -> Result<(TasiEhtResult, Vec<f64>)> {
        match self.model.clone() {
            MethodModel::Tasi => {
                let params = TasiEhtParams::from_default_json_file()?;
                self.mol.tasi_eht_energy_gradient(&params, 1.0e-10)
            }
            MethodModel::TasiEht { params, tol } => self.mol.tasi_eht_energy_gradient(&params, tol),
            _ => bail!("get_tasi_energy_gradient is only available for TasiEht"),
        }
    }

    pub fn get_gradient(mut self) -> Result<Vec<f64>> {
        match self.model.clone() {
            MethodModel::XtbGfn1(params) => self.xtb_gradient(&params),
            MethodModel::Tasi => {
                let params = TasiEhtParams::from_default_json_file()?;
                let (_res, grad) = self.mol.tasi_eht_energy_gradient(&params, 1.0e-10)?;
                Ok(grad)
            }
            MethodModel::TasiEht { params, tol } => {
                let (_res, grad) = self.mol.tasi_eht_energy_gradient(&params, tol)?;
                Ok(grad)
            }
            MethodModel::Eht { .. } => bail!("EHT gradient is not implemented"),
        }
    }

    pub fn get_hessian(mut self) -> Result<HessianOutput> {
        match self.model.clone() {
            MethodModel::XtbGfn1(params) => {
                let e = match self.spinpol {
                    SpinPol::Rhf => self.xtb_energy(&params)?,
                    SpinPol::Rohf | SpinPol::Uhf | SpinPol::TotalChargeUhf => self
                        .xtb_energy_detail(&params)?
                        .total_free_energy_or_internal(),
                };
                self.mol.energy = e;
                let hess = gfn1_hessian_fd_with(self.mol, &params, self.verbosity, self.spinpol, self.hessian_assembly)?;
                Ok(self.hessian_output(hess))
            }
            MethodModel::Tasi => {
                let params = TasiEhtParams::from_default_json_file()?;
                let tol = 1.0e-10;
                if self.mol.multi != 1 {
                    bail!("Tasi EHT Hessian/frequency calculation currently supports closed-shell systems only (multi=1)");
                }
                let res = self.mol.tasi_eht_energy_closed_shell(&params, tol)?;
                self.mol.energy = res.e_tot;
                let hess = tasi_hessian_fd(self.mol, &params, tol, self.verbosity, self.hessian_assembly)?;
                Ok(self.hessian_output(hess))
            }
            MethodModel::TasiEht { params, tol } => {
                if self.mol.multi != 1 {
                    bail!("Tasi EHT Hessian/frequency calculation currently supports closed-shell systems only (multi=1)");
                }
                let res = self.mol.tasi_eht_energy_closed_shell(&params, tol)?;
                self.mol.energy = res.e_tot;
                let hess = tasi_hessian_fd(self.mol, &params, tol, self.verbosity, self.hessian_assembly)?;
                Ok(self.hessian_output(hess))
            }
            MethodModel::Eht { .. } => bail!("EHT Hessian is not implemented"),
        }
    }

    pub fn run_moldyn(mut self, config: MdConfig) -> Result<MdResult> {
        self.mol.method.max_scf_cycles = self.mol.method.max_scf_cycles.max(500);
        match self.model.clone() {
            MethodModel::XtbGfn1(params) => {
                let spinpol = self.spinpol;
                let verbosity = self.verbosity;
                let mut electronic_history =
                    XtbMdElectronicHistory::new(config.xtb_md_initial_guess.unwrap_or_default());
                let xtb_md_scf_diagnostics = config.xtb_md_scf_diagnostics;
                let mut md_grad = |m: &mut Molecule| -> Result<MdForceResult> {
                    let candidates = electronic_history.candidate_restarts(m, &params, spinpol)?;
                    let mut last_error = None;
                    let n_candidates = candidates.len();
                    for (candidate_index, candidate) in candidates.into_iter().enumerate() {
                        let original_scf_damping = m.method.scf_damping;
                        if candidate_index > 0 {
                            m.method.scf_damping = m.method.emergency_scf_damping;
                        }
                        let result = match spinpol {
                            SpinPol::Rhf => {
                                if m.multi > 1 {
                                    bail!(
                                        "RHF requested for open-shell system (multi={})",
                                        m.multi
                                    );
                                }
                                gfn1_energy_gradient_closed_shell_with_restart(
                                    m,
                                    &params,
                                    verbosity,
                                    Some(&candidate.restart),
                                )
                            }
                            SpinPol::Rohf => {
                                if m.multi == 1 {
                                    gfn1_energy_gradient_closed_shell_with_restart(
                                        m,
                                        &params,
                                        verbosity,
                                        Some(&candidate.restart),
                                    )
                                } else {
                                    gfn1_energy_gradient_rohf_with_restart(
                                        m,
                                        &params,
                                        verbosity,
                                        Some(&candidate.restart),
                                    )
                                }
                            }
                            SpinPol::Uhf => {
                                if m.multi == 1 {
                                    gfn1_energy_gradient_closed_shell_with_restart(
                                        m,
                                        &params,
                                        verbosity,
                                        Some(&candidate.restart),
                                    )
                                } else {
                                    gfn1_energy_gradient_spin_separated_charge_uhf_with_restart(
                                        m,
                                        &params,
                                        verbosity,
                                        Some(&candidate.restart),
                                    )
                                }
                            }
                            SpinPol::TotalChargeUhf => {
                                if m.multi == 1 {
                                    gfn1_energy_gradient_closed_shell_with_restart(
                                        m,
                                        &params,
                                        verbosity,
                                        Some(&candidate.restart),
                                    )
                                } else {
                                    gfn1_energy_gradient_total_charge_uhf_with_restart(
                                        m,
                                        &params,
                                        verbosity,
                                        Some(&candidate.restart),
                                    )
                                }
                            }
                        };
                        m.method.scf_damping = original_scf_damping;
                        match result {
                            Ok((mut energy, grad)) => {
                                if candidate_index + 1 < n_candidates
                                    && electronic_history.should_retry_slow_success(
                                        candidate.kind,
                                        energy.scf_iterations,
                                    )
                                {
                                    last_error = Some(format!(
                                        "{:?} guess converged slowly in {} SCC cycles",
                                        candidate.kind, energy.scf_iterations
                                    ));
                                    continue;
                                }
                                energy.scf_report.fallback_count = candidate_index;
                                if candidate_index > 0 {
                                    energy.scf_report.warnings.push(format!(
                                        "MD SCF fallback accepted {:?} after {} failed or slow guess(es)",
                                        candidate.kind, candidate_index
                                    ));
                                }
                                let max_charge_step = electronic_history
                                    .max_shell_charge_step_from_last(&candidate.restart);
                                let scf_diagnostics =
                                    xtb_md_scf_diagnostics.then(|| MdScfDiagnostics {
                                        iterations: energy.scf_iterations,
                                        initial_guess: format!("{:?}", candidate.kind),
                                        fallback_count: candidate_index,
                                        max_charge_step,
                                    });
                                electronic_history.record_success(m, &params, spinpol, &energy)?;
                                return Ok(MdForceResult {
                                    energy: energy.total_free_energy_or_internal(),
                                    gradient: grad,
                                    scf_diagnostics,
                                });
                            }
                            Err(err) => {
                                last_error =
                                    Some(format!("{:?} guess failed: {err}", candidate.kind));
                            }
                        }
                    }
                    bail!(
                        "all xTB MD initial guesses failed{}",
                        last_error.map(|err| format!(": {err}")).unwrap_or_default()
                    )
                };
                match config.ensemble {
                    MdEnsemble::Nve => run_nve(self.mol, &config, &mut md_grad),
                    MdEnsemble::Nvt => run_nvt(self.mol, &config, &mut md_grad),
                }
            }
            _ => bail!("run_moldyn is only available for XtbGfn1"),
        }
    }

    pub fn finite_field_polarizability(
        mut self,
        delta_field: f64,
    ) -> Result<crate::properties::polarizability_finitefield::FiniteFieldPolarizability> {
        use crate::properties::polarizability_finitefield::{
            build_tensor, diag_tensor, dipole_from_scf, print_polarizability, ts_alpha_from_scf,
            FiniteFieldPolarizability,
        };
        match self.model.clone() {
            MethodModel::XtbGfn1(params) => {
                if delta_field <= 0.0 {
                    bail!("delta_field must be positive");
                }
                let e0 = self.xtb_energy_detail(&params)?;
                let scf0 = match e0.scf_data.as_ref() {
                    Some(s) => s,
                    None => bail!("SCF data missing for finite-field analysis"),
                };
                let ts_alpha = ts_alpha_from_scf(scf0).ok();

                let mut mu_pos = [[0.0f64; 3]; 3];
                let mut mu_neg = [[0.0f64; 3]; 3];
                for axis in 0..3 {
                    let mut field = [0.0f64; 3];
                    field[axis] = delta_field;
                    self.mol.method.elec_field = field;
                    let e_plus = self.xtb_energy_detail(&params)?;
                    let scf_plus = match e_plus.scf_data.as_ref() {
                        Some(s) => s,
                        None => bail!("SCF data missing for +field"),
                    };
                    let mu_p = dipole_from_scf(scf_plus)?;
                    mu_pos[axis] = mu_p;

                    field[axis] = -delta_field;
                    self.mol.method.elec_field = field;
                    let e_minus = self.xtb_energy_detail(&params)?;
                    let scf_minus = match e_minus.scf_data.as_ref() {
                        Some(s) => s,
                        None => bail!("SCF data missing for -field"),
                    };
                    let mu_m = dipole_from_scf(scf_minus)?;
                    mu_neg[axis] = mu_m;
                }

                self.mol.method.elec_field = [0.0; 3];
                let tensor = build_tensor(&mu_pos, &mu_neg, delta_field)?;
                let evals = diag_tensor(&tensor)?;
                let isotropic = (tensor[0][0] + tensor[1][1] + tensor[2][2]) / 3.0;
                let pol = FiniteFieldPolarizability {
                    tensor,
                    eigenvalues: evals,
                    isotropic,
                    ts_alpha,
                    delta_field,
                };
                print_polarizability(&pol);
                self.mol.polarizability = Some(pol.clone());
                Ok(pol)
            }
            _ => bail!("finite_field_polarizability is only available for xTB"),
        }
    }

    pub fn finite_field_dipole(
        mut self,
        delta_field: f64,
    ) -> Result<crate::properties::dipole_finitefield::FiniteFieldDipole> {
        use crate::properties::dipole_finitefield::{
            build_dipole_from_energies, finalize_dipole, print_finite_field_dipole,
            FiniteFieldDipole,
        };
        use crate::properties::polarizability_finitefield::dipole_from_scf;
        match self.model.clone() {
            MethodModel::XtbGfn1(params) => {
                if delta_field <= 0.0 {
                    bail!("delta_field must be positive");
                }
                let e0 = self.xtb_energy_detail(&params)?;
                let mut e_pos = [0.0f64; 3];
                let mut e_neg = [0.0f64; 3];
                for axis in 0..3 {
                    let mut field = [0.0f64; 3];
                    field[axis] = delta_field;
                    self.mol.method.elec_field = field;
                    let e_plus = self.xtb_energy_detail(&params)?;
                    e_pos[axis] = e_plus.total_free_energy_or_internal();

                    field[axis] = -delta_field;
                    self.mol.method.elec_field = field;
                    let e_minus = self.xtb_energy_detail(&params)?;
                    e_neg[axis] = e_minus.total_free_energy_or_internal();
                }
                self.mol.method.elec_field = [0.0; 3];
                let mu = build_dipole_from_energies(&e_pos, &e_neg, delta_field)?;
                let xtb_mu = e0
                    .scf_data
                    .as_ref()
                    .and_then(|scf| dipole_from_scf(scf).ok());
                let dip = finalize_dipole(mu, delta_field, xtb_mu);
                print_finite_field_dipole(&dip);
                self.mol.dipole_ff = Some(dip.clone());
                Ok(dip)
            }
            _ => bail!("finite_field_dipole is only available for xTB"),
        }
    }

    pub fn run_geomopt(mut self, opts: GeomOptOptions) -> Result<GeomOptResult> {
        match self.model {
            MethodModel::XtbGfn1(params) => {
                let mut obj = match self.spinpol {
                    SpinPol::Uhf => XtbGfn1Objective::new_uhf(self.mol.clone(), params),
                    SpinPol::TotalChargeUhf => {
                        XtbGfn1Objective::new_total_charge_uhf(self.mol.clone(), params)
                    }
                    SpinPol::Rohf | SpinPol::Rhf => XtbGfn1Objective::new(self.mol.clone(), params),
                };
                if self.spinpol == SpinPol::Rhf && self.mol.multi > 1 {
                    bail!(
                        "RHF requested for open-shell system (multi={})",
                        self.mol.multi
                    );
                }
                let conn = obj.connectivity_model()?;
                let x0 = obj.x0();
                let res = geom_opt_internal_bfgs(x0, conn, &mut obj, opts)?;
                apply_coords(self.mol, &res.x);
                Ok(res)
            }
            MethodModel::Tasi => {
                let params = TasiEhtParams::from_default_json_file()?;
                if self.mol.multi != 1 {
                    bail!("Tasi EHT geometry optimization currently supports closed-shell systems only (multi=1)");
                }
                let mut obj = TasiEhtObjective::new(self.mol.clone(), params)?;
                let conn = obj.connectivity_model()?;
                let x0 = obj.x0();
                let res = geom_opt_internal_bfgs(x0, conn, &mut obj, opts)?;
                apply_coords(self.mol, &res.x);
                Ok(res)
            }
            MethodModel::TasiEht { params, .. } => {
                if self.mol.multi != 1 {
                    bail!("Tasi EHT geometry optimization currently supports closed-shell systems only (multi=1)");
                }
                let mut obj = TasiEhtObjective::new(self.mol.clone(), params)?;
                let conn = obj.connectivity_model()?;
                let x0 = obj.x0();
                let res = geom_opt_internal_bfgs(x0, conn, &mut obj, opts)?;
                apply_coords(self.mol, &res.x);
                Ok(res)
            }
            MethodModel::Eht { .. } => bail!("EHT geometry optimization is not implemented"),
        }
    }

    fn xtb_energy(&mut self, params: &XtbParams) -> Result<f64> {
        Ok(self
            .xtb_energy_detail(params)?
            .total_free_energy_or_internal())
    }

    fn xtb_energy_detail(&mut self, params: &XtbParams) -> Result<XtbEnergy> {
        if self.mol.method.point_charge_embedding.is_some() && self.mol.multi > 1 {
            bail!("xTB damped point-charge embedding is currently implemented for closed-shell RHF only");
        }
        match self.spinpol {
            SpinPol::Rhf => {
                if self.mol.multi > 1 {
                    bail!(
                        "RHF requested for open-shell system (multi={})",
                        self.mol.multi
                    );
                }
                gfn1_energy_closed_shell(self.mol, params, self.verbosity)
            }
            SpinPol::Rohf => {
                if self.mol.multi == 1 {
                    gfn1_energy_closed_shell(self.mol, params, self.verbosity)
                } else {
                    let (e, _g) = gfn1_energy_gradient_rohf(self.mol, params, self.verbosity)?;
                    Ok(e)
                }
            }
            SpinPol::Uhf => {
                if self.mol.multi == 1 {
                    gfn1_energy_closed_shell(self.mol, params, self.verbosity)
                } else {
                    let (e, _g) = gfn1_energy_gradient_spin_separated_charge_uhf(
                        self.mol,
                        params,
                        self.verbosity,
                    )?;
                    Ok(e)
                }
            }
            SpinPol::TotalChargeUhf => {
                if self.mol.multi == 1 {
                    gfn1_energy_closed_shell(self.mol, params, self.verbosity)
                } else {
                    let (e, _g) =
                        gfn1_energy_gradient_total_charge_uhf(self.mol, params, self.verbosity)?;
                    Ok(e)
                }
            }
        }
    }

    fn xtb_gradient(&mut self, params: &XtbParams) -> Result<Vec<f64>> {
        Ok(self.xtb_energy_gradient_detail(params)?.1)
    }

    fn xtb_energy_gradient_detail(&mut self, params: &XtbParams) -> Result<(XtbEnergy, Vec<f64>)> {
        if self.mol.method.point_charge_embedding.is_some() && self.mol.multi > 1 {
            bail!("xTB damped point-charge embedding is currently implemented for closed-shell RHF only");
        }
        let (e, grad) = match self.spinpol {
            SpinPol::Rhf => {
                if self.mol.multi > 1 {
                    bail!(
                        "RHF requested for open-shell system (multi={})",
                        self.mol.multi
                    );
                }
                gfn1_energy_gradient_closed_shell(self.mol, params, self.verbosity)?
            }
            SpinPol::Rohf => {
                if self.mol.multi == 1 {
                    gfn1_energy_gradient_closed_shell(self.mol, params, self.verbosity)?
                } else {
                    gfn1_energy_gradient_rohf(self.mol, params, self.verbosity)?
                }
            }
            SpinPol::Uhf => {
                if self.mol.multi == 1 {
                    gfn1_energy_gradient_closed_shell(self.mol, params, self.verbosity)?
                } else {
                    gfn1_energy_gradient_spin_separated_charge_uhf(
                        self.mol,
                        params,
                        self.verbosity,
                    )?
                }
            }
            SpinPol::TotalChargeUhf => {
                if self.mol.multi == 1 {
                    gfn1_energy_gradient_closed_shell(self.mol, params, self.verbosity)?
                } else {
                    gfn1_energy_gradient_total_charge_uhf(self.mol, params, self.verbosity)?
                }
            }
        };
        Ok((e, grad))
    }

    fn hessian_output(&self, hessian: Array2<f64>) -> HessianOutput {
        HessianOutput {
            hessian,
            elements: self.mol.atom.iter().map(|a| a.element.clone()).collect(),
            coords_bohr: flatten_coords(self.mol),
            masses: self.mol.mass.clone(),
            name: self.mol.name.clone(),
            multi: self.mol.multi,
            energy: self.mol.energy,
            method_model: Some(self.model.clone()),
            spinpol: Some(self.spinpol),
            verbosity: self.verbosity,
            base_mol: Some(self.mol.clone()),
        }
    }
}

impl Default for Molecule {
    fn default() -> Self {
        Molecule {
            name: "NoName".to_string(),
            natoms: 0,
            xyz: Vec::new(),
            atom: vec![AtomType::default()],
            charge: 0,
            multi: 1,
            mass: Vec::new(),
            mocoeff: Vec::new(),
            moenergy: Vec::new(),
            moocc: Vec::new(),
            energy: 0.0,
            ao_labels: Vec::new(),
            ao_data_flat: Vec::new(),
            method: MethodStruct::default(),
            thermo: None,
            polarizability: None,
            dipole_ff: None,
        }
    }
}

impl Molecule {
    /// Construct a molecule from trusted XYZ text in Angstrom.
    /// Panics for invalid geometry; use [`Self::try_new`] for user-supplied data.
    pub fn new(xyz_data: &str) -> Self {
        Self::try_new(xyz_data).expect("invalid XYZ geometry")
    }

    /// Construct a molecule with validated atom counts and finite coordinates.
    /// XYZ coordinates are converted from Angstrom to internal atomic units
    /// (bohr). Ghost centres retain their basis element but carry neither
    /// nuclear charge nor mass. Invalid input returns an error before a
    /// partially specified molecular Hamiltonian can be constructed.
    pub fn try_new(xyz_data: &str) -> Result<Self> {
        let (natoms, elements, coord_vec) = try_parse_xyz(xyz_data)?;

        let coords: Vec<[f64; 3]> = coord_vec.into_iter().map(|v| [v[0], v[1], v[2]]).collect();

        let mass_table = AtomicMasses::new();
        let atomic_numbers = AtomicNumbers::new();

        let mut atom_types = Vec::new();
        let mut mass = Vec::new();

        for (i, label) in elements.iter().enumerate() {
            // A ghost (`Gh(O)`, `@O`) keeps its element for the basis and the
            // grid, but has no nucleus, no electrons and no mass.
            let ghost_element = crate::utils::ghost_atoms::ghost_element(label);
            let ghost = ghost_element.is_some();
            let element = ghost_element.unwrap_or_else(|| label.clone());
            anyhow::ensure!(mass_table.contains_element(&element), "unknown element {label} at atom {}", i+1);
            let mass_val = if ghost { 0.0 } else { mass_table.get_mass(&element) };
            let nproton = if ghost { 0 } else { atomic_numbers.get_nproton(&element) };
            mass.push(mass_val);

            atom_types.push(AtomType {
                nproton,
                mass: mass_val,
                coord: coords[i],
                element,
                ghost,
                ..Default::default()
            });
        }

        Ok(Molecule {
            xyz: coords,
            natoms,
            atom: atom_types,
            mass,
            ..Default::default()
        })
    }

    pub fn name(mut self, name: &str) -> Self {
        self.name = name.to_string();
        self
    }

    pub fn charge(mut self, charge: isize) -> Self {
        self.charge = charge;
        self
    }

    pub fn multi(mut self, multi: usize) -> Self {
        self.multi = multi;
        self
    }

    pub fn method_settings(mut self, method: MethodStruct) -> Self {
        self.method = method;
        self
    }

    pub fn method(&mut self, model: MethodModel) -> MethodRunner<'_> {
        MethodRunner {
            mol: self,
            model,
            spinpol: SpinPol::Rohf,
            verbosity: 0,
            hessian_assembly: Default::default(),
        }
    }

    pub fn run_moldyn(
        &mut self,
        model: MethodModel,
        spinpol: SpinPol,
        config: MdConfig,
    ) -> Result<MdResult> {
        self.method(model).set_spinpol(spinpol).run_moldyn(config)
    }

    pub fn use_diis(mut self, enabled: bool) -> Self {
        self.method.use_diis = enabled;
        self
    }

    pub fn diis_max(mut self, max_vecs: usize) -> Self {
        self.method.diis_max = max_vecs;
        self
    }

    pub fn diis_damping(mut self, damping: f64) -> Self {
        self.method.diis_damping = damping;
        self
    }

    pub fn diis_error(mut self, error: DiisError) -> Self {
        self.method.diis_error = error;
        self
    }

    pub fn scf_mixer(mut self, mixer: ScfMixer) -> Self {
        self.method.scf_mixer = mixer;
        self
    }

    pub fn broyden_beta(mut self, beta: f64) -> Self {
        self.method.broyden_beta = beta;
        self
    }

    pub fn scf_energy_threshold(mut self, threshold: f64) -> Self {
        self.method.scf_energy_threshold = threshold;
        self
    }

    pub fn scf_charge_threshold(mut self, threshold: f64) -> Self {
        self.method.scf_charge_threshold = threshold;
        self
    }

    pub fn scf_damping(mut self, damping: f64) -> Self {
        self.method.scf_damping = damping;
        self
    }

    pub fn emergency_scf_damping(mut self, damping: f64) -> Self {
        self.method.emergency_scf_damping = damping;
        self
    }

    pub fn initial_guess(mut self, guess: InitialGuess) -> Self {
        self.method.initial_guess = guess;
        self
    }

    pub fn elec_temp(mut self, temp: f64) -> Self {
        self.method.elec_temp = temp;
        self
    }

    pub fn level_shift(mut self, shift: f64) -> Self {
        self.method.level_shift = shift;
        self
    }
}

fn flatten_coords(mol: &Molecule) -> Vec<f64> {
    mol.xyz.iter().flat_map(|c| c.iter().copied()).collect()
}

fn tasi_hessian_fd(
    mol: &Molecule,
    params: &TasiEhtParams,
    tol: f64,
    verbosity: u8,
    assembly: HessianAssembly,
) -> Result<Array2<f64>> {
    if mol.multi != 1 {
        bail!("Tasi EHT Hessian currently supports closed-shell systems only (multi=1)");
    }
    // The gradient is the only TASI-specific part; the central difference and
    // its optional graph colouring are the shared ones in `normalmode`.
    let x0 = flatten_coords(mol);
    let h = 5.0e-3_f64;
    assemble_numerical_hessian(&x0, h, verbosity.saturating_sub(1), assembly, |x| {
        let mut displaced = mol.clone();
        apply_coords(&mut displaced, x);
        let (_, grad) = displaced.tasi_eht_energy_gradient_closed_shell(params, tol)?;
        Ok(grad)
    })
}

pub fn detect_linear(coords_bohr: &[f64], tol: f64) -> bool {
    let nat = coords_bohr.len() / 3;
    if nat <= 2 {
        return true;
    }
    let mut coords = Vec::with_capacity(nat);
    for i in 0..nat {
        let k = 3 * i;
        coords.push([coords_bohr[k], coords_bohr[k + 1], coords_bohr[k + 2]]);
    }
    let r0 = coords[0];
    let mut v0 = [0.0; 3];
    let mut v0_norm = 0.0;
    for i in 1..nat {
        let dx = coords[i][0] - r0[0];
        let dy = coords[i][1] - r0[1];
        let dz = coords[i][2] - r0[2];
        let norm = (dx * dx + dy * dy + dz * dz).sqrt();
        if norm > tol {
            v0 = [dx, dy, dz];
            v0_norm = norm;
            break;
        }
    }
    if v0_norm <= tol {
        return true;
    }
    for i in 1..nat {
        let wx = coords[i][0] - r0[0];
        let wy = coords[i][1] - r0[1];
        let wz = coords[i][2] - r0[2];
        let w_norm = (wx * wx + wy * wy + wz * wz).sqrt();
        if w_norm <= tol {
            continue;
        }
        let cx = v0[1] * wz - v0[2] * wy;
        let cy = v0[2] * wx - v0[0] * wz;
        let cz = v0[0] * wy - v0[1] * wx;
        let c_norm = (cx * cx + cy * cy + cz * cz).sqrt();
        let sin_theta = c_norm / (v0_norm * w_norm);
        if sin_theta > tol {
            return false;
        }
    }
    true
}

fn apply_coords(mol: &mut Molecule, x: &[f64]) {
    if x.len() != 3 * mol.natoms {
        return;
    }
    for i in 0..mol.natoms {
        let k = 3 * i;
        let c = [x[k], x[k + 1], x[k + 2]];
        mol.xyz[i] = c;
        mol.atom[i].coord = c;
    }
}
