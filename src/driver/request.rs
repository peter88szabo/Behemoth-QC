use crate::correlation::adc2::Adc2Scaling;
use std::fmt;

/// Electronic method selected independently of any frontend spelling.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ElectronicMethod {
    Xtb,
    Tasi,
    Hf,
    Uhf,
    Rohf,
    Mp2,
    Ump2,
    RiMp2,
    /// Correlation-fitted spin-unrestricted MP2 on a conventional UHF reference.
    RiUmp2,
    /// Spin-adapted CC2 on a conventional closed-shell RHF reference.
    Cc2,
    /// CC2 with a Coulomb fitting basis for the correlation terms.
    RiCc2,
    /// Neutral strict ADC(2) on conventional RHF. The RI option fits the
    /// correlation interaction only, for the ground and excited states.
    Adc2 { scaling: Adc2Scaling, ri: bool },
    /// Neutral EOM-EE-CCSD on closed-shell RHF.
    EomCcsd,
    /// Neutral EOM-EE-CCSD with RI for the correlation interaction only.
    RiEomCcsd,
    /// Noniterative Stanton–Gauss final-state triples correction.
    EomCcsdStar,
    /// Pair coupled-cluster doubles, orbital-optimised unless switched off.
    Pccd,
    /// Closed-shell coupled-cluster singles and doubles, frozen core by default.
    Ccsd,
    /// CCSD plus the perturbative triples correction.
    CcsdT,
    /// Unrestricted CCSD on a UHF or ROHF determinant, frozen core by default.
    Uccsd,
    /// UCCSD plus the perturbative triples, in semicanonical orbitals.
    UccsdT,
    /// Geminal PT2 on the natural orbitals of an M_S = 0 UHF determinant.
    Unoslgpt2,
    Rks,
    Uks,
    /// High-spin restricted open-shell Kohn-Sham, one determinant.
    Roks,
    LowspinRoks,
    LowspinRohf,
}

impl ElectronicMethod {
    pub fn requires_ao_basis(self) -> bool {
        !matches!(self, Self::Xtb | Self::Tasi)
    }

    pub fn requires_functional(self) -> bool {
        matches!(self, Self::Rks | Self::Uks | Self::Roks | Self::LowspinRoks)
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Xtb => "xtb",
            Self::Tasi => "tasi",
            Self::Hf => "hf",
            Self::Uhf => "uhf",
            Self::Rohf => "rohf",
            Self::Mp2 => "mp2",
            Self::Ump2 => "ump2",
            Self::RiMp2 => "ri-mp2",
            Self::RiUmp2 => "ri-ump2",
            Self::Cc2 => "cc2",
            Self::RiCc2 => "ri-cc2",
            Self::Adc2 { scaling, ri } => match (scaling, ri) {
                (Adc2Scaling::Standard, false) => "adc2",
                (Adc2Scaling::Scs, false) => "scs-adc2",
                (Adc2Scaling::Sos, false) => "sos-adc2",
                (Adc2Scaling::Standard, true) => "ri-adc2",
                (Adc2Scaling::Scs, true) => "ri-scs-adc2",
                (Adc2Scaling::Sos, true) => "ri-sos-adc2",
            },
            Self::EomCcsd => "eom-ccsd",
            Self::RiEomCcsd => "ri-eom-ccsd",
            Self::EomCcsdStar => "eom-ccsd*",
            Self::Pccd => "pccd",
            Self::Ccsd => "ccsd",
            Self::CcsdT => "ccsd(t)",
            Self::Uccsd => "uccsd",
            Self::UccsdT => "uccsd(t)",
            Self::Unoslgpt2 => "unoslgpt2",
            Self::Rks => "rks",
            Self::Uks => "uks",
            Self::Roks => "roks",
            Self::LowspinRoks => "lowspin-roks",
            Self::LowspinRohf => "lowspin-rohf",
        }
    }
}

impl fmt::Display for ElectronicMethod {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.name())
    }
}

/// Coulomb/exchange backend selected for a mean-field reference.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum TwoElectronModel {
    #[default]
    Exact,
    Rijk,
}

impl TwoElectronModel {
    pub fn name(self) -> &'static str {
        match self {
            Self::Exact => "exact",
            Self::Rijk => "rijk",
        }
    }
}

impl fmt::Display for TwoElectronModel {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.name())
    }
}

/// A frontend-independent calculation or follow-up task.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CalculationTask {
    Energy,
    Gradient,
    Hessian,
    Frequencies,
    MinimumOptimization,
    ConformerSearch,
    Scan,
    TransitionState,
    Irc,
    SpinCrossing,
    ReactionPath,
    MolecularDynamics,
    PopulationAnalysis,
    Localization,
    NaturalOrbitals,
    WriteMolden,
    ElectricProperties,
    FiniteFieldDipole,
    FiniteFieldPolarizability,
    Apsg,
    Rpa,
    Tda,
}

impl CalculationTask {
    pub fn name(self) -> &'static str {
        match self {
            Self::Energy => "energy",
            Self::Gradient => "gradient",
            Self::Hessian => "hessian",
            Self::Frequencies => "frequencies",
            Self::MinimumOptimization => "minimum optimization",
            Self::ConformerSearch => "conformer search",
            Self::Scan => "scan",
            Self::TransitionState => "transition-state optimization",
            Self::Irc => "IRC",
            Self::SpinCrossing => "spin-crossing optimization",
            Self::ReactionPath => "RDA/poor-man's NEB",
            Self::MolecularDynamics => "molecular dynamics",
            Self::PopulationAnalysis => "population analysis",
            Self::Localization => "orbital localization",
            Self::NaturalOrbitals => "natural orbitals",
            Self::WriteMolden => "Molden wavefunction export",
            Self::ElectricProperties => "electric properties",
            Self::FiniteFieldDipole => "finite-field dipole",
            Self::FiniteFieldPolarizability => "finite-field polarizability",
            Self::Apsg => "APSG",
            Self::Rpa => "RPA-xTB",
            Self::Tda => "TDA-xTB",
        }
    }

    pub fn requires_analytic_gradient(self) -> bool {
        matches!(
            self,
            Self::Gradient
                | Self::Hessian
                | Self::Frequencies
                | Self::MinimumOptimization
                | Self::ConformerSearch
                | Self::Scan
                | Self::TransitionState
                | Self::Irc
                | Self::SpinCrossing
                | Self::ReactionPath
                | Self::MolecularDynamics
        )
    }
}

/// Minimal scientific request shared by CLI, Rust, and future Python drivers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CalculationRequest {
    pub method: ElectronicMethod,
    pub two_electron: TwoElectronModel,
    pub charge: isize,
    pub multiplicity: usize,
    pub functional: Option<String>,
    pub tasks: Vec<CalculationTask>,
}

impl CalculationRequest {
    pub fn new(method: ElectronicMethod) -> Self {
        Self {
            method,
            two_electron: TwoElectronModel::Exact,
            charge: 0,
            multiplicity: 1,
            functional: None,
            tasks: vec![CalculationTask::Energy],
        }
    }

    pub fn add_task(&mut self, task: CalculationTask) {
        if !self.tasks.contains(&task) {
            self.tasks.push(task);
        }
    }

    pub fn requests(&self, task: CalculationTask) -> bool {
        self.tasks.contains(&task)
    }

    pub fn requires_analytic_gradient(&self) -> bool {
        self.tasks
            .iter()
            .copied()
            .any(CalculationTask::requires_analytic_gradient)
    }
}
