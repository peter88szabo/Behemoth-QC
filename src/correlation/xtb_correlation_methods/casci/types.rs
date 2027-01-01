use std::fmt;

use anyhow::{ensure, Result};
use ndarray::{Array1, Array2, Array4};

use crate::numeric::davidson::DavidsonOptions;
use crate::numeric::linalg::Backend;

use super::determinant::Determinant;

#[derive(Debug, Clone)]
pub struct ActiveSpaceIntegrals {
    pub n_orbitals: usize,
    pub n_alpha: usize,
    pub n_beta: usize,
    pub core_energy: f64,
    pub one_body: Array2<f64>,
    pub two_body: Array4<f64>,
}

impl ActiveSpaceIntegrals {
    pub fn new(
        n_orbitals: usize,
        n_alpha: usize,
        n_beta: usize,
        core_energy: f64,
        one_body: Array2<f64>,
        two_body: Array4<f64>,
    ) -> Result<Self> {
        let integrals = Self {
            n_orbitals,
            n_alpha,
            n_beta,
            core_energy,
            one_body,
            two_body,
        };
        integrals.validate()?;
        Ok(integrals)
    }

    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.n_orbitals > 0,
            "active CASCI orbital count must be positive"
        );
        ensure!(
            self.n_orbitals <= 64,
            "CASCI supports at most 64 active spatial orbitals"
        );
        ensure!(self.n_alpha <= self.n_orbitals, "too many alpha electrons");
        ensure!(self.n_beta <= self.n_orbitals, "too many beta electrons");
        ensure!(
            self.one_body.dim() == (self.n_orbitals, self.n_orbitals),
            "one-body active integral shape mismatch"
        );
        ensure!(
            self.two_body.dim()
                == (
                    self.n_orbitals,
                    self.n_orbitals,
                    self.n_orbitals,
                    self.n_orbitals
                ),
            "two-body active integral shape mismatch"
        );
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SolverMode {
    Davidson,
    Dense,
}

#[derive(Debug, Clone)]
pub struct CasciOptions {
    pub n_roots: usize,
    pub solver: SolverMode,
    pub davidson: DavidsonOptions,
    pub backend: Backend,
    pub build_dense_hamiltonian: bool,
    pub spin_penalty: Option<SpinPenaltyOptions>,
    pub leading_determinants: usize,
}

impl Default for CasciOptions {
    fn default() -> Self {
        Self {
            n_roots: 1,
            solver: SolverMode::Davidson,
            davidson: DavidsonOptions::default(),
            backend: Backend::Auto,
            build_dense_hamiltonian: false,
            spin_penalty: None,
            leading_determinants: 5,
        }
    }
}

#[derive(Debug, Clone)]
pub struct CasciState {
    pub root: usize,
    pub energy: f64,
    pub excitation_energy: f64,
    pub ci_vector: Array1<f64>,
    pub residual_norm: f64,
    pub spin_squared: f64,
    pub spin_label: SpinLabel,
    pub leading_determinants: Vec<LeadingDeterminant>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpinLabel {
    Singlet,
    Doublet,
    Triplet,
    Quartet,
    Quintet,
    Sextet,
    Septet,
    Octet,
    MixedSpin,
}

impl SpinLabel {
    pub fn from_spin_squared(spin_squared: f64) -> Self {
        const TOL: f64 = 0.15;
        let labels = [
            (Self::Singlet, 0.0),
            (Self::Doublet, 0.75),
            (Self::Triplet, 2.0),
            (Self::Quartet, 3.75),
            (Self::Quintet, 6.0),
            (Self::Sextet, 8.75),
            (Self::Septet, 12.0),
            (Self::Octet, 15.75),
        ];
        labels
            .iter()
            .find_map(|&(label, ideal)| {
                if (spin_squared - ideal).abs() <= TOL {
                    Some(label)
                } else {
                    None
                }
            })
            .unwrap_or(Self::MixedSpin)
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Singlet => "Singlet",
            Self::Doublet => "Doublet",
            Self::Triplet => "Triplet",
            Self::Quartet => "Quartet",
            Self::Quintet => "Quintet",
            Self::Sextet => "Sextet",
            Self::Septet => "Septet",
            Self::Octet => "Octet",
            Self::MixedSpin => "MixedSpin",
        }
    }
}

impl fmt::Display for SpinLabel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

#[derive(Debug, Clone)]
pub struct LeadingDeterminant {
    pub index: usize,
    pub determinant: Determinant,
    pub coefficient: f64,
    pub weight: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpinPenaltyMode {
    Linear,
    Quadratic,
}

#[derive(Debug, Clone, Copy)]
pub struct SpinPenaltyOptions {
    pub target_spin: f64,
    pub lambda: Option<f64>,
    pub mode: SpinPenaltyMode,
}

impl SpinPenaltyOptions {
    pub fn singlet(lambda: Option<f64>) -> Self {
        Self {
            target_spin: 0.0,
            lambda,
            mode: SpinPenaltyMode::Linear,
        }
    }

    pub fn triplet(lambda: Option<f64>) -> Self {
        Self {
            target_spin: 1.0,
            lambda,
            mode: SpinPenaltyMode::Quadratic,
        }
    }

    pub fn effective_lambda(self) -> f64 {
        if let Some(lambda) = self.lambda {
            return lambda;
        }
        if self.mode == SpinPenaltyMode::Linear && (self.target_spin - 0.0).abs() < 1.0e-12 {
            0.1
        } else if self.mode == SpinPenaltyMode::Quadratic
            && (self.target_spin - 1.0).abs() < 1.0e-12
        {
            0.5
        } else {
            0.5
        }
    }
}

#[derive(Debug, Clone)]
pub struct CasciResult {
    pub states: Vec<CasciState>,
    pub determinants: Vec<Determinant>,
    pub n_orbitals: usize,
    pub n_alpha: usize,
    pub n_beta: usize,
    pub iterations: usize,
    pub converged: bool,
    pub dense_hamiltonian: Option<Array2<f64>>,
}

#[derive(Debug, Clone)]
pub struct DipoleIntegrals {
    pub x: Array2<f64>,
    pub y: Array2<f64>,
    pub z: Array2<f64>,
}

impl DipoleIntegrals {
    pub fn validate(&self, n_orb: usize) -> Result<()> {
        let shape = (n_orb, n_orb);
        ensure!(self.x.dim() == shape, "x dipole integral shape mismatch");
        ensure!(self.y.dim() == shape, "y dipole integral shape mismatch");
        ensure!(self.z.dim() == shape, "z dipole integral shape mismatch");
        Ok(())
    }
}
