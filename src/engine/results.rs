//! Owned results for use from Rust, or through the CLI JSON mode.
//! Field suffixes specify units. Dense matrices are stored in row order.

use super::{Spin, Task};
use crate::molecule::Molecule;
use crate::utils::xyzparser::XYZ_BOHR_TO_ANGSTROM;
use ndarray::Array2;
use serde::Serialize;

/// XYZ-order nuclear positions in bohr. Ghost labels retain the Gh() marker.
#[derive(Clone, Debug, Serialize)]
pub struct Geometry {
    pub symbols: Vec<String>,
    pub coordinates_bohr: Vec<[f64; 3]>,
}

impl Geometry {
    /// Preserve the electronic geometry exactly without an XYZ round trip.
    pub(super) fn from_molecule(m: &Molecule) -> Self {
        Self {
            symbols: m
                .atom
                .iter()
                .map(|a| {
                    if a.ghost {
                        format!("Gh({})", a.element)
                    } else {
                        a.element.clone()
                    }
                })
                .collect(),
            coordinates_bohr: m.atom.iter().map(|a| a.coord).collect(),
        }
    }

    /// Convert to a standard XYZ frame in ångström.
    pub fn to_xyz(&self, title: &str) -> String {
        use std::fmt::Write;
        let title = title.replace(['\r', '\n'], " ");
        let mut xyz = crate::utils::xyzparser::xyz_header(self.symbols.len(), &title);
        for (symbol, pos) in self.symbols.iter().zip(&self.coordinates_bohr) {
            let [x, y, z] = pos.map(|r| r * XYZ_BOHR_TO_ANGSTROM);
            writeln!(xyz, "{symbol:<6} {x:18.12} {y:18.12} {z:18.12}").unwrap();
        }
        xyz
    }
}

/// A stationary response eigenvalue and its electric-dipole strength.
/// The latter is dimensionless. Spin-forbidden transitions have zero
/// electric-dipole strength in the spin-adapted model.
#[derive(Clone, Debug, Serialize)]
pub struct Excitation {
    pub root: usize,
    pub energy_hartree: f64,
    pub energy_ev: f64,
    pub oscillator_strength: f64,
    pub transition_dipole_au: [f64; 3],
}

/// One accepted optimization or reaction-path geometry.
#[derive(Clone, Debug, Serialize)]
pub struct OptimizationStep {
    pub geometry: Geometry,
    pub energy_hartree: f64,
    pub rms_gradient: Option<f64>,
}

/// Projected harmonic modes. A negative wavenumber denotes imaginary
/// frequency. The zero-point sum includes only real positive vibrations.
#[derive(Clone, Debug, Serialize)]
pub struct Vibrations {
    pub frequencies_cm1: Vec<f64>,
    pub modes: Vec<Vec<f64>>,
    pub zero_point_hartree: f64,
    pub ir_intensities_km_mol: Option<Vec<f64>>,
    pub thermochemistry: Option<Thermochemistry>,
}

/// Ideal-gas corrections relative to the electronic energy including the
/// vibrational zero point. A positive crossover uses the qRRHO entropy
/// interpolation implemented in the thermochemistry module.
#[derive(Clone, Debug, Serialize)]
pub struct Thermochemistry {
    /// Actual rotational symmetry number used in the partition function.
    pub rotational_symmetry: usize,
    /// Entropy interpolation crossover in wavenumbers.
    pub qrrho_cutoff_cm1: f64,
    pub temperature_k: f64,
    pub pressure_pa: f64,
    pub enthalpy_correction_hartree: f64,
    pub gibbs_correction_hartree: f64,
    pub entropy_j_mol_k: f64,
}

/// One SCF spin block. Columns of the coefficient matrix index orbitals.
/// The occupied count refers to spatial orbitals in this block.
#[derive(Clone, Debug, Serialize)]
pub struct Orbitals {
    pub spin: String,
    pub occupied: usize,
    pub energies_hartree: Vec<f64>,
    pub coefficients: Vec<Vec<f64>>,
}

#[derive(Clone, Debug, Serialize)]
pub struct CalculationResult {
    pub method: String,
    pub spin: Spin,
    pub task: Task,
    pub orbital_basis: Vec<String>,
    pub jk_basis: Option<String>,
    pub correlation_basis: Option<String>,
    /// Resolved number of occupied orbitals excluded per spin. Each
    /// frozen pair accounts for two *explicit* electrons, after ECPs.
    /// None means this calculation has no such correlation space.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub frozen_occupied_orbitals: Option<usize>,
    pub electrons: usize,
    pub geometry: Geometry,
    pub energy_hartree: f64,
    pub reference_energy_hartree: Option<f64>,
    pub scf_cycles: Option<usize>,
    pub grid_points: Option<usize>,
    pub gradient_hartree_per_bohr: Option<Vec<[f64; 3]>>,
    pub hessian_hartree_per_bohr2: Option<Vec<Vec<f64>>>,
    pub hessian_kind: Option<String>,
    pub vibrations: Option<Vibrations>,
    pub excitations: Vec<Excitation>,
    pub target_root: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub spectroscopy: Option<super::SpectroscopyResult>,
    pub orbitals: Vec<Orbitals>,
    pub dipole_au: Option<[f64; 3]>,
    pub trajectory: Vec<OptimizationStep>,
    pub warnings: Vec<String>,
    pub elapsed_seconds: f64,
}

/// Convert to a portable row-major representation even when an underlying
/// LAPACK result is column-major.
pub(super) fn rows(matrix: &Array2<f64>) -> Vec<Vec<f64>> {
    matrix.rows().into_iter().map(|row| row.to_vec()).collect()
}

impl CalculationResult {
    /// Initialize labels once. An undelivered energy is invalid and is
    /// rejected before returning a result.
    pub(super) fn empty(request: &super::Calculation, m: &Molecule) -> anyhow::Result<Self> {
        Ok(Self {
            method: request.method.name().to_owned(),
            spin: request.reference(),
            task: request.task,
            orbital_basis: m.atom.iter().map(|a| a.basis.name.clone()).collect(),
            jk_basis: request
                .fitted()
                .then(|| request.reference_jk_options(m).auxiliary_basis_name),
            correlation_basis: None,
            frozen_occupied_orbitals: None,
            electrons: m.electron_count()?,
            geometry: Geometry::from_molecule(m),
            energy_hartree: f64::NAN,
            reference_energy_hartree: None,
            scf_cycles: None,
            grid_points: None,
            gradient_hartree_per_bohr: None,
            hessian_hartree_per_bohr2: None,
            hessian_kind: None,
            vibrations: None,
            excitations: Vec::new(),
            target_root: request.excitations.as_ref().and_then(|e| e.target),
            spectroscopy: None,
            orbitals: Vec::new(),
            dipole_au: None,
            trajectory: Vec::new(),
            warnings: Vec::new(),
            elapsed_seconds: 0.0,
        })
    }

    /// Preserve center order and reject malformed derivative vectors.
    pub(super) fn gradient(&mut self, g: &[f64]) -> anyhow::Result<()> {
        anyhow::ensure!(
            g.len() == 3 * self.geometry.symbols.len() && g.iter().all(|x| x.is_finite()),
            "invalid Cartesian gradient"
        );
        self.gradient_hartree_per_bohr =
            Some(g.chunks_exact(3).map(|p| [p[0], p[1], p[2]]).collect());
        Ok(())
    }

    /// Expose a contiguous optimizer gradient from the atom-wise representation.
    pub(super) fn flat_gradient(&self) -> anyhow::Result<Vec<f64>> {
        Ok(self
            .gradient_hartree_per_bohr
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("no analytical gradient for this request"))?
            .iter()
            .flatten()
            .copied()
            .collect())
    }

    pub(super) fn orbital_block(
        &mut self,
        spin: &str,
        occupied: usize,
        energies: &[f64],
        c: &Array2<f64>,
    ) {
        self.orbitals.push(Orbitals {
            spin: spin.to_owned(),
            occupied,
            energies_hartree: energies.to_owned(),
            coefficients: rows(c),
        });
    }
}
