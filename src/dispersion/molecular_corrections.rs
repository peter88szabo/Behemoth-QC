use std::time::Instant;

use anyhow::{bail, Result};

use crate::molecule::Molecule;

use super::dft_d3::D3Config;
use super::dft_d4::D4Config;
use super::gcp::GcpConfig;
use super::{dft_d3, dft_d4, gcp};

/// Optional geometry-only corrections added after an SCF wavefunction has
/// converged. They do not enter the Kohn--Sham matrix.
///
/// `d3` and `d4` are mutually exclusive in practice (a functional is
/// parametrized against one dispersion model or the other, never both) but
/// are kept as two independent options rather than one enum so a caller
/// that already builds a `D3Config`/`D4Config` directly (bypassing the CLI)
/// is not forced to funnel it through a third wrapper type.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct MolecularCorrectionOptions {
    /// Original Chai–Head-Gordon correction used only by wB97X-D.
    pub chg: bool,
    pub d3: Option<D3Config>,
    pub d4: Option<D4Config>,
    pub gcp: Option<GcpConfig>,
}

#[derive(Clone, Debug, Default)]
pub struct MolecularCorrectionResult {
    pub chg_enabled: bool,
    pub chg_energy: f64,
    pub d3_enabled: bool,
    pub d4_enabled: bool,
    pub gcp_enabled: bool,
    pub energy: f64,
    pub d3_energy: f64,
    pub d4_energy: f64,
    pub gcp_energy: f64,
    pub gradient: Vec<[f64; 3]>,
    pub d3_gradient: Vec<[f64; 3]>,
    pub d4_gradient: Vec<[f64; 3]>,
    pub gcp_gradient: Vec<[f64; 3]>,
    pub seconds: f64,
}

/// Evaluate each enabled geometry correction once, accumulating energy in
/// hartree and Cartesian gradients in hartree/bohr. CHG cannot coexist with
/// another dispersion model; gCP remains an independent basis correction.
pub fn evaluate_molecular_corrections(
    molecule: &Molecule,
    options: &MolecularCorrectionOptions,
) -> Result<MolecularCorrectionResult> {
    let start = Instant::now();
    let natoms = molecule.atom.len();
    let mut result = MolecularCorrectionResult {
        gradient: vec![[0.0; 3]; natoms],
        d3_gradient: vec![[0.0; 3]; natoms],
        d4_gradient: vec![[0.0; 3]; natoms],
        gcp_gradient: vec![[0.0; 3]; natoms],
        ..MolecularCorrectionResult::default()
    };
    if !options.chg && options.d3.is_none() && options.d4.is_none() && options.gcp.is_none() {
        return Ok(result);
    }
    if options.chg {
        anyhow::ensure!(
            options.d3.is_none() && options.d4.is_none(),
            "CHG cannot be combined with D3/D4"
        );
        let (energy, gradient) = super::chg::evaluate_molecule(molecule)?;
        result.chg_enabled = true;
        result.chg_energy = energy;
        result.gradient = gradient;
    }
    if let Some(config) = &options.d3 {
        result.d3_enabled = true;
        let d3 = dft_d3::evaluate_molecule(molecule, config)?;
        result.d3_energy = d3.energy;
        result.d3_gradient = d3.gradient;
    }
    if let Some(config) = &options.d4 {
        result.d4_enabled = true;
        let d4 = dft_d4::evaluate_molecule(molecule, config)?;
        result.d4_energy = d4.energy;
        result.d4_gradient = d4.gradient;
    }
    if let Some(config) = &options.gcp {
        result.gcp_enabled = true;
        let gcp = gcp::evaluate_molecule(molecule, config)?;
        result.gcp_energy = gcp.energy;
        result.gcp_gradient = gcp.gradient;
    }
    if result.d3_gradient.len() != natoms
        || result.d4_gradient.len() != natoms
        || result.gcp_gradient.len() != natoms
    {
        bail!("molecular correction gradient has the wrong atom count");
    }
    for atom in 0..natoms {
        for axis in 0..3 {
            result.gradient[atom][axis] += result.d3_gradient[atom][axis]
                + result.d4_gradient[atom][axis]
                + result.gcp_gradient[atom][axis];
        }
    }
    result.energy = result.chg_energy + result.d3_energy + result.d4_energy + result.gcp_energy;
    result.seconds = start.elapsed().as_secs_f64();
    Ok(result)
}
