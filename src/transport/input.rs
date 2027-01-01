//! Versioned, explicit matrix transport input. JSON never guesses a Fermi
//! energy, spin multiplicity, basis ordering or physical contact parameters.

use super::algebra::{Complex, Matrix};
use super::density::{nonequilibrium_density, BoundState};
use super::integration::{current, IntegrationOptions};
use super::observables::{HARTREE_TO_EV, KB_HARTREE};
use super::{
    solve, Device, LayeredLead, Lead, Reservoir, SolveOptions, SurfaceOptions, WideBandLead,
};
use anyhow::{ensure, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

/// One energy unit for every input Hamiltonian, width, shift, mu and panel.
/// Overlap and density coefficients are dimensionless. Library APIs use hartree.
#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum EnergyUnit {
    Hartree,
    Ev,
}
impl EnergyUnit {
    /// Convert one input energy unit into hartree.
    fn factor(self) -> f64 {
        match self {
            Self::Hartree => 1.0,
            Self::Ev => 1.0 / HARTREE_TO_EV,
        }
    }
}

/// Row-major real and optional imaginary matrix components in identical order.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct MatrixInput {
    pub real: Vec<Vec<f64>>,
    #[serde(default)]
    pub imaginary: Option<Vec<Vec<f64>>>,
}
impl MatrixInput {
    /// Reject ragged/nonfinite matrices and apply the requested energy scale.
    /// For overlaps and density residues use scale=1, never the energy factor.
    pub(crate) fn matrix(&self, scale: f64) -> Result<Matrix> {
        ensure!(
            !self.real.is_empty() && !self.real[0].is_empty(),
            "empty input matrix"
        );
        let n = self.real.len();
        let m = self.real[0].len();
        ensure!(
            self.real
                .iter()
                .all(|r| r.len() == m && r.iter().all(|v| v.is_finite())),
            "ragged or nonfinite real matrix"
        );
        if let Some(im) = &self.imaginary {
            ensure!(
                im.len() == n
                    && im
                        .iter()
                        .all(|r| r.len() == m && r.iter().all(|v| v.is_finite())),
                "imaginary matrix shape/values invalid"
            );
        }
        Ok(Matrix::from_shape_fn((n, m), |(i, j)| {
            Complex::new(
                self.real[i][j],
                self.imaginary.as_ref().map_or(0.0, |v| v[i][j]),
            ) * scale
        }))
    }
    /// Serialize all complex density phases; discarding them loses currents.
    pub fn from_matrix(a: &Matrix) -> Self {
        Self {
            real: a
                .rows()
                .into_iter()
                .map(|r| r.iter().map(|v| v.re).collect())
                .collect(),
            imaginary: Some(
                a.rows()
                    .into_iter()
                    .map(|r| r.iter().map(|v| v.im).collect())
                    .collect(),
            ),
        }
    }
}

/// Contact construction, in the same full AO ordering as H and S.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum ContactModel {
    WideBand {
        aos: Vec<usize>,
        width: f64,
        shift: f64,
    },
    Layered {
        h00: MatrixInput,
        s00: MatrixInput,
        h01: MatrixInput,
        s01: MatrixInput,
        h_device_lead: MatrixInput,
        s_device_lead: MatrixInput,
        rigid_shift: f64,
    },
}

/// Reservoir distribution independent of the retarded lead model. A rigid
/// shift of a real electrode normally shifts its chemical potential equally.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ContactInput {
    pub label: String,
    pub chemical_potential: f64,
    pub temperature_kelvin: f64,
    pub model: ContactModel,
}

/// Explicit bound-state preparation, including the projected residue matrix.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct BoundInput {
    pub energy: f64,
    pub occupation: f64,
    pub residue: MatrixInput,
}

/// Optional filled-sea and bias density. Empty bound_states explicitly uses
/// the chosen reference Fermi filling for decoupled states; it is reported.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct DensityInput {
    pub pole_order: usize,
    pub reference_lead: usize,
    pub bound_states: Vec<BoundInput>,
}

/// Portable frozen-Hamiltonian calculation. Metadata is required and should
/// record basis, functional/ECP, geometry, normalization, AO order and energy
/// alignment, or identify an analytic model. Spin degeneracy is always explicit.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct TransportInput {
    pub format_version: u32,
    pub metadata: Value,
    pub energy_unit: EnergyUnit,
    pub hamiltonian: MatrixInput,
    pub overlap: MatrixInput,
    pub contacts: Vec<ContactInput>,
    pub energies: Vec<f64>,
    pub integration_panels: Vec<f64>,
    pub spin_degeneracy: usize,
    pub eta: f64,
    pub negative_width_tolerance: f64,
    pub overlap_floor: f64,
    pub density: Option<DensityInput>,
}

impl TransportInput {
    /// Evaluate an explicit two-terminal frozen model. The output preserves
    /// original input/metadata and reports quadrature and spectral diagnostics.
    /// Finite-temperature panels must cover at least 20 kT beyond both mu;
    /// that check prevents accidental zero-tail omission but does not replace
    /// interval/pole/eta convergence. Spectral output is per spin, current is
    /// multiplied by the declared degeneracy exactly once.
    pub fn evaluate(&self) -> Result<Value> {
        ensure!(
            self.format_version == 1,
            "unsupported transport format version"
        );
        ensure!(
            self.metadata.as_object().map_or(false, |m| !m.is_empty()),
            "nonempty model metadata is required"
        );
        ensure!(
            self.contacts.len() == 2,
            "this CLI requires exactly two contacts"
        );
        ensure!(
            self.spin_degeneracy == 1 || self.spin_degeneracy == 2,
            "spin_degeneracy must be 1 or 2"
        );
        ensure!(
            !self.energies.is_empty(),
            "spectral energies must be supplied"
        );
        let factor = self.energy_unit.factor();
        let device = Device::new(
            self.hamiltonian.matrix(factor)?,
            self.overlap.matrix(1.0)?,
            self.overlap_floor,
        )?;
        let mut owned: Vec<Box<dyn Lead>> = Vec::new();
        let mut reservoirs = Vec::new();
        for contact in &self.contacts {
            ensure!(!contact.label.trim().is_empty(), "contact label is empty");
            let r = Reservoir {
                chemical_potential: contact.chemical_potential * factor,
                temperature_kelvin: contact.temperature_kelvin,
            };
            r.validate()?;
            reservoirs.push(r);
            owned.push(match &contact.model {
                ContactModel::WideBand { aos, width, shift } => Box::new(WideBandLead::on_aos(
                    device.overlap(),
                    aos,
                    width * factor,
                    shift * factor,
                )?),
                ContactModel::Layered {
                    h00,
                    s00,
                    h01,
                    s01,
                    h_device_lead,
                    s_device_lead,
                    rigid_shift,
                } => Box::new(LayeredLead::new(
                    h00.matrix(factor)?,
                    s00.matrix(1.0)?,
                    h01.matrix(factor)?,
                    s01.matrix(1.0)?,
                    h_device_lead.matrix(factor)?,
                    s_device_lead.matrix(1.0)?,
                    rigid_shift * factor,
                    SurfaceOptions::default(),
                )?),
            });
        }
        let leads: Vec<&dyn Lead> = owned.iter().map(|l| l.as_ref()).collect();
        let options = SolveOptions {
            eta: self.eta * factor,
            negative_width_tolerance: self.negative_width_tolerance * factor,
        };
        let panels: Vec<_> = self.integration_panels.iter().map(|e| e * factor).collect();
        ensure!(
            panels.len() >= 2,
            "current/density integration panels are required"
        );
        for r in &reservoirs {
            let thermal = 20.0 * KB_HARTREE * r.temperature_kelvin;
            ensure!(
                panels[0] <= r.chemical_potential - thermal + 1e-14
                    && panels[panels.len() - 1] >= r.chemical_potential + thermal - 1e-14,
                "integration window must cover both chemical potentials and 20 kT tails"
            );
        }
        let mut spectra = Vec::new();
        for &energy in &self.energies {
            let p = solve(&device, &leads, energy * factor, options)?;
            spectra.push(json!({"energy":energy,"transmission_per_spin":p.transmissions[(1,0)],"reverse_transmission_per_spin":p.transmissions[(0,1)],"dos_per_hartree_per_spin":p.density_of_states,"minimum_broadenings_hartree":p.minimum_broadenings,"spectral_identity_residual":p.spectral_residual,"linear_solve_residual":p.solve_residual}));
        }
        let (microamp, error, evaluations) = current(
            &device,
            &leads,
            &reservoirs,
            0,
            1,
            self.spin_degeneracy,
            &panels,
            options,
            IntegrationOptions::default(),
        )?;
        let density = if let Some(settings) = &self.density {
            let bounds: Vec<_> = settings
                .bound_states
                .iter()
                .map(|b| {
                    Ok(BoundState {
                        energy: b.energy * factor,
                        occupation: b.occupation,
                        residue: b.residue.matrix(1.0)?,
                    })
                })
                .collect::<Result<_>>()?;
            let p = nonequilibrium_density(
                &device,
                &leads,
                &reservoirs,
                settings.reference_lead,
                settings.pole_order,
                &panels,
                &bounds,
                options,
                IntegrationOptions::default(),
            )?;
            Some(
                json!({"coefficients_per_spin":MatrixInput::from_matrix(&p.density),"electron_count_per_spin":p.electron_count,"bias_error_estimate":p.bias_error_estimate,"bias_evaluations":p.bias_evaluations,"unspecified_bound_state_policy":"reference_fermi_filling"}),
            )
        } else {
            None
        };
        Ok(
            json!({"format_version":1,"approximation":"elastic_frozen_hamiltonian","input":self,"minimum_overlap_eigenvalue":device.minimum_overlap(),"spectra":spectra,"current_microampere":microamp,"current_quadrature_error_microampere":error,"current_evaluations":evaluations,"positive_current":"electrons from contact 0 to contact 1, multiplied by +e","density":density}),
        )
    }
}
