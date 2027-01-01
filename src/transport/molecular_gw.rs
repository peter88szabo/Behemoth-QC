//! Molecular nonequilibrium GW with the same electrode Poisson boundary model.

use super::algebra::{adjoint, metric_power, trace, Matrix};
use super::calculation_input::NegfInput;
use super::electrostatics::{density_on_grid, project_potential, solve_dirichlet, PoissonOptions};
use super::gw::{solve_self_consistent, EnergyMesh, GwOptions, GwProblem, GwResult};
use super::input::MatrixInput;
use super::molecular_scf::{solve_bias, GaussianTransportGrid};
use super::observables::HARTREE_TO_EV;
use super::reference_runner::{build_contact, energy_panels};
use super::{Device, Lead, Reservoir};
use crate::correlation::dft::SpinXcIntegrationResult;
use crate::molecule::Molecule;
use crate::reference::OrbitalReference;
use anyhow::{Context, Result};
use ndarray::Array2;
use serde_json::{json, Value};

/// Retain actual convergence history and interacting spectra. A Caroli
/// transmission of the dressed retarded G is not substituted for the
/// Meir-Wingreen current; correlation injection/removal remains in G</>.
fn report(mesh: EnergyMesh, fermi_ev: f64, bias: f64, result: &GwResult) -> Value {
    let history:Vec<_>=result.history.iter().map(|h|json!({"iteration":h.iteration,"self_energy_residual_hartree":h.self_energy_residual,"density_residual":h.density_residual,"lead_currents_microampere":h.lead_currents_microampere,"current_change_microampere":h.current_change,"current_sum_microampere":h.lead_currents_microampere.iter().sum::<f64>(),"spectral_sum_error":h.spectral_sum_error,"keldysh_identity_error":h.keldysh_identity_error,"electron_count":h.electron_count})).collect();
    let spectra:Vec<_>=(0..2).map(|s|(0..mesh.points).map(|i|json!({"energy_relative_fermi_ev":mesh.energy(i)*HARTREE_TO_EV-fermi_ev,"dos_per_ev":-trace(&result.retarded[s][i]).im/(std::f64::consts::PI*HARTREE_TO_EV),"occupied_spectral_density_per_ev":trace(&result.keldysh[s].lesser[i]).im/(2.0*std::f64::consts::PI*HARTREE_TO_EV)})).collect::<Vec<_>>()).collect();
    let last = result.history.last().unwrap();
    json!({"bias_volt":bias,"spins":spectra,"densities":result.densities.iter().map(MatrixInput::from_matrix).collect::<Vec<_>>(),"lead_currents_microampere":last.lead_currents_microampere,"current_sum_microampere":last.lead_currents_microampere.iter().sum::<f64>(),"electron_count":last.electron_count,"gw_history":history})
}

/// First equilibrate a semilocal Gaussian reference with the contacts. Replace
/// its active XC by explicit exchange plus correlation, retaining its exterior
/// XC frozen. The active orbital span and RI vertices are fixed throughout.
/// The callback must supply the actual reference functional even when the
/// input requests frozen XC response during the preliminary contact SCF.
pub fn molecular_gw<F>(
    input: &NegfInput,
    molecule: &Molecule,
    reference: &OrbitalReference<'_>,
    max_memory_mb: usize,
    mut xc: F,
) -> Result<Value>
where
    F: FnMut(&Array2<f64>, &Array2<f64>) -> Result<SpinXcIntegrationResult>,
{
    let open = input
        .open
        .as_ref()
        .context("missing GW electrostatic settings")?;
    let settings = open.gw.as_ref().context("missing molecular GW settings")?;
    let prepared = GaussianTransportGrid::new(input, molecule, reference)?;
    let initial_xc = xc(
        &prepared.reference_p[0].mapv(|v| v.re),
        &prepared.reference_p[1].mapv(|v| v.re),
    )?;
    let mut response = |a: &Array2<f64>, b: &Array2<f64>| {
        if open.frozen_xc {
            Ok(initial_xc.clone())
        } else {
            xc(a, b)
        }
    };
    let equilibrium = solve_bias(
        input,
        reference,
        &prepared,
        0.0,
        prepared.reference_p.clone(),
        &mut response,
    )?;
    drop(response);
    let equilibrium_xc = if open.frozen_xc {
        initial_xc
    } else {
        xc(
            &equilibrium.densities[0].mapv(|v| v.re),
            &equilibrium.densities[1].mapv(|v| v.re),
        )?
    };
    let active = super::gw::gaussian::gaussian_active_space(
        molecule,
        reference,
        &settings.active_orbitals,
        &settings.auxiliary_basis,
        max_memory_mb,
        input.overlap_floor,
    )?;
    let overlap = reference.overlap.mapv(|v| v.into());
    let x = metric_power(&overlap, -0.5, input.overlap_floor)?;
    let coefficients = x.dot(&active.projection);
    let ct = adjoint(&coefficients);
    let reference_xc = [
        equilibrium_xc.alpha_xc_matrix,
        equilibrium_xc.beta_xc_matrix,
    ]
    .map(|v| ct.dot(&v.mapv(|z| z.into())).dot(&coefficients));
    let devices = [
        Device::new(
            equilibrium.hamiltonians[0].clone(),
            overlap.clone(),
            input.overlap_floor,
        )?,
        Device::new(
            equilibrium.hamiltonians[1].clone(),
            overlap,
            input.overlap_floor,
        )?,
    ];
    let mut problem = GwProblem {
        devices,
        active: active.projection,
        interaction: active.interaction,
        reference_xc,
        initial_density: equilibrium.densities.clone(),
    };
    let mesh = EnergyMesh {
        first: (input.fermi_energy_ev + input.energy_min_ev) / HARTREE_TO_EV,
        step: (input.energy_max_ev - input.energy_min_ev)
            / ((input.energy_points - 1) as f64 * HARTREE_TO_EV),
        points: input.energy_points,
    };
    let options = GwOptions {
        max_iterations: settings.max_iterations,
        mixing: settings.mixing,
        self_energy_tolerance: settings.self_energy_tolerance_ev / HARTREE_TO_EV,
        density_tolerance: settings.density_tolerance,
        current_tolerance: settings.current_tolerance_microampere,
        continuity_tolerance: settings.continuity_tolerance_microampere,
        spectral_sum_tolerance: settings.spectral_sum_tolerance,
        eta: input.eta_ev / HARTREE_TO_EV,
        overlap_floor: input.overlap_floor,
        negative_width_tolerance: input.negative_width_tolerance_ev / HARTREE_TO_EV,
        print_iterations: true,
    };
    let poisson_options = PoissonOptions {
        absolute_tolerance: open.poisson_absolute_tolerance,
        relative_tolerance: open.poisson_relative_tolerance,
        max_iterations: open.poisson_max_iterations,
    };
    let zero_boundary = open.boundary([0.0, 0.0])?;
    let mut biases = vec![0.0];
    biases.extend(input.biases_volt.iter().copied().filter(|v| *v != 0.0));
    let mut results = Vec::new();
    let mut equilibrium_report = Value::Null;
    for bias in biases {
        let shifts = [
            input.voltage_partition * bias,
            -(1.0 - input.voltage_partition) * bias,
        ];
        let reservoirs = shifts.map(|v| Reservoir {
            chemical_potential: (input.fermi_energy_ev + v) / HARTREE_TO_EV,
            temperature_kelvin: input.temperature_kelvin,
        });
        energy_panels(input, &reservoirs)?;
        let owned = [
            build_contact(
                &input.contacts[0],
                reference,
                &problem.devices[0],
                shifts[0],
            )?,
            build_contact(
                &input.contacts[1],
                reference,
                &problem.devices[0],
                shifts[1],
            )?,
        ];
        let leads: [&dyn Lead; 2] = [&*owned[0], &*owned[1]];
        // The fixed gate is already included in the equilibrium reference.
        // Only the bias CHANGE belongs in the subsequent GW Poisson solve.
        let boundary: Vec<_> = open
            .boundary(shifts)?
            .iter()
            .zip(&zero_boundary)
            .map(|(a, b)| a - b)
            .collect();
        println!("  Fully self-consistent molecular GW at bias {bias:+.6} V");
        let result = solve_self_consistent(
            &problem,
            [&leads, &leads],
            &reservoirs,
            mesh,
            options,
            |p| {
                let delta = &p[0] + &p[1] - &equilibrium.densities[0] - &equilibrium.densities[1];
                let source = density_on_grid(&prepared.ao, &delta)?;
                let potential = solve_dirichlet(&open.grid(), &source, &boundary, poisson_options)?;
                project_potential(&open.grid(), &prepared.ao, &potential.potential)
            },
        )?;
        let point = report(mesh, input.fermi_energy_ev, bias, &result);
        if bias == 0.0 {
            equilibrium_report = point.clone();
        }
        if bias != 0.0 || input.biases_volt.contains(&0.0) {
            results.push(point);
        }
        problem.initial_density = result.densities;
    }
    Ok(
        json!({"format_version":1,"method":"self_consistent_nonequilibrium_gw","input":input,"poisson_ao_overlap_relative_error":prepared.overlap_error,"active_projection":MatrixInput::from_matrix(&problem.active),"whitened_coulomb_vertices":problem.interaction.vertices().iter().map(MatrixInput::from_matrix).collect::<Vec<_>>(),"gw_equilibrium_reference":equilibrium_report,"bias_results":results,"current_convention":"Meir-Wingreen independent reservoir collision integrals, alpha+beta summed once"}),
    )
}
