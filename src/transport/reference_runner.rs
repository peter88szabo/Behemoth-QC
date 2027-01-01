//! Input-driven transport on a converged molecular AO reference. Reporting
//! preserves alpha/beta channels and the energy gauge used to align electrodes.

use super::calculation_input::{ContactSettings, NegfInput, TransportMethod};
use super::density::nonequilibrium_density;
use super::input::{ContactModel, MatrixInput};
use super::integration::{integrate, IntegrationOptions};
use super::observables::{CONDUCTANCE_MICROSIEMENS, HARTREE_TO_EV, KB_HARTREE};
use super::{
    solve, Device, LayeredLead, Lead, Matrix, Reservoir, SolveOptions, SurfaceOptions, WideBandLead,
};
use crate::reference::OrbitalReference;
use anyhow::{ensure, Context, Result};
use serde_json::{json, Value};

/// Turn the explicitly chosen atom or AO list into native zero-based AO indices.
/// Atom selections include all radial shells on those atoms. No orbitals are
/// dropped or transformed independently of the Hamiltonian and overlap.
pub fn contact_aos(
    settings: &ContactSettings,
    reference: &OrbitalReference<'_>,
) -> Result<Vec<usize>> {
    let n = reference.overlap.nrows();
    ensure!(
        settings.orbitals == "all" || settings.resolved_aos.is_some(),
        "angular contact selections must first be resolved with the molecular AO ordering"
    );
    let selected = settings.resolved_aos.as_ref().unwrap_or(&settings.aos);
    let aos = if !selected.is_empty() {
        ensure!(
            selected.iter().all(|&i| i > 0 && i <= n),
            "contact AO selection exceeds the {n} AO functions"
        );
        selected.iter().map(|&i| i - 1).collect()
    } else {
        ensure!(
            settings
                .atoms
                .iter()
                .all(|&i| i > 0 && i <= reference.metadata.atom_labels.len()),
            "contact atom selection exceeds the geometry"
        );
        reference
            .metadata
            .ao_to_atom
            .iter()
            .enumerate()
            .filter_map(|(ao, &atom)| settings.atoms.contains(&(atom + 1)).then_some(ao))
            .collect::<Vec<_>>()
    };
    ensure!(!aos.is_empty(), "contact selects no AO functions");
    Ok(aos)
}

/// Construct a reservoir embedding. A principal-layer electrode shifts both
/// its bulk and interface Hamiltonian consistently with its bias potential.
/// An ideal infinite wide band is invariant under that rigid energy shift;
/// its optional real shift is a separate, fixed interface parameter.
pub fn build_contact(
    settings: &ContactSettings,
    reference: &OrbitalReference<'_>,
    device: &Device,
    potential_ev: f64,
) -> Result<Box<dyn Lead>> {
    let factor = 1.0 / HARTREE_TO_EV;
    if let Some(path) = &settings.file {
        let contents = std::fs::read_to_string(path)
            .with_context(|| format!("reading contact {}", path.display()))?;
        let model: ContactModel = serde_json::from_str(&contents).with_context(|| {
            format!(
                "contact {} must contain a ContactModel with energies in eV",
                path.display()
            )
        })?;
        Ok(match model {
            ContactModel::WideBand { aos, width, shift } => Box::new(WideBandLead::on_aos(
                device.overlap(),
                &aos,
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
                (rigid_shift + potential_ev) * factor,
                SurfaceOptions::default(),
            )?),
        })
    } else {
        Ok(Box::new(WideBandLead::on_aos(
            device.overlap(),
            &contact_aos(settings, reference)?,
            settings.width_ev.context("missing contact width")? * factor,
            settings.shift_ev * factor,
        )?))
    }
}

/// Energy panel boundaries in hartree, including both chemical potentials.
/// The spectrum grid seeds the quadrature so narrow structures are less likely
/// to be skipped. Refining this grid is still a required convergence test.
pub fn energy_panels(input: &NegfInput, reservoirs: &[Reservoir]) -> Result<Vec<f64>> {
    let mut panels: Vec<_> = (0..input.energy_points)
        .map(|i| {
            (input.fermi_energy_ev
                + input.energy_min_ev
                + (input.energy_max_ev - input.energy_min_ev) * i as f64
                    / (input.energy_points - 1) as f64)
                / HARTREE_TO_EV
        })
        .collect();
    let bounds = [panels[0], panels[panels.len() - 1]];
    for r in reservoirs {
        let tail = 30.0 * KB_HARTREE * r.temperature_kelvin;
        ensure!(bounds[0] <= r.chemical_potential-tail && bounds[1] >= r.chemical_potential+tail, "@negf energy_min_ev/energy_max_ev must enclose each chemical potential by at least 30 kT");
        panels.push(r.chemical_potential);
    }
    panels.sort_by(f64::total_cmp);
    panels.dedup_by(|a, b| (*a - *b).abs() < 1e-14);
    Ok(panels)
}

/// Elastic observables for one spin. Both lead currents are independently
/// evaluated from their Keldysh collision terms as a continuity check.
/// Their sum is never forced to zero. DOS is reported per eV; P is the native
/// contravariant AO density, and N=Tr(PS), not Tr(P).
pub fn elastic_report(
    input: &NegfInput,
    device: &Device,
    leads: &[&dyn Lead],
    reservoirs: &[Reservoir],
    panels: &[f64],
) -> Result<Value> {
    let solver = SolveOptions {
        eta: input.eta_ev / HARTREE_TO_EV,
        negative_width_tolerance: input.negative_width_tolerance_ev / HARTREE_TO_EV,
    };
    let quadrature = IntegrationOptions {
        absolute_tolerance: input.integration_absolute_tolerance,
        relative_tolerance: input.integration_relative_tolerance,
        ..Default::default()
    };
    let mut spectrum = Vec::new();
    for i in 0..input.energy_points {
        let relative = input.energy_min_ev
            + (input.energy_max_ev - input.energy_min_ev) * i as f64
                / (input.energy_points - 1) as f64;
        let point = solve(
            device,
            leads,
            (input.fermi_energy_ev + relative) / HARTREE_TO_EV,
            solver,
        )?;
        spectrum.push(json!({"energy_relative_fermi_ev":relative,"transmission_tip_to_sample":point.transmissions[(1,0)],"dos_per_ev":point.density_of_states/HARTREE_TO_EV,"spectral_identity_residual":point.spectral_residual,"linear_solve_residual":point.solve_residual}));
    }
    let currents = integrate(panels, quadrature, |energy| {
        let occupations = reservoirs
            .iter()
            .map(|r| r.occupation(energy))
            .collect::<Result<Vec<_>>>()?;
        // Equal reservoir occupations make each elastic collision term zero,
        // including equilibrium and exactly filled/empty floating-point tails.
        // This is an exact algebraic check, never a small-current cutoff.
        if occupations.len() == 2 && occupations[0] == occupations[1] {
            return Ok(Matrix::zeros((2, 1)));
        }
        let point = solve(device, leads, energy, solver)?;
        let values = point.lead_current_integrands(energy, reservoirs)?;
        Ok(Matrix::from_shape_fn((2, 1), |(i, _)| values[i].into()))
    })?;
    let scale = CONDUCTANCE_MICROSIEMENS * HARTREE_TO_EV;
    let lead_currents: Vec<_> = (0..2).map(|i| currents.value[(i, 0)].re * scale).collect();
    let density = nonequilibrium_density(
        device,
        leads,
        reservoirs,
        input.reference_lead,
        input.pole_order,
        panels,
        &[],
        solver,
        quadrature,
    )?;
    Ok(
        json!({"spectrum":spectrum,"lead_currents_microampere":lead_currents,"current_sum_microampere":lead_currents.iter().sum::<f64>(),"current_quadrature_error_microampere":currents.estimated_error*scale,"density":MatrixInput::from_matrix(&density.density),"electron_count":density.electron_count,"density_bias_quadrature_error":density.bias_error_estimate}),
    )
}

/// Calculate a frozen bias series from the same molecular reference. JSON
/// preserves the input, basis mapping, Fock matrices, and explicit bound-state
/// filling policy so the calculation can be reproduced independently.
pub fn frozen_reference(input: &NegfInput, reference: &OrbitalReference<'_>) -> Result<Value> {
    ensure!(
        input.method == TransportMethod::Frozen,
        "frozen_reference requires @negf method=frozen"
    );
    let devices = Device::from_reference(reference, input.overlap_floor)?;
    let mut results = Vec::new();
    for &bias in &input.biases_volt {
        println!("  Frozen NEGF at bias {bias:+.6} V");
        let shifts = [
            input.voltage_partition * bias,
            -(1.0 - input.voltage_partition) * bias,
        ];
        let reservoirs = shifts.map(|v| Reservoir {
            chemical_potential: (input.fermi_energy_ev + v) / HARTREE_TO_EV,
            temperature_kelvin: input.temperature_kelvin,
        });
        let owned = [
            build_contact(&input.contacts[0], reference, &devices[0], shifts[0])?,
            build_contact(&input.contacts[1], reference, &devices[0], shifts[1])?,
        ];
        let leads: [&dyn Lead; 2] = [&*owned[0], &*owned[1]];
        let panels = energy_panels(input, &reservoirs)?;
        let spins: Vec<_> = devices
            .iter()
            .enumerate()
            .map(|(spin, d)| {
                println!(
                    "    {} spin: spectrum, lead currents, and density",
                    if spin == 0 { "alpha" } else { "beta" }
                );
                elastic_report(input, d, &leads, &reservoirs, &panels)
            })
            .collect::<Result<_>>()?;
        let currents: Vec<_> = (0..2)
            .map(|lead| {
                spins
                    .iter()
                    .map(|spin| spin["lead_currents_microampere"][lead].as_f64().unwrap())
                    .sum::<f64>()
            })
            .collect();
        let count: f64 = spins
            .iter()
            .map(|s| s["electron_count"].as_f64().unwrap())
            .sum();
        println!(
            "  NEGF bias {bias:>10.5} V: I_tip={:+.9e}, I_sample={:+.9e} uA; N={count:.9}",
            currents[0], currents[1]
        );
        results.push(json!({"bias_volt":bias,"spins":spins,"lead_currents_microampere":currents,"current_sum_microampere":currents.iter().sum::<f64>(),"electron_count":count}));
    }
    Ok(
        json!({"format_version":1,"method":"elastic_frozen","input":input,"reference_method":format!("{:?}",reference.method),"ao_to_atom_one_based":reference.metadata.ao_to_atom.iter().map(|i|i+1).collect::<Vec<_>>(),"overlap":MatrixInput::from_matrix(devices[0].overlap()),"hamiltonians_hartree":devices.iter().map(|d|MatrixInput::from_matrix(d.hamiltonian())).collect::<Vec<_>>(),"current_convention":"positive electron flow from tip into device; explicit alpha+beta sum","bound_state_policy":"reference reservoir Fermi occupation; no explicit preparation supplied","bias_results":results}),
    )
}
