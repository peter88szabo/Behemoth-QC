//! Open Gaussian SCF driven by the normal `@negf` input section.

use super::algebra::{norm, Matrix};
use super::calculation_input::NegfInput;
use super::electrostatics::{project_potential, PoissonOptions};
use super::input::MatrixInput;
use super::integration::IntegrationOptions;
use super::mean_field::{sample_gaussian_grid, GridMeanField};
use super::observables::HARTREE_TO_EV;
use super::reference_runner::{build_contact, elastic_report, energy_panels};
use super::scf::{solve_open_scf, Mixing, ScfOptions, ScfResult};
use super::{Device, Lead, Reservoir, SolveOptions};
use crate::correlation::dft::{PreparedAoBasis, SpinXcIntegrationResult};
use crate::molecule::Molecule;
use crate::reference::OrbitalReference;
use anyhow::{ensure, Context, Result};
use ndarray::Array2;
use serde_json::{json, Value};

/// Initial reference and sampled Gaussian values shared by the bias series.
/// All functions use the exact Cartesian/spherical ordering of the SCF result.
pub struct GaussianTransportGrid {
    pub reference_h: [Matrix; 2],
    pub reference_p: [Matrix; 2],
    pub ao: Array2<f64>,
    pub overlap_error: f64,
}
impl GaussianTransportGrid {
    /// Validate that nuclei lie inside the electrostatic box and measure the
    /// numerical AO-overlap error. A poor mesh cannot represent even a constant
    /// potential shift correctly; reject >1% relative error before iterating.
    pub fn new(
        input: &NegfInput,
        molecule: &Molecule,
        reference: &OrbitalReference<'_>,
    ) -> Result<Self> {
        let open = input
            .open
            .as_ref()
            .context("missing self-consistent transport settings")?;
        let grid = open.grid();
        for r in &reference.metadata.atom_coords_bohr {
            for axis in 0..3 {
                ensure!(
                    r[axis] > grid.origin[axis]
                        && r[axis]
                            < grid.origin[axis]
                                + grid.spacing[axis] * (grid.shape[axis] - 1) as f64,
                    "a nucleus lies outside/on the Poisson box; set an explicit enclosing domain"
                );
            }
        }
        let basis = PreparedAoBasis::new(
            molecule,
            reference
                .basis_representation
                .context("Gaussian transport needs an AO representation")?,
        )?;
        let ao = sample_gaussian_grid(&basis, &grid)?;
        let devices = Device::from_reference(reference, input.overlap_floor)?;
        let sampled_overlap = project_potential(&grid, &ao, &vec![1.0; grid.len()?])?;
        let overlap_error =
            norm(&(&sampled_overlap - devices[0].overlap())) / norm(devices[0].overlap());
        ensure!(overlap_error<0.01,"Poisson mesh AO-overlap error {overlap_error:.3e} exceeds 1%; refine spacing or enlarge the box");
        println!(
            "  Poisson grid {:?}, spacing {:?} bohr; AO-overlap relative error {overlap_error:.3e}",
            grid.shape, grid.spacing
        );
        Ok(Self {
            reference_h: devices.each_ref().map(|d| d.hamiltonian().clone()),
            reference_p: [
                reference.alpha.density.mapv(|v| v.into()),
                reference.beta.density.mapv(|v| v.into()),
            ],
            ao,
            overlap_error,
        })
    }
}

/// Map explicit input tolerances to the spin-resolved library SCF. The density
/// is never rescaled to the isolated molecule's electron number.
pub fn options(input: &NegfInput) -> Result<ScfOptions> {
    let open = input
        .open
        .as_ref()
        .context("missing open-system settings")?;
    Ok(ScfOptions {
        max_iterations: open.max_iterations,
        density_tolerance: open.density_tolerance,
        hamiltonian_tolerance: open.hamiltonian_tolerance_ev / HARTREE_TO_EV,
        current_tolerance: open.current_tolerance_microampere,
        mixing: if open.pulay {
            Mixing::Pulay {
                fraction: open.mixing_fraction,
                history: open.pulay_history,
            }
        } else {
            Mixing::Linear {
                fraction: open.mixing_fraction,
            }
        },
        pole_order: input.pole_order,
        reference_lead: input.reference_lead,
        overlap_floor: input.overlap_floor,
        solver: SolveOptions {
            eta: input.eta_ev / HARTREE_TO_EV,
            negative_width_tolerance: input.negative_width_tolerance_ev / HARTREE_TO_EV,
        },
        quadrature: IntegrationOptions {
            absolute_tolerance: input.integration_absolute_tolerance,
            relative_tolerance: input.integration_relative_tolerance,
            ..Default::default()
        },
        print_iterations: true,
    })
}

/// Solve one biased reference using a matching prepared semilocal XC callback.
/// All biases remain anchored to the ORIGINAL molecular H0/P0, so a fixed gate
/// supplied in boundary_file is applied once. A converged zero-bias contact
/// calculation supplies the starting density, not an extra Hartree potential.
pub fn solve_bias<F>(
    input: &NegfInput,
    reference: &OrbitalReference<'_>,
    prepared: &GaussianTransportGrid,
    bias: f64,
    initial: [Matrix; 2],
    xc: &mut F,
) -> Result<ScfResult>
where
    F: FnMut(&Array2<f64>, &Array2<f64>) -> Result<SpinXcIntegrationResult>,
{
    let open = input
        .open
        .as_ref()
        .context("missing open-system settings")?;
    let devices = Device::from_reference(reference, input.overlap_floor)?;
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
    let mut field = GridMeanField::new(
        prepared.reference_h.clone(),
        prepared.reference_p.clone(),
        open.grid(),
        prepared.ao.clone(),
        open.boundary(shifts)?,
        PoissonOptions {
            absolute_tolerance: open.poisson_absolute_tolerance,
            relative_tolerance: open.poisson_relative_tolerance,
            max_iterations: open.poisson_max_iterations,
        },
        xc,
    )?;
    println!("  Open-system electrostatics at bias {bias:+.6} V");
    solve_open_scf(
        devices[0].overlap(),
        initial,
        [&leads, &leads],
        &reservoirs,
        &panels,
        [&[], &[]],
        options(input)?,
        |p| field.build(p),
    )
}

/// Report a self-consistent bias point with independent elastic lead currents
/// and its actual iteration history. This does not substitute a Landauer
/// current for an interacting GW result; it is the mean-field-only reporter.
pub fn report_bias(
    input: &NegfInput,
    reference: &OrbitalReference<'_>,
    bias: f64,
    result: &ScfResult,
) -> Result<Value> {
    let overlap = reference.overlap.mapv(|v| v.into());
    let devices = [
        Device::new(
            result.hamiltonians[0].clone(),
            overlap.clone(),
            input.overlap_floor,
        )?,
        Device::new(result.hamiltonians[1].clone(), overlap, input.overlap_floor)?,
    ];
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
        .map(|d| elastic_report(input, d, &leads, &reservoirs, &panels))
        .collect::<Result<_>>()?;
    let history:Vec<_>=result.history.iter().map(|h|json!({"iteration":h.iteration,"density_residual":h.density_residual,"hamiltonian_change_hartree":h.hamiltonian_change,"current_microampere":h.current_microampere,"current_change_microampere":h.current_change,"electron_count":h.electron_count})).collect();
    let currents: Vec<_> = (0..2)
        .map(|a| {
            spins
                .iter()
                .map(|s| s["lead_currents_microampere"][a].as_f64().unwrap())
                .sum::<f64>()
        })
        .collect();
    Ok(
        json!({"bias_volt":bias,"spins":spins,"lead_currents_microampere":currents,"current_sum_microampere":currents.iter().sum::<f64>(),"scf_history":history,"hamiltonians_hartree":result.hamiltonians.iter().map(MatrixInput::from_matrix).collect::<Vec<_>>()}),
    )
}

/// Start with open equilibrium, then use nearby converged densities as guesses
/// for the requested biases. The equilibrium point is retained separately even
/// when zero was omitted from the requested bias list.
pub fn self_consistent_reference<F>(
    input: &NegfInput,
    molecule: &Molecule,
    reference: &OrbitalReference<'_>,
    xc: F,
) -> Result<Value>
where
    F: FnMut(&Array2<f64>, &Array2<f64>) -> Result<SpinXcIntegrationResult>,
{
    self_consistent_reference_with_checkpoint(input, molecule, reference, xc, |_| Ok(()))
}

/// Solve the same open-SCF problem while publishing completed bias points.
/// The callback receives only converged, fully integrated reports, first for
/// contact equilibrium and then after each requested bias. It may atomically
/// persist these before the next expensive step. An error or timeout later in
/// the series must not turn an unconverged iterate into an accepted result.
/// `calculation_complete` distinguishes partial bias coverage from completion
/// of the entire requested series; every retained point itself is converged.
pub fn self_consistent_reference_with_checkpoint<F, C>(
    input: &NegfInput,
    molecule: &Molecule,
    reference: &OrbitalReference<'_>,
    mut xc: F,
    mut checkpoint: C,
) -> Result<Value>
where
    F: FnMut(&Array2<f64>, &Array2<f64>) -> Result<SpinXcIntegrationResult>,
    C: FnMut(&Value) -> Result<()>,
{
    let prepared = GaussianTransportGrid::new(input, molecule, reference)?;
    let equilibrium = solve_bias(
        input,
        reference,
        &prepared,
        0.0,
        prepared.reference_p.clone(),
        &mut xc,
    )?;
    let equilibrium_report = report_bias(input, reference, 0.0, &equilibrium)?;
    let mut initial = equilibrium.densities.clone();
    let mut results = Vec::new();
    let report = |results: &Vec<Value>| json!({"format_version":1,"method":"self_consistent_poisson","input":input,"poisson_ao_overlap_relative_error":prepared.overlap_error,"equilibrium_reference":equilibrium_report,"bias_results":results,"calculation_complete":results.len()==input.biases_volt.len(),"bound_state_policy":"reference reservoir Fermi occupation","current_convention":"independent tip/sample electron inflow, alpha+beta summed once"});
    checkpoint(&report(&results))?;
    for &bias in &input.biases_volt {
        if bias == 0.0 {
            results.push(equilibrium_report.clone());
            initial = equilibrium.densities.clone();
        } else {
            let point = solve_bias(input, reference, &prepared, bias, initial, &mut xc)?;
            results.push(report_bias(input, reference, bias, &point)?);
            initial = point.densities;
        }
        checkpoint(&report(&results))?;
    }
    Ok(report(&results))
}
