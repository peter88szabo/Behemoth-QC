//! Python bindings for the public Behemoth-QC workspace.
//!
//! The ordinary input interface runs in its own Python worker. It shares the
//! executable's input routing, printed reports and method-specific drivers.
//! PyO3's small xTB entry points remain available for direct in-process use.

#[path = "../../../src/commands/driver.rs"]
mod advanced;
#[path = "../../../src/cli/dispatch.rs"]
mod dispatch;

use anyhow::{Context, Result};
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;

use behemoth::hamiltonian::xtb_hamiltonian::{SpinPol, XtbParams};
use behemoth::molecule::{MethodModel, Molecule};
use behemoth::optimizer::GeomOptOptions;

fn py_err(err: anyhow::Error) -> PyErr {
    PyRuntimeError::new_err(format!("{err:#}"))
}

/// Run exactly one public CLI invocation in a fresh worker. The worker
/// redirects native stdout/stderr separately from this private result file.
/// A create-new open avoids truncating any existing scientific result.
/// The caller receives a failed process and the diagnostic if a native
/// driver terminates early. Never rerun a job to collect its output.
#[pyfunction]
fn _execute(argv: Vec<String>, destination: std::path::PathBuf) -> PyResult<()> {
    use std::io::{BufWriter, Write};

    advanced::records::enable();
    let result = dispatch::run(argv).map_err(py_err)?;
    let mut writer = BufWriter::new(std::fs::File::create_new(destination)?);
    serde_json::to_writer(&mut writer, &result)
        .context("could not serialize the calculation result")
        .map_err(py_err)?;
    writer.flush()?;
    Ok(())
}

/// Use the same embedded GFN1 parameters as the Rust engine.
fn load_xtb_params() -> Result<XtbParams> {
    XtbParams::from_default_gfn1_json_file().context("failed to load default GFN1 parameters")
}

fn parse_spinpol(spinpol: Option<&str>, multiplicity: usize) -> Result<SpinPol> {
    match spinpol {
        Some(value) => match value.to_ascii_lowercase().replace(['-', '_'], "").as_str() {
            "rhf" => {
                anyhow::ensure!(multiplicity == 1, "RHF requires multiplicity 1");
                Ok(SpinPol::Rhf)
            }
            "rohf" => Ok(SpinPol::Rohf),
            "uhf" => Ok(SpinPol::Uhf),
            "totalchargeuhf" => Ok(SpinPol::TotalChargeUhf),
            other => anyhow::bail!(
                "unsupported spinpol `{other}`; use rhf, rohf, uhf, or total-charge-uhf"
            ),
        },
        None => {
            if multiplicity == 1 {
                Ok(SpinPol::Rhf)
            } else {
                Ok(SpinPol::Rohf)
            }
        }
    }
}

/// Validate Angstrom XYZ input before entering a quantum-chemistry driver.
/// Returning an error lets Python receive an exception even in release builds
/// compiled with panic=abort, where an infallible constructor would exit Python.
fn molecule_from_xyz(xyz: &str, charge: isize, multiplicity: usize) -> Result<Molecule> {
    anyhow::ensure!(
        charge.unsigned_abs() < i32::MAX as usize,
        "charge is out of range"
    );
    let mol = Molecule::try_new(xyz)?.charge(charge).multi(multiplicity);
    anyhow::ensure!(
        !mol.atom.iter().any(|a| a.ghost),
        "GFN1-xTB does not support ghosts"
    );
    let electrons = mol.electron_count()?;
    anyhow::ensure!(electrons > 0, "the molecule has no explicit electrons");
    // N_alpha - N_beta = multiplicity - 1. Do this before the xTB
    // occupation code, which otherwise allows fractional populations.
    mol.spin_partition(electrons)?;
    Ok(mol)
}

fn gradient_triples(gradient: &[f64]) -> Vec<(f64, f64, f64)> {
    gradient
        .chunks_exact(3)
        .map(|g| (g[0], g[1], g[2]))
        .collect()
}

fn coords_angstrom(
    mol: &Molecule,
    coords_bohr: &[f64],
    bohr_to_ang: f64,
) -> Vec<(String, f64, f64, f64)> {
    mol.atom
        .iter()
        .zip(coords_bohr.chunks_exact(3))
        .map(|(atom, c)| {
            (
                atom.element.clone(),
                c[0] * bohr_to_ang,
                c[1] * bohr_to_ang,
                c[2] * bohr_to_ang,
            )
        })
        .collect()
}

#[pyfunction(signature = (xyz, charge = 0, multiplicity = 1, spinpol = None))]
fn xtb_energy(
    xyz: &str,
    charge: isize,
    multiplicity: usize,
    spinpol: Option<&str>,
) -> PyResult<f64> {
    let params = load_xtb_params().map_err(py_err)?;
    let spin = parse_spinpol(spinpol, multiplicity).map_err(py_err)?;
    let energy = molecule_from_xyz(xyz, charge, multiplicity)
        .map_err(py_err)?
        .method(MethodModel::XtbGfn1(params))
        .set_spinpol(spin)
        .get_xtb_energy()
        .map_err(py_err)?;
    Ok(energy.e_total)
}

#[pyfunction(signature = (xyz, charge = 0, multiplicity = 1, spinpol = None))]
fn xtb_gradient(
    xyz: &str,
    charge: isize,
    multiplicity: usize,
    spinpol: Option<&str>,
) -> PyResult<(f64, Vec<(f64, f64, f64)>)> {
    let params = load_xtb_params().map_err(py_err)?;
    let spin = parse_spinpol(spinpol, multiplicity).map_err(py_err)?;
    let (energy, gradient) = molecule_from_xyz(xyz, charge, multiplicity)
        .map_err(py_err)?
        .method(MethodModel::XtbGfn1(params))
        .set_spinpol(spin)
        .get_xtb_energy_gradient()
        .map_err(py_err)?;
    // Forces at fractional occupations differentiate F = U - T S. The
    // separate single-point API returns U, as does the command line.
    Ok((
        energy.total_free_energy_or_internal(),
        gradient_triples(&gradient),
    ))
}

#[pyfunction(signature = (xyz, charge = 0, multiplicity = 1, spinpol = None, max_cycles = 100, g_rms_tol = 1.0e-4))]
fn xtb_optimize(
    xyz: &str,
    charge: isize,
    multiplicity: usize,
    spinpol: Option<&str>,
    max_cycles: usize,
    g_rms_tol: f64,
) -> PyResult<(f64, bool, usize, Vec<(String, f64, f64, f64)>)> {
    let params = load_xtb_params().map_err(py_err)?;
    let bohr_to_ang = params.bohr_to_ang;
    let spin = parse_spinpol(spinpol, multiplicity).map_err(py_err)?;
    let mol = molecule_from_xyz(xyz, charge, multiplicity).map_err(py_err)?;
    if max_cycles == 0 || !g_rms_tol.is_finite() || g_rms_tol <= 0. {
        return Err(PyRuntimeError::new_err(
            "max_cycles and g_rms_tol must be positive and finite",
        ));
    }
    let mut opts = GeomOptOptions::default();
    opts.max_cycles = max_cycles;
    opts.g_rms_tol = g_rms_tol;
    opts.verbosity = 0;
    let result = mol
        .clone()
        .method(MethodModel::XtbGfn1(params))
        .set_spinpol(spin)
        .run_geomopt(opts)
        .map_err(py_err)?;
    Ok((
        result.energy,
        result.converged,
        result.cycles,
        coords_angstrom(&mol, &result.x, bohr_to_ang),
    ))
}

#[pyfunction(signature = (xyz, charge = 0, multiplicity = 1, spinpol = None, delta_field = 0.002))]
fn xtb_finite_field_polarizability(
    xyz: &str,
    charge: isize,
    multiplicity: usize,
    spinpol: Option<&str>,
    delta_field: f64,
) -> PyResult<(f64, Vec<Vec<f64>>, Vec<f64>, Option<f64>)> {
    let params = load_xtb_params().map_err(py_err)?;
    let spin = parse_spinpol(spinpol, multiplicity).map_err(py_err)?;
    if !delta_field.is_finite() || delta_field <= 0. {
        return Err(PyRuntimeError::new_err(
            "delta_field must be positive and finite",
        ));
    }
    let pol = molecule_from_xyz(xyz, charge, multiplicity)
        .map_err(py_err)?
        .method(MethodModel::XtbGfn1(params))
        .set_spinpol(spin)
        .finite_field_polarizability(delta_field)
        .map_err(py_err)?;
    Ok((
        pol.isotropic,
        pol.tensor.iter().map(|row| row.to_vec()).collect(),
        pol.eigenvalues.to_vec(),
        pol.ts_alpha,
    ))
}

#[pyfunction(signature = (xyz, charge = 0, multiplicity = 1, spinpol = None, delta_field = 0.002))]
fn xtb_finite_field_dipole(
    xyz: &str,
    charge: isize,
    multiplicity: usize,
    spinpol: Option<&str>,
    delta_field: f64,
) -> PyResult<(Vec<f64>, Vec<f64>, f64, f64)> {
    let params = load_xtb_params().map_err(py_err)?;
    let spin = parse_spinpol(spinpol, multiplicity).map_err(py_err)?;
    if !delta_field.is_finite() || delta_field <= 0. {
        return Err(PyRuntimeError::new_err(
            "delta_field must be positive and finite",
        ));
    }
    let dip = molecule_from_xyz(xyz, charge, multiplicity)
        .map_err(py_err)?
        .method(MethodModel::XtbGfn1(params))
        .set_spinpol(spin)
        .finite_field_dipole(delta_field)
        .map_err(py_err)?;
    Ok((
        dip.mu.to_vec(),
        dip.mu_debye.to_vec(),
        dip.mu_norm,
        dip.mu_norm_debye,
    ))
}

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(_execute, m)?)?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add_function(wrap_pyfunction!(xtb_energy, m)?)?;
    m.add_function(wrap_pyfunction!(xtb_gradient, m)?)?;
    m.add_function(wrap_pyfunction!(xtb_optimize, m)?)?;
    m.add_function(wrap_pyfunction!(xtb_finite_field_polarizability, m)?)?;
    m.add_function(wrap_pyfunction!(xtb_finite_field_dipole, m)?)?;
    Ok(())
}
