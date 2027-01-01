use anyhow::{Context, Result};
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;

use behemoth::hamiltonian::xtb_hamiltonian::{SpinPol, XtbParams};
use behemoth::molecule::{MethodModel, Molecule};
use behemoth::optimizer::GeomOptOptions;

fn py_err(err: anyhow::Error) -> PyErr {
    PyRuntimeError::new_err(err.to_string())
}

/// Use the same embedded GFN1 parameters as the Rust engine.
fn load_xtb_params() -> Result<XtbParams> {
    XtbParams::from_default_gfn1_json_file().context("failed to load default GFN1 parameters")
}

fn parse_spinpol(spinpol: Option<&str>, multiplicity: usize) -> Result<SpinPol> {
    match spinpol {
        Some(value) => match value.to_ascii_lowercase().replace(['-', '_'], "").as_str() {
            "rhf" => Ok(SpinPol::Rhf),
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
    Ok(Molecule::try_new(xyz)?.charge(charge).multi(multiplicity))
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
    Ok((energy.e_total, gradient_triples(&gradient)))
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
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add_function(wrap_pyfunction!(xtb_energy, m)?)?;
    m.add_function(wrap_pyfunction!(xtb_gradient, m)?)?;
    m.add_function(wrap_pyfunction!(xtb_optimize, m)?)?;
    m.add_function(wrap_pyfunction!(xtb_finite_field_polarizability, m)?)?;
    m.add_function(wrap_pyfunction!(xtb_finite_field_dipole, m)?)?;
    Ok(())
}
