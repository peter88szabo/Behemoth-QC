//! Numerical nuclear Hessian for GFN1-xTB (FD of analytic gradients).
//!
//! This is a general FD Hessian: it dispatches to RHF/ROHF/UHF gradients
//! based on multiplicity and the spin polarization selection.

use anyhow::{bail, Result};
use ndarray::Array2;

use crate::normalmode::fd_hessian_coloured::{assemble_numerical_hessian, HessianAssembly};

use crate::molecule::Molecule;

use super::{
    gfn1::gfn1_energy_gradient_closed_shell, gfn1_energy_gradient_rohf,
    gfn1_energy_gradient_spin_separated_charge_uhf, gfn1_energy_gradient_total_charge_uhf, SpinPol,
    XtbParams,
};

fn flatten_coords(m: &Molecule) -> Vec<f64> {
    m.xyz.iter().flat_map(|c| c.iter().copied()).collect()
}

fn set_coords(m: &mut Molecule, x: &[f64]) {
    for i in 0..m.natoms {
        let k = 3 * i;
        let c = [x[k], x[k + 1], x[k + 2]];
        m.xyz[i] = c;
        m.atom[i].coord = c;
    }
}

fn gfn1_energy_gradient_dispatch(
    m: &Molecule,
    params: &XtbParams,
    spin: SpinPol,
) -> Result<(super::XtbEnergy, Vec<f64>)> {
    match spin {
        SpinPol::Rhf => {
            if m.multi > 1 {
                bail!("RHF requested for open-shell system (multi={})", m.multi);
            }
            gfn1_energy_gradient_closed_shell(m, params, 0)
        }
        SpinPol::Rohf => {
            if m.multi == 1 {
                gfn1_energy_gradient_closed_shell(m, params, 0)
            } else {
                gfn1_energy_gradient_rohf(m, params, 0)
            }
        }
        SpinPol::Uhf => {
            if m.multi == 1 {
                gfn1_energy_gradient_closed_shell(m, params, 0)
            } else {
                gfn1_energy_gradient_spin_separated_charge_uhf(m, params, 0)
            }
        }
        SpinPol::TotalChargeUhf => {
            if m.multi == 1 {
                gfn1_energy_gradient_closed_shell(m, params, 0)
            } else {
                gfn1_energy_gradient_total_charge_uhf(m, params, 0)
            }
        }
    }
}

/// General GFN1-xTB Hessian via finite-difference gradients.
///
/// Notes:
/// - Uses central differences of analytic gradients.
/// - `spin` selects RHF/ROHF/UHF dispatch.
pub fn gfn1_hessian_fd(
    m: &Molecule,
    params: &XtbParams,
    verbosity: u8,
    spin: SpinPol,
) -> Result<Array2<f64>> {
    gfn1_hessian_fd_with(m, params, verbosity, spin, HessianAssembly::Dense)
}

/// GFN1-xTB finite-difference Hessian by a chosen assembly scheme.
///
/// The gradient is the only method-specific part; the finite difference and
/// its colouring are the generic ones in `normalmode`, so this file no longer
/// carries its own copy of the column loop.
pub fn gfn1_hessian_fd_with(
    m: &Molecule,
    params: &XtbParams,
    verbosity: u8,
    spin: SpinPol,
    assembly: HessianAssembly,
) -> Result<Array2<f64>> {
    let x0 = flatten_coords(m);
    let h = 5e-3_f64;
    assemble_numerical_hessian(&x0, h, verbosity.saturating_sub(1), assembly, |x| {
        let mut mol = m.clone();
        set_coords(&mut mol, x);
        let (_, grad) = gfn1_energy_gradient_dispatch(&mol, params, spin)?;
        Ok(grad)
    })
}

fn hessian_asymmetry_ratio(h: &Array2<f64>) -> f64 {
    let (n, m) = h.dim();
    if n != m {
        return 0.0;
    }
    let mut diff_sq = 0.0;
    let mut norm_sq = 0.0;
    for i in 0..n {
        for j in 0..n {
            let hij = h[(i, j)];
            let hji = h[(j, i)];
            let d = hij - hji;
            diff_sq += d * d;
            norm_sq += hij * hij;
        }
    }
    let diff = diff_sq.sqrt();
    let norm = norm_sq.sqrt();
    if norm > 0.0 {
        diff / norm
    } else {
        0.0
    }
}

/// Closed-shell (RHF) Hessian for GFN1-xTB (compatibility wrapper).
pub fn gfn1_hessian_closed_shell(
    m: &Molecule,
    params: &XtbParams,
    verbosity: u8,
) -> Result<Array2<f64>> {
    gfn1_hessian_fd(m, params, verbosity, SpinPol::Rhf)
}

#[cfg(test)]
mod tests {
    use super::*;
    use anyhow::Result;

    fn set_coords(mol: &mut Molecule, x: &[f64]) {
        for i in 0..mol.natoms {
            let k = 3 * i;
            let c = [x[k], x[k + 1], x[k + 2]];
            mol.xyz[i] = c;
            mol.atom[i].coord = c;
        }
    }

    #[test]
    fn gfn1_hessian_fd_water_matches_gradient_step() -> Result<()> {
        let params = XtbParams::from_default_gfn1_json_file()?;
        let xyz = "3

O 0.00000 0.00000 0.12008
H 0.00000 0.71604 -0.48061
H 0.00000 -0.71604 -0.48061
";
        let mol = Molecule::new(xyz);

        let hess = gfn1_hessian_fd(&mol, &params, 0, SpinPol::Rhf)?;
        assert_eq!(hess.dim(), (9, 9));

        let x0 = flatten_coords(&mol);
        let (_, grad0) = gfn1_energy_gradient_dispatch(&mol, &params, SpinPol::Rhf)?;
        let delta = 1e-4_f64;

        let mut x1 = x0.clone();
        x1[0] += delta;
        let mut mol1 = mol.clone();
        set_coords(&mut mol1, &x1);
        let (_, grad1) = gfn1_energy_gradient_dispatch(&mol1, &params, SpinPol::Rhf)?;

        let mut max_abs = 0.0_f64;
        for i in 0..grad0.len() {
            let approx = grad0[i] + hess[(i, 0)] * delta;
            max_abs = max_abs.max((grad1[i] - approx).abs());
        }

        assert!(
            max_abs < 5e-3,
            "FD Hessian mismatch vs gradient step (max abs {:.3e})",
            max_abs
        );
        Ok(())
    }
}
