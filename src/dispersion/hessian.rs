//! Nuclear Hessians of post-SCF, geometry-only molecular corrections.
//! Their Cartesian curvatures add directly to the explicit electronic
//! Hessian. They have no orbital driving terms or dipole derivatives.

mod atm;
mod chain;
mod jet;
#[cfg(test)]
mod tests;

use super::{
    chg_data::{C6, RADII},
    dft_d3, dft_d4, gcp, MolecularCorrectionOptions, MolecularCorrectionResult,
};
use crate::molecule::Molecule;
use anyhow::{ensure, Result};
pub(crate) use atm::{atm, switch, Edge};
pub(crate) use chain::{Bond, Derivatives, Variable};
pub(crate) use jet::Jet;
use ndarray::Array2;

/// Original Chai–Head-Gordon damping for omega-B97X-D. Its radial
/// polynomial differs from every D3 damping prescription.
fn chg(mol: &Molecule) -> Result<Derivatives> {
    let n = mol.atom.len();
    let mut result = Derivatives::zeros(3 * n);
    for i in 0..n {
        let zi = mol.atom[i].nproton as usize;
        ensure!(
            zi < C6.len(),
            "CHG parameters are available only through Xe"
        );
        for j in 0..i {
            let zj = mol.atom[j].nproton as usize;
            let c = (C6[zi] * C6[zj]).sqrt();
            if c == 0. {
                continue;
            }
            let b = Bond::new(mol, i, j);
            let r6 = Jet::variable(b.u, 0).powi(3);
            result.pair(
                b,
                -c * r6 / (r6 * r6 + 6. * (RADII[zi] + RADII[zj]).powi(12)),
            );
        }
    }
    Ok(result)
}

/// Compute the unprojected Cartesian correction Hessian, atom-major in
/// Eh/bohr². All parameters, basis choices and cutoff memberships belong
/// to the supplied geometry, including non-stationary points. No displaced
/// evaluations occur.
pub fn molecular_correction_hessian(
    mol: &Molecule,
    options: &MolecularCorrectionOptions,
) -> Result<Array2<f64>> {
    Ok(evaluate(mol, options)?.hessian)
}

/// Check the SCF energy, correction flags and independently computed
/// gradient before attaching a curvature. This catches stale references
/// and prevents silent omissions or duplicate dispersion terms.
pub(crate) fn checked(
    mol: &Molecule,
    o: &MolecularCorrectionOptions,
    reference: &MolecularCorrectionResult,
) -> Result<Option<Array2<f64>>> {
    ensure!(
        reference.chg_enabled == o.chg
            && reference.d3_enabled == o.d3.is_some()
            && reference.d4_enabled == o.d4.is_some()
            && reference.gcp_enabled == o.gcp.is_some(),
        "molecular correction model differs from SCF"
    );
    if *o == MolecularCorrectionOptions::default() {
        ensure!(
            reference.energy == 0.,
            "unexpected correction in uncorrected SCF result"
        );
        return Ok(None);
    }
    let h = evaluate(mol, o)?;
    ensure!(
        (h.energy - reference.energy).abs() < 2e-10
            && h.gradient.len() == 3 * reference.gradient.len()
            && h.gradient
                .iter()
                .zip(reference.gradient.iter().flatten())
                .all(|(a, b)| (a - b).abs() < 2e-9),
        "molecular correction Hessian differs from the SCF energy or gradient"
    );
    Ok(Some(h.hessian))
}

/// Add only the requested independent terms. The older D3 and gCP
/// routines read xyz whereas the electronic and D4 routines read atom
/// coordinates. Refuse an inconsistent geometry before differentiating.
fn evaluate(mol: &Molecule, o: &MolecularCorrectionOptions) -> Result<Derivatives> {
    ensure!(
        !o.chg || (o.d3.is_none() && o.d4.is_none()),
        "CHG cannot be combined with D3/D4"
    );
    if o.d3.is_some() || o.gcp.is_some() {
        ensure!(
            mol.xyz.len() == mol.atom.len()
                && mol.atom.iter().zip(&mol.xyz).all(|(a, &x)| a.coord == x),
            "orbital and molecular-correction coordinates differ"
        );
    }
    let mut result = Derivatives::zeros(3 * mol.atom.len());
    let mut add = |h: Derivatives| {
        result.energy += h.energy;
        for (u, v) in result.gradient.iter_mut().zip(h.gradient) {
            *u += v
        }
        result.hessian += &h.hessian;
    };
    if o.chg {
        add(chg(mol)?)
    }
    if let Some(config) = &o.d3 {
        add(dft_d3::hessian::evaluate(mol, config)?)
    }
    if let Some(config) = &o.d4 {
        add(dft_d4::hessian::evaluate(mol, config)?)
    }
    if let Some(config) = &o.gcp {
        add(gcp::hessian::evaluate(mol, config)?)
    }
    ensure!(
        result.energy.is_finite()
            && result
                .gradient
                .iter()
                .chain(result.hessian.iter())
                .all(|v| v.is_finite()),
        "non-finite analytical molecular correction response"
    );
    // The two contractions of a charge or CN Jacobian generally round
    // differently. Verify mixed partials before removing the roundoff,
    // so attaching the correction preserves exact Hessian symmetry.
    for i in 0..result.hessian.nrows() {
        for j in 0..i {
            let a = result.hessian[(i, j)];
            let b = result.hessian[(j, i)];
            ensure!(
                (a - b).abs() <= 1e-10 * (1. + a.abs().max(b.abs())),
                "inconsistent mixed derivatives of molecular corrections at ({i},{j})"
            );
            let value = 0.5 * (a + b);
            result.hessian[(i, j)] = value;
            result.hessian[(j, i)] = value;
        }
    }
    Ok(result)
}
