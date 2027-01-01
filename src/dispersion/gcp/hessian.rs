//! Geometric counterpoise and the two short-range bond corrections.
//! Geometry-only terms are radial. Their common Cartesian projection
//! includes both the longitudinal and transverse force constants.

use super::{
    inverse_sqrt_virtual, overlap::slater_overlap_curvature, pair_vdw_radius, parameters::prepare,
    GcpConfig,
};
use crate::{
    dispersion::hessian::{Bond, Derivatives, Jet},
    molecule::Molecule,
};
use anyhow::{ensure, Result};

/// Evaluate the native gCP recipe. The bond terms use actual atomic
/// numbers for B97-3c and effective atomic numbers for the HF-3c base.
pub(crate) fn evaluate(mol: &Molecule, config: &GcpConfig) -> Result<Derivatives> {
    let n = mol.atom.len();
    let z: Vec<_> = mol.atom.iter().map(|a| a.nproton as usize).collect();
    let p = prepare(&z, config)?;
    let mut result = Derivatives::zeros(3 * n);
    for i in 1..n {
        for j in 0..i {
            let b = Bond::new(mol, i, j);
            ensure!(b.u >= f64::EPSILON, "coincident centres in gCP response");
            let r = Jet::<1>::variable(b.u, 0).sqrt();
            let zi = p.effective_numbers[i];
            let zj = p.effective_numbers[j];
            let mut energy = Jet::constant(0.);
            if r.v <= config.cutoff && p.sigma != 0. {
                let emission = p.sigma
                    * (p.emiss[i] * inverse_sqrt_virtual(p.virtual_orbitals[j])
                        + p.emiss[j] * inverse_sqrt_virtual(p.virtual_orbitals[i]));
                let (s, ds, d2s) = slater_overlap_curvature(r.v, zi, zj, p.slater[i], p.slater[j])?;
                ensure!(
                    s.is_finite() && s > 0.,
                    "invalid gCP overlap for atom pair {i}-{j}"
                );
                let damping = if p.damp {
                    let radius = pair_vdw_radius(zi, zj)?;
                    1. - 1. / (1. + p.damping_scale * (r / radius).powf(p.damping_exponent))
                } else {
                    Jet::constant(1.)
                };
                energy = emission * damping * (-p.alpha * r.powf(p.beta)).exp()
                    / r.map(s, ds, d2s).sqrt();
            }
            if r.v <= config.short_range_cutoff {
                let term = |a: usize, b: usize, rpower: f64, zpower: f64| -> Result<Jet<1>> {
                    let exponent = p.radius_scale * pair_vdw_radius(a, b)?.powf(rpower);
                    Ok(-p.charge_scale * ((a * b) as f64).powf(zpower) * (-exponent * r).exp())
                };
                if p.short_range_bond {
                    energy = energy + term(z[i], z[j], -1., 0.5)?
                }
                if p.hf3c_base {
                    energy = energy + term(zi, zj, 0.75, 1.5)?
                }
            }
            result.pair(b, energy);
        }
    }
    Ok(result)
}
