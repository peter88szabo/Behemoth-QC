//! Tier bases: confined atomic valence plus hydrogenic additions.
//!
//! A minimal set of occupied confined atomic orbitals cannot describe
//! polarization, and no amount of confinement tuning fixes that. The standard
//! remedy in numeric-atom-centered-orbital codes is to append functions chosen
//! from a pool of confined *hydrogenic* solutions, selected once per element
//! and grouped into tiers.
//!
//! A hydrogenic addition labelled `(n, l, z)` is the `(n, l)` eigenstate of
//!
//! ```text
//! v(r) = -z/r + v_conf(r),
//! ```
//!
//! i.e. a hydrogen-like problem with effective nuclear charge `z`, solved in
//! the same confining potential as the rest of the basis. It therefore reuses
//! the existing radial eigensolver directly; `z` is a shape parameter, not a
//! physical charge, and is what the tier tables tabulate.
//!
//! Each addition is orthogonalized against the already-accepted functions of
//! the same angular momentum on the same atom, and rejected if almost nothing
//! survives -- otherwise a near-duplicate would make the molecular overlap
//! matrix ill-conditioned for no gain.
//!
//! # References
//!
//! * V. Blum, R. Gehrke, F. Hanke, P. Havu, V. Havu, X. Ren, K. Reuter,
//!   M. Scheffler, *Ab initio molecular simulations with numeric atom-centered
//!   orbitals*, Comput. Phys. Commun. **180**, 2175 (2009). Defines the tier
//!   construction and the `hydro n l z` / `ionic n l` function pool.
//! * J. Junquera, Ó. Paz, D. Sánchez-Portal, E. Artacho, Phys. Rev. B **64**,
//!   235111 (2001), for the confining-potential strategy.
//!
//! Numerical parameters (which `(n, l, z)` to include per element) are read at
//! run time from a user-supplied species file and are deliberately not vendored
//! into this repository.

use std::sync::Arc;

use anyhow::{bail, Context, Result};

use super::super::basis::{NaoShell, SpeciesBasis};
use super::atomic_scf::{aufbau_configuration, solve_atom, AtomicScfOptions};
use super::minimal_basis::{push_shell, GeneratedBasis, GeneratedShell, GenerationOptions};
use super::radial_schrodinger::{logarithmic_mesh, solve_bound_state};

/// One hydrogenic addition, as tier tables specify it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HydrogenicShell {
    pub principal: usize,
    pub angular_momentum: usize,
    /// Effective nuclear charge; a shape parameter, not a physical charge.
    pub effective_charge: f64,
}

/// Smallest surviving norm for an addition to be kept.
///
/// Applied to the squared norm remaining after orthogonalization against the
/// accepted functions of the same angular momentum, which is the same criterion
/// the auxiliary construction uses.
pub const DEFAULT_ORTHOGONALIZATION_FLOOR: f64 = 1.0e-4;

/// Builds a tier basis: every occupied confined shell plus the additions.
pub fn tier_species_basis(
    atomic_number: u32,
    options: &GenerationOptions,
    additions: &[HydrogenicShell],
) -> Result<GeneratedBasis> {
    options.confinement.validate()?;
    let cutoff = options
        .confinement
        .cutoff_radius()
        .context("a tier basis needs a confinement cutoff to bound the radial support")?;
    let radii = logarithmic_mesh(options.first_radius, cutoff, options.mesh_points)?;
    let step = (radii[1] / radii[0]).ln();

    let occupations = aufbau_configuration(atomic_number)?;
    let scf_options = AtomicScfOptions {
        confinement: options.confinement,
        ..options.scf.clone()
    };
    let solution = solve_atom(atomic_number, &radii, &occupations, &scf_options)
        .with_context(|| format!("confined atomic SCF for Z={atomic_number}"))?;

    let mut shells: Vec<GeneratedShell> = Vec::new();
    let mut nao_shells: Vec<NaoShell> = Vec::new();
    // Accepted reduced radial functions, kept per angular momentum so an
    // addition can be orthogonalized against its own channel only.
    let mut accepted: Vec<(usize, Vec<f64>)> = Vec::new();

    for (index, occupation) in occupations.iter().enumerate() {
        let u = &solution.radial_functions[index];
        accepted.push((occupation.angular_momentum, u.clone()));
        push_shell(
            &radii,
            step,
            cutoff,
            occupation.principal,
            occupation.angular_momentum,
            solution.eigenvalues[index],
            occupation.electrons,
            u,
            &mut shells,
            &mut nao_shells,
        )?;
    }

    let confinement = options.confinement.sample(&radii);
    for addition in additions {
        if addition.principal <= addition.angular_momentum {
            bail!(
                "hydrogenic shell {}{} is impossible: n must exceed l",
                addition.principal,
                addition.angular_momentum
            );
        }
        if !(addition.effective_charge > 0.0) {
            bail!("hydrogenic effective charge must be positive");
        }

        // v(r) = -z/r + v_conf(r): a hydrogen-like problem in the same wall.
        let potential: Vec<f64> = radii
            .iter()
            .zip(&confinement)
            .map(|(&r, &wall)| -addition.effective_charge / r + wall)
            .collect();
        let active = radii.iter().take_while(|&&r| r < cutoff).count();
        let state = solve_bound_state(
            &radii[..active],
            &potential[..active],
            addition.angular_momentum,
            addition.principal - addition.angular_momentum - 1,
            &options.scf.solver,
        )
        .with_context(|| {
            format!(
                "hydrogenic shell {}{} with z={} for Z={atomic_number}",
                addition.principal, addition.angular_momentum, addition.effective_charge
            )
        })?;

        let mut u = state.u;
        u.resize(radii.len(), 0.0);

        // On-site orthogonalization within this angular momentum.
        let mut residual = u.clone();
        for (l, previous) in accepted
            .iter()
            .filter(|(l, _)| *l == addition.angular_momentum)
        {
            debug_assert_eq!(*l, addition.angular_momentum);
            let overlap = radial_overlap(&radii, &residual, previous);
            let self_overlap = radial_overlap(&radii, previous, previous);
            if self_overlap <= 0.0 {
                continue;
            }
            let factor = overlap / self_overlap;
            for (value, &subtract) in residual.iter_mut().zip(previous.iter()) {
                *value -= factor * subtract;
            }
        }
        let surviving = radial_overlap(&radii, &residual, &residual);
        let original = radial_overlap(&radii, &u, &u);
        if original <= 0.0 || surviving / original < DEFAULT_ORTHOGONALIZATION_FLOOR {
            // Essentially a duplicate of what the basis already spans; keeping
            // it would only degrade the overlap matrix's conditioning.
            continue;
        }
        let scale = surviving.sqrt();
        for value in residual.iter_mut() {
            *value /= scale;
        }

        accepted.push((addition.angular_momentum, residual.clone()));
        push_shell(
            &radii,
            step,
            cutoff,
            addition.principal,
            addition.angular_momentum,
            state.energy,
            0.0,
            &residual,
            &mut shells,
            &mut nao_shells,
        )?;
    }

    let basis = Arc::new(SpeciesBasis::new(
        atomic_number,
        format!("BNAO-tier-Z{atomic_number}"),
        nao_shells,
    )?);
    Ok(GeneratedBasis {
        basis,
        shells,
        converged: solution.converged,
        cutoff_radius: cutoff,
    })
}

/// `int u_a(r) u_b(r) dr` on a logarithmic mesh.
///
/// The reduced radial functions already carry the `r` Jacobian, so the overlap
/// of two of them is a plain integral of their product.
fn radial_overlap(radii: &[f64], left: &[f64], right: &[f64]) -> f64 {
    let mut total = 0.0;
    for index in 1..radii.len() {
        let width = radii[index] - radii[index - 1];
        let lower = left[index - 1] * right[index - 1];
        let upper = left[index] * right[index];
        total += 0.5 * (lower + upper) * width;
    }
    total
}
