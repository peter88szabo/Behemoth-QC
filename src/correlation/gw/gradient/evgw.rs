//! The fixed point of eigenvalue-self-consistent GW, prepared for the
//! reverse pass of [`super::spectral_adjoint::SpectralG0W0Forward::full_adjoint`].
//!
//! The production iteration ([`super::super::evgw::restricted_evgw`]) finds
//! `E*`; one more evaluation at `E*` (poles at `E*`, screening at `E*` or at
//! the reference for evGW0, Newton seeded from `E*` so it stays on the same
//! solution) supplies everything the adjoint needs.

use std::ops::Range;

use anyhow::{bail, ensure, Result};

use super::super::evgw::{restricted_evgw, EvGwOptions};
use super::super::g0w0::{ExchangeCorrelationShift, G0W0Options};
use super::super::integrals::GwIntegrals;
use super::super::orbital_windows::GwOrbitalWindows;
use super::super::reference::GwReference;
use super::spectral_adjoint::{
    spectral_g0w0_forward, spectral_gw_forward, GwEnergies, SelfConsistency, SpectralG0W0Forward,
};

/// One-shot or self-consistent GW forward, ready for the reverse pass.
#[allow(clippy::too_many_arguments)]
pub(crate) fn gw_forward(
    integrals: &dyn GwIntegrals,
    reference: &GwReference,
    windows: &GwOrbitalWindows,
    static_shift: &[f64],
    kohn_sham_exchange: Option<f64>,
    g0w0: &G0W0Options,
    self_consistency: Option<&EvGwOptions>,
    scissor: Option<&Range<usize>>,
) -> Result<SpectralG0W0Forward> {
    let base = &reference.orbital_energies[0];
    if let Some(solved) = scissor {
        let green = windows.green();
        let homo = green.active_occupied().end - 1;
        let lumo = green.active_virtual().start;
        ensure!(
            solved.contains(&homo) && solved.contains(&lumo),
            "the solved quasiparticle window must contain the HOMO and the LUMO"
        );
    }
    let Some(evgw) = self_consistency else {
        let mut forward = spectral_g0w0_forward(
            integrals,
            base,
            windows,
            static_shift,
            &g0w0.screening,
            g0w0.broadening,
            g0w0.regularisation,
            &g0w0.quasiparticle,
            kohn_sham_exchange,
        )?;
        forward.scissor = scissor.cloned();
        return Ok(forward);
    };
    if let Some(solved) = scissor {
        return scissored_evgw(
            integrals,
            base,
            windows,
            static_shift,
            kohn_sham_exchange,
            g0w0,
            evgw,
            solved,
        );
    }
    let shift = match kohn_sham_exchange {
        Some(_) => ExchangeCorrelationShift::PerOrbital(static_shift.to_vec()),
        None => ExchangeCorrelationShift::NotNeeded,
    };
    let converged = restricted_evgw(integrals, reference, windows, &shift, g0w0, evgw)?;
    ensure!(
        converged.converged,
        "evGW did not converge in {} cycles; its gradient is undefined",
        converged.iterations
    );
    if converged.history.last().map_or(0, |cycle| cycle.satellites) > 0 {
        bail!(
            "evGW converged only with the satellite scissor engaged; the scissor is a \
             discontinuous map and has no analytic gradient"
        );
    }
    let fixed_point = converged.g0w0.quasiparticle.energies;
    let window = windows.green().active_orbitals();
    let mut current = base.clone();
    for (local, energy) in fixed_point.iter().enumerate() {
        current[window.start + local] = *energy;
    }
    let screening = if evgw.frozen_screening { base.clone() } else { current.clone() };
    let mut forward = spectral_gw_forward(
        integrals,
        GwEnergies {
            base,
            poles: &current,
            screening: &screening,
        },
        windows,
        static_shift,
        &g0w0.screening,
        g0w0.broadening,
        g0w0.regularisation,
        &g0w0.quasiparticle,
        kohn_sham_exchange,
        Some(&fixed_point),
    )?;
    let drift = forward
        .quasiparticle
        .energies
        .iter()
        .zip(&fixed_point)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max);
    ensure!(
        drift <= 10.0 * evgw.convergence + 1.0e-10,
        "re-evaluating evGW at its fixed point moved a quasiparticle energy by {drift:.3e} Eh; \
         tighten the evGW convergence"
    );
    forward.self_consistency = Some(SelfConsistency {
        frozen_screening: evgw.frozen_screening,
    });
    Ok(forward)
}

/// evGW whose map applies the frontier scissor: `E* = S(G(E*))`.
///
/// Poles (and, unless `W` is frozen, screening gaps) of the Green's window sit
/// at `E`; one quasiparticle solve, seeded from the previous roots, gives `Q`;
/// `S` keeps the roots of `solved` and shifts every other window orbital with
/// the HOMO or LUMO correction. Pulay DIIS on `E`.
#[allow(clippy::too_many_arguments)]
fn scissored_evgw(
    integrals: &dyn GwIntegrals,
    base: &[f64],
    windows: &GwOrbitalWindows,
    static_shift: &[f64],
    kohn_sham_exchange: Option<f64>,
    g0w0: &G0W0Options,
    evgw: &EvGwOptions,
    solved: &Range<usize>,
) -> Result<SpectralG0W0Forward> {
    let window = windows.green().active_orbitals();
    let evaluate = |energies: &[f64], roots: Option<&[f64]>| -> Result<SpectralG0W0Forward> {
        let mut current = base.to_vec();
        current[window.clone()].copy_from_slice(energies);
        let screening = if evgw.frozen_screening { base.to_vec() } else { current.clone() };
        let mut forward = spectral_gw_forward(
            integrals,
            GwEnergies { base, poles: &current, screening: &screening },
            windows,
            static_shift,
            &g0w0.screening,
            g0w0.broadening,
            g0w0.regularisation,
            &g0w0.quasiparticle,
            kohn_sham_exchange,
            roots,
        )?;
        forward.scissor = Some(solved.clone());
        Ok(forward)
    };
    let mut energies = base[window.clone()].to_vec();
    let mut roots: Option<Vec<f64>> = None;
    let mut history: Vec<(Vec<f64>, Vec<f64>)> = Vec::new();
    let mut converged = false;
    for _ in 0..evgw.max_iterations {
        let forward = evaluate(&energies, roots.as_deref())?;
        let mapped = forward.energies();
        let residual: Vec<f64> = mapped.iter().zip(&energies).map(|(a, b)| a - b).collect();
        let change = residual.iter().fold(0.0_f64, |m, r| m.max(r.abs()));
        roots = Some(forward.quasiparticle.energies.clone());
        if change < evgw.convergence {
            energies = mapped;
            converged = true;
            break;
        }
        history.push((mapped.clone(), residual));
        if history.len() > evgw.diis_vectors.max(1) {
            history.remove(0);
        }
        energies = if evgw.diis_vectors >= 2 && history.len() >= 2 {
            diis(&history).unwrap_or(mapped)
        } else {
            mapped
        };
    }
    ensure!(
        converged,
        "the scissored evGW did not converge in {} cycles; its gradient is undefined",
        evgw.max_iterations
    );
    let mut forward = evaluate(&energies, roots.as_deref())?;
    let drift = forward
        .energies()
        .iter()
        .zip(&energies)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max);
    ensure!(
        drift <= 10.0 * evgw.convergence + 1.0e-10,
        "re-evaluating the scissored evGW at its fixed point moved an energy by {drift:.3e} Eh"
    );
    forward.self_consistency = Some(SelfConsistency { frozen_screening: evgw.frozen_screening });
    Ok(forward)
}

/// Pulay extrapolation of `(value, residual)` pairs; `None` if singular.
fn diis(history: &[(Vec<f64>, Vec<f64>)]) -> Option<Vec<f64>> {
    let n = history.len();
    let mut matrix = ndarray::Array2::<f64>::zeros((n + 1, n + 1));
    for i in 0..n {
        for j in 0..n {
            matrix[(i, j)] = history[i].1.iter().zip(&history[j].1).map(|(a, b)| a * b).sum();
        }
        matrix[(i, n)] = -1.0;
        matrix[(n, i)] = -1.0;
    }
    let mut rhs = ndarray::Array1::<f64>::zeros(n + 1);
    rhs[n] = -1.0;
    let coefficients = crate::numeric::linalg::solve_linear_system_array2(&matrix, &rhs).ok()?;
    let length = history[0].0.len();
    let mut out = vec![0.0; length];
    for (i, (value, _)) in history.iter().enumerate() {
        for k in 0..length {
            out[k] += coefficients[i] * value[k];
        }
    }
    out.iter().all(|x| x.is_finite()).then_some(out)
}
