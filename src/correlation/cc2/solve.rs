//! Ground-state CC2 DIIS and the unfolded CC2 and ADC(2) eigensolvers.
//!
//! The ground equations eliminate doubles at every T1 update. For multiple
//! roots we use the *linear*, unfolded Jacobian, not an ordinary Davidson
//! iteration on a matrix depending on an unknown eigenvalue. The action
//! stores one spin-combined doubles panel per trial vector. The left root
//! for energy derivatives follows separately from the folded adjoint.

use super::equations::{Integrals, Model};
use super::plan::dot;
use super::types::{Cc2Options, Cc2Root, Cc2Spin};
pub(super) use crate::correlation::cc_davidson::subspace;
use crate::correlation::cc_davidson::{self, Search};
use crate::numeric::linalg::{Backend, LinAlg};
use crate::solver::diis::Diis;
use anyhow::{bail, ensure, Result};
use ndarray::{Array2, ArrayView2};

/// Norm of a real vector or flattened tensor.
fn norm(x: &[f64]) -> f64 {
    dot(x, x).sqrt()
}

/// The Jacobi preconditioner uses positive occupied-virtual gaps. DIIS
/// minimizes the actual projected residual, in Eh. The amplitudes, energy
/// and residual returned to the next stage all refer to the same iterate.
pub(super) fn amplitudes(model: &mut Model, opt: &Cc2Options) -> Result<(usize, f64)> {
    let q = model.space.m();
    let gaps: Vec<_> = (0..q)
        .map(|i| model.plan.data[model.gap][i * q + i])
        .collect();
    ensure!(
        gaps.iter()
            .all(|d| d.is_finite() && *d > opt.pole_tolerance),
        "{} requires a gapped Aufbau RHF reference",
        model.theory.name()
    );
    let Some((_, omega)) = model.cluster else {
        // ADC uses the already resolved, optionally spin-scaled MP2 pairs.
        // No ground singles equations, DIIS or multipliers survive Eq. (20)
        // of Tew, Hättig and Graf, DOI 10.1039/C8CP06952B.
        ensure!(
            model.plan.data[model.energy][0].is_finite(),
            "non-finite ADC(2) ground energy"
        );
        return Ok((0, 0.));
    };
    let mut history = Diis::new(8);
    let mut last = f64::INFINITY;
    let mut t = vec![0.; q];
    for it in 1..=opt.max_iterations {
        if it > 1 {
            model.ground(&t)?;
        }
        let res = &model.plan.data[omega];
        let e = model.plan.data[model.energy][0];
        last = norm(res);
        ensure!(
            last.is_finite() && e.is_finite(),
            "non-finite CC2 amplitude residual or energy at iteration {it}"
        );
        if opt.verbosity > 1 {
            println!("  CC2 amplitudes {it:3}   E_corr {e:18.12} Eh    |Omega| {last:.3e}");
        }
        if last <= opt.tolerance {
            return Ok((it, last));
        }
        for ((a, r), d) in t.iter_mut().zip(res).zip(&gaps) {
            *a -= r / d;
        }
        history.push(t.clone(), res.clone());
        if let Some(predicted) = history.extrapolate_conditioned(0., 1e-14, true) {
            t = predicted;
        }
    }
    bail!(
        "CC2 ground-state amplitudes did not converge in {} iterations (residual {last:.3e} Eh)",
        opt.max_iterations
    )
}

/// Obtain guesses by diagonalizing the symmetric singles block at T=0
/// without the doubles correction. No assumption of symmetry is made for
/// the actual CC2 operator.
fn guesses(model: &Model, opt: &Cc2Options) -> Result<Vec<Vec<f64>>> {
    let s = model.space;
    let (o, v, k, q) = (s.o, s.v, s.k, s.m());
    let values = &model.plan.data;
    let view = |id: usize, r: usize| ArrayView2::from_shape((r, k), &values[id]).unwrap();
    let cis = if let Some(id) = model.root.and_then(|a| a.cis) {
        // ADC already recorded the undressed CIS block for this spin.
        Array2::from_shape_vec((q, q), values[id].clone())?
    } else {
        let Integrals::Factors(a, b) = model.input.integrals else {
            bail!("missing interaction factors for the CC2 initial space");
        };
        let ex = view(a.oo, o * o).dot(&view(b.vv, v * v).t());
        let mut cis = if opt.spin == Cc2Spin::Singlet {
            view(a.ov, q).dot(&view(b.ov, q).t()) * 2.
        } else {
            Array2::zeros((q, q))
        };
        for ((ia, jb), x) in cis.indexed_iter_mut() {
            *x += values[model.gap][ia * q + jb] - ex[(ia / v * o + jb / v, ia % v * v + jb % v)];
        }
        cis
    };
    let (_, coeff) = LinAlg::new(Backend::Auto)?.eigh(&cis)?;
    let mut out = vec![];
    for j in 0..q.min(opt.roots + 3) {
        let mut x = coeff.column(j).to_vec();
        x.resize(q + q * q, 0.);
        out.push(x);
    }
    Ok(out)
}
/// Solve the lowest roots reached from the singles space. Every accepted
/// pair satisfies the unprojected right equation. On a thick restart we
/// retain several extra Ritz directions near the requested cluster.
pub(super) fn spectrum(model: &mut Model, opt: &Cc2Options) -> Result<(Vec<Cc2Root>, usize)> {
    if opt.roots == 0 {
        return Ok((vec![], 0));
    }
    model.prepare_roots()?;
    let q = model.space.m();
    let gap = &model.plan.data[model.gap];
    let mut diagonal: Vec<f64> = (0..q).map(|i| gap[i * q + i]).collect();
    for i in 0..q {
        for j in 0..q {
            diagonal.push(diagonal[i] + diagonal[j]);
        }
    }
    let settings = Search {
        name: model.theory.name(),
        roots: opt.roots,
        verbosity: opt.verbosity,
        tolerance: opt.tolerance,
        max_iterations: opt.max_iterations,
        positive: opt.pole_tolerance,
    };
    let basis = guesses(model, opt)?;
    let (ritz, it) = if model.cluster.is_none() {
        cc_davidson::symmetric_spectrum(settings, &diagonal, basis, |v| model.apply(v))?
    } else {
        cc_davidson::spectrum(settings, &diagonal, basis, |v| model.apply(v))?
    };
    let mut roots = Vec::with_capacity(ritz.len());
    for (index, r) in ritz.into_iter().enumerate() {
        let a = norm(&r.vector[..q]);
        ensure!(
            a > 1e-6,
            "{} root {} has a vanishing singles projection",
            model.theory.name(),
            index + 1
        );
        roots.push(Cc2Root {
            excitation_energy: r.excitation_energy,
            residual_norm: r.residual_norm,
            singles: r.vector[..q].iter().map(|x| x / a).collect(),
        });
    }
    Ok((roots, it))
}
