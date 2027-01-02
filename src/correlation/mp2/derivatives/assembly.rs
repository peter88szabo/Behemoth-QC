//! Analytical nuclear and mixed-field Hessian of the PT2 Lagrangian.
//!
//! In the real AO basis P=w C_o C_o^t, D=C R C^t and W is the full
//! orthogonality multiplier. At fixed doubles amplitudes and multipliers
//! the scalar being differentiated is
//!
//!   E_ref(P) + D:F(P) + H:(M^t g M) - W:(C^t S C-I).
//!
//! Its explicit second derivatives are contracted in the AO basis. The
//! remaining first-order MO variations enter a symmetric quadratic form.
//! See Helgaker, Jørgensen and Handy (1989), doi:10.1007/BF00532006,
//! and Stanton, Gauss & Bartlett (1992), doi:10.1016/0009-2614(92)86135-5.
//! No second-order orbital coefficients are constructed.

use super::{
    amplitudes::Doubles,
    apply_pairs, dot,
    orbitals::{self, Bare, Motion, Response},
    pairs, sym, Mat, Model, Pt2Hessian, Reference, RhfOptions, State,
};
use crate::integrals::hessian::{
    correlated, one_electron_derivatives, position_response, IntegralHessianOptions,
};
use crate::molecule::Molecule;
use anyhow::{ensure, Result};
use ndarray::s;

/// Group the mixed metric and Fock terms by a single perturbation X.
/// The contribution for XY is L_X:U_Y + L_Y:U_X. In MO coordinates,
/// F_X is the AO Fock derivative including K[P_X] projected with the
/// unperturbed orbitals. It excludes the external coefficient changes.
/// The quadratic C_X R C_Y^t and C_X W C_Y^t contractions occur once in
/// each order. The factors 2 and w below follow from the two AO legs
/// and the restricted spin sum. Purely local third XC derivatives, if
/// present, are added separately to the fixed-density grid contraction.
pub(super) fn orbital_weight(
    r: &Reference,
    adj: &orbitals::Adjoint,
    bare: &Bare,
    x: usize,
    motion: &Motion,
    k: usize,
) -> Mat {
    let space = &r.spins[k];
    let o = space.occ;
    let u = &motion.u[k];
    let w = &adj.w[k];
    let f = &space.fock;
    let sx = orbitals::project(r, k, &bare.overlap[x]);
    let fx = orbitals::project(r, k, &motion.f[k]);
    let mut left = r.l.matmul(f, u);
    left.scaled_add(2., &fx);
    let mut result = r.l.matmul(&left, &adj.rmo[k]);
    if o > 0 {
        let mut occ =
            r.l.matmul_views((f + &adj.kd[k]).view(), u.slice(s![.., ..o]));
        let driving = &bare.fock[k][x] + &(&bare.kd[k][x] * 2.);
        occ += &space.project(&r.l, &driving);
        occ += &fx.slice(s![.., ..o]);
        result.slice_mut(s![.., ..o]).scaled_add(r.weight(), &occ);
    }
    result -= &r.l.matmul(&(u + &(sx * 2.)), w);
    result
}

/// Add response curvature to the fixed-orbital terms. At any time only
/// the current direction needs a set of first-order pair potentials.
/// The smaller orbital and doubles weights are kept for the XY products.
fn relax(
    r: &Reference,
    model: &Model,
    state: &State,
    ops: &Response,
    bare: &Bare,
    motions: &[Motion],
    interaction: Option<&correlated::PairMotion>,
    mut fitted: Option<super::fit::Motion>,
    out: &mut Mat,
) -> Result<()> {
    let nc = out.nrows() - 3;
    let mut history = Vec::new();
    let mut weights: Vec<Vec<Mat>> = Vec::new();
    for (x, motion) in motions.iter().enumerate() {
        let mut weight: Vec<_> = (0..r.spins.len())
            .map(|k| orbital_weight(r, &state.adj, bare, x, motion, k))
            .collect();
        if !state.doubles.t.is_empty() {
            let dx: Vec<_> = r
                .spins
                .iter()
                .zip(&motion.u)
                .map(|(s, u)| r.l.matmul(s.c, u))
                .collect();
            let (dg, extra) = match (&state.fit, fitted.as_mut(), interaction) {
                (Some(fit), Some(aux), None) => fit.motion(r, state, aux, x, &dx)?,
                (None, None, Some(exact)) => {
                    let p = state
                        .panels
                        .as_ref()
                        .ok_or_else(|| anyhow::anyhow!("missing conventional pair panels"))?;
                    let mx = pairs::products(r, &state.spins, Some(&dx));
                    let vx = apply_pairs(r, ops, None, &mx)?;
                    let gx = if x < nc {
                        exact.direction(&r.l, x)
                    } else {
                        Mat::zeros(p.m.dim())
                    };
                    pairs::motion(
                        r,
                        &state.spins,
                        &p.m,
                        &p.potential,
                        &state.doubles.h,
                        &p.pair_gradient,
                        &dx,
                        &mx,
                        &vx,
                        gx,
                    )
                }
                _ => anyhow::bail!("missing or inconsistent PT2 interaction derivatives"),
            };
            for (w, v) in weight.iter_mut().zip(extra) {
                *w += &v;
            }
            let b = state.doubles.driving(r, &state.spins, &motion.fmo, dg);
            for (y, val) in Doubles::relax(&state.spins, model, b, &mut history, x < nc)
                .into_iter()
                .enumerate()
            {
                out[(x, y)] += val;
                if x != y {
                    out[(y, x)] += val;
                }
            }
        }
        weights.push(weight);
    }
    for (x, w) in weights.iter().enumerate() {
        for (y, m) in motions.iter().enumerate() {
            let val = w.iter().zip(&m.u).map(|(a, b)| dot(a, b)).sum::<f64>();
            out[(x, y)] += val;
            out[(y, x)] += val;
        }
    }
    Ok(())
}

/// Evaluate the total force constants in hartree/bohr² and the correlated
/// dipole derivatives. With H_ext=+E dot r for electrons the mixed energy
/// derivative is minus the dipole Jacobian, including the ionic charges.
pub(super) fn compute(
    mol: &mut Molecule,
    r: &Reference,
    o: &RhfOptions,
    model: &Model,
    state: &State,
    ops: &mut Response,
) -> Result<Pt2Hessian> {
    let nc = mol.atom.len() * 3;
    let n = r.nao();
    let rep = o.basis_representation;
    let mut opts = IntegralHessianOptions::new(rep, model.ax);
    opts.max_memory_mb = ops.kernel.budget.remaining_after(ops.kernel.resident) / 1048576;
    let one = one_electron_derivatives(mol, &state.total, &state.weighted, opts)?;
    let (position, dip) = position_response(mol, &state.total, rep)?;
    let mut matrix = Mat::zeros((nc + 3, nc + 3));
    matrix
        .slice_mut(s![..nc, ..nc])
        .assign(&(one.core + one.overlap + one.nuclear));
    matrix.slice_mut(s![..nc, nc..]).assign(&(-&dip));
    matrix.slice_mut(s![nc.., ..nc]).scaled_add(-1., &dip.t());
    let projection = state
        .panels
        .as_ref()
        .filter(|p| state.fit.is_none() && !p.m.is_empty())
        .map(|p| (&p.m, &state.doubles.h));
    let budget = ops.kernel.budget;
    let resident = ops.kernel.resident;
    let d = &state.adj.d;
    let blocks = if let Some(jk) = &state.jk {
        // Only the JK derivative scratch is live here. Its own residual
        // history is destroyed before fit.derivatives() and relax() build
        // the correlation histories. Do not count those twice. Keep the
        // original reservation for the remainder of the response, and
        // for the conventional case where AO pair derivatives can live on.
        let during_jk = if let Some(fit) = &state.fit {
            let later = 8 * super::later_hessian_elements(
                nc as u128,
                state.doubles.t.nrows() as u128,
                Some(&fit.aux),
            );
            let bytes = usize::try_from(later)
                .map_err(|_| anyhow::anyhow!("PT2 response history size overflow"))?;
            resident
                .checked_sub(bytes)
                .ok_or_else(|| anyhow::anyhow!("inconsistent PT2 response reservation"))?
        } else {
            resident
        };
        jk.hessian(mol, r, d, rep, projection, budget, during_jk)?
    } else if r.spins.len() == 1 {
        correlated::contract_exchange(
            mol,
            rep,
            [r.spins[0].density],
            [&d[0]],
            model.ax,
            model.range,
            projection,
            None,
            &r.l,
            budget,
            resident,
        )?
    } else {
        correlated::contract_exchange(
            mol,
            rep,
            [r.spins[0].density, r.spins[1].density],
            [&d[0], &d[1]],
            model.ax,
            model.range,
            projection,
            None,
            &r.l,
            budget,
            resident,
        )?
    };
    let mut explicit = blocks.hessian;
    let fitted = if let Some(fit) = &state.fit {
        fit.derivatives(
            mol,
            r,
            state,
            &mut vec![[0.; 3]; mol.atom.len()],
            Some(&mut explicit),
        )?
    } else {
        None
    };
    let mut bare = Bare {
        overlap: one.overlap_first,
        fock: blocks.first,
        kd: blocks.correction,
    };
    let cubic = if let Some(xc) = &model.xc {
        let targets = orbitals::XcHessian {
            h: &mut explicit,
            fock: &mut bare.fock,
            kd: &mut bare.kd,
        };
        xc.explicit(r, d, &mut vec![[0.; 3]; mol.atom.len()], Some(targets))?
    } else {
        None
    };
    matrix.slice_mut(s![..nc, ..nc]).scaled_add(1., &explicit);
    for k in 0..r.spins.len() {
        for (fx, hx) in bare.fock[k].iter_mut().zip(&one.core_first) {
            *fx += hx;
        }
        bare.fock[k].extend(position.iter().cloned());
        bare.kd[k].extend((0..3).map(|_| Mat::zeros((n, n))));
    }
    bare.overlap.extend((0..3).map(|_| Mat::zeros((n, n))));
    let (motions, solver, maximum_residual) = orbitals::displacements(r, &state.spins, ops, &bare)?;
    if let Some(third) = cubic {
        third.add(
            &motions.iter().map(|m| m.p.as_slice()).collect::<Vec<_>>(),
            &mut matrix,
        )?;
    }
    relax(
        r,
        model,
        state,
        ops,
        &bare,
        &motions,
        blocks.pairs.as_ref(),
        fitted,
        &mut matrix,
    )?;
    ensure!(
        matrix.iter().all(|v| v.is_finite()),
        "non-finite analytical PT2 Hessian or dipole response"
    );
    let maximum_asymmetry = (&matrix - &matrix.t())
        .iter()
        .map(|x| x.abs())
        .fold(0., f64::max);
    ensure!(
        maximum_asymmetry < 1e-7,
        "inconsistent analytical PT2 Hessian symmetry ({maximum_asymmetry:.3e})"
    );
    let matrix = sym(&matrix);
    let hessian = matrix.slice(s![..nc, ..nc]).to_owned();
    let dipole_derivatives = -matrix.slice(s![..nc, nc..]).to_owned();
    let mut translation_residual = 0.0_f64;
    for row in hessian.rows() {
        for axis in 0..3 {
            translation_residual =
                translation_residual.max(row.iter().skip(axis).step_by(3).sum::<f64>().abs());
        }
    }
    Ok(Pt2Hessian {
        energy: state.energy,
        hessian,
        dipole_derivatives,
        rotations: r.nrot,
        solver,
        maximum_residual,
        z_residual: state.adj.residual,
        translation_residual,
        maximum_asymmetry,
    })
}
