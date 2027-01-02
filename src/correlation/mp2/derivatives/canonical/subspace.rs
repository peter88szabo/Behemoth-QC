//! RHF contribution to derivatives of an orbital-invariant post-SCF scalar.
//!
//! The post-SCF Lagrangian supplies the full F_oo/F_vv adjoint and
//! either a symmetric active-pair coefficient or two three-index factors.
//! Its second derivative in these variables is added by the caller in
//! the tangent callback. Unlike an orbital-energy-only model, there is
//! no division by gaps inside the active occupied or virtual spaces.
//! Only the frozen/active boundary and the usual CPHF solve remain.
//!
//! This reuses the nonvariational HF orbital Lagrangian of the MP2
//! derivative driver. There are no MP2 amplitudes or energies here.
use super::super::gradient::{contract_relaxed, Cumulant, RangeGradient};
use super::super::rijk::ReferenceFit;
use super::{
    correlated, dot, expand, one_electron_derivatives, orbital_weight, orbitals, position_response,
    products, pullback, sym, Bare, Curvature, IntegralHessianOptions, Kernel, Mat, MemoryBudget,
    Molecule, Pairs, Reference, Response, RhfOptions, Spin,
};
use crate::hamiltonian::hartree_fock::build_nuclear_repulsion_gradient;
use anyhow::{ensure, Context, Result};
use ndarray::s;

/// Interface for an energy expressed directly in two MO three-index
/// factors. No four-index AO fit or AO-pair to MO-pair map is required.
pub(crate) trait Factors {
    /// Orbital derivative with respect to the full right rotation C -> C(I+U).
    fn rotation(&self, r: &Reference) -> Mat;
    /// Accumulate explicit nuclear derivatives for fixed orbitals.
    fn contract(
        &mut self,
        mol: &Molecule,
        r: &Reference,
        g: &mut [[f64; 3]],
        h: Option<&mut Mat>,
    ) -> Result<()>;
    /// Return both total factor derivatives. Also add the fixed-multiplier
    /// mixed orbital and Coulomb metric terms to the orbital and XY weights.
    fn direction(
        &mut self,
        r: &Reference,
        x: usize,
        u: &Mat,
        weight: &mut Mat,
        h: &mut Mat,
    ) -> Result<(Mat, Mat)>;
    /// Complete terms requiring *all* displacements, e.g. a moving RI projector.
    fn finish(&mut self, h: &mut Mat);
}

/// Alternative representations of the same scalar pair contraction.
/// In the four-index case the unique orbital pairs use the full MO labels.
pub(crate) enum Interaction<'a> {
    Conventional(&'a [(usize, usize)], &'a Mat),
    Fitted(&'a mut dyn Factors),
    /// Exact parent electron-hole interaction and independent fitted
    /// perturbation. Both contribute to the SAME orbital Z-vector.
    Mixed(&'a [(usize, usize)], &'a Mat, &'a mut dyn Factors),
}

/// Extra weights of a restricted GGA hybrid. Rotation is the derivative
/// of the transition scalar with respect to the full right variation
/// C -> C(I+U). The caller handles its explicit nuclear terms and curvature.
pub(crate) struct Hybrid<'a> {
    pub ax: f64,
    pub range: Option<Separated<'a>>,
    /// A fitted determinant and its parent A/B pullback share one JK domain.
    pub fitted: Option<(&'a ReferenceFit, &'a mut dyn Factors)>,
    pub xc: &'a dyn super::Xc,
    pub rotation: &'a Mat,
}

/// Weighted exchange already used to build the unperturbed TD pencil.
/// The signed matrix is dL/dG_x on the same unique MO pairs as dL/dG.
/// Ownership of the AO tensor moves to the CPKS kernel for all solves.
pub(crate) struct Separated<'a> {
    pub kernel: super::CoulombKernel,
    pub packed: crate::molecule_integrals::PackedAoEri,
    pub adjoint: &'a Mat,
}

/// Solve the RHF Z-vector, then either contract the gradient only or
/// assemble the extended (3N+3) square Hessian. The last three coordinates
/// are homogeneous electric fields, with electronic operator +E dot r.
/// The callback sees total MO Fock and interaction tangents at each step.
/// The AO relaxed density is returned for dipoles and diagnostics.
#[allow(clippy::too_many_arguments)]
pub(crate) fn assemble(
    mol: &mut Molecule,
    r: &Reference,
    o: &RhfOptions,
    eps: &[f64],
    frozen: usize,
    density: Mat,
    interaction: Interaction<'_>,
    resident: usize,
    hessian: bool,
    mut take: impl FnMut(&Mat, &Mat, Option<&Mat>, &mut Mat) -> Result<()>,
) -> Result<(Curvature, Mat)> {
    assemble_functional(
        mol,
        r,
        o,
        eps,
        frozen,
        density,
        interaction,
        resident,
        hessian,
        None,
        |df, exact, _, fit, _, _, h| match (exact, fit) {
            (Some(dg), None) => take(df, dg, None, h),
            (None, Some((da, db))) => take(df, da, Some(db), h),
            _ => anyhow::bail!(
                "single-interaction orbital response received mixed integral tangents"
            ),
        },
    )
}

/// Differentiate the same functional with an optional semilocal GGA
/// reference. The primitive callback also receives U=C^{-1} C_x in the
/// smooth orbital gauge, including the moving frozen-core boundary.
#[allow(clippy::too_many_arguments)]
pub(crate) fn assemble_functional(
    mol: &mut Molecule,
    r: &Reference,
    o: &RhfOptions,
    eps: &[f64],
    frozen: usize,
    mut density: Mat,
    interaction: Interaction<'_>,
    resident: usize,
    hessian: bool,
    mut hybrid: Option<Hybrid<'_>>,
    mut take: impl FnMut(
        &Mat,
        Option<&Mat>,
        Option<&Mat>,
        Option<(&Mat, &Mat)>,
        Option<(&Mat, &Mat)>,
        &Mat,
        &mut Mat,
    ) -> Result<()>,
) -> Result<(Curvature, Mat)> {
    let n = r.nao();
    let nc = 3 * mol.atom.len();
    let q = nc + 3;
    let rep = o.basis_representation;
    let space = &r.spins[0];
    let occ = space.occ;
    ensure!(
        r.spins.len() == 1
            && !r.common
            && eps.len() == n
            && density.dim() == (n, n)
            && frozen < occ,
        "inconsistent dimensions of the restricted correlated orbital response"
    );
    let budget = MemoryBudget::from_megabytes(o.max_memory_mb)?;
    let (jk, mut pencil) = match hybrid.as_mut().and_then(|h| h.fitted.take()) {
        Some((jk, fit)) => (Some(jk), Some(fit)),
        None => (None, None),
    };
    let mut kernel = if let Some(jk) = jk {
        jk.kernel(r, resident, budget)?
    } else {
        Kernel::new(mol, r, o, resident, budget)?
    };
    let ax = hybrid.as_ref().map_or(1., |x| x.ax);
    let range = if jk.is_some() {
        ensure!(
            hybrid.as_ref().is_some_and(|x| x.range.is_none()),
            "conflicting integral models for CPKS"
        );
        None
    } else if let Some(sep) = hybrid.as_mut().and_then(|x| x.range.take()) {
        kernel.use_weighted_exchange(sep.packed)?;
        Some((sep.kernel, sep.adjoint))
    } else {
        kernel.set_exchange(
            mol,
            rep,
            super::CoulombKernel::Separated {
                omega: 0.,
                short_range: ax,
                long_range: ax,
            },
        )?;
        None
    };
    if let Some(x) = &hybrid {
        kernel.xc = Some(super::OrbitalKernel::Dense(x.xc.orbital(r)?));
        // F_core,active = 0 is itself a constraint. Its multiplier is
        // determined by stationarity below and replaces any bare weight
        // of this block from a parent spanning all occupied orbitals.
        density.slice_mut(s![..frozen, frozen..occ]).fill(0.);
        density.slice_mut(s![frozen..occ, ..frozen]).fill(0.);
    }
    let xc = hybrid.as_ref().map(|x| x.xc);
    let mut ops = Response { kernel, xc };
    let mut gradient = build_nuclear_repulsion_gradient(mol)?;
    let (four_center, mut fitted) = match interaction {
        Interaction::Conventional(pairs, h) => (Some((pairs, h)), None),
        Interaction::Fitted(fit) => (None, Some(fit)),
        Interaction::Mixed(pairs, h, fit) => (Some((pairs, h)), Some(fit)),
    };
    let mut j = Mat::zeros((n, n));
    let exact = if let Some((pairs, h)) = four_center {
        let m = products(space.c, pairs, None);
        let data = Pairs::new(r, &ops, &m, h, pairs)?;
        j += &pullback(r, &data.bar, space.c, pairs);
        Some((data, m))
    } else {
        None
    };
    // Both radial contractions act on the same product matrix. Only
    // the potential and its pullback change. Sum them before solving Z.
    let separated = if let Some((_, h)) = range {
        let (full, m) = exact
            .as_ref()
            .context("missing full-range parent products")?;
        let data = Pairs::with_operator(r, &ops, m, h, full.pairs, true)?;
        j += &pullback(r, &data.bar, space.c, full.pairs);
        Some(data)
    } else {
        None
    };
    if let Some(fit) = &mut fitted {
        j += &fit.rotation(r);
        if !hessian {
            fit.contract(mol, r, &mut gradient, None)?;
        }
    }
    if let Some(fit) = &mut pencil {
        j += &fit.rotation(r);
        if !hessian {
            fit.contract(mol, r, &mut gradient, None)?;
        }
    }
    if let Some(x) = &hybrid {
        ensure!(
            x.rotation.dim() == (n, n),
            "invalid extra hybrid orbital weight"
        );
        j += x.rotation;
    }
    let spins = [Spin {
        n,
        o: occ,
        nv: n - occ,
        eps: eps.to_vec(),
        frozen: (0..frozen).collect(),
        active: (frozen..occ).collect(),
        start: 0,
    }];
    let adj = orbitals::relax(r, &spins, &mut ops, &[j], vec![density])?;
    let total = space.density + &adj.d[0];
    let weighted = expand(r, 0, &adj.w[0]);
    if !hessian {
        if let Some(x) = xc {
            x.explicit(r, &adj.d, &mut gradient, None)?;
        }
        let cumulant = exact
            .as_ref()
            .map(|(data, m)| r.l.matmul_views(r.l.matmul(m, data.h).view(), m.t()));
        let exchange = range.map(|(kernel, h)| RangeGradient {
            kernel,
            cumulant: exact
                .as_ref()
                .map(|(_, m)| r.l.matmul_views(r.l.matmul(m, h).view(), m.t())),
            scratch: budget.remaining_after(ops.kernel.resident),
        });
        if let Some(jk) = jk {
            jk.gradient(
                mol,
                r,
                &adj.d[0],
                budget.remaining_after(ops.kernel.resident),
                &mut gradient,
            )?;
        }
        contract_relaxed(
            mol,
            r,
            o,
            ax,
            &total,
            &weighted,
            &adj.d,
            cumulant.map(Cumulant::Dense),
            jk.is_some(),
            exchange,
            &mut gradient,
        )?;
        return Ok((
            Curvature {
                gradient,
                matrix: Mat::zeros((0, 0)),
                cphf_residual: 0.,
                z_residual: adj.residual,
            },
            total,
        ));
    }
    let mut opts = IntegralHessianOptions::new(rep, ax);
    opts.max_memory_mb = budget.remaining_after(ops.kernel.resident) / 1048576;
    let one = one_electron_derivatives(mol, &sym(&total), &sym(&weighted), opts)?;
    let (position, dip) = position_response(mol, &total, rep)?;
    let mut matrix = Mat::zeros((q, q));
    matrix
        .slice_mut(s![..nc, ..nc])
        .assign(&(one.core + one.overlap + one.nuclear));
    matrix.slice_mut(s![..nc, nc..]).assign(&(-&dip));
    matrix.slice_mut(s![nc.., ..nc]).scaled_add(-1., &dip.t());
    let mut blocks = if let Some(jk) = jk {
        jk.hessian(
            mol,
            r,
            &adj.d[0],
            rep,
            exact.as_ref().map(|(data, m)| (m, data.h)),
            budget,
            ops.kernel.resident,
        )?
    } else {
        correlated::contract_exchange(
            mol,
            rep,
            [space.density],
            [&adj.d[0]],
            ax,
            range.map(|(kernel, _)| kernel),
            exact.as_ref().map(|(data, m)| (m, data.h)),
            separated
                .as_ref()
                .zip(exact.as_ref())
                .map(|(data, (_, m))| (m, data.h)),
            &r.l,
            budget,
            ops.kernel.resident,
        )?
    };
    matrix
        .slice_mut(s![..nc, ..nc])
        .scaled_add(1., &blocks.hessian);
    // The reference JK derivative is 1/2 P:G_X[P]. Its adjoint correction
    // D:G_X[P] is linear in D. No D:G_X[D] is present.
    let two = space.density * 0.5 + &adj.d[0];
    for (x, v) in gradient.iter_mut().flatten().enumerate() {
        *v += dot(&total, &one.core_first[x]) - dot(&weighted, &one.overlap_first[x])
            + dot(&two, &blocks.first[0][x]);
    }
    let mut bare = Bare {
        overlap: one.overlap_first,
        fock: blocks.first,
        kd: blocks.correction,
    };
    let cubic = if let Some(x) = xc {
        let mut semi = Mat::zeros((nc, nc));
        let cubic = x.explicit(
            r,
            &adj.d,
            &mut gradient,
            Some(orbitals::XcHessian {
                h: &mut semi,
                fock: &mut bare.fock,
                kd: &mut bare.kd,
            }),
        )?;
        matrix.slice_mut(s![..nc, ..nc]).scaled_add(1., &semi);
        cubic
    } else {
        None
    };
    for (v, hx) in bare.fock[0].iter_mut().zip(&one.core_first) {
        *v += hx;
    }
    bare.fock[0].extend(position);
    bare.kd[0].extend((0..3).map(|_| Mat::zeros((n, n))));
    bare.overlap.extend((0..3).map(|_| Mat::zeros((n, n))));
    let (motions, _, cphf_residual) = orbitals::displacements(r, &spins, &mut ops, &bare)?;
    if let Some(third) = cubic {
        third.add(
            &motions.iter().map(|m| m.p.as_slice()).collect::<Vec<_>>(),
            &mut matrix,
        )?;
    }
    // The Z-vector and CPKS equations used only the central rotation
    // weights. Their solutions now determine every orbital tangent.
    // Sweep the fitted parent and the perturbative fit separately, so
    // neither their nuclear jets nor their residual histories coexist.
    // Exact MO derivatives still need the packed orbital operator.
    let exact_ops = exact.as_ref().map(|_| ops);
    let mut weights: Vec<_> = motions
        .iter()
        .enumerate()
        .map(|(x, motion)| orbital_weight(r, &adj, &bare, x, motion, 0))
        .collect();
    drop(bare);
    let mut explicit_fit = Mat::zeros((nc, nc));
    let mut actions = Vec::new();
    if let Some(parent) = pencil {
        parent.contract(mol, r, &mut gradient, Some(&mut explicit_fit))?;
        for (x, motion) in motions.iter().enumerate() {
            actions.push(parent.direction(r, x, &motion.u[0], &mut weights[x], &mut matrix)?);
        }
        parent.finish(&mut matrix);
    }
    let mut actions = actions.into_iter();
    if let Some(fit) = &mut fitted {
        fit.contract(mol, r, &mut gradient, Some(&mut explicit_fit))?;
    }
    matrix
        .slice_mut(s![..nc, ..nc])
        .scaled_add(1., &explicit_fit);
    for (x, motion) in motions.iter().enumerate() {
        let u = &motion.u[0];
        let weight = &mut weights[x];
        let (dv, dk) = if let Some((data, m)) = &exact {
            let ops = exact_ops
                .as_ref()
                .context("missing exact orbital operator")?;
            let dc = r.l.matmul(space.c, u);
            let dm = products(space.c, data.pairs, Some(&dc));
            // Field perturbations have only moving-orbital ERI terms.
            let mut direction =
                |p: &Pairs, rows: &mut Option<correlated::PairMotion>| -> Result<Mat> {
                    let gx = if x < nc {
                        rows.as_mut()
                            .context("missing correlated ERI derivatives")?
                            .take_direction(&r.l, x)
                    } else {
                        Mat::zeros(m.dim())
                    };
                    let (dv, fixed) = p.direction(r, ops, m, &dm, &dc, gx, weight)?;
                    if x < nc {
                        gradient[x / 3][x % 3] += fixed;
                    }
                    Ok(dv)
                };
            let dv = direction(data, &mut blocks.pairs)?;
            let dk = separated
                .as_ref()
                .map(|p| direction(p, &mut blocks.exchange_pairs))
                .transpose()?;
            (Some(dv), dk)
        } else {
            (None, None)
        };
        let legs = fitted
            .as_mut()
            .map(|fit| fit.direction(r, x, u, weight, &mut matrix))
            .transpose()?;
        let ab = actions.next();
        take(
            &motion.fmo[0],
            dv.as_ref(),
            dk.as_ref(),
            legs.as_ref().map(|(a, b)| (a, b)),
            ab.as_ref().map(|(a, b)| (a, b)),
            u,
            &mut matrix,
        )?;
    }
    if let Some(fit) = fitted {
        fit.finish(&mut matrix);
    }
    for (x, a) in weights.iter().enumerate() {
        for (y, b) in motions.iter().enumerate() {
            let v = dot(a, &b.u[0]);
            matrix[(x, y)] += v;
            matrix[(y, x)] += v;
        }
    }
    Ok((
        Curvature {
            gradient,
            matrix,
            cphf_residual,
            z_residual: adj.residual,
        },
        total,
    ))
}
