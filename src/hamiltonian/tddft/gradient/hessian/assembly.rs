//! Assemble the Hartree/bohr² Cartesian and mixed electric response of
//! E_KS + omega from the stationary Lagrangian. Its four density arguments
//! D, P, Q, R and their physical sign conventions are described in the
//! companion derivation. No displaced SCFs or finite differences enter.

use super::frame::{ao, cpks, curvature, dot, mo, transition, transport, Frame};
use super::*;
use crate::integrals::hessian::{
    one_electron_derivatives, position_response, IntegralHessianOptions,
};

/// Stationary quantities from the gradient. Keep the two spin blocks
/// separate through every XC, exchange and orbital response contraction.
pub(super) struct State<'a, G, const S: usize> {
    gradient: G,
    p: [&'a Mat; S],
    plus: [&'a Mat; S],
    minus: [&'a Mat; S],
    omega: f64,
    first: Vec<f64>,
    /// None for ordinary derivatives, Some(static Raman requested) for spectra.
    pub(super) optics: Option<bool>,
}

/// Extract the independent Hellmann-Feynman check from either spin
/// convention. Electric fields have the opposite sign to dipoles.
macro_rules! state_data {
    ($gradient:ty,$spins:literal) => {
        impl<'a> State<'a, $gradient, $spins> {
            pub(super) fn new(
                gradient: $gradient,
                p: [&'a Mat; $spins],
                plus: [&'a Mat; $spins],
                minus: [&'a Mat; $spins],
            ) -> Self {
                let omega = gradient.excitation_energy;
                let first = gradient
                    .excitation
                    .iter()
                    .flatten()
                    .copied()
                    .chain(gradient.dipole.difference.iter().map(|x| -*x))
                    .collect();
                Self {
                    gradient,
                    p,
                    plus,
                    minus,
                    omega,
                    optics: None,
                    first,
                }
            }
        }
    };
}
state_data!(RestrictedExcitedStateGradientResult, 1);
state_data!(RestrictedExcitedStateGradientResult, 2);
state_data!(UnrestrictedExcitedStateGradientResult, 2);

/// Use the actual exchange radial kernel of the SCF solution.
pub(super) fn integral_options(
    rep: crate::hamiltonian::hartree_fock::RhfBasisRepresentation,
    ax: f64,
    range: Option<crate::integrals::range_separated::CoulombKernel>,
) -> IntegralHessianOptions {
    let mut opts = IntegralHessianOptions::new(rep, ax);
    if let Some(kernel) = range {
        opts.exchange = kernel;
    }
    opts
}

/// Differentiate the fixed-AO Lagrangian first, then relax the SCF
/// occupied subspace and the normalized excited state. Electric fields
/// use h_E = +r, so the state dipole Jacobian is minus the mixed block.
pub(super) fn assemble<G, const S: usize>(
    mol: &Molecule,
    overlap: &Mat,
    root: State<'_, G, S>,
    r: &Reference,
    op: &Operators<'_>,
    mut opts: IntegralHessianOptions,
    coupled: bool,
    budget: MemoryBudget,
    with_ir: bool,
) -> Result<StateHessianResult<G>> {
    let mut timings = RestrictedExcitedStateHessianTimings::default();
    let mut phase = Instant::now();
    let nc = mol.atom.len() * 3;
    let q = if with_ir { nc + 3 } else { nc };
    let n = r.nao();
    let rep = opts.representation;
    ensure!(
        r.spins.len() == S && (S == 1 || S == 2) && !r.common,
        "unexpected orbital response space"
    );
    let packed = if r.packed.is_some() {
        packed_eri_bytes(n).context("packed state ERI size overflow")?
    } else {
        0
    };
    let resident = r
        .retained_bytes
        .checked_add(packed)
        .context("state Hessian memory overflow")?;
    opts.max_memory_mb = budget.remaining_after(resident) / 1048576;
    ensure!(
        opts.max_memory_mb > 0,
        "no memory remains for state derivative integrals"
    );
    // Q and R are normalized such that 1/2 sum_s Q_s : K_s(Q)
    // is the state or spin-conserving transition energy. UKS uses
    // (X +/- Y)/sqrt(2) for *each* spin, without a spin multiplicity.
    let scale = (r.weight() / 2.).sqrt();
    let qm = root.plus.map(|p| transition(p, 1.) * scale);
    let rm = root.minus.map(|p| transition(p, -1.) * scale);
    let tq = std::array::from_fn::<_, S, _>(|s| ao(r.spins[s].c, &qm[s]));
    let tr = std::array::from_fn::<_, S, _>(|s| ao(r.spins[s].c, &rm[s]));
    let d = std::array::from_fn::<_, S, _>(|s| r.spins[s].density);
    let totals = std::array::from_fn::<_, S, _>(|s| d[s] + root.p[s]);
    let total = totals.iter().fold(Mat::zeros((n, n)), |u, v| u + v);
    timings.setup_seconds = phase.elapsed().as_secs_f64();
    phase = Instant::now();
    let two = fit::contract(
        mol,
        rep,
        op,
        std::array::from_fn::<_, S, _>(|s| [d[s], root.p[s], &tq[s], &tr[s]]),
        opts.exchange,
        budget,
        resident,
    )?;
    let mut fixed = two.h;
    let mut first = two.first;
    if let Some(env) = op.solvent {
        // The solvent couples to total charge only. For a longitudinal
        // triplet the signed transition densities cancel exactly.
        let p = root.p.iter().fold(Mat::zeros((n, n)), |u, v| u + *v);
        let t = tq.iter().fold(Mat::zeros((n, n)), |u, v| u + v);
        let jets = env.explicit(mol, [&total, &p, &t], &mut fixed)?;
        for spin in &mut first {
            for (dst, src) in spin.iter_mut().zip(&jets) {
                for (u, v) in dst.iter_mut().zip(src) {
                    *u += v;
                }
            }
        }
    }
    timings.integral_seconds = phase.elapsed().as_secs_f64();
    phase = Instant::now();
    let (central, xc) = op.grid.state_explicit(
        std::array::from_fn(|s| [&totals[s], d[s], &tq[s]]),
        root.p,
        &mut fixed,
        first
            .each_mut()
            .map(|[f, kp, t, _]| [f.as_mut_slice(), kp.as_mut_slice(), t.as_mut_slice()]),
    )?;
    timings.xc_seconds = phase.elapsed().as_secs_f64();
    phase = Instant::now();
    let scf = op.reference();
    let wd = scf.kernel_eri(root.p)?;
    let wq = op.kernel_eri(tq.each_ref())?;
    let wr = op.exchange(tr.each_ref())?;
    let mut weighted = Mat::zeros((n, n));
    let frame = std::array::from_fn::<_, S, _>(|s| {
        let a = &r.spins[s];
        let c = a.c;
        let mut d = Mat::zeros((n, n));
        for i in 0..a.occ {
            d[(i, i)] = r.weight();
        }
        let p = mo(&overlap.dot(c), root.p[s]);
        let m = [d, p, qm[s].clone(), rm[s].clone()];
        let w = [
            &a.fock + &mo(c, &(&wd[s] + &central[s][0])),
            a.fock.clone(),
            mo(c, &(&wq[s] + &central[s][1])),
            mo(c, &wr[s]),
        ];
        let v = Frame::from_channels(m, w);
        weighted += &ao(c, &((&v.g + &v.g.t()) * 0.5));
        v
    });
    timings.setup_seconds += phase.elapsed().as_secs_f64();
    phase = Instant::now();
    let one = one_electron_derivatives(mol, &total, &weighted, opts)?;
    fixed += &one.core;
    fixed += &one.overlap;
    fixed += &one.nuclear;
    for [f, kp, t, u] in &mut first {
        for (a, b) in f.iter_mut().zip(&one.core_first) {
            *a += b;
        }
        for a in [t, u, kp] {
            a.resize_with(q, || Mat::zeros((n, n)));
        }
    }
    let mut h = Mat::zeros((q, q));
    if with_ir {
        let (position, mixed) = position_response(mol, &total, rep)?;
        h.slice_mut(s![..nc, nc..]).scaled_add(-1., &mixed);
        h.slice_mut(s![nc.., ..nc]).scaled_add(-1., &mixed.t());
        for [f, _, _, _] in &mut first {
            f.extend(position.iter().cloned());
        }
    }
    timings.integral_seconds += phase.elapsed().as_secs_f64();
    phase = Instant::now();
    // If excitation and reference domains differ, the two plus
    // blocks differ as well. Drop the SCF solve before the excitation.
    let base = (!op.matrix_free)
        .then(|| response::blocks(r, &scf, opts.max_memory_mb))
        .transpose()?;
    let (motion, cpks_residual, cpks_iterations) = cpks(
        r,
        &frame,
        &scf,
        base.as_ref().map(|b| &b.plus),
        &one.overlap_first,
        first.each_ref().map(|e| e[0].as_slice()),
    )?;
    let blocks = if op.scf.is_some() && !op.matrix_free {
        drop(base);
        Some(response::blocks(r, op, opts.max_memory_mb)?)
    } else {
        base
    };
    timings.cpks_seconds = phase.elapsed().as_secs_f64();
    phase = Instant::now();
    // Each D_x enters both contracted XC curvatures. Share the AO-to-grid
    // projection for the Hessian and the transition-potential derivative.
    let changes: Vec<_> = motion
        .iter()
        .map(|m| m.each_ref().map(|x| &x.changes[0]))
        .collect();
    let mixed = xc.project_changes(&changes, &mut h)?;
    h.slice_mut(s![..nc, ..nc]).scaled_add(1., &fixed);

    timings.xc_seconds += phase.elapsed().as_secs_f64();
    phase = Instant::now();
    let mut b = Mat::zeros(((if coupled { 2 } else { 1 }) * r.nrot + 1, q));
    let mut optical_fock=Vec::new();
    // Ordered (x,y) contributions. The transpose restores both explicit
    // first-potential terms, both Q-D cubic contractions, and the complete
    // symmetric density curvature. Self-pairs have weight 1/2 here.
    for (x, row) in motion.iter().enumerate() {
        let kd = scf.kernel(row.each_ref().map(|v| &v.changes[0]))?;
        let kq = op.kernel(row.each_ref().map(|v| &v.changes[2]))?;
        let kr = op.exchange(row.each_ref().map(|v| &v.changes[3]))?;
        let mut offset = 0;
        for s in 0..S {
            let c = r.spins[s].c;
            let mx = &row[s];
            let [f, kp, t, u] = &first[s];
            let fd = transport(c, &frame[s].w[1], &(&f[x] + &kd[s]), &mx.a);
            let td = transport(c, &frame[s].w[2], &(&t[x] + &kq[s] + &mixed[s][x]), &mx.a);
            let ud = transport(c, &frame[s].w[3], &(&u[x] + &kr[s]), &mx.a);
            response::forcing(
                root.plus[s],
                root.minus[s],
                coupled,
                &fd,
                &td,
                &ud,
                2. * scale,
                offset,
                r.nrot,
                b.column_mut(x),
            );
            if root.optics==Some(true) && x < nc {optical_fock.push(fd);}
            offset += root.plus[s].len();
            let wd = &f[x] + &kp[x] + &kd[s] * 0.5;
            let wp = &f[x] + &kd[s];
            let wq = &t[x] + &mixed[s][x] + &kq[s] * 0.5;
            let wr = &u[x] + &kr[s] * 0.5;
            for (y, col) in motion.iter().enumerate() {
                let my = &col[s];
                let [dy, py, qy, ry] = &my.changes;
                let value =
                    curvature(mx, my) + dot(&wd, dy) + dot(&wp, py) + dot(&wq, qy) + dot(&wr, ry);
                h[(x, y)] += value;
                h[(y, x)] += value;
            }
        }
    }
    timings.tangent_seconds = phase.elapsed().as_secs_f64();
    phase = Instant::now();
    let flat = |a: [&Mat; S]| {
        Mat::from_shape_vec(
            (r.nrot, 1),
            a.iter().flat_map(|m| m.iter().copied()).collect(),
        )
    };
    let sector = if op.triplet {
        response::Sector::Spin
    } else {
        response::Sector::Full
    };
    let blocks = blocks.map(|blocks| {
        if op.triplet {
            response::Blocks {
                plus: sector.matrix(&blocks.plus),
                minus: sector.matrix(&blocks.minus),
                diagonal: blocks.diagonal,
            }
        } else {
            blocks
        }
    });
    let diag = response::relax(
        r,
        op,
        sector,
        blocks,
        &sector.project(flat(root.plus)?, r.nrot),
        &sector.project(flat(root.minus)?, r.nrot),
        root.omega,
        &root.first[..q],
        coupled,
        sector.project(b, r.nrot),
        &mut h,
    )?;
    // The energy Hessian is now stationary. Retain only the field and
    // mode tangents needed by a separately requested transition property.
    let optics = if let Some(raman) = root.optics {
        ensure!(S == 1 && with_ir && !op.triplet && op.solvent.is_none(),
            "optical response requires single-channel vacuum RKS and field columns");
        drop(first);
        drop(mixed);
        Some(optical::observables(mol, rep, r, &scf, &motion, root.plus[0],
            &diag.tangent, coupled, raman, &optical_fock, opts.exchange, budget, resident)?)
    } else {None};
    timings.excitation_seconds = phase.elapsed().as_secs_f64();
    ensure!(
        response::maximum(&h).is_finite() && response::maximum(&(&h - &h.t())) < 1e-8,
        "nonfinite or asymmetric analytical state Hessian"
    );
    let dipole_derivatives = with_ir.then(|| -h.slice(s![..nc, nc..]).to_owned());
    let hessian = h.slice(s![..nc, ..nc]).to_owned();
    Ok(StateHessianResult {
        solver: if op.matrix_free {
            StateHessianSolver::MatrixFree
        } else {
            StateHessianSolver::Dense
        },
        cpks_iterations,
        amplitude_iterations: diag.iterations,
        gradient: root.gradient,
        hessian,
        dipole_derivatives,
        optics,
        cpks_residual,
        root_residual: diag.root_error,
        amplitude_residual: diag.residual,
        first_derivative_error: diag.derivative_error,
        reciprocity_error: diag.reciprocity_error,
        timings,
    })
}
