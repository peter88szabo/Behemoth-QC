//! Ordered occupied-virtual transitions in a symmetry-unique AO pair basis.
//! Each off-diagonal row represents two AO products, including the two
//! different coefficient variations upon differentiation. The Coulomb
//! matrix itself therefore has no pair multiplicities.

use super::{Mat, Reference, Spin};
use ndarray::{s, Array2};

/// Lower triangle index, independent of the order of its AO labels.
#[inline]
pub(super) fn pair(i: usize, j: usize) -> usize {
    let (a, b) = if i >= j { (i, j) } else { (j, i) };
    a * (a + 1) / 2 + b
}

/// Assemble M_{mu nu,ia} or its first variation. Columns belonging to
/// opposite spins remain distinct, including in the closed-shell limit
/// of a UHF reference. Real AO orbital coefficients are dimensionless.
pub(super) fn products(r: &Reference, spins: &[Spin], change: Option<&[Mat]>) -> Mat {
    let n = r.nao();
    let m = spins.iter().map(Spin::len).sum();
    let mut out = Array2::zeros((pair(n, 0), m));
    for (k, s) in spins.iter().enumerate() {
        let c = r.spins[k].c;
        let dx = change.map(|x| &x[k]);
        for mu in 0..n {
            for nu in 0..=mu {
                let mut row = out.row_mut(pair(mu, nu));
                let row = row.as_slice_mut().unwrap();
                for (i, &oi) in s.active.iter().enumerate() {
                    let offset = s.start + i * s.nv;
                    let dest = &mut row[offset..offset + s.nv];
                    let mut term = |a: usize, b: usize, u: &Mat, v: &Mat| {
                        let fac = u[(a, oi)];
                        for (x, y) in dest.iter_mut().zip(v.slice(s![b, s.o..])) {
                            *x += fac * y;
                        }
                    };
                    let mut add = |a, b| {
                        if let Some(dc) = dx {
                            term(a, b, dc, c);
                            term(a, b, c, dc);
                        } else {
                            term(a, b, c, c);
                        }
                    };
                    add(mu, nu);
                    if mu != nu {
                        add(nu, mu);
                    }
                }
            }
        }
    }
    out
}

/// Adjoint of the transition-product builder, in MO coordinates. Given
/// a pair potential B, return the matrices J such that
/// sum_s J_s:U_s = B:M'(C)[C U]. With C_X supplied instead of C in
/// the undifferentiated leg the same routine yields the mixed product
/// B:M''[C_X,C_Y] after contraction with U_Y. Off-diagonal AO entries
/// are explicitly mirrored once. The result has units of B times the
/// units of the optional derivative leg.
pub(super) fn pullback(
    r: &Reference,
    spins: &[Spin],
    potential: &Mat,
    leg: Option<&[Mat]>,
) -> Vec<Mat> {
    let n = r.nao();
    spins
        .iter()
        .enumerate()
        .map(|(k, s)| {
            let c = r.spins[k].c;
            let other = leg.map_or(c, |d| &d[k]);
            let mut g = Mat::zeros((n, n));
            for mu in 0..n {
                for nu in 0..=mu {
                    let row = potential.row(pair(mu, nu));
                    let mut term = |a: usize, b: usize| {
                        for (i, &oi) in s.active.iter().enumerate() {
                            let offset = s.start + i * s.nv;
                            let mut occupied = 0.;
                            let co = other[(a, oi)];
                            for (v, &weight) in
                                row.slice(s![offset..offset + s.nv]).iter().enumerate()
                            {
                                occupied += weight * other[(b, s.o + v)];
                                g[(b, s.o + v)] += co * weight;
                            }
                            g[(a, oi)] += occupied;
                        }
                    };
                    term(mu, nu);
                    if mu != nu {
                        term(nu, mu);
                    }
                }
            }
            r.l.matmul_views(c.t(), g.view())
        })
        .collect()
}

/// The stationary ERI term is H:(M^t g M). Its bare second integral
/// derivative is handled by the shell driver. Return the MO orbital
/// weight L_X for all other terms, so that the remaining Hessian is
/// L_X:U_Y + L_Y:U_X. This groups the transformations by a single
/// perturbation as in steps 6-9 of Stanton, Gauss & Bartlett (1992).
/// The other output is the complete first-order MO integral G_X used
/// to relax the amplitudes. Both quantities are evaluated at fixed H.
pub(super) fn motion(
    r: &Reference,
    spins: &[Spin],
    m: &Mat,
    v: &Mat,
    h: &Mat,
    j: &Mat,
    dx: &[Mat],
    mx: &Mat,
    vx: &Mat,
    mut explicit: Mat,
) -> (Mat, Vec<Mat>) {
    let cross = r.l.matmul_views(mx.t(), v.view());
    let mut dg = r.l.matmul_views(m.t(), explicit.view());
    dg += &cross;
    dg += &cross.t();
    explicit *= 2.;
    explicit += vx;
    let mut weights = pullback(r, spins, &r.l.matmul(&explicit, h), None);
    for (w, quadratic) in weights.iter_mut().zip(pullback(r, spins, j, Some(dx))) {
        w.scaled_add(0.5, &quadratic);
    }
    (super::sym(&dg), weights)
}
