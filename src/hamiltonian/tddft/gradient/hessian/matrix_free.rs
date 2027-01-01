//! Matrix-free first responses for a stationary determinant and an
//! isolated TDDFT state. The final 3N by 3N molecular Hessian is still
//! assembled. Only applications of the electronic Hessians are needed.
mod action;
mod gcr;

use super::response::{maximum, Sector};
use super::*;
use action::{Action, Part};
pub(super) use gcr::RESTART;

/// Orbital rotations are in the even spin sector for a restricted
/// triplet. Apply the level-gap preconditioner to trials alone.
pub(super) fn cpks(r: &Reference, op: &Operators<'_>, rhs: Mat) -> Result<(Mat, f64, usize)> {
    let sector = if op.triplet {
        Sector::Charge
    } else {
        Sector::Full
    };
    let a = Action::new(r, op, sector)?;
    let b = sector.project(rhs, r.nrot);
    let (answer, residual, steps) = gcr::solve(
        &r.l,
        &b,
        op.maxiter,
        "ground-state CPKS",
        |x| a.apply(x, Part::Plus),
        |x| {
            for (mut row, d) in x.rows_mut().into_iter().zip(&a.gaps) {
                row /= d.abs().max(1e-3);
            }
        },
        Pt2Grid::ACTION_WIDTH,
    )?;
    Ok((sector.expand(answer), residual, steps))
}

/// The shifted Casida operator in orthogonal (X+Y,X-Y)/sqrt(2)
/// coordinates. The TDA kernel is (A+B + A-B)/2 = A. No approximation
/// to the orbital Hessian or to the full Casida coupling is made.
fn shifted(a: &Action<'_, '_>, x: &Mat, omega: f64, coupled: bool) -> Result<Mat> {
    let m = a.gaps.len();
    if coupled {
        let p = x.slice(s![..m, ..]).to_owned();
        let n = x.slice(s![m.., ..]).to_owned();
        let mut y = Mat::zeros(x.dim());
        let mut u = a.apply(&p, Part::Plus)?;
        u.scaled_add(-omega, &n);
        let mut v = a.apply(&n, Part::Minus)?;
        v.scaled_add(-omega, &p);
        y.slice_mut(s![..m, ..]).assign(&u);
        y.slice_mut(s![m.., ..]).assign(&v);
        Ok(y)
    } else {
        let mut y = a.apply(x, Part::Tda)?;
        y.scaled_add(-omega, x);
        Ok(y)
    }
}

/// Apply the inverse of each diagonal 2x2 block in the X,Y basis.
/// Keep small denominators finite in the search direction only.
/// Even when an orbital gap equals omega, the actual response operator
/// has no level shift and the residual is checked in its original units.
fn precondition(gaps: &[f64], omega: f64, coupled: bool, x: &mut Mat) {
    let m = gaps.len();
    for (i, &e) in gaps.iter().enumerate() {
        let a = 1. / (e - omega).abs().max(0.03);
        let b = 1. / (e + omega).abs().max(0.03);
        if coupled {
            for j in 0..x.ncols() {
                let p = x[(i, j)];
                let n = x[(i + m, j)];
                let xp = 0.5 * a * (p + n);
                let yp = 0.5 * b * (p - n);
                x[(i, j)] = xp + yp;
                x[(i + m, j)] = xp - yp;
            }
        } else {
            x.row_mut(i).mapv_inplace(|v| a * v);
        }
    }
}

/// Eliminate the multiplier by orthogonally projecting both sides
/// perpendicular to u = eta q. The normalized tangent then obeys
/// u^T q_x=0. Reconstruct the multiplier from stationarity and check
/// the *unprojected* equations including the normalization row.
pub(super) fn excitation(
    r: &Reference,
    op: &Operators<'_>,
    sector: Sector,
    p: &Mat,
    n: &Mat,
    omega: f64,
    coupled: bool,
    b: &Mat,
) -> Result<(Mat, Mat, f64, f64, usize)> {
    let a = Action::new(r, op, sector)?;
    let m = p.len();
    let d = b.nrows() - 1;
    let width = Pt2Grid::ACTION_WIDTH;
    ensure!(
        m == a.gaps.len() && n.len() == m && d == if coupled { 2 * m } else { m },
        "bad state response dimensions"
    );
    let mut q = Mat::zeros((d + 1, 1));
    let mut u = Mat::zeros((d, 1));
    for i in 0..m {
        if coupled {
            let w = std::f64::consts::FRAC_1_SQRT_2;
            q[(i, 0)] = w * p[(i, 0)];
            u[(i + m, 0)] = q[(i, 0)];
            q[(i + m, 0)] = w * n[(i, 0)];
            u[(i, 0)] = q[(i + m, 0)];
        } else {
            q[(i, 0)] = p[(i, 0)];
            u[(i, 0)] = p[(i, 0)];
        }
    }
    let center = q.slice(s![..d, ..]).to_owned();
    let norm = u.column(0).dot(&center.column(0));
    let root_error = maximum(&shifted(&a, &center, omega, coupled)?).max((norm - 1.).abs());
    ensure!(
        root_error < 2e-7,
        "inconsistent matrix-free central excitation (residual {root_error:.3e})"
    );
    // For a multiplet use U=eta Q and project against its *entire*
    // range. Form its Euclidean Gram inverse before the first iteration.
    let u = op.subspace.map_or(&u, |s| &s.u);
    let inverse = if u.ncols() == 1 {
        Mat::from_elem((1, 1), 1. / u.column(0).dot(&u.column(0)))
    } else {
        let gram = r.l.matmul_views(u.t(), u.view());
        response::solve(&r.l, &gram, &Mat::eye(u.ncols()), "multiplet Gram matrix")?.0
    };
    let dual = r.l.matmul_views(inverse.view(), u.t());
    let project = |x: &mut Mat| {
        let weights = r.l.matmul(&dual, x);
        *x -= &r.l.matmul(u, &weights);
    };
    let mut rhs = b.slice(s![..d, ..]).to_owned();
    project(&mut rhs);
    let action = |x: &Mat| -> Result<Mat> {
        let mut y = shifted(&a, x, omega, coupled)?;
        project(&mut y);
        Ok(y)
    };
    let trial = |x: &mut Mat| {
        precondition(&a.gaps, omega, coupled, x);
        project(x);
    };
    let (mut x, _, steps) = gcr::solve(
        &r.l,
        &rhs,
        op.maxiter,
        "normalized excitation",
        action,
        trial,
        width,
    )?;
    project(&mut x);
    let mut y = Mat::zeros(x.dim());
    for first in (0..x.ncols()).step_by(width) {
        let range = first..(first + width).min(x.ncols());
        let z = shifted(
            &a,
            &x.slice(s![.., range.clone()]).to_owned(),
            omega,
            coupled,
        )?;
        y.slice_mut(s![.., range]).assign(&z);
    }
    y -= &b.slice(s![..d, ..]);
    let multipliers = r.l.matmul(&dual, &y);
    let correction = r.l.matmul(u, &multipliers);
    let dw = r.l.matmul_views(center.t(), correction.view());
    y -= &correction;
    let residual = maximum(&y).max(maximum(&r.l.matmul_views(u.t(), x.view())));
    ensure!(
        residual < 1e-8 * (1. + maximum(b)),
        "matrix-free border residual {residual:.3e} is too large"
    );
    let mut full = Mat::zeros(b.dim());
    full.slice_mut(s![..d, ..]).assign(&x);
    full.slice_mut(s![d.., ..]).assign(&dw);
    Ok((full, q, root_error, residual, steps))
}
