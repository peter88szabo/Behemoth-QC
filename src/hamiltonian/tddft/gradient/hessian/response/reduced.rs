//! Eliminate the antisymmetric Casida response, keeping the normalization
//! equation. Based on Liu & Liang, JCP 135, 184111 (2011), Eqs. (9)-(16),
//! doi:10.1063/1.3659312. Their diagonal A-B shortcut applies to pure
//! adiabatic density kernels. We use a symmetric congruence with the full
//! exchange-dependent A-B for global and range-separated hybrids.
//!
//! The accompanying TDDFT Hessian derivation gives the bordered Schur
//! complement. All energy-like entries and perturbations are in atomic
//! units. This is a linear solve at one geometry, so there is no derivative
//! of the auxiliary Cholesky factor. No root denominators are shifted.

use super::*;

/// A-B = L L^T. The diagonal branch stores the square roots of orbital
/// gaps (Eh^1/2), avoiding a dense factorization for a pure functional.
enum Factor {
    Gaps(Vec<f64>),
    Exchange(Mat),
}

impl Factor {
    /// Require the stable positive metric used by the central Casida
    /// eigensolver. Never suppress an unresolved or negative mode.
    fn new(l: &LinAlg, blocks: &Blocks) -> Result<Self> {
        let d = &blocks.minus;
        if blocks.diagonal {
            ensure!(
                d.diag().iter().all(|e| e.is_finite() && *e > 1e-10),
                "nonpositive or unresolved A-B gap in singlet Hessian"
            );
            Ok(Self::Gaps(d.diag().iter().map(|e| e.sqrt()).collect()))
        } else {
            ensure!(maximum(&(d - &d.t())) < 1e-9, "invalid singlet A-B matrix");
            let mut lower = l
                .cholesky_lower(d)
                .context("singlet Hessian requires positive definite A-B including exchange")?;
            // Only the lower triangle is meaningful to a triangular solve.
            // Matrix multiplication below also reads the upper triangle.
            for ((i, j), v) in lower.indexed_iter_mut() {
                if j > i {
                    *v = 0.;
                }
            }
            ensure!(
                maximum(&lower).is_finite(),
                "invalid Cholesky factor of singlet A-B"
            );
            Ok(Self::Exchange(lower))
        }
    }

    /// Apply L or L^T to one block of vectors. Scaling rows costs O(m q)
    /// for a pure functional and q nuclear or field directions.
    fn times(&self, l: &LinAlg, mut z: Mat, transpose: bool) -> Mat {
        match self {
            Self::Gaps(g) => {
                for (mut row, e) in z.rows_mut().into_iter().zip(g) {
                    row *= *e;
                }
                z
            }
            Self::Exchange(a) if transpose => l.matmul_views(a.t(), z.view()),
            Self::Exchange(a) => l.matmul(a, &z),
        }
    }

    /// Apply the inverse factor by row scaling or a triangular solve.
    /// No inverse of A-B or of the singular unbordered pencil is formed.
    fn inverse(&self, l: &LinAlg, mut z: Mat, transpose: bool) -> Result<Mat> {
        match self {
            Self::Gaps(g) => {
                for (mut row, e) in z.rows_mut().into_iter().zip(g) {
                    row /= *e;
                }
                Ok(z)
            }
            Self::Exchange(a) if transpose => l.solve_upper_matrix(&a.t().to_owned(), &z),
            Self::Exchange(a) => l.solve_lower_matrix(a, &z),
        }
    }

    /// Congruence L^T (A+B) L in Eh². Both sides matter, in particular
    /// when the nonlocal exchange and the symmetric kernel do not commute.
    fn congruence(&self, l: &LinAlg, h: &Mat) -> Mat {
        match self {
            Self::Gaps(g) => Mat::from_shape_fn(h.dim(), |(i, j)| h[(i, j)] * (g[i] * g[j])),
            Self::Exchange(a) => l.matmul_views(a.t(), l.matmul(h, a).view()),
        }
    }
}

/// Apply the original (2m+1)-dimensional bordered operator to an arbitrary
/// set of columns. Its action on [r,s,0] must give the last negative unit
/// vector. Its action on a tangent must recover the signed driving terms,
/// including a zero derivative of 2 r^T s = 1.
fn apply(l: &LinAlg, blocks: &Blocks, omega: f64, r: &Mat, s: &Mat, x: &Mat) -> Mat {
    let m = r.nrows();
    let mut z = Mat::zeros(x.dim());
    let p = x.slice(s![..m, ..]);
    let n = x.slice(s![m..2 * m, ..]);
    let w = x.slice(s![2 * m.., ..]);
    let mut a = l.matmul_views(blocks.plus.view(), p);
    a.scaled_add(-omega, &n);
    a -= &l.matmul_views(s.view(), w);
    let mut b = l.matmul_views(blocks.minus.view(), n);
    b.scaled_add(-omega, &p);
    b -= &l.matmul_views(r.view(), w);
    z.slice_mut(s![..m, ..]).assign(&a);
    z.slice_mut(s![m..2 * m, ..]).assign(&b);
    z.slice_mut(s![2 * m.., ..])
        .assign(&(-l.matmul_views(s.t(), p) - l.matmul_views(r.t(), n)));
    z
}

/// Inputs p=X+Y, n=X-Y and signed forcing b=[-c,-d,0]. Return the full
/// tangents [r_x,s_x,omega_x], the central vector and original residuals.
/// For r=L t, set r_x=L y. The reduced diagonal block is L^T (A+B) L
/// minus omega² I. The normalization border is -L^T s-omega t with a
/// nonzero lower corner -t^T t. Both negative-frequency partners and the
/// normalization derivative thus survive the elimination.
pub(super) fn coupled(
    l: &LinAlg,
    blocks: &Blocks,
    p: &Mat,
    n: &Mat,
    omega: f64,
    b: &Mat,
) -> Result<(Mat, Mat, f64, f64)> {
    let m = p.len();
    let q = b.ncols();
    ensure!(
        m > 0 && n.len() == m && b.nrows() == 2 * m + 1 && b.row(2 * m).iter().all(|&x| x == 0.),
        "invalid coupled singlet Hessian dimensions or normalization forcing"
    );
    let r = Mat::from_shape_vec((m, 1), p.iter().map(|x| x * FRAC_1_SQRT_2).collect())?;
    let s = Mat::from_shape_vec((m, 1), n.iter().map(|x| x * FRAC_1_SQRT_2).collect())?;
    let mut root = Mat::zeros((2 * m + 1, 1));
    root.slice_mut(s![..m, ..]).assign(&r);
    root.slice_mut(s![m..2 * m, ..]).assign(&s);
    let mut center = apply(l, blocks, omega, &r, &s, &root);
    center[(2 * m, 0)] += 1.;
    let root_error = maximum(&center);

    let factor = Factor::new(l, blocks)?;
    let t = factor.inverse(l, r.clone(), false)?;
    let a = factor.times(l, s.clone(), true) + omega * &t;
    let mut pencil = Mat::zeros((m + 1, m + 1));
    pencil
        .slice_mut(s![..m, ..m])
        .assign(&factor.congruence(l, &blocks.plus));
    for i in 0..m {
        pencil[(i, i)] -= omega * omega;
        pencil[(i, m)] = -a[(i, 0)];
        pencil[(m, i)] = -a[(i, 0)];
    }
    pencil[(m, m)] = -l.matmul_views(t.t(), t.view())[(0, 0)];
    let mut v = factor.inverse(l, b.slice(s![m..2 * m, ..]).to_owned(), false)?;
    let mut rhs = Mat::zeros((m + 1, q));
    let mut d = factor.times(l, b.slice(s![..m, ..]).to_owned(), true);
    d.scaled_add(omega, &v);
    rhs.slice_mut(s![..m, ..]).assign(&d);
    rhs.slice_mut(s![m.., ..])
        .assign(&l.matmul_views(t.t(), v.view()));
    let (y, _) = solve(
        l,
        &pencil,
        &rhs,
        "reduced bordered singlet response (check root degeneracy)",
    )?;
    let mut x = Mat::zeros(b.dim());
    let amp = y.slice(s![..m, ..]);
    let dw = y.slice(s![m.., ..]);
    v.scaled_add(omega, &amp);
    v += &l.matmul_views(t.view(), dw);
    x.slice_mut(s![..m, ..])
        .assign(&factor.times(l, amp.to_owned(), false));
    x.slice_mut(s![m..2 * m, ..])
        .assign(&factor.inverse(l, v, true)?);
    x.slice_mut(s![2 * m.., ..]).assign(&dw);
    let residual = maximum(&(apply(l, blocks, omega, &r, &s, &x) - b));
    ensure!(
        residual < 1e-8 * (1. + maximum(b)),
        "reconstructed singlet response lost accuracy (residual {residual:.3e})"
    );
    Ok((x, root, root_error, residual))
}
