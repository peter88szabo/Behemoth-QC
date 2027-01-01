//! Common matrix-free Davidson iteration for real coupled-cluster and ADC
//! response. Use the complete excitation space to measure residuals.
//! The singles guesses, the diagonal preconditioner and the action of A are
//! specific to each method, and do not enter the orthogonalization metric.

use super::cc2::plan::{axpy, dot};
use anyhow::{bail, ensure, Context, Result};
use ndarray::Array2;

/// Converged right Ritz vector. Each vector has unit Euclidean norm in
/// the coordinates provided by the caller. The residual is in hartree.
pub(super) struct Root {
    pub excitation_energy: f64,
    pub residual_norm: f64,
    pub vector: Vec<f64>,
}

/// Control parameters. A small positive threshold for accepting a real
/// excitation keeps negative and zero-frequency solutions visible as errors.
pub(super) struct Search {
    pub name: &'static str,
    pub roots: usize,
    pub verbosity: usize,
    pub tolerance: f64,
    pub max_iterations: usize,
    pub positive: f64,
}

/// Norm of a real vector or flattened tensor.
fn norm(x: &[f64]) -> f64 {
    dot(x, x).sqrt()
}
/// Extra roots in the initial space reduce dependence on the order of the
/// starting CIS states. Subspace storage includes one trial and one image
/// per vector. Never allocate a full doubles-by-doubles matrix.
pub(super) fn subspace(roots: usize) -> usize {
    if roots == 0 {
        0
    } else {
        (roots * 8 + 12).max(32)
    }
}
#[cfg(any(feature = "openblas", feature = "openblas-src", feature = "intel-mkl"))]
/// Projected right eigenpairs, ordered by the real part. Keep the
/// imaginary part to prevent a complex solution silently appearing real.
fn projected(a: &Array2<f64>) -> Result<Vec<(f64, f64, Vec<f64>)>> {
    use ndarray_linalg::Eig;
    // A one-orbital CIS guess (e.g. H2/STO-3G) produces a 1 by 1
    // slice whose singleton strides can both be zero in ndarray. Its
    // exact eigenpair is scalar and requires no LAPACK layout check.
    if a.dim() == (1, 1) {
        let w = a[(0, 0)];
        ensure!(w.is_finite(), "non-finite projected coupled cluster root");
        return Ok(vec![(w, 0., vec![1.])]);
    }
    let (values, vecs) = a
        .eig()
        .context("nonsymmetric coupled cluster Davidson projection")?;
    let mut out = Vec::new();
    for (i, w) in values.iter().enumerate() {
        ensure!(
            w.re.is_finite() && w.im.is_finite(),
            "non-finite projected coupled cluster root"
        );
        let mut column = vecs.column(i).iter().map(|z| z.re).collect::<Vec<_>>();
        let n = norm(&column);
        ensure!(n > 1e-13, "coupled cluster Ritz vector has no real part");
        for c in &mut column {
            *c /= n;
        }
        out.push((w.re, w.im, column));
    }
    out.sort_by(|x, y| x.0.total_cmp(&y.0));
    Ok(out)
}
#[cfg(not(any(feature = "openblas", feature = "openblas-src", feature = "intel-mkl")))]
fn projected(_: &Array2<f64>) -> Result<Vec<(f64, f64, Vec<f64>)>> {
    bail!("coupled cluster excited states require a LAPACK build (openblas or intel-mkl)")
}

/// Twice modified Gram-Schmidt. A rejected vector adds no new information.
fn append(vectors: &mut Vec<Vec<f64>>, mut x: Vec<f64>) -> bool {
    let initial = norm(&x);
    if initial == 0. || !initial.is_finite() {
        return false;
    }
    for _ in 0..2 {
        for v in vectors.iter() {
            let a = dot(v, &x);
            axpy(&mut x, -a, v);
        }
    }
    let n = norm(&x);
    if n < 1e-11 * initial {
        return false;
    }
    for a in &mut x {
        *a /= n
    }
    vectors.push(x);
    true
}

/// Linear combination of trial vectors or their Jacobian images.
fn expand(basis: &[Vec<f64>], c: &[f64]) -> Vec<f64> {
    let mut y = vec![];
    for (v, &a) in basis.iter().zip(c) {
        axpy(&mut y, a, v);
    }
    y
}

/// Solve for the lowest roots reached from the initial subspace. At a
/// thick restart retain extra projected directions near the window. A
/// complex projected root cannot be returned as a real excitation.
pub(super) fn spectrum(
    opt: Search,
    diagonal: &[f64],
    basis: Vec<Vec<f64>>,
    apply: impl FnMut(&[f64]) -> Result<Vec<f64>>,
) -> Result<(Vec<Root>, usize)> {
    iterate(opt, diagonal, basis, apply, projected)
}

/// ADC(2) has a real symmetric operator in the square-root spin metric.
/// Use orthonormal Ritz vectors even for a cluster of very close roots.
/// Check Hermiticity before letting the eigensolver read one triangle.
pub(super) fn symmetric_spectrum(
    opt: Search,
    diagonal: &[f64],
    basis: Vec<Vec<f64>>,
    apply: impl FnMut(&[f64]) -> Result<Vec<f64>>,
) -> Result<(Vec<Root>, usize)> {
    use crate::numeric::linalg::{Backend, LinAlg};
    let solver = LinAlg::new(Backend::Auto)?;
    iterate(opt, diagonal, basis, apply, |a| {
        let asym = (a - &a.t()).iter().fold(0.0_f64, |m, x| m.max(x.abs()));
        ensure!(
            asym < 1e-8,
            "asymmetric projected ADC(2) matrix ({asym:.3e} Eh)"
        );
        let (values, vectors) = solver.eigh(a)?;
        Ok(values
            .iter()
            .enumerate()
            .map(|(i, &w)| (w, 0., vectors.column(i).to_vec()))
            .collect())
    })
}

/// Davidson expansion and thick restart, with the reduced eigensolver
/// chosen by the response theory. Only the basis and its images contain
/// doubles-sized columns. Returned residuals refer to the unprojected action.
fn iterate(
    opt: Search,
    diagonal: &[f64],
    mut basis: Vec<Vec<f64>>,
    mut apply: impl FnMut(&[f64]) -> Result<Vec<f64>>,
    diagonalize: impl Fn(&Array2<f64>) -> Result<Vec<(f64, f64, Vec<f64>)>>,
) -> Result<(Vec<Root>, usize)> {
    let name = opt.name;
    ensure!(
        basis.len() >= opt.roots && basis.len() <= subspace(opt.roots),
        "invalid {name} Davidson starting dimension"
    );
    ensure!(
        basis.iter().all(|v| v.len() == diagonal.len()),
        "invalid {name} guess"
    );
    let mut images = vec![];
    let mut last = f64::INFINITY;
    let mut sub = Array2::zeros((subspace(opt.roots), subspace(opt.roots)));
    for it in 1..=opt.max_iterations {
        let old = images.len();
        let n = basis.len();
        for v in &basis[old..] {
            images.push(apply(v)?);
        }
        for j in old..n {
            for i in 0..n {
                sub[(i, j)] = dot(&basis[i], &images[j]);
                if i < old {
                    sub[(j, i)] = dot(&basis[j], &images[i]);
                }
            }
        }
        // A one-vector Ritz projection is already diagonal. In particular,
        // ndarray may give a 1 x 1 slice two zero strides that LAPACK
        // cannot interpret. Keep the usual full residual check below.
        let poles = if n == 1 {
            vec![(sub[(0, 0)], 0., vec![1.])]
        } else {
            diagonalize(&sub.slice(ndarray::s![..n, ..n]).to_owned())?
        };
        let mut accepted = vec![];
        let mut corrections = vec![];
        last = 0.;
        for (index, (omega, imag, coeff)) in poles.iter().take(opt.roots).enumerate() {
            let w = *omega;
            let vector = expand(&basis, coeff);
            let mut residual = expand(&images, coeff);
            axpy(&mut residual, -w, &vector);
            let error = norm(&residual).max(imag.abs());
            ensure!(error.is_finite(), "non-finite {name} right residual");
            last = last.max(error);
            if opt.verbosity > 2 {
                println!(
                    "  {name} Davidson {it:3}   root {:3}   {w:.12} Eh   |res| {error:.3e}",
                    index + 1
                );
            }
            if error <= opt.tolerance {
                ensure!(
                    w > opt.positive,
                    "the {name} reference has a nonpositive excitation ({w:.10} Eh)"
                );
                accepted.push(Root {
                    excitation_energy: w,
                    residual_norm: error,
                    vector,
                });
            } else {
                // Floor only a preconditioner. The physical doubles denominators
                // and the Jacobian itself are untouched.
                for (x, d) in residual.iter_mut().zip(diagonal) {
                    let g = w - d;
                    *x /= g.abs().max(0.02).copysign(g);
                }
                corrections.push(residual);
            }
        }
        if accepted.len() == opt.roots {
            return Ok((accepted, it));
        }
        if n + corrections.len() > sub.nrows() {
            let mut restarted = Vec::new();
            for (_, _, c) in poles.iter().take(opt.roots + 4) {
                append(&mut restarted, expand(&basis, c));
            }
            basis = restarted;
            images.clear();
        }
        let count = basis.len();
        for v in corrections {
            append(&mut basis, v);
        }
        ensure!(
            basis.len() > count,
            "{name} Davidson space exhausted at residual {last:.3e} Eh. \
             Check for a complex root or a state dominated by doubles"
        );
    }
    bail!(
        "{name} Davidson solver did not converge in {} iterations (residual {last:.3e} Eh)",
        opt.max_iterations
    )
}
