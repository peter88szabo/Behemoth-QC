//! Implicit nuclear derivatives for the geometry-dependent EEQ2019
//! charges used by the molecular D4 dispersion. The charge constraint
//! and its Lagrange multiplier are retained in every linear solve.

use super::{
    apply_cn_ceiling, build_eeq_matrix, cn_ceiling_derivative, covalent_radius,
    eeq_rhs_derivative_wrt_capped_cn, eeq_species, parameters, raw_coordination_numbers,
    CN_CUTOFF_SQUARED, CN_REGULARIZATION, CN_STEEPNESS,
};
use crate::{
    dispersion::hessian::{Bond, Jet},
    molecule::Molecule,
    numeric::linalg::{Backend, LinAlg},
};
use anyhow::{ensure, Result};
use ndarray::{s, Array2};

/// b(c)=-chi+k c/(sqrt(c)+eps), c the smoothly capped raw count.
/// Return db/draw and d²b/draw². At an isolated atom the raw count is
/// constant at zero. Retain the regularized slope from the gradient,
/// with a vanishing second chain contribution on that constant branch.
fn slopes(k: f64, raw: f64) -> (f64, f64) {
    let c = apply_cn_ceiling(raw);
    let s = c.max(0.).sqrt();
    let ds = cn_ceiling_derivative(raw);
    let b1 = eeq_rhs_derivative_wrt_capped_cn(k, c);
    let b2 = if s == 0. {
        0.
    } else {
        -k * (s + 3. * CN_REGULARIZATION) / (4. * s * (s + CN_REGULARIZATION).powi(3))
    };
    (b1 * ds, b2 * ds * ds - b1 * ds * (1. - ds))
}

/// For A z=b at fixed molecular charge, solve A z_X=b_X-A_X z
/// and A lambda=(dE/dq,0) with one symmetric indefinite factorization.
/// Add lambda^t (b_XY-A_XY z-A_X z_Y-A_Y z_X) in Eh/bohr² and return
/// dq/dR in electrons/bohr. The ordinary J^t H J term, including all
/// charge/CN/distances cross derivatives, is formed by the caller.
/// The second response z_XY is never stored or solved individually.
pub(crate) fn charge_hessian_response(
    mol: &Molecule,
    q: &[f64],
    bar: &[f64],
    h: &mut Array2<f64>,
) -> Result<Array2<f64>> {
    let n = mol.atom.len();
    let dim = 3 * n;
    ensure!(
        n > 0 && q.len() == n && bar.len() == n && h.dim() == (dim, dim),
        "EEQ Hessian dimensions differ"
    );
    let params = parameters()?;
    let z = eeq_species(mol, params)?;
    let raw = raw_coordination_numbers(mol)?;
    let a = build_eeq_matrix(mol, params, &z);
    let mut rhs = Array2::zeros((n + 1, dim + 1));
    let mut cn = Array2::<f64>::zeros((n, dim));
    let mut terms = Vec::new();
    let mut b = Vec::new();
    for i in 0..n {
        rhs[(i, dim)] = bar[i];
        b.push(slopes(params.cn_scaling[z[i]], raw[i]));
        for j in 0..i {
            let edge = Bond::new(mol, i, j);
            ensure!(edge.u >= 1e-12, "coincident centres in EEQ curvature");
            let r = Jet::<1>::variable(edge.u, 0).sqrt();
            let width =
                (params.charge_width[z[i]].powi(2) + params.charge_width[z[j]].powi(2)).sqrt();
            let v = (r / width).erf() / r;
            // The EEQ count is distinct from the electronegativity-
            // weighted D4 count, with its own steepness and ceiling.
            let count = if edge.u <= CN_CUTOFF_SQUARED {
                let rad = covalent_radius(mol.atom[i].nproton as usize)?
                    + covalent_radius(mol.atom[j].nproton as usize)?;
                0.5 * (1. + (-CN_STEEPNESS * (r - rad) / rad).erf())
            } else {
                Jet::constant(0.)
            };
            for (x, u) in edge.slopes() {
                rhs[(i, x)] -= v.d[0] * u * q[j];
                rhs[(j, x)] -= v.d[0] * u * q[i];
                cn[(i, x)] += count.d[0] * u;
                cn[(j, x)] += count.d[0] * u;
            }
            terms.push((edge, v, count));
        }
    }
    for i in 0..n {
        for x in 0..dim {
            rhs[(i, x)] += b[i].0 * cn[(i, x)]
        }
    }
    let l = LinAlg::new(Backend::Auto)?;
    let (values, vectors) = l.eigh_divide_conquer(&a)?;
    let mut tmp = l.matmul_views(vectors.t(), rhs.view());
    for (mut row, &eig) in tmp.rows_mut().into_iter().zip(&values) {
        ensure!(
            eig.is_finite() && eig.abs() > 1e-14,
            "singular EEQ charge-response matrix"
        );
        row /= eig;
    }
    let response = l.matmul(&vectors, &tmp);
    let residual = l.matmul(&a, &response) - rhs;
    ensure!(
        residual.iter().all(|x| x.is_finite() && x.abs() < 1e-9),
        "unconverged EEQ charge or adjoint response"
    );
    let adj = response.column(dim);
    let dq = response.slice(s![..n, ..dim]);
    let mut weighted = cn.clone();
    for i in 0..n {
        weighted.row_mut(i).mapv_inplace(|v| v * adj[i] * b[i].1)
    }
    *h += &l.matmul_views(cn.t(), weighted.view());
    for (edge, v, count) in terms {
        let (i, j) = (edge.i, edge.j);
        edge.curvature(h, adj[i] * b[i].0 + adj[j] * b[j].0, count);
        edge.curvature(h, -(adj[i] * q[j] + adj[j] * q[i]), v);
        for (x, u) in edge.slopes() {
            for y in 0..dim {
                let e = -v.d[0] * u * (adj[i] * dq[(j, y)] + adj[j] * dq[(i, y)]);
                h[(x, y)] += e;
                h[(y, x)] += e;
            }
        }
    }
    Ok(dq.to_owned())
}
