//! Packed four-centre value and first-derivative panels for differentiating
//! an entire optical matrix. The Hessian OS recurrence is specialized with
//! H=0. Each shell quartet is evaluated once, with the same pure transforms
//! and the same range separation as in the reference calculation.
use super::{
    orbital_shells, packed as pair, prepared_pairs, validate_shell, CoulombDerivatives,
    OrbitalShell,
};
use crate::hamiltonian::hartree_fock::RhfBasisRepresentation as Basis;
use crate::integrals::{range_separated::CoulombKernel, ri_three_center_gradient::shell_count};
use crate::molecule::Molecule;
use anyhow::{ensure, Result};
use ndarray::{s, Array2, ArrayView2};
use rayon::prelude::*;
type Mat = Array2<f64>;
/// Expand packed rows into i,(j P) for a pair of BLAS contractions.
pub(crate) fn expand(n: usize, b: ArrayView2<'_, f64>, adjoint: bool) -> Mat {
    let rank = b.ncols();
    let mut full = Mat::zeros((n, n * rank));
    for i in 0..n {
        for j in 0..n {
            let mut row = full.slice_mut(s![i, j * rank..(j + 1) * rank]);
            row.assign(&b.row(pair(i, j)));
            if adjoint && i != j {
                row *= 0.5;
            }
        }
    }
    full
}

/// Transform an AO three-centre panel into the current MO basis, or
/// push its adjoint in the other direction. No derivative of a Cholesky
/// factor is used: the metric equation itself is differentiated below.
pub(crate) fn transform(c: &Mat, b: ArrayView2<'_, f64>, adjoint: bool) -> Mat {
    let left = if adjoint { c.view() } else { c.t() };
    let (out, n) = left.dim();
    let rank = b.ncols();
    let half = left.dot(&expand(n, b, adjoint));
    let swap = Mat::from_shape_fn((n, out * rank), |(j, ip)| {
        half[(ip / rank, j * rank + ip % rank)]
    });
    let t = left.dot(&swap);
    let mut result = Mat::zeros((pair(out, 0), rank));
    for i in 0..out {
        for j in 0..=i {
            let mut row = result.row_mut(pair(i, j));
            row.assign(&t.slice(s![i, j * rank..(j + 1) * rank]));
            if adjoint && i != j {
                row *= 2.;
            }
        }
    }
    result
}

/// A moving orbital appears on both sides of each symmetric product.
/// Differentiate just the first MO pair of G, then restore pair exchange.
pub(crate) fn rotate_pairs(g: &Mat, u: &Mat) -> Mat {
    let n = u.nrows();
    let half = u.t().dot(&expand(n, g.view(), false));
    let rank = g.ncols();
    let mut m = Mat::zeros(g.dim());
    for i in 0..n {
        for j in 0..=i {
            let mut row = m.row_mut(pair(i, j));
            row.assign(&half.slice(s![i, j * rank..(j + 1) * rank]));
            row += &half.slice(s![j, i * rank..(i + 1) * rank]);
        }
    }
    &m + &m.t()
}

/// Lower triangular shell-pair storage. For each row the last index
/// is the Cartesian displacement, preceded by the central value.
struct Panel {
    indices: Vec<usize>,
    stride: usize,
    data: Vec<f64>,
}

/// Return the global packed pairs in local Cartesian or pure-shell order.
fn coordinates([a, b]: [&OrbitalShell; 2], rep: Basis) -> Vec<(usize, usize)> {
    let na = shell_count(a.shell.l, rep);
    let nb = shell_count(b.shell.l, rep);
    (0..na)
        .flat_map(|i| {
            (0..nb).filter_map(move |j| {
                let p = a.first_function + i;
                let q = b.first_function + j;
                (p >= q).then(|| (i * nb + j, pair(p, q)))
            })
        })
        .collect()
}

/// Cache only unique pair permutations, including derivatives when
/// several Gaussian centres move with the same nucleus.
pub(crate) struct OpticalPairs {
    rows: Vec<Panel>,
    n: usize,
    coordinates: usize,
}

impl OpticalPairs {
    /// Central and explicit derivative panel sizes, without BLAS scratch.
    pub(crate) fn bytes(n: usize, nc: usize) -> u128 {
        let m = (n as u128) * (n as u128 + 1) / 2;
        8 * m * (m + 1) / 2 * (nc as u128 + 1) + 128 * m
    }

    pub(crate) fn new(
        mol: &Molecule,
        rep: Basis,
        kernel: CoulombKernel,
        limit: usize,
    ) -> Result<Self> {
        kernel.validate()?;
        let nc = mol.atom.len() * 3;
        let shells = orbital_shells(mol, rep)?;
        for s in &shells {
            validate_shell(&s.shell)?;
        }
        let n = shells
            .iter()
            .map(|s| shell_count(s.shell.l, rep))
            .sum::<usize>();
        ensure!(
            n > 0 && Self::bytes(n, nc) <= limit as u128,
            "insufficient memory for the optical ERI derivatives"
        );
        let (pairs, _) = prepared_pairs(&shells);
        let mut offsets = vec![0usize];
        let layout = pairs
            .iter()
            .map(|p| {
                let x = coordinates(p.indices.map(|i| &shells[i]), rep);
                offsets.push(offsets.last().unwrap() + x.len());
                x
            })
            .collect::<Vec<_>>();
        let count = pair(n, 0);
        ensure!(
            offsets[pairs.len()] == count,
            "incomplete shell pair layout"
        );
        let rows = pairs
            .par_iter()
            .enumerate()
            .map_init(CoulombDerivatives::<9, 0>::new, |engine, (k, bra)| {
                let [a, b] = bra.indices.map(|i| &shells[i]);
                let stride = offsets[k];
                let mut row = Panel {
                    stride,
                    indices: layout[k].iter().map(|i| i.1).collect(),
                    data: vec![
                        0.;
                        layout[k].len() * (2 * stride + layout[k].len() + 1) / 2 * (nc + 1)
                    ],
                };
                for (j, ket) in pairs[..=k].iter().enumerate() {
                    let [c, d] = ket.indices.map(|i| &shells[i]);
                    let q = [a, b, c, d].map(|s| &s.shell);
                    let atoms = [a, b, c, d].map(|s| s.atom_index);
                    engine.prepared_cartesian(
                        q,
                        [&bra.products, &ket.products],
                        [0, 1, 2, 3],
                        kernel,
                    );
                    let block = engine.finish(q.map(|s| s.l), rep);
                    let m = shell_count(c.shell.l, rep) * shell_count(d.shell.l, rep);
                    for (u, &(ab, _)) in layout[k].iter().enumerate() {
                        for (v, &(cd, _)) in layout[j].iter().enumerate() {
                            if j == k && v > u {
                                continue;
                            }
                            let eri = &block[ab * m + cd];
                            let begin = (u * stride + u * (u + 1) / 2 + offsets[j] + v) * (nc + 1);
                            let dst = &mut row.data[begin..begin + nc + 1];
                            dst[0] = eri.value;
                            for (i, &atom) in atoms.iter().enumerate().take(3) {
                                if atom != atoms[3] {
                                    for t in 0..3 {
                                        let dx = eri.derivative(i, t);
                                        dst[1 + 3 * atom + t] += dx;
                                        dst[1 + 3 * atoms[3] + t] -= dx;
                                    }
                                }
                            }
                        }
                    }
                }
                row
            })
            .collect();
        Ok(Self {
            rows,
            n,
            coordinates: nc,
        })
    }

    /// Recover one symmetric pair matrix at fixed AO labels.
    pub(crate) fn ao(&self, x: Option<usize>) -> Mat {
        let m = pair(self.n, 0);
        let mut out = Mat::zeros((m, m));
        let z = x.map_or(0, |t| t + 1);
        let mut prev = 0;
        let cols = self
            .rows
            .iter()
            .flat_map(|p| p.indices.iter().copied())
            .collect::<Vec<_>>();
        for row in &self.rows {
            for (i, &p) in row.indices.iter().enumerate() {
                for (j, &q) in cols[..=prev + i].iter().enumerate() {
                    let v = row.data
                        [(row.stride * i + i * (i + 1) / 2 + j) * (self.coordinates + 1) + z];
                    out[(p, q)] = v;
                    out[(q, p)] = v;
                }
            }
            prev += row.indices.len();
        }
        out
    }

    /// Four-index transform via four ordinary matrix multiplies.
    pub(crate) fn mo(&self, c: &Mat, x: Option<usize>) -> Mat {
        let half = transform(c, self.ao(x).view(), false);
        transform(c, half.t(), false)
    }
}
