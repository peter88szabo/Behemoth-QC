//! Production ERPA kernels `K_+-[H]` over the whole pair space, from three-index
//! factors (Cholesky or RI) -- no four-index MO array, no `O(n^2)` work per element.
//!
//! # What is assembled
//!
//! The general double commutator (`kernel_general`) splits exactly into a
//! mean-field part, a closed formula in the natural occupations and
//! `f = F^I + F^A`, and a cumulant part that needs two of the four indices
//! active. With `I = (p,q)`,
//! `J = (r,s)`, `m` the metric and `w_IJ = sqrt(m_I m_J)`:
//!
//! ```text
//! K_+ = 4 w (pq|rs) - w [(pr|qs) + (qr|ps)] + F_+ + Lambda_+
//! K_- =             - w [(pr|qs) - (qr|ps)] + F_- + Lambda_-
//! F_+- = sqrt(m_I / m_J) [ (delta_qs f_pr - delta_pr f_sq) +- (delta_ps f_rq - delta_qr f_ps) ]
//! ```
//!
//! (an RHF reference gives `m = 1`, `Lambda = 0`: singlet TDHF `A +- B`.)
//!
//! * **Coulomb**: `4 w (pq|rs) = 4 (D^T D)_IJ` with `D[Q, I] = sqrt(m_I) L^Q_pq`,
//!   one threaded GEMM over all pairs -- the same `D` the energy uses.
//! * **Exchange**: for every pair of sectors `(X, Y)`, `(pr|qs)` and `(qr|ps)`
//!   come from one GEMM each over the factor blocks of the orbital lists the
//!   two sectors use, then are gathered into the pair matrix.
//! * **Fock**: Kronecker terms, only between pairs that share an orbital.
//! * **Cumulant** (`Lambda_tuvw` of the active space): with the intermediates
//!   `Y^Q_tu = sum_vw Lambda_tuvw L^Q_vw`, `W3 = L^T Y` and the four
//!   contractions of `(t x|u y)` with rearranged `Lambda` (one GEMM each),
//!   every term of the general formula becomes a table look-up. Only pairs
//!   that touch the active space (`Aa`, `Oa`, `Av`) have such terms.
//!
//! The result is checked element by element against the dense general-formula
//! kernels in `kernel_sectors_tests`.
//!
//! # Memory
//!
//! `K_+`, `K_-` are `n_pairs^2`; the factors are held for all MO pairs
//! (`n_mo^2 x rank`); the cumulant tables are `n_mo^2 n_act^2`.

use anyhow::{ensure, Result};
use ndarray::Array2;

use super::mo_factors::MoFactors;
use super::pair_space::{PairSpace, Sector};
use super::reference::AcReference;
use crate::numeric::tensor_contractions::row_major_matrix_product_left_transposed;

/// `K_+[H]`, `K_-[H]` over the pair space (full Hamiltonian, not symmetrised),
/// plus the factor products every AC energy needs.
#[derive(Debug, Clone)]
pub struct SectorKernels {
    pub plus: Array2<f64>,
    pub minus: Array2<f64>,
    /// `g_IJ = sqrt(m_I m_J) (pq|rs) = (D^T D)_IJ`: the energy's pair Coulomb matrix.
    pub pair_coulomb: Array2<f64>,
    /// `D[Q, I] = sqrt(m_I) L^Q_pq` (rank x n_pairs): the factorised `g` ACn uses.
    pub scaled_factors: Array2<f64>,
}

/// `X^T Y` for factor-major `X: rank x m`, `Y: rank x n` (threaded CBLAS).
fn transpose_product(x: &Array2<f64>, y: &Array2<f64>) -> Array2<f64> {
    let rank = x.nrows();
    let (m, n) = (x.ncols(), y.ncols());
    let x = x.as_standard_layout();
    let y = y.as_standard_layout();
    let mut out = vec![0.0; m * n];
    row_major_matrix_product_left_transposed(rank, m, n, x.as_slice().unwrap(), y.as_slice().unwrap(), &mut out);
    Array2::from_shape_vec((m, n), out).expect("product shape")
}

/// Factor columns `L^Q_{x y}` for every `x in left`, `y in right`, factor-major,
/// column `i * right.len() + j`.
fn gather(factors: &MoFactors, left: &[usize], right: &[usize]) -> Array2<f64> {
    let n = factors.right.len();
    let rank = factors.rank();
    let mut out = Array2::<f64>::zeros((rank, left.len() * right.len()));
    for (i, &x) in left.iter().enumerate() {
        for (j, &y) in right.iter().enumerate() {
            let column = factors.values.column(x * n + y);
            out.column_mut(i * right.len() + j).assign(&column);
        }
    }
    out
}

/// Distinct orbitals in order of first appearance, and the position map.
fn distinct(indices: impl Iterator<Item = usize>, n_mo: usize) -> (Vec<usize>, Vec<usize>) {
    let mut list = Vec::new();
    let mut position = vec![usize::MAX; n_mo];
    for p in indices {
        if position[p] == usize::MAX {
            position[p] = list.len();
            list.push(p);
        }
    }
    (list, position)
}

/// Builds `K_+[H]` and `K_-[H]`. `factors` must cover all MOs on both sides
/// (`MoFactors::transform(.., all, all)`).
pub fn full_kernels(reference: &AcReference, pairs: &PairSpace, factors: &MoFactors) -> Result<SectorKernels> {
    let n_mo = reference.number_of_orbitals();
    ensure!(
        factors.left.len() == n_mo && factors.right.len() == n_mo,
        "sector kernels need factors over all {n_mo} MOs"
    );
    let dimension = pairs.len();
    let metric: Vec<f64> = pairs.pairs.iter().map(|pair| pair.metric).collect();
    let root: Vec<f64> = metric.iter().map(|m| m.sqrt()).collect();

    // Coulomb: K_+ = 4 D^T D, D = sqrt(e m) L with e the convention's energy
    // scale (spin orbitals: 4 D^T D = 2 w (pq|rs), the spin-orbital Coulomb
    // term, and D^T D = g/2 carries the 1/2 of the spin-orbital energy).
    let energy_scale = reference.convention.energy_scale();
    let half = reference.convention.density_scale();
    let mut d = gather_pairs(factors, pairs);
    for (i, column) in d.columns_mut().into_iter().enumerate() {
        let scale = (energy_scale * metric[i]).sqrt();
        column.into_iter().for_each(|value| *value *= scale);
    }
    let coulomb = transpose_product(&d, &d);
    let mut plus = &coulomb * 4.0;
    let mut minus = Array2::<f64>::zeros((dimension, dimension));

    // Exchange, sector pair by sector pair.
    let sectors = [Sector::Aa, Sector::Oa, Sector::Av, Sector::Ov];
    for &x in &sectors {
        let (x_start, x_end) = pairs.range(x);
        if x_end == x_start {
            continue;
        }
        let (px, px_pos) = distinct(pairs.pairs[x_start..x_end].iter().map(|pair| pair.p), n_mo);
        let (qx, qx_pos) = distinct(pairs.pairs[x_start..x_end].iter().map(|pair| pair.q), n_mo);
        for &y in &sectors {
            let (y_start, y_end) = pairs.range(y);
            if y_end == y_start {
                continue;
            }
            let (py, py_pos) = distinct(pairs.pairs[y_start..y_end].iter().map(|pair| pair.p), n_mo);
            let (qy, qy_pos) = distinct(pairs.pairs[y_start..y_end].iter().map(|pair| pair.q), n_mo);
            // (pr|qs): rows (p in X.p, r in Y.p), columns (q in X.q, s in Y.q).
            let direct = transpose_product(&gather(factors, &px, &py), &gather(factors, &qx, &qy));
            // (qr|ps): rows (q in X.q, r in Y.p), columns (p in X.p, s in Y.q).
            let crossed = transpose_product(&gather(factors, &qx, &py), &gather(factors, &px, &qy));
            for i in x_start..x_end {
                let (p, q) = (pairs.pairs[i].p, pairs.pairs[i].q);
                for j in y_start..y_end {
                    let (r, s) = (pairs.pairs[j].p, pairs.pairs[j].q);
                    let e1 = direct[(px_pos[p] * py.len() + py_pos[r], qx_pos[q] * qy.len() + qy_pos[s])];
                    let e2 = crossed[(qx_pos[q] * py.len() + py_pos[r], px_pos[p] * qy.len() + qy_pos[s])];
                    let w = root[i] * root[j];
                    plus[(i, j)] -= w * (e1 + e2);
                    minus[(i, j)] -= w * (e1 - e2);
                }
            }
        }
    }

    // Cumulant tables (two-active-index contractions and F^Lambda).
    let tables = if reference.active.is_empty() { None } else { Some(CumulantTables::build(reference, factors)) };
    let f_lambda = |m: usize, n: usize| -> f64 {
        match (&tables, tables.as_ref().and_then(|t| t.position[m])) {
            (Some(t), Some(tm)) => t.f_lambda[(tm, n)],
            _ => 0.0,
        }
    };

    // Fock terms (mean field f, and the cumulant part F^Lambda of the
    // generalised Fock): only pairs sharing an orbital. F^Lambda also couples
    // Oa and Av pairs to Ov pairs, so it is applied here, over all pairs.
    let f = &reference.fock;
    for (i, left) in pairs.pairs.iter().enumerate() {
        let (p, q) = (left.p, left.q);
        for (j, right) in pairs.pairs.iter().enumerate() {
            let (r, s) = (right.p, right.q);
            if q != s && p != r && q != r && p != s {
                continue;
            }
            let mut direct = 0.0;
            if q == s {
                direct += f[(p, r)];
            }
            if p == r {
                direct -= f[(s, q)];
            }
            let mut swapped = 0.0;
            if p == s {
                swapped += f[(r, q)];
            }
            if q == r {
                swapped -= f[(p, s)];
            }
            let scale = (metric[i] / metric[j]).sqrt();
            plus[(i, j)] += scale * (direct + swapped);
            minus[(i, j)] += scale * (direct - swapped);
            // -delta_ad F^L_bc - delta_bc F^L_ad with A: (a,b,c,d) = (q,p,r,s),
            // B: (q,p,s,r); A = D/2, B = -D/2.
            let mut a_lambda = 0.0;
            if q == s {
                a_lambda -= f_lambda(p, r);
            }
            if p == r {
                a_lambda -= f_lambda(q, s);
            }
            let mut b_lambda = 0.0;
            if q == r {
                b_lambda -= f_lambda(p, s);
            }
            if p == s {
                b_lambda -= f_lambda(q, r);
            }
            let (a_term, b_term) = (half * a_lambda, -half * b_lambda);
            let norm = 1.0 / (metric[i] * metric[j]).sqrt();
            plus[(i, j)] += (a_term + b_term) * norm;
            minus[(i, j)] += (a_term - b_term) * norm;
        }
    }

    // Two-active-index cumulant terms.
    if let Some(tables) = &tables {
        add_cumulant_terms(tables, pairs, half, &mut plus, &mut minus);
    }
    Ok(SectorKernels { plus, minus, pair_coulomb: coulomb, scaled_factors: d })
}

/// `L^Q_pq` for every pair, factor-major, column = pair index.
pub fn gather_pairs(factors: &MoFactors, pairs: &PairSpace) -> Array2<f64> {
    let n = factors.right.len();
    let mut out = Array2::<f64>::zeros((factors.rank(), pairs.len()));
    for (i, pair) in pairs.pairs.iter().enumerate() {
        out.column_mut(i).assign(&factors.values.column(pair.p * n + pair.q));
    }
    out
}

/// Contractions of the active cumulant `Lambda_tuvw` with the factors that the
/// cumulant part of the general double commutator needs (see the module note).
struct CumulantTables {
    n: usize,
    na: usize,
    position: Vec<Option<usize>>,
    /// `F^Lambda_{t n} = sum_{uvw} (n u|v w) Lambda_tuvw` (t active position).
    f_lambda: Array2<f64>,
    /// `W3[(b,c),(t,u)] = sum_vw (bc|vw) Lambda_tuvw`.
    w3: Array2<f64>,
    /// `W5[(c,a),(d,b)] = sum_pr (pc|ra) Lambda_pdrb`, etc. (p, r, d, b active).
    w5: Array2<f64>,
    w6: Array2<f64>,
    w7: Array2<f64>,
    w8: Array2<f64>,
}

impl CumulantTables {
    fn build(reference: &AcReference, factors: &MoFactors) -> Self {
        let n = reference.number_of_orbitals();
        let active = &reference.active;
        let na = active.len();
        let lambda = &reference.active_cumulant;
        let all: Vec<usize> = (0..n).collect();
        let mut position = vec![None; n];
        for (k, &t) in active.iter().enumerate() {
            position[t] = Some(k);
        }
        // Y^Q_tu = sum_vw Lambda_tuvw L^Q_vw  (rank x na^2).
        let l_aa = gather(factors, active, active);
        let lambda_matrix =
            Array2::from_shape_fn((na * na, na * na), |(tu, vw)| lambda[(tu / na, tu % na, vw / na, vw % na)]);
        let y = l_aa.dot(&lambda_matrix.t());
        // W3 = L^T Y over all MO pairs (factors.values is already (rank, n*n)).
        let w3 = transpose_product(&factors.values, &y);
        let mut f_lambda = Array2::<f64>::zeros((na, n));
        for t in 0..na {
            for m in 0..n {
                f_lambda[(t, m)] = (0..na).map(|u| w3[(m * n + active[u], t * na + u)]).sum();
            }
        }
        // E[(x,y),(p,r)] = (t_p x | t_r y) from G = LA^T LA.
        let l_a_all = gather(factors, active, &all);
        let g = transpose_product(&l_a_all, &l_a_all);
        let e = Array2::from_shape_fn((n * n, na * na), |(xy, pr)| {
            let (x, yy, p, r) = (xy / n, xy % n, pr / na, pr % na);
            g[(p * n + x, r * n + yy)]
        });
        let rearranged = |f: &dyn Fn(usize, usize, usize, usize) -> f64| -> Array2<f64> {
            Array2::from_shape_fn((na * na, na * na), |(pr, db)| f(pr / na, pr % na, db / na, db % na))
        };
        let w5 = e.dot(&rearranged(&|p, r, d, b| lambda[(p, d, r, b)]));
        let w6 = e.dot(&rearranged(&|p, r, c, b| lambda[(c, p, r, b)]));
        let w7 = e.dot(&rearranged(&|p, s, d, a| lambda[(p, d, a, s)]));
        let w8 = e.dot(&rearranged(&|p, s, c, a| lambda[(c, p, a, s)]));
        Self { n, na, position, f_lambda, w3, w5, w6, w7, w8 }
    }

    /// The two-active-index part of `D^Lambda(a,b,c,d)` (the `F^Lambda` part is
    /// applied with the Fock terms).
    fn two_index_terms(&self, a: usize, b: usize, c: usize, d: usize) -> f64 {
        let (n, na) = (self.n, self.na);
        let (pa, pb, pc, pd) = (self.position[a], self.position[b], self.position[c], self.position[d]);
        let mut value = 0.0;
        if let (Some(ta), Some(td)) = (pa, pd) {
            value += self.w3[(b * n + c, ta * na + td)]; //  sum_rs (bc|rs) Lambda_adrs
            value += self.w7[(c * n + b, td * na + ta)]; //  sum_ps (pc|bs) Lambda_pdas
        }
        if let (Some(tc), Some(tb)) = (pc, pb) {
            value += self.w3[(d * n + a, tc * na + tb)]; //  sum_rs (da|rs) Lambda_cbrs
            value += self.w6[(d * n + a, tc * na + tb)]; //  sum_pr (dp|ra) Lambda_cprb
        }
        if let (Some(td), Some(tb)) = (pd, pb) {
            value -= self.w5[(c * n + a, td * na + tb)]; // -sum_pr (pc|ra) Lambda_pdrb
        }
        if let (Some(tc), Some(ta)) = (pc, pa) {
            value -= self.w8[(d * n + b, tc * na + ta)]; // -sum_ps (dp|bs) Lambda_cpas
        }
        value
    }
}

/// Adds the two-active-index cumulant terms, `K_+- += (A +- B)/sqrt(m_I m_J)`
/// with `A = 1/2 D(q,p,r,s)`, `B = -1/2 D(q,p,s,r)`. Each needs two of the four
/// orbitals active, which never holds when either pair is inactive-virtual.
fn add_cumulant_terms(tables: &CumulantTables, pairs: &PairSpace, half: f64, plus: &mut Array2<f64>, minus: &mut Array2<f64>) {
    let touching: Vec<usize> = (0..pairs.len()).filter(|&i| pairs.pairs[i].sector != Sector::Ov).collect();
    for &i in &touching {
        let left = pairs.pairs[i];
        for &j in &touching {
            let right = pairs.pairs[j];
            let a = half * tables.two_index_terms(left.q, left.p, right.p, right.q);
            let b = -half * tables.two_index_terms(left.q, left.p, right.q, right.p);
            let scale = 1.0 / (left.metric * right.metric).sqrt();
            plus[(i, j)] += (a + b) * scale;
            minus[(i, j)] += (a - b) * scale;
        }
    }
}
