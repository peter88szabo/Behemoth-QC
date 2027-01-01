//! Particle-hole products in the response solver's ia ordering.
//! Cache only the occupied half transform for fitted exchange. No
//! four-index MO block or dense rotation kernel is constructed.
use super::*;
use crate::hamiltonian::tddft::integral_source::PreparedExchange;

/// Even and odd amplitude kernels. For TDA both act on the same input,
/// so one half-density exchange supplies their mean without subtraction.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Part {
    Plus,
    Minus,
    Tda,
}

pub(super) struct Action<'a, 'b> {
    r: &'a Reference<'b>,
    op: &'a Operators<'b>,
    sector: Sector,
    occupied: Vec<Mat>,
    exchange: Vec<Option<PreparedExchange>>,
    pub gaps: Vec<f64>,
}

impl<'a, 'b> Action<'a, 'b> {
    /// Prepare K[C_o R^T] for repeated products at fixed orbitals, with
    /// R=C_v X^T. Orbital energy differences are in hartree.
    pub fn new(r: &'a Reference<'b>, op: &'a Operators<'b>, sector: Sector) -> Result<Self> {
        let mut occupied = vec![];
        let mut exchange = vec![];
        let mut gaps = vec![];
        for a in &r.spins {
            let co = a.c.slice(s![.., ..a.occ]).to_owned();
            let nv = r.nao() - a.occ;
            let k = if op.ax == 0. || co.ncols() == 0 || nv == 0 {
                None
            } else {
                Some(op.eri.prepare_exchange(&co)?)
            };
            for i in 0..a.occ {
                for j in a.occ..r.nao() {
                    gaps.push(a.fock[(j, j)] - a.fock[(i, i)]);
                }
            }
            occupied.push(co);
            exchange.push(k);
        }
        if !matches!(sector, Sector::Full) {
            gaps.truncate(r.nrot / 2);
        }
        Ok(Self {
            r,
            op,
            sector,
            occupied,
            exchange,
            gaps,
        })
    }

    /// Apply A+B, A-B or A to an arbitrary block. For symmetric
    /// transitions the Hartree and dielectric see the spin sum. The
    /// XC tensor couples all spins. Exchange acts on each spin separately.
    /// The single factor for exchange is (-a_x/w)*w where w=2 for RKS.
    pub fn apply(&self, x: &Mat, part: Part) -> Result<Mat> {
        let r = self.r;
        let op = self.op;
        let x = self.sector.expand(x.clone());
        let (m, k) = x.dim();
        let n = r.nao();
        ensure!(
            m == r.nrot && k > 0 && k <= Pt2Grid::ACTION_WIDTH,
            "invalid matrix-free trial shape"
        );
        let even = part != Part::Minus;
        let charge = even && !matches!(self.sector, Sector::Spin);
        let half = if part == Part::Tda { 0.5 } else { 1. };
        let mut y = if even {
            op.grid.state_action(r, &x)? * half
        } else {
            Mat::zeros(x.dim())
        };
        let mut density = if charge {
            vec![Mat::zeros((n, n)); k]
        } else {
            Vec::new()
        };
        let mut offset = 0;
        for (s, a) in r.spins.iter().enumerate() {
            let (o, v) = (a.occ, n - a.occ);
            let len = o * v;
            if len == 0 {
                continue;
            }
            let co = &self.occupied[s];
            let cv = a.c.slice(s![.., o..]);
            for i in 0..o {
                for j in 0..v {
                    let row = offset + i * v + j;
                    let gap = a.fock[(o + j, o + j)] - a.fock[(i, i)];
                    y.row_mut(row).scaled_add(gap, &x.row(row));
                }
            }
            if charge || self.exchange[s].is_some() {
                let mut halves = Vec::with_capacity(k);
                let mut factors = Vec::with_capacity(k);
                for l in 0..k {
                    let t = Mat::from_shape_fn((o, v), |(i, j)| x[(offset + i * v + j, l)]);
                    let right = r.l.matmul_views(cv, t.t());
                    let d = r.l.matmul_views(co.view(), right.t());
                    if charge {
                        density[l] += &d;
                        density[l] += &d.t();
                    }
                    if self.exchange[s].is_some() {
                        halves.push(d);
                        factors.push(right);
                    }
                }
                if let Some(exchange) = &self.exchange[s] {
                    let matrices = exchange.apply_block(op.eri, &halves, &factors)?;
                    for (l, w) in matrices.into_iter().enumerate() {
                        // The ordering K[T]_{mu nu} fixes the sign in A-B.
                        let op_k = match part {
                            Part::Plus => &w + &w.t(),
                            Part::Minus => &w - &w.t(),
                            Part::Tda => w,
                        };
                        let out =
                            r.l.matmul_views(r.l.matmul_views(co.t(), op_k.view()).view(), cv);
                        for (i, &u) in out.iter().enumerate() {
                            y[(offset + i, l)] -= op.ax * u;
                        }
                    }
                }
            }
            offset += len;
        }
        for (l, d) in density.iter().enumerate() {
            let mut j = op.eri.coulomb(d)?;
            if let Some(e) = op.solvent {
                j += &e.field.apply(d)?;
            }
            let mut row = 0;
            for (s, a) in r.spins.iter().enumerate() {
                if a.occ == 0 || a.occ == n {
                    continue;
                }
                let out = r.l.matmul_views(
                    r.l.matmul_views(self.occupied[s].t(), j.view()).view(),
                    a.c.slice(s![.., a.occ..]),
                );
                for &u in out.iter() {
                    y[(row, l)] += half * r.weight() * u;
                    row += 1;
                }
            }
        }
        Ok(self.sector.project(y, m))
    }
}
