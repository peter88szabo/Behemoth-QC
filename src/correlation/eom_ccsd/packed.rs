//! Exact spatial pair contractions for the two uses of <ab||cd> in
//! the CCSD polynomial. No four-virtual spin panels are formed.
//!
//! The particle ladder follows the symmetric/antisymmetric split of
//! Scuseria, Janssen and Schaefer, JCP 89, 7382 (1988). Unlike the
//! ground-state ladder we use orthonormal pairs and keep both matrices
//! as full pair matrices for repeated right and transposed BLAS actions.
//! The singles transformation uses a different grouping of the same
//! integrals. All three inputs have explicit transpose maps to (ac|bd).

use super::integrals::pair;
use super::tensor::{Builder, Tensor};
use crate::correlation::cc2::plan::{view, Id, PairMap, Panels};
use ndarray::Array2;
use rayon::prelude::*;
use std::f64::consts::FRAC_1_SQRT_2 as C;

#[derive(Clone, Copy)]
pub(super) struct Virtuals {
    shear: Id,
    even: Id,
    odd: Option<Id>,
    o: usize,
    v: usize,
}

/// Lower triangle in the same order used by PairMap. An antisymmetric
/// pair has no repeated-index component.
fn labels(v: usize, odd: bool) -> Vec<(usize, usize)> {
    (0..v)
        .flat_map(|a| (0..a + usize::from(!odd)).map(move |b| (a, b)))
        .collect()
}

/// Norm factor in <ab,+|G|cd,+>. A diagonal basis element occurs once.
fn norm(a: usize, b: usize) -> f64 {
    if a == b {
        C
    } else {
        1.
    }
}

impl Virtuals {
    /// Record spatial inputs before any T-dependent work. Only the
    /// contracted three-virtual results enter the subsequent singles shear.
    pub fn record(b: &mut Builder) -> Self {
        let (o, v) = (b.o, b.v);
        let plus = v * (v + 1) / 2;
        let minus = v * (v - 1) / 2;
        Self {
            shear: b.leaf(plus * v * v, 4),
            even: b.leaf(plus * plus, 4),
            odd: (minus > 0).then(|| b.leaf(minus * minus, 4)),
            o,
            v,
        }
    }

    /// Fill the bare Hamiltonian (or its tangent) from a symmetric active
    /// MO pair matrix in hartree. The leading occupied indices are active
    /// only. Neither the spin ordering nor the orbital frame changes here.
    pub fn write(&self, data: &mut Panels, g: &Array2<f64>) {
        let (o, v) = (self.o, self.v);
        let at = |a, b| pair(a + o, b + o);
        let plus = labels(v, false);
        let mut shear = vec![0.; plus.len() * v * v];
        let fill = |(row, out): (usize, &mut [f64])| {
            let (a, c) = plus[row];
            let p = at(a, c);
            for (b, x) in out.chunks_exact_mut(v).enumerate() {
                for (d, y) in x.iter_mut().enumerate() {
                    *y = g[(p, at(b, d))];
                }
            }
        };
        if shear.len() > 65536 {
            shear.par_chunks_exact_mut(v * v).enumerate().for_each(fill);
        } else {
            shear.chunks_exact_mut(v * v).enumerate().for_each(fill);
        }
        data[self.shear] = shear;
        for (id, odd) in [(Some(self.even), false), (self.odd, true)] {
            let Some(id) = id else { continue };
            let ab = labels(v, odd);
            let n = ab.len();
            let sign = if odd { -1. } else { 1. };
            let mut k = vec![0.; n * n];
            let fill = |(i, row): (usize, &mut [f64])| {
                let (a, b) = ab[i];
                for (x, &(c, d)) in row.iter_mut().zip(&ab) {
                    *x = norm(a, b)
                        * norm(c, d)
                        * (g[(at(a, c), at(b, d))] + sign * g[(at(a, d), at(b, c))]);
                }
            };
            if k.len() > 65536 {
                k.par_chunks_exact_mut(n).enumerate().for_each(fill);
            } else {
                k.chunks_exact_mut(n).enumerate().for_each(fill);
            }
            data[id] = k;
        }
    }

    /// Transpose of write, including the two occurrences of an off-diagonal
    /// spatial pair. Project the four-virtual matrix onto its symmetric
    /// part here. This also applies to the mixed derivative density.
    pub fn pullback(&self, bar: &Panels, g: &mut Array2<f64>) {
        let (o, v) = (self.o, self.v);
        let at = |a, b| pair(a + o, b + o);
        for ((a, c), row) in labels(v, false)
            .into_iter()
            .zip(bar[self.shear].chunks_exact(v * v))
        {
            let p = at(a, c);
            for (b, x) in row.chunks_exact(v).enumerate() {
                for (d, &y) in x.iter().enumerate() {
                    g[(p, at(b, d))] += y;
                }
            }
        }
        for (id, odd) in [(Some(self.even), false), (self.odd, true)] {
            let Some(id) = id else { continue };
            if bar[id].is_empty() {
                continue;
            }
            let ab = labels(v, odd);
            let sign = if odd { -1. } else { 1. };
            for (&(a, b), row) in ab.iter().zip(bar[id].chunks_exact(ab.len())) {
                for (&(c, d), &w) in ab.iter().zip(row) {
                    let x = norm(a, b) * norm(c, d) * w;
                    g[(at(a, c), at(b, d))] += x;
                    g[(at(a, d), at(b, c))] += sign * x;
                }
            }
        }
        // Only the all-virtual subset is disjoint from all other inputs.
        let pp: Vec<_> = labels(v, false)
            .into_iter()
            .map(|(a, b)| at(a, b))
            .collect();
        for (i, &p) in pp.iter().enumerate() {
            for &q in &pp[..i] {
                let w = 0.5 * (g[(p, q)] + g[(q, p)]);
                g[(p, q)] = w;
                g[(q, p)] = w;
            }
        }
    }

    /// Sum over virtual d first. Direct spin gives (ac|bd) t_id.
    /// The exchange term follows by swapping a and b on the output,
    /// since (ad|bc)=(bc|ad). This saves a four-virtual permutation.
    pub fn singles(
        b: &mut Builder,
        t: Tensor,
        slot: usize,
        exact: Option<Self>,
        fit: Option<super::ri::Factors>,
    ) -> Tensor {
        let (o, v) = (b.o, b.v);
        let rows = v * (v + 1) / 2 * v;
        let mut direct = [0; 2];
        for spin in 0..2 {
            if spin == 1 && t.id(3) == t.id(0) {
                direct[1] = direct[0];
                break;
            }
            if let Some(fit) = fit {
                direct[spin] = fit.shear(b, t.id(3 * spin));
                continue;
            }
            let x = b.matmul(
                view(
                    exact.expect("missing virtual integral source").shear,
                    rows,
                    v,
                ),
                view(t.id(3 * spin), o, v).t(),
                [rows, v, o],
                false,
                true,
            );
            direct[spin] = b.pair_map(x, PairMap::Shear { n: v, holes: o });
        }
        let mut y = b.blank("abci");
        for s in 0..16 {
            let (a, j, c, i) = (s >> 3, (s >> 2) & 1, (s >> 1) & 1, s & 1);
            let mut terms = Vec::new();
            if a == c && j == i {
                terms.push((1., direct[i]));
            }
            if a == i && j == c {
                let ex = b.perm(direct[i], [v, v, v, o], [1, 0, 2, 3]);
                terms.push((-1., ex));
            }
            if !terms.is_empty() {
                y.ids[s] = Some(b.add(&terms));
            }
        }
        // Antisymmetry on the ket converts the case where c is contracted.
        if slot == 2 {
            let ex = b.exchange(y, 2, 3);
            return b.sum(&[(-1., ex)]);
        }
        assert_eq!(slot, 3);
        y
    }

    /// sum_ef t_ij^ef <ab||ef> = 2 sum_ef t_ij^ef (ae|bf) with the
    /// spin of e,f fixed by a,b. Exchange follows by relabeling e and f
    /// in the antisymmetric spin-orbital doubles. This holds for T, R
    /// and their tangents. The residual still includes the factor 1/2.
    pub fn particles(&self, b: &mut Builder, u: Tensor) -> Tensor {
        let v = self.v;
        let rows = self.o * self.o;
        let mut y = b.blank("ijab");
        // Only the three independent residual blocks are observable.
        // On the restricted singlet branch the mixed block determines both others.
        for s in [0, 5, 15] {
            if b.singlet_only && s != 5 {
                continue;
            }
            let mut terms = Vec::new();
            for (id, odd) in [(Some(self.even), false), (self.odd, true)] {
                let Some(id) = id else { continue };
                if !odd && s != 5 {
                    continue;
                }
                let n = v * (v + 1 - 2 * usize::from(odd)) / 2;
                let x = b.pair_map(
                    u.id(s),
                    PairMap::Parity {
                        n: v,
                        odd,
                        expand: false,
                    },
                );
                let z = b.matmul(
                    view(x, rows, n),
                    view(id, n, n).t(),
                    [rows, n, n],
                    false,
                    true,
                );
                let out = b.pair_map(
                    z,
                    PairMap::Parity {
                        n: v,
                        odd,
                        expand: true,
                    },
                );
                terms.push((2., out));
            }
            if !terms.is_empty() {
                y.ids[s] = Some(b.add(&terms));
            }
        }
        y
    }
}
