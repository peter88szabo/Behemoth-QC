//! Fixed linear changes of pair coordinates for a contraction plan.
//! Each map has a Euclidean transpose. The derivative graph therefore
//! uses the same operation on a tangent and its transpose on an adjoint.

use rayon::prelude::*;
use std::f64::consts::FRAC_1_SQRT_2 as C;

#[derive(Clone, Copy, Debug)]
pub(in crate::correlation) enum PairMap {
    /// Last two axes (a,b). The symmetric basis includes a=b and the
    /// antisymmetric basis omits it. Rows preceding the pair are independent.
    Parity { n: usize, odd: bool, expand: bool },
    /// Expand a lower triangle over (a,c) to a,b,c,i, preserving b and i.
    /// No normalization. The transpose sums the two off-diagonal weights.
    Shear { n: usize, holes: usize },
}

impl PairMap {
    /// Number of real components in one transformed output. A zero
    /// antisymmetric sector is omitted when the graph is built.
    pub(in crate::correlation) fn output(self, input: usize) -> usize {
        match self {
            Self::Parity { n, odd, expand } => {
                let pairs = n * (n + 1 - 2 * usize::from(odd)) / 2;
                if expand {
                    input / pairs * n * n
                } else {
                    input / (n * n) * pairs
                }
            }
            Self::Shear { n, holes } => n * n * n * holes,
        }
    }

    /// Accumulate P x (or P^T x in reverse) in an existing output.
    /// The two parity sectors are isometries on their respective ranges.
    pub(in crate::correlation) fn apply(self, dst: &mut Vec<f64>, src: &[f64], reverse: bool) {
        if src.is_empty() {
            return;
        }
        match self {
            Self::Parity { n, odd, expand } => {
                let expand = expand ^ reverse;
                let pairs = n * (n + 1 - 2 * usize::from(odd)) / 2;
                let (ins, outs) = if expand {
                    (pairs, n * n)
                } else {
                    (n * n, pairs)
                };
                let sign = if odd { -1. } else { 1. };
                if dst.is_empty() {
                    dst.resize(src.len() / ins * outs, 0.);
                }
                let row = |(to, from): (&mut [f64], &[f64])| {
                    let mut k = 0;
                    for a in 0..n {
                        for b in 0..a {
                            if expand {
                                let x = C * from[k];
                                to[a * n + b] += x;
                                to[b * n + a] += sign * x;
                            } else {
                                to[k] += C * (from[a * n + b] + sign * from[b * n + a]);
                            }
                            k += 1;
                        }
                        if !odd {
                            if expand {
                                to[a * n + a] += from[k];
                            } else {
                                to[k] += from[a * n + a];
                            }
                            k += 1;
                        }
                    }
                };
                if src.len() > 65536 {
                    dst.par_chunks_exact_mut(outs)
                        .zip_eq(src.par_chunks_exact(ins))
                        .for_each(row);
                } else {
                    dst.chunks_exact_mut(outs)
                        .zip(src.chunks_exact(ins))
                        .for_each(row);
                }
            }
            Self::Shear { n, holes: o } => {
                let p = n * (n + 1) / 2;
                if reverse {
                    if dst.is_empty() {
                        dst.resize(p * n * o, 0.);
                    }
                    // Partition by the larger member of the pair, so even
                    // the transpose has disjoint output blocks.
                    let mut rest = dst.as_mut_slice();
                    let mut spans = Vec::with_capacity(n);
                    for a in 0..n {
                        let (block, tail) = rest.split_at_mut((a + 1) * n * o);
                        spans.push(block);
                        rest = tail;
                    }
                    let row = |(a, block): (usize, &mut [f64])| {
                        for c in 0..=a {
                            for b in 0..n {
                                let j = ((a * n + b) * n + c) * o;
                                let k = ((c * n + b) * n + a) * o;
                                let out = &mut block[(c * n + b) * o..(c * n + b + 1) * o];
                                for i in 0..o {
                                    out[i] += src[j + i] + if a == c { 0. } else { src[k + i] };
                                }
                            }
                        }
                    };
                    if src.len() > 65536 {
                        spans.into_par_iter().enumerate().for_each(row);
                    } else {
                        spans.into_iter().enumerate().for_each(row);
                    }
                } else {
                    if dst.is_empty() {
                        dst.resize(n * n * n * o, 0.);
                    }
                    let row = |(a, block): (usize, &mut [f64])| {
                        for b in 0..n {
                            for c in 0..n {
                                let x = a.max(c);
                                let j = ((x * (x + 1) / 2 + a.min(c)) * n + b) * o;
                                let out = &mut block[(b * n + c) * o..(b * n + c + 1) * o];
                                for i in 0..o {
                                    out[i] += src[j + i];
                                }
                            }
                        }
                    };
                    if src.len() > 65536 {
                        dst.par_chunks_exact_mut(n * n * o)
                            .enumerate()
                            .for_each(row);
                    } else {
                        dst.chunks_exact_mut(n * n * o).enumerate().for_each(row);
                    }
                }
            }
        }
    }
}
