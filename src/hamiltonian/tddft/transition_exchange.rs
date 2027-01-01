//! Exact exchange with a nonsymmetric real transition density.
//!
//! Write P=(a,b), Q=(c,d) for canonical AO pairs. For Q<P a single
//! integral g=(ab|cd) contributes
//!
//!   K_ac += g T_bd,  K_ad += g T_bc,
//!   K_bc += g T_ad,  K_bd += g T_ac.
//!
//! Interchanging the pairs gives the same four updates with T transposed
//! and the output transposed. Process T and T^T side by side, then fold
//! the outputs together. Their antisymmetric information must survive
//! until the caller forms A-B. Equal indices within either pair remove
//! duplicates. On P=Q the two orientations coincide and take half weight.
//! AO integrals are in hartree and the transition densities are dimensionless.

use crate::molecule_integrals::PackedAoEri;
use crate::numeric::parallel::contiguous_cost_balanced_ranges;
use ndarray::Array2;
use rayon::prelude::*;

/// Contract at most four trials per packed integral pass. This bounds
/// worker scratch regardless of the eigensolver's subspace dimension.
/// Common widths one and two have no unused lanes.
pub(super) fn contract(trials: &[Array2<f64>], eri: &PackedAoEri) -> Vec<Array2<f64>> {
    let n = eri.number_of_aos();
    if n == 0 {
        return vec![Array2::zeros((0, 0)); trials.len()];
    }
    let pairs: Vec<_> = (0..n).flat_map(|a| (0..=a).map(move |b| (a, b))).collect();
    let mut result = Vec::with_capacity(trials.len());
    for block in trials.chunks(4) {
        let answers = match block.len() {
            1 => packed::<2>(eri, &pairs, block),
            2 => packed::<4>(eri, &pairs, block),
            _ => packed::<8>(eri, &pairs, block),
        };
        result.extend(answers);
    }
    result
}

/// The even lanes hold T, the odd ones T^T. Work for pair p is proportional
/// to the p+1 integrals in its row. Use deterministic contiguous partitions,
/// with a 48 MiB target for all partial matrices combined. No thread writes
/// into another thread's matrix. A single partial is the minimum allocation.
fn packed<const L: usize>(
    eri: &PackedAoEri,
    pairs: &[(usize, usize)],
    trials: &[Array2<f64>],
) -> Vec<Array2<f64>> {
    let n = eri.number_of_aos();
    let mut t = vec![[0.; L]; n * n];
    for (j, trial) in trials.iter().enumerate() {
        // Logical indexing also covers Fortran-order outer products.
        for ((a, b), &v) in trial.indexed_iter() {
            t[a * n + b][2 * j] = v;
            t[b * n + a][2 * j + 1] = v;
        }
    }
    let bytes = n * n * std::mem::size_of::<[f64; L]>();
    let groups = (48 * 1024 * 1024 / bytes).clamp(1, 16);
    let costs: Vec<_> = (1..=pairs.len() as u64).collect();
    let ranges = contiguous_cost_balanced_ranges(&costs, if n < 16 { 1 } else { groups });
    let partials: Vec<_> = ranges
        .into_par_iter()
        .map(|range| {
            // All rows updated by P=(a,b) have index <=a.
            let rows = pairs[range.end - 1].0 + 1;
            let mut out = vec![[0.; L]; rows * n];
            for p in range {
                let (a, b) = pairs[p];
                let row = eri.pair_row(p);
                let ta = &t[a * n..(a + 1) * n];
                let (lo, hi) = out.split_at_mut(a * n);
                let ka = &mut hi[..n];
                if a == b {
                    diagonal(a, row, ta, ka);
                } else {
                    let tb = &t[b * n..(b + 1) * n];
                    let kb = &mut lo[b * n..(b + 1) * n];
                    off_diagonal(a, b, row, ta, tb, ka, kb);
                }
            }
            out
        })
        .collect();
    let mut result = vec![Array2::zeros((n, n)); trials.len()];
    for partial in partials {
        for (i, lanes) in partial.iter().enumerate() {
            let (a, b) = (i / n, i % n);
            for (j, k) in result.iter_mut().enumerate() {
                k[(a, b)] += lanes[2 * j];
                k[(b, a)] += lanes[2 * j + 1];
            }
        }
    }
    result
}

/// P=(a,a) has only one outer orientation. The inner diagonal Q=(c,c)
/// also has only one orientation. All other Q update two columns of K.
fn diagonal<const L: usize>(a: usize, row: &[f64], t: &[[f64; L]], k: &mut [[f64; L]]) {
    let mut pos = 0;
    for c in 0..=a {
        for d in 0..c {
            let g = row[pos + d];
            for j in 0..L {
                k[c][j] += g * t[d][j];
                k[d][j] += g * t[c][j];
            }
        }
        let g = if c == a {
            0.5 * row[pos + c]
        } else {
            row[pos + c]
        };
        for j in 0..L {
            k[c][j] += g * t[c][j];
        }
        pos += c + 1;
    }
}

/// P=(a,b), a>b. Rows c<a of the inner triangle are complete. Row
/// c=a stops at b, so its final integral belongs to the pair diagonal.
/// Sweep the packed ERIs sequentially, updating rows a and b together.
#[inline]
fn off_diagonal<const L: usize>(
    a: usize,
    b: usize,
    row: &[f64],
    ta: &[[f64; L]],
    tb: &[[f64; L]],
    ka: &mut [[f64; L]],
    kb: &mut [[f64; L]],
) {
    let mut pos = 0;
    for c in 0..=a {
        let last = if c == a { b } else { c };
        let gac = ta[c];
        let gbc = tb[c];
        let g = &row[pos..pos + last];
        let mut ac = [0.; L];
        let mut bc = [0.; L];
        // The independent lane updates handle both pair orientations
        // and all current trial vectors with a single integral load.
        let (ta_d, tb_d) = (&ta[..last], &tb[..last]);
        let (ka_d, kb_d) = (&mut ka[..last], &mut kb[..last]);
        for d in 0..last {
            let v = g[d];
            for j in 0..L {
                ac[j] += v * tb_d[d][j];
                bc[j] += v * ta_d[d][j];
                ka_d[d][j] += v * gbc[j];
                kb_d[d][j] += v * gac[j];
            }
        }
        let v = row[pos + last];
        if c < a {
            for j in 0..L {
                ka[c][j] += ac[j] + v * gbc[j];
                kb[c][j] += bc[j] + v * gac[j];
            }
        } else {
            // P=Q with a>b has two inner orientations and half weight.
            let half = 0.5 * v;
            for j in 0..L {
                ka[a][j] += ac[j] + half * tb[b][j];
                kb[a][j] += bc[j] + half * ta[b][j];
                ka[b][j] += half * gbc[j];
                kb[b][j] += half * gac[j];
            }
        }
        pos += last + 1;
    }
}

#[cfg(test)]
mod tests {
    use super::super::{transition_exchange, transition_exchange_block};
    use super::*;
    use anyhow::Result;

    /// A literal four-index sum sets the reference independently of the
    /// multiplicity of each packed integral. Use a nonsymmetric matrix,
    /// its transpose, a skew matrix and a final non-full column group.
    #[test]
    fn transition_exchange_preserves_both_channels() -> Result<()> {
        for n in [1, 2, 5, 17, 26] {
            let mut eri = PackedAoEri::zeros(n);
            for (p, g) in eri.values_mut().iter_mut().enumerate() {
                *g = ((2 * p + 1) as f64).cos() / (n as f64);
            }
            let t = Array2::from_shape_fn((n, n), |(i, j)| ((7 * i + 11 * j + 2) as f64).sin());
            let mut trials = vec![
                t.clone(),
                t.clone().reversed_axes(),
                &t - &t.t(),
                &t + &t.t(),
            ];
            for phase in 1..=5 {
                trials.push(t.mapv(|v| (v * phase as f64).cos()));
            }
            let reference: Vec<_> = trials
                .iter()
                .map(|t| {
                    Array2::from_shape_fn((n, n), |(a, c)| {
                        let mut sum = 0.;
                        for b in 0..n {
                            for d in 0..n {
                                sum += t[(b, d)] * eri.get(a, b, c, d);
                            }
                        }
                        sum
                    })
                })
                .collect();
            for width in [1, 2, 3, 4, 7, 9] {
                let block = transition_exchange_block(&trials[..width], &eri)?;
                assert_eq!(block.len(), width);
                for (j, m) in block.iter().enumerate() {
                    let error = m
                        .iter()
                        .zip(&reference[j])
                        .map(|(x, y)| (x - y).abs())
                        .fold(0., f64::max);
                    assert!(
                        error < 2e-12,
                        "n={n} width={width} column={j} error={error}"
                    );
                }
            }
            let k = transition_exchange(&trials[1], &eri)?;
            assert!(k
                .iter()
                .zip(reference[0].t())
                .all(|(a, b)| (a - b).abs() < 2e-12));
            assert!(transition_exchange_block(&[], &eri).is_err());
            assert!(transition_exchange(&Array2::zeros((n + 1, n)), &eri).is_err());
        }
        Ok(())
    }
}
