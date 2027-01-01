//! Test-only reference in the full M_S = 0 determinant space (theory note,
//! Sec. 6.4): the SLG vector as an explicit product of geminals, `H` and the
//! zero-order `H0` as dense matrices, and
//! `E2 = <SLG| H Q (E0 - H0)^-1 Q H |SLG>` summed over the eigenstates of `H0`
//! separately for zero, one and two electrons in the virtual space. No
//! excitation case is enumerated, so this checks the case-by-case code
//! independently.

use std::collections::HashMap;

use ndarray::{Array1, Array2, Array4};

use super::partition::GeminalPartition;
use super::reference::SlgReference;
use crate::numeric::linalg::{Backend, LinAlg};

pub(super) struct BruteForce {
    /// Electronic SLG energy `<SLG|H|SLG>`.
    pub slg_energy: f64,
    pub norm: f64,
    /// `|H0 SLG - E0 SLG|`.
    pub zero_order_residual: f64,
    /// Largest `|<K|H|SLG>|` over states that replace one geminal only.
    pub e2_static: f64,
    pub e2_one_virtual: f64,
    pub e2_two_virtual: f64,
}

/// Spin orbital `p` (alpha `0..n`, beta `n..2n`) in a determinant mask.
#[inline]
fn sign_below(det: u64, t: usize) -> f64 {
    if (det & ((1u64 << t) - 1)).count_ones() % 2 == 0 {
        1.0
    } else {
        -1.0
    }
}

#[inline]
fn create(det: u64, t: usize) -> Option<(u64, f64)> {
    if det & (1 << t) != 0 {
        None
    } else {
        Some((det | (1 << t), sign_below(det, t)))
    }
}

#[inline]
fn annihilate(det: u64, t: usize) -> Option<(u64, f64)> {
    if det & (1 << t) == 0 {
        None
    } else {
        Some((det & !(1 << t), sign_below(det, t)))
    }
}

/// Matrix of `sum one(s, p, q) a+_ps a_qs + 1/2 sum two(p, q, r, s) a+_p a+_q a_s a_r`
/// (`two` is `<pq|rs>`, spin-free) in the given determinant basis.
fn operator_matrix(
    n: usize,
    basis: &[u64],
    index: &HashMap<u64, usize>,
    one: &dyn Fn(usize, usize, usize) -> f64,
    two: &dyn Fn(usize, usize, usize, usize) -> f64,
) -> Array2<f64> {
    let dim = basis.len();
    let mut m = Array2::<f64>::zeros((dim, dim));
    for (col, &det) in basis.iter().enumerate() {
        for spin in 0..2 {
            for q in 0..n {
                let Some((d1, s1)) = annihilate(det, q + spin * n) else { continue };
                for p in 0..n {
                    let v = one(spin, p, q);
                    if v == 0.0 {
                        continue;
                    }
                    let Some((d2, s2)) = create(d1, p + spin * n) else { continue };
                    if let Some(&row) = index.get(&d2) {
                        m[(row, col)] += v * s1 * s2;
                    }
                }
            }
        }
        for sr in 0..2 {
            for ss in 0..2 {
                for r in 0..n {
                    let Some((d1, s1)) = annihilate(det, r + sr * n) else { continue };
                    for s in 0..n {
                        let Some((d2, s2)) = annihilate(d1, s + ss * n) else { continue };
                        for q in 0..n {
                            let Some((d3, s3)) = create(d2, q + ss * n) else { continue };
                            for p in 0..n {
                                let v = two(p, q, r, s);
                                if v == 0.0 {
                                    continue;
                                }
                                let Some((d4, s4)) = create(d3, p + sr * n) else { continue };
                                if let Some(&row) = index.get(&d4) {
                                    m[(row, col)] += 0.5 * v * s1 * s2 * s3 * s4;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    m
}

/// Lowest eigenvalues of the full Hamiltonian in the M_S = 0 space with the
/// given number of electron pairs, and their <S^2> (electronic, no nuclear).
pub(super) fn full_ci(chem: &Array4<f64>, h: &Array2<f64>, pairs: usize, roots: usize) -> Vec<(f64, f64)> {
    let n = h.nrows();
    let strings: Vec<u64> = (0u64..(1 << n)).filter(|m| m.count_ones() as usize == pairs).collect();
    let mut basis = Vec::new();
    for &a in &strings {
        for &b in &strings {
            basis.push(a | (b << n));
        }
    }
    let index: HashMap<u64, usize> = basis.iter().enumerate().map(|(k, &d)| (d, k)).collect();
    let dirac = |p: usize, q: usize, r: usize, s: usize| chem[(p, r, q, s)];
    let hmat = operator_matrix(n, &basis, &index, &|_, p, q| h[(p, q)], &dirac);
    // S^2 = S_- S_+ + S_z (S_z + 1) with S_z = 0: S_- S_+ = sum_pq b+_p a_p a+_q b_q.
    let dim = basis.len();
    let mut s2 = Array2::<f64>::zeros((dim, dim));
    for (col, &det) in basis.iter().enumerate() {
        for q in 0..n {
            let Some((d1, s1)) = annihilate(det, q + n) else { continue };
            let Some((d2, s2a)) = create(d1, q) else { continue };
            for p in 0..n {
                let Some((d3, s3)) = annihilate(d2, p) else { continue };
                let Some((d4, s4)) = create(d3, p + n) else { continue };
                if let Some(&row) = index.get(&d4) {
                    s2[(row, col)] += s1 * s2a * s3 * s4;
                }
            }
        }
    }
    let linalg = LinAlg::new(Backend::Auto).expect("linalg");
    let (w, u) = linalg.eigh(&hmat).expect("eigh");
    (0..roots.min(dim))
        .map(|k| {
            let v = u.column(k);
            (w[k], v.dot(&s2.dot(&v)))
        })
        .collect()
}

pub(super) fn brute_force(
    chem: &Array4<f64>,
    h: &Array2<f64>,
    partition: &GeminalPartition,
    reference: &SlgReference,
    v2: bool,
) -> BruteForce {
    let n = partition.n_mo();
    let n_g = partition.n_geminal;
    let pairs = reference.geminals.len();
    assert!(2 * n <= 63);
    // Determinants with `pairs` alpha and `pairs` beta electrons.
    let strings: Vec<u64> = (0u64..(1 << n)).filter(|m| m.count_ones() as usize == pairs).collect();
    let mut basis = Vec::with_capacity(strings.len() * strings.len());
    for &a in &strings {
        for &b in &strings {
            basis.push(a | (b << n));
        }
    }
    let index: HashMap<u64, usize> = basis.iter().enumerate().map(|(k, &d)| (d, k)).collect();
    let dirac = |p: usize, q: usize, r: usize, s: usize| chem[(p, r, q, s)];
    let owner = partition.owner();
    let block_of = |p: usize| owner[p].map_or(usize::MAX, |mu| mu);

    let hmat = operator_matrix(n, &basis, &index, &|_, p, q| h[(p, q)], &dirac);
    // Zero-order Hamiltonian: geminal heff and intra-subspace repulsion; V
    // gets F^sigma and, for V2, its own repulsion.
    let local_pos = |p: usize| -> usize {
        let mu = owner[p].expect("geminal orbital");
        reference.geminals[mu].orbitals.iter().position(|&x| x == p).expect("in subspace")
    };
    let one0 = |spin: usize, p: usize, q: usize| -> f64 {
        match (owner[p], owner[q]) {
            (Some(a), Some(b)) if a == b => reference.geminals[a].heff[spin][(local_pos(p), local_pos(q))],
            (None, None) => reference.fock[spin][(p, q)],
            _ => 0.0,
        }
    };
    let two0 = |p: usize, q: usize, r: usize, s: usize| -> f64 {
        let b = block_of(p);
        if block_of(q) != b || block_of(r) != b || block_of(s) != b {
            return 0.0;
        }
        if b == usize::MAX && !v2 {
            return 0.0;
        }
        dirac(p, q, r, s)
    };
    let h0 = operator_matrix(n, &basis, &index, &one0, &two0);

    // SLG vector: apply sum_kl C_kl k+_beta l+_alpha for every geminal.
    let mut vector: HashMap<u64, f64> = HashMap::from([(0u64, 1.0)]);
    for g in &reference.geminals {
        let mut next: HashMap<u64, f64> = HashMap::new();
        for (&det, &amp) in &vector {
            for (a, &k) in g.orbitals.iter().enumerate() {
                for (b, &l) in g.orbitals.iter().enumerate() {
                    let c = g.coefficients[(a, b)];
                    if c == 0.0 {
                        continue;
                    }
                    let Some((d1, s1)) = create(det, l) else { continue };
                    let Some((d2, s2)) = create(d1, k + n) else { continue };
                    *next.entry(d2).or_insert(0.0) += amp * c * s1 * s2;
                }
            }
        }
        vector = next;
    }
    let mut v = Array1::<f64>::zeros(basis.len());
    for (det, amp) in vector {
        v[index[&det]] += amp;
    }
    let norm = v.dot(&v);
    let hv = hmat.dot(&v);
    let slg_energy = v.dot(&hv) / norm;
    let e0 = reference.zero_order_energy;
    let residual = (&h0.dot(&v) - &(&v * e0)).iter().map(|x| x * x).sum::<f64>().sqrt();
    let y = &hv - &(&v * slg_energy);

    let linalg = LinAlg::new(Backend::Auto).expect("linalg");
    let mut e2 = [0.0; 3];
    for nv in 0..=2usize {
        let idx: Vec<usize> = basis
            .iter()
            .enumerate()
            .filter(|(_, &d)| {
                let in_v = (n_g..n).filter(|&p| d & (1 << p) != 0).count()
                    + (n_g..n).filter(|&p| d & (1 << (p + n)) != 0).count();
                in_v == nv
            })
            .map(|(k, _)| k)
            .collect();
        if idx.is_empty() {
            continue;
        }
        let sub = Array2::from_shape_fn((idx.len(), idx.len()), |(a, b)| h0[(idx[a], idx[b])]);
        let ys = Array1::from_iter(idx.iter().map(|&k| y[k]));
        let (w, u) = linalg.eigh(&sub).expect("eigh");
        for k in 0..w.len() {
            let num = u.column(k).dot(&ys);
            let den = e0 - w[k];
            if den.abs() < 1.0e-8 {
                assert!(num.abs() < 1.0e-6, "coupling {num:.3e} to a degenerate zero-order state");
                continue;
            }
            e2[nv] += num * num / den;
        }
    }
    let _ = n_g;
    BruteForce {
        slg_energy,
        norm,
        zero_order_residual: residual,
        e2_static: e2[0],
        e2_one_virtual: e2[1],
        e2_two_virtual: e2[2],
    }
}
