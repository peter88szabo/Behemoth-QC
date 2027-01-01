//! Transition densities `<bra| ... |ket>` between two CI roots, up to
//! two-body: what the QD-NEVPT2 couplings need.
//!
//! The off-diagonal element of the QD-NEVPT2 effective Hamiltonian is the
//! perturber *norm* with the state densities replaced by transition ones
//! ([`super::quasi_degenerate`]). Every SC-NEVPT2 norm uses at most
//! `gamma`, `<E E>` and their normal-ordered and hole forms -- the 3-body
//! densities enter only the commutators, which stay the ket root's own -- so
//! no transition 3-RDM is built:
//!
//! ```text
//! gamma[p,q]   = <bra|E_pq|ket>              = sum_I bra_I <I|E_pq|ket>
//! t2[p,q,r,s]  = <bra|E_pq E_rs|ket>         = sum_I <I|E_qp|bra> <I|E_rs|ket>
//! ```
//!
//! summed over blocks of determinants (one GEMM per block, nothing
//! full-length stored). The derived densities are the same formulas as a
//! state's ([`ActiveTensors::derive_two_body`]) with the pure-delta terms
//! multiplied by `<bra|ket>`, which is 0 between different roots: the
//! constant parts of `E~_pq = 2 d_pq - E_qp` do not connect orthogonal states.

use anyhow::{ensure, Result};
use rayon::prelude::*;

use super::active_products::{ActiveTensors, DensityTimings};
use crate::correlation::casscf::determinant_block_gather::gather_single_excitations;
use crate::correlation::casscf::strings::ExcitationTable;
use crate::numeric::tensor_contractions::row_major_matrix_product_left_transposed;

const BLOCK: usize = 512;

impl ActiveTensors {
    /// Two-body transition densities `<bra|...|ket>`; the 3-body fields are
    /// left empty.
    pub fn transition(bra: &[f64], ket: &[f64], n: usize, n_alpha: usize, n_beta: usize) -> Result<Self> {
        let start_time = std::time::Instant::now();
        let alpha = ExcitationTable::build(n, n_alpha)?;
        let beta = ExcitationTable::build(n, n_beta)?;
        let n_det = alpha.len() * beta.len();
        ensure!(bra.len() == n_det && ket.len() == n_det, "CI vectors do not match the ({n_alpha},{n_beta}) space");
        let n2 = n * n;
        let blocks: Vec<usize> = (0..n_det).step_by(BLOCK).collect();
        let _blas = crate::numeric::blas_threads::SingleThreadedBlas::acquire();
        let (gamma, products) = blocks
            .par_iter()
            .map(|&start| {
                let end = (start + BLOCK).min(n_det);
                let width = end - start;
                let mut x_bra = vec![0.0; width * n2];
                let mut x_ket = vec![0.0; width * n2];
                gather_single_excitations(bra, &alpha, &beta, start, end, &mut x_bra);
                gather_single_excitations(ket, &alpha, &beta, start, end, &mut x_ket);
                // products[ab, cd] = sum_I <I|E_ab|bra> <I|E_cd|ket>
                let mut products = vec![0.0; n2 * n2];
                row_major_matrix_product_left_transposed(width, n2, n2, &x_bra, &x_ket, &mut products);
                let mut gamma = vec![0.0; n2];
                for (local, determinant) in (start..end).enumerate() {
                    let weight = bra[determinant];
                    for (target, value) in gamma.iter_mut().zip(&x_ket[local * n2..(local + 1) * n2]) {
                        *target += weight * value;
                    }
                }
                (gamma, products)
            })
            .reduce(
                || (vec![0.0; n2], vec![0.0; n2 * n2]),
                |(mut g, mut p), (g2, p2)| {
                    g.iter_mut().zip(&g2).for_each(|(a, b)| *a += b);
                    p.iter_mut().zip(&p2).for_each(|(a, b)| *a += b);
                    (g, p)
                },
            );
        let mut t2 = vec![0.0; n2 * n2];
        for p in 0..n {
            for q in 0..n {
                for r in 0..n {
                    for s in 0..n {
                        // <bra|E_pq E_rs|ket> = (E_qp bra).(E_rs ket)
                        t2[((p * n + q) * n + r) * n + s] = products[(q * n + p) * n2 + r * n + s];
                    }
                }
            }
        }
        // Symmetrise in bra and ket: <ket|E_pq|bra> = gamma[q,p] and
        // <ket|E_pq E_rs|bra> = t2[s,r,q,p]. The norm formulas were reduced
        // with the symmetries of a state's own densities (gamma_pq = gamma_qp,
        // ...), which transition densities lack: class (0)' gave
        // -7.9e-4 for <2|..|0> and -1.03e-2 for <0|..|2> on formaldehyde. By
        // polarisation the symmetrised densities are a combination of state
        // densities, (D(n+m) - D(n) - D(m)) / 2, on which every formula is
        // exact, so they give the true numerator <V bra|V ket>, symmetric as it
        // must be.
        let mut symmetric_gamma = gamma.clone();
        for p in 0..n {
            for q in 0..n {
                symmetric_gamma[p * n + q] = 0.5 * (gamma[p * n + q] + gamma[q * n + p]);
            }
        }
        let mut symmetric_t2 = t2.clone();
        for p in 0..n {
            for q in 0..n {
                for r in 0..n {
                    for s in 0..n {
                        let index = |a: usize, b: usize, c: usize, d: usize| ((a * n + b) * n + c) * n + d;
                        symmetric_t2[index(p, q, r, s)] = 0.5 * (t2[index(p, q, r, s)] + t2[index(s, r, q, p)]);
                    }
                }
            }
        }
        let (gamma, t2) = (symmetric_gamma, symmetric_t2);
        let overlap = bra.iter().zip(ket).map(|(a, b)| a * b).sum();
        let mut tensors = Self {
            timings: DensityTimings::default(),
            n,
            overlap,
            gamma,
            t2,
            t3: Vec::new(),
            gam: vec![0.0; n2 * n2],
            gam3: Vec::new(),
            r1t: vec![0.0; n2],
            r2t: vec![0.0; n2 * n2],
            r3t: Vec::new(),
            r2p: vec![0.0; n2 * n2],
        };
        tensors.derive_two_body();
        tensors.timings.single_excitations = start_time.elapsed().as_secs_f64();
        Ok(tensors)
    }
}
