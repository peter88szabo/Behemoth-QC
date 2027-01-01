//! `<I|E_pq|Psi>` for one block of determinants, gathered from `Psi` through
//! the string tables -- the low-memory alternative to storing `E_pq Psi` over
//! the whole determinant space.
//!
//! A table row lists `E_(p q)|I> = phase |K>` for string `I`, so
//! `<I|E_pq|K> = <K|E_qp|I>` is the row entry with the orbitals swapped:
//!
//! ```text
//! X1[I, (f.q, f.p)] += f.phase * Psi_K     for every f in row(I_alpha) and row(I_beta)
//! ```
//!
//! Used by the blocked CASSCF densities ([`super::rdm_blocked`]) and the
//! NEVPT2 single-external classes.

use super::strings::ExcitationTable;

/// `out[(I - start) n^2 + p n + q] = <I|E_pq|Psi>` for `I` in `start..end`.
pub(crate) fn gather_single_excitations(
    psi: &[f64],
    alpha: &ExcitationTable,
    beta: &ExcitationTable,
    start: usize,
    end: usize,
    out: &mut [f64],
) {
    let n = alpha.n_orbitals;
    let n2 = n * n;
    let nb = beta.len();
    debug_assert_eq!(out.len(), (end - start) * n2);
    out.fill(0.0);
    for (local, determinant) in (start..end).enumerate() {
        let (ia, ib) = (determinant / nb, determinant % nb);
        let row = &mut out[local * n2..(local + 1) * n2];
        for f in &alpha.rows[ia] {
            row[f.q as usize * n + f.p as usize] += f.phase as f64 * psi[f.target as usize * nb + ib];
        }
        for f in &beta.rows[ib] {
            row[f.q as usize * n + f.p as usize] += f.phase as f64 * psi[ia * nb + f.target as usize];
        }
    }
}
