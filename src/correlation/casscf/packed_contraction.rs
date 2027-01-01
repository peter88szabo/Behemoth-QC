//! One sequential sweep of the packed AO integrals, many densities at once.
//!
//! The CASSCF orbital gradient needs the block `(n v | w x)`: one general
//! index and three active ones. Written directly that is `n_act^2` separate
//! contractions of the full AO integral tensor, and at 24 orbitals it was 95%
//! of the gradient and half of the whole calculation.
//!
//! Two observations collapse it.
//!
//! **It is a Coulomb build.** For fixed `(w, x)`,
//!
//! ```text
//!   half^{wx}_{mu nu} = sum_{kappa lambda} (mu nu | kappa lambda) C_kappa w C_lambda x
//! ```
//!
//! is exactly `J[D]` for the AO "density" `D = C_w C_x^T`, after which
//! `(n v | w x) = [C^T half^{wx} C_act]_{n v}` is two small matrix products.
//!
//! **Half of them are duplicates.** `(mu nu | kappa lambda)` is symmetric in
//! `kappa <-> lambda`, so only the symmetric part of `C_w C_x^T` contributes
//! and `half^{wx} == half^{xw}`. `n_act^2` builds become `n_act (n_act + 1)/2`.
//!
//! What is left is a symmetric-packed matrix times a thin dense matrix, in
//! AO-*pair* space. [`coulomb_batch`] does that in a single pass: the packed
//! integrals are read once, front to back, and every density rides along in
//! the innermost loop. That is the opposite of the access pattern it replaces,
//! where each density re-read the whole tensor out of order.

use anyhow::{ensure, Result};
use ndarray::Array2;

use crate::molecule_integrals::PackedAoEri;

/// Coulomb matrices for several symmetric AO densities, in one pass.
///
/// ```text
///   J^d_{mu nu} = sum_{kappa lambda} (mu nu | kappa lambda) D^d_{kappa lambda}
/// ```
///
/// Each density must be symmetric; only its lower triangle is read, so an
/// asymmetric argument is silently symmetrised rather than rejected, and
/// callers that build `C_w C_x^T` must symmetrise it themselves.
pub(super) fn coulomb_batch(
    densities: &[Array2<f64>],
    eris: &PackedAoEri,
) -> Result<Vec<Array2<f64>>> {
    let n_ao = eris.number_of_aos();
    let n_densities = densities.len();
    if n_densities == 0 {
        return Ok(Vec::new());
    }
    for density in densities {
        ensure!(
            density.dim() == (n_ao, n_ao),
            "density is {:?} but the integrals have {n_ao} atomic orbitals",
            density.dim()
        );
    }
    let n_pairs = n_ao * (n_ao + 1) / 2;

    // Pack the densities into AO-pair space, densities fastest. The
    // off-diagonal weight of two folds `D_{kappa lambda} + D_{lambda kappa}`
    // into the single stored pair, which is what lets the sweep below visit
    // each unique integral once.
    let mut packed_densities = vec![0.0; n_pairs * n_densities];
    for kappa in 0..n_ao {
        for lambda in 0..=kappa {
            let pair = kappa * (kappa + 1) / 2 + lambda;
            let weight = if kappa == lambda { 1.0 } else { 2.0 };
            let slot = &mut packed_densities[pair * n_densities..(pair + 1) * n_densities];
            for (value, density) in slot.iter_mut().zip(densities) {
                *value = weight * density[(kappa, lambda)];
            }
        }
    }

    // The sweep. `pair_row(p)` is the stored lower triangle of row `p`, so a
    // stored entry with `q < p` stands for both `(p, q)` and `(q, p)` and has
    // to be scattered in both directions.
    let mut packed_coulomb = vec![0.0; n_pairs * n_densities];
    for p in 0..n_pairs {
        let row = eris.pair_row(p);
        let (below, from_p) = packed_coulomb.split_at_mut(p * n_densities);
        let target = &mut from_p[..n_densities];
        let own = &packed_densities[p * n_densities..(p + 1) * n_densities];
        for (q, &integral) in row.iter().enumerate() {
            if integral == 0.0 {
                continue;
            }
            let source = &packed_densities[q * n_densities..(q + 1) * n_densities];
            for (accumulator, &density) in target.iter_mut().zip(source) {
                *accumulator += integral * density;
            }
            if q != p {
                let back = &mut below[q * n_densities..(q + 1) * n_densities];
                for (accumulator, &density) in back.iter_mut().zip(own) {
                    *accumulator += integral * density;
                }
            }
        }
    }

    let mut coulomb = vec![Array2::<f64>::zeros((n_ao, n_ao)); n_densities];
    for mu in 0..n_ao {
        for nu in 0..=mu {
            let pair = mu * (mu + 1) / 2 + nu;
            let slot = &packed_coulomb[pair * n_densities..(pair + 1) * n_densities];
            for (matrix, &value) in coulomb.iter_mut().zip(slot) {
                matrix[(mu, nu)] = value;
                matrix[(nu, mu)] = value;
            }
        }
    }
    Ok(coulomb)
}
