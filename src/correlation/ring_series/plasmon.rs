//! The plasmon formula, an independent route to the resummed energy.
//!
//! ```text
//! E = pref (sum_n Omega_n - tr A),  Omega_n^2 = eig[(A-B)^(1/2) (A+B) (A-B)^(1/2)]
//! ```
//!
//! with `A = D + A'` and `B = B'`. It shares nothing with the frequency sweep
//! beyond the integrals, so agreement checks the sweep's quadrature.

use anyhow::Result;
use ndarray::Array2;
use ndarray_linalg::{Eigh, EigValsh, UPLO};

/// `None` when `A - B` or the product is not positive definite.
pub(super) fn plasmon_energy(gaps: &[f64], a_prime: &Array2<f64>, b_prime: &Array2<f64>, prefactor: f64) -> Result<Option<f64>> {
    let mut a = a_prime.clone();
    for (p, d) in gaps.iter().enumerate() {
        a[(p, p)] += d;
    }
    let (values, vectors) = (&a - b_prime).eigh(UPLO::Upper)?;
    if values[0] <= 0.0 {
        return Ok(None);
    }
    let root = Array2::from_shape_fn(vectors.dim(), |(p, k)| vectors[(p, k)] * values[k].sqrt()).dot(&vectors.t());
    let squared = root.dot(&(&a + b_prime)).dot(&root).eigvalsh(UPLO::Upper)?;
    if squared[0] <= 0.0 {
        return Ok(None);
    }
    let trace: f64 = a.diag().sum();
    Ok(Some(prefactor * (squared.iter().map(|x| x.sqrt()).sum::<f64>() - trace)))
}
