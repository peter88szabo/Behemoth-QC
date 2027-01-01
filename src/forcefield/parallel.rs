//! Deterministic multi-core reduction for pair sums.
//!
//! Every force-field kernel here has the same shape: an outer loop over some
//! index, an inner loop over its partners, an energy and a gradient
//! accumulated along the way. This is how that shape runs on every core
//! without giving up reproducibility.
//!
//! The pattern is OpenMM's: each thread owns a private gradient buffer and a
//! private energy, and the buffers are summed once the loop is over, so no
//! two threads ever write the same address and there is nothing to lock. What
//! differs is the scheduling. OpenMM hands out work through an atomic counter,
//! which balances load well but makes the summation order depend on which
//! thread got there first -- and floating-point addition is not associative,
//! so the same coordinates can give an energy that differs in the last bits
//! from one run to the next. For a dynamics trajectory that is the difference
//! between reproducing a run from its seed and not. So here the work is cut
//! into a fixed number of *stripes* -- stripe `s` takes outer indices `s`,
//! `s + n_stripes`, `s + 2 n_stripes`, ... -- and the stripe results are
//! summed in stripe order. Striping rather than contiguous blocks is what
//! keeps a triangular loop balanced: index `i` has `n - i` partners, so
//! contiguous blocks would hand the first thread most of the work.
//!
//! The stripe count is fixed by the thread count at the time of the call, and
//! that is the one thing a user can change that alters the last bits: the
//! same input on 8 threads and on 16 threads sums in a different order. Within
//! a thread count the result is bit-identical run to run.

use std::ops::AddAssign;

use anyhow::Result;
use rayon::prelude::*;

/// Runs `body(index, energy, gradient)` for every `index in 0..n` across the
/// thread pool and returns the summed energy and gradient.
///
/// `gradient_len` is the length of the flat gradient each stripe accumulates
/// into; the returned vector has that length. `E` is whatever energy type the
/// kernel accumulates -- a plain `f64` or a per-term struct -- and needs only
/// `Default` and `AddAssign`.
pub fn striped_reduce<E, F>(n: usize, gradient_len: usize, body: F) -> Result<(E, Vec<f64>)>
where
    E: Default + AddAssign + Send,
    F: Fn(usize, &mut E, &mut [f64]) -> Result<()> + Sync,
{
    let stripes = stripe_count(n);
    let partials: Vec<Result<(E, Vec<f64>)>> = (0..stripes)
        .into_par_iter()
        .map(|stripe| {
            let mut energy = E::default();
            let mut gradient = vec![0.0; gradient_len];
            let mut index = stripe;
            while index < n {
                body(index, &mut energy, &mut gradient)?;
                index += stripes;
            }
            Ok((energy, gradient))
        })
        .collect();

    // Fixed order: stripe 0, then 1, ... regardless of which finished first.
    let mut energy = E::default();
    let mut gradient = vec![0.0; gradient_len];
    for partial in partials {
        let (e, g) = partial?;
        energy += e;
        for (total, part) in gradient.iter_mut().zip(&g) {
            *total += part;
        }
    }
    Ok((energy, gradient))
}

/// How many stripes to cut `n` outer indices into.
///
/// One per thread is the natural choice and is what a fixed thread count
/// makes reproducible. A very short loop gets fewer, because a stripe that
/// owns a gradient buffer the size of the whole system and then does one
/// pair of work is pure overhead.
fn stripe_count(n: usize) -> usize {
    let threads = rayon::current_num_threads().max(1);
    threads.min(n.max(1))
}

/// As [`striped_reduce`], with a scratch value built once per stripe and
/// handed to every call in it.
///
/// For a kernel that needs working memory per index -- a structure-factor
/// array per reciprocal column, say -- allocating it inside the body means an
/// allocation per index, thousands per force evaluation. One per stripe is
/// one per thread.
pub fn striped_reduce_with_scratch<E, S, M, F>(n: usize, gradient_len: usize, make_scratch: M, body: F) -> Result<(E, Vec<f64>)>
where
    E: Default + AddAssign + Send,
    S: Send,
    M: Fn() -> S + Sync,
    F: Fn(usize, &mut S, &mut E, &mut [f64]) -> Result<()> + Sync,
{
    let stripes = stripe_count(n);
    let partials: Vec<Result<(E, Vec<f64>)>> = (0..stripes)
        .into_par_iter()
        .map(|stripe| {
            let mut scratch = make_scratch();
            let mut energy = E::default();
            let mut gradient = vec![0.0; gradient_len];
            let mut index = stripe;
            while index < n {
                body(index, &mut scratch, &mut energy, &mut gradient)?;
                index += stripes;
            }
            Ok((energy, gradient))
        })
        .collect();
    let mut energy = E::default();
    let mut gradient = vec![0.0; gradient_len];
    for partial in partials {
        let (e, g) = partial?;
        energy += e;
        for (total, part) in gradient.iter_mut().zip(&g) {
            *total += part;
        }
    }
    Ok((energy, gradient))
}

/// Adds a flat gradient into another in place.
pub fn add_gradient(into: &mut [f64], from: &[f64]) {
    for (a, b) in into.iter_mut().zip(from) {
        *a += b;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The reduction must give the same answer as the serial loop -- to the
    /// last bit when the loop is one stripe, and to rounding otherwise -- and
    /// the same answer every time it is called.
    #[test]
    fn a_striped_sum_matches_the_serial_sum_and_repeats_exactly() {
        let n = 1000;
        let values: Vec<f64> = (0..n).map(|i| ((i * 7919) % 1000) as f64 * 1.0e-3 + 0.1).collect();
        let body = |i: usize, e: &mut f64, g: &mut [f64]| -> Result<()> {
            // A triangular pair loop, like every kernel here.
            for j in (i + 1)..n {
                let v = values[i] * values[j];
                *e += v;
                g[i] += v;
                g[j] -= v;
            }
            Ok(())
        };
        let (e1, g1) = striped_reduce::<f64, _>(n, n, body).unwrap();
        let (e2, g2) = striped_reduce::<f64, _>(n, n, body).unwrap();
        assert_eq!(e1, e2, "the same call must give the same bits");
        assert_eq!(g1, g2);

        let mut serial_e = 0.0;
        let mut serial_g = vec![0.0; n];
        for i in 0..n {
            body(i, &mut serial_e, &mut serial_g).unwrap();
        }
        assert!((e1 - serial_e).abs() < 1e-9 * serial_e.abs(), "{e1} vs {serial_e}");
        for (a, b) in g1.iter().zip(&serial_g) {
            assert!((a - b).abs() < 1e-9 * (1.0 + b.abs()));
        }
    }

    /// An error inside any stripe must surface, not be swallowed by the
    /// reduction.
    #[test]
    fn an_error_in_one_stripe_propagates() {
        let result = striped_reduce::<f64, _>(64, 64, |i, _, _| {
            if i == 37 {
                anyhow::bail!("stripe failure at {i}")
            }
            Ok(())
        });
        assert!(result.is_err());
        assert!(result.unwrap_err().to_string().contains("37"));
    }
}
