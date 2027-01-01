use crate::lowdin_gendiag::lowdin_gendiag;
use crate::masamura_gendiag::masamura_gendiag;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Method {
    Masamura,
    Lowdin,
}

/// Solve H C = S C diag(e).
/// Strategy: try Masamura (fast, no diagonalization).i
/// If it reports ill-conditioning, fall back to Löwdin.
/// Lowdin is more stable, however more expensive

pub fn gendiag(
    n: usize,
    eps: f64,
    iord: usize,
    h: &[Vec<f64>],
    s: &[Vec<f64>],
) -> (Vec<f64>, Vec<Vec<f64>>, Method) {
    match masamura_gendiag(n, eps, iord, h, s) {
        Ok((e, c)) => (e, c, Method::Masamura),
        Err(_ill) => {
            // If overlap looks dodgy for Masamura; use robust Löwdin path.
            let (e, c) = lowdin_gendiag(n, eps, iord, h, s);
            (e, c, Method::Lowdin)
        }
    }
}
