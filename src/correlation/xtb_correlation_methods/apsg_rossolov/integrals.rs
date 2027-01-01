use ndarray::{Array1, Array2};

/// Contract two atom-resolved orbital populations with the xTB gamma kernel.
///
/// This is the monopole version of the Rassolov two-electron integral
/// replacement. For diagonal transition charges, the transition charge is just
/// the Mulliken population of one molecular orbital on each atom.
pub(crate) fn coulomb_from_populations(p: &[f64], q: &[f64], gamma_atom: &Array2<f64>) -> f64 {
    let mut val = 0.0;
    for a in 0..p.len() {
        for b in 0..q.len() {
            val += p[a] * gamma_atom[(a, b)] * q[b];
        }
    }
    val
}

/// Compute a molecular-orbital matrix element between two AO coefficient vectors.
///
/// The frozen and Rassolov SSG approximations both need simple projected
/// matrix elements of the converged xTB interaction potential. Keeping this
/// helper local avoids spreading ndarray dot-product details through the
/// geminal algebra.
pub(crate) fn bilinear(left: &Array1<f64>, matrix: &Array2<f64>, right: &Array1<f64>) -> f64 {
    left.dot(&matrix.dot(right))
}
