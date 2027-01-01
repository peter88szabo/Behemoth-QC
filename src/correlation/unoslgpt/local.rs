//! Fock spaces of one- and two-orbital geminal subspaces.
//!
//! Spin orbital `t = 2 l + s` for local orbital `l` and spin `s` (0 = alpha,
//! 1 = beta). A determinant is a bit mask; its canonical form is the product
//! of creation operators in ascending `t`, leftmost first, acting on the
//! vacuum. Every local state of the perturbation theory is written in the
//! paper as a creation string; [`apply_creations`] turns such a string into
//! its canonical determinant and sign, so the local Hamiltonian matrices and
//! the coupling elements are always expressed in one basis.

use ndarray::Array2;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Spin {
    Alpha,
    Beta,
}

impl Spin {
    #[inline]
    pub fn index(self) -> usize {
        match self {
            Spin::Alpha => 0,
            Spin::Beta => 1,
        }
    }
}

#[inline]
fn spin_orbital(orbital: usize, spin: Spin) -> usize {
    2 * orbital + spin.index()
}

/// `a^+_t |det>`: the new determinant and its sign, or `None` if occupied.
#[inline]
fn create(det: u32, t: usize) -> Option<(u32, f64)> {
    if det & (1 << t) != 0 {
        return None;
    }
    let below = (det & ((1u32 << t) - 1)).count_ones();
    Some((det | (1 << t), if below % 2 == 0 { 1.0 } else { -1.0 }))
}

/// `a_t |det>`.
#[inline]
fn annihilate(det: u32, t: usize) -> Option<(u32, f64)> {
    if det & (1 << t) == 0 {
        return None;
    }
    let below = (det & ((1u32 << t) - 1)).count_ones();
    Some((det & !(1 << t), if below % 2 == 0 { 1.0 } else { -1.0 }))
}

/// The canonical determinant and sign of `c^+_1 c^+_2 ... c^+_n |vac>` for a
/// string of (local orbital, spin), leftmost operator first.
pub(crate) fn apply_creations(string: &[(usize, Spin)]) -> Option<(u32, f64)> {
    let mut det = 0u32;
    let mut sign = 1.0;
    for &(orbital, spin) in string.iter().rev() {
        let (next, s) = create(det, spin_orbital(orbital, spin))?;
        det = next;
        sign *= s;
    }
    Some((det, sign))
}

/// Canonical determinants of `d` orbitals with the given electron numbers.
pub(crate) fn sector_basis(d: usize, n_alpha: usize, n_beta: usize) -> Vec<u32> {
    let mut out = Vec::new();
    for det in 0u32..(1 << (2 * d)) {
        let alpha = (0..d).filter(|&l| det & (1 << (2 * l)) != 0).count();
        let beta = (0..d).filter(|&l| det & (1 << (2 * l + 1)) != 0).count();
        if alpha == n_alpha && beta == n_beta {
            out.push(det);
        }
    }
    out
}

/// Matrix of the local Hamiltonian
/// `sum h^sigma_ij a+_i a_j + 1/2 sum <ij|kl> a+_i a+_j a_l a_k`
/// over local orbitals, in the given basis of canonical determinants.
/// `two(i, j, k, l)` is `<ij|kl>` with local orbital labels.
pub(crate) fn hamiltonian_matrix(
    d: usize,
    basis: &[u32],
    h_alpha: &Array2<f64>,
    h_beta: &Array2<f64>,
    two: &dyn Fn(usize, usize, usize, usize) -> f64,
) -> Array2<f64> {
    let n = basis.len();
    let index = |det: u32| basis.iter().position(|&b| b == det);
    let mut m = Array2::<f64>::zeros((n, n));
    let spins = [Spin::Alpha, Spin::Beta];
    for (col, &det) in basis.iter().enumerate() {
        // One-electron part.
        for spin in spins {
            let h = if spin == Spin::Alpha { h_alpha } else { h_beta };
            for j in 0..d {
                let Some((d1, s1)) = annihilate(det, spin_orbital(j, spin)) else { continue };
                for i in 0..d {
                    let Some((d2, s2)) = create(d1, spin_orbital(i, spin)) else { continue };
                    if let Some(row) = index(d2) {
                        m[(row, col)] += h[(i, j)] * s1 * s2;
                    }
                }
            }
        }
        // Two-electron part: 1/2 <ij|kl> a+_i(s) a+_j(s') a_l(s') a_k(s).
        for s in spins {
            for sp in spins {
                for k in 0..d {
                    let Some((d1, s1)) = annihilate(det, spin_orbital(k, s)) else { continue };
                    for l in 0..d {
                        let Some((d2, s2)) = annihilate(d1, spin_orbital(l, sp)) else { continue };
                        for j in 0..d {
                            let Some((d3, s3)) = create(d2, spin_orbital(j, sp)) else { continue };
                            for i in 0..d {
                                let Some((d4, s4)) = create(d3, spin_orbital(i, s)) else { continue };
                                if let Some(row) = index(d4) {
                                    m[(row, col)] += 0.5 * two(i, j, k, l) * s1 * s2 * s3 * s4;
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

#[cfg(test)]
mod tests {
    use super::*;

    /// The M_S = 0 two-electron matrix equals the closed form
    /// `h^b_km d_ln + h^a_ln d_km + <kl|mn>` in the paper's basis
    /// `k^+_beta l^+_alpha |vac>` (theory note, Eq. 4x4).
    #[test]
    fn two_orbital_ms0_block_matches_the_closed_form() {
        let ha = Array2::from_shape_vec((2, 2), vec![-1.0, 0.1, 0.1, 0.4]).unwrap();
        let hb = Array2::from_shape_vec((2, 2), vec![-0.9, 0.2, 0.2, 0.5]).unwrap();
        // A two-electron integral with the 8-fold symmetry of real orbitals.
        let chem = |p: usize, q: usize, r: usize, s: usize| -> f64 {
            let (a, b) = if p >= q { (p, q) } else { (q, p) };
            let (c, e) = if r >= s { (r, s) } else { (s, r) };
            let x = a * 2 + b;
            let y = c * 2 + e;
            let (x, y) = if x >= y { (x, y) } else { (y, x) };
            0.3 + 0.07 * x as f64 + 0.05 * y as f64 + 0.01 * (x * y) as f64
        };
        let two = |i: usize, j: usize, k: usize, l: usize| chem(i, k, j, l);
        let basis = sector_basis(2, 1, 1);
        let m = hamiltonian_matrix(2, &basis, &ha, &hb, &two);
        for k in 0..2 {
            for l in 0..2 {
                let (bra, sb) = apply_creations(&[(k, Spin::Beta), (l, Spin::Alpha)]).unwrap();
                for mm in 0..2 {
                    for n in 0..2 {
                        let (ket, sk) =
                            apply_creations(&[(mm, Spin::Beta), (n, Spin::Alpha)]).unwrap();
                        let r = basis.iter().position(|&b| b == bra).unwrap();
                        let c = basis.iter().position(|&b| b == ket).unwrap();
                        let expected = hb[(k, mm)] * f64::from(u8::from(l == n))
                            + ha[(l, n)] * f64::from(u8::from(k == mm))
                            + two(k, l, mm, n);
                        assert!((m[(r, c)] * sb * sk - expected).abs() < 1.0e-12);
                    }
                }
            }
        }
    }
}
