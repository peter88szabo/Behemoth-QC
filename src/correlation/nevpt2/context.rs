//! Everything the eight classes share for one state.
//!
//! Notation of the working equations (design report, section 3): core `i,j`
//! (correlated inactive orbitals), active `a..f`, virtual `r,s`; chemist
//! integrals `(pq|rs)`; `ph(p,q,r,s) = (pr|qs)`; `kf = F^I` on the active
//! block; `hba = F^I - 1/2 sum_b (pb|bq)`; `hp = F^I - sum_b (pb|bq)`.

use ndarray::Array2;

use super::active_products::ActiveTensors;
use super::occupied_factors::OccupiedFactors;

pub struct NevptContext {
    /// Correlated inactive orbitals (frozen core removed).
    pub core: Vec<usize>,
    pub active: Vec<usize>,
    pub virtuals: Vec<usize>,
    /// Orbital energies per MO, diagonal of the generalised Fock.
    pub eps: Vec<f64>,
    /// Inactive Fock `F^I`, MO basis, every orbital.
    pub fi: Array2<f64>,
    pub factors: OccupiedFactors,
    pub tensors: ActiveTensors,
    pub n: usize,
    /// Chemist active integrals `ga[a,b,c,d] = (ab|cd)`.
    pub ga: Vec<f64>,
    /// Physicist active integrals `pa[p,q,r,s] = (pr|qs)`.
    pub pa: Vec<f64>,
    pub kf: Vec<f64>,
    pub hba: Vec<f64>,
    pub zero_norm: f64,
    occupied: Vec<bool>,
}

impl NevptContext {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        core: Vec<usize>,
        inactive: &[usize],
        active: Vec<usize>,
        virtuals: Vec<usize>,
        eps: Vec<f64>,
        fi: Array2<f64>,
        factors: OccupiedFactors,
        tensors: ActiveTensors,
        zero_norm: f64,
    ) -> Self {
        let n = active.len();
        let mut occupied = vec![false; fi.nrows()];
        for &o in inactive.iter().chain(&active) {
            occupied[o] = true;
        }
        let mut ga = vec![0.0; n * n * n * n];
        for a in 0..n {
            for b in 0..n {
                for c in 0..n {
                    for d in 0..n {
                        ga[((a * n + b) * n + c) * n + d] =
                            factors.eri(active[a], active[b], active[c], active[d]);
                    }
                }
            }
        }
        let mut pa = vec![0.0; n * n * n * n];
        for p in 0..n {
            for q in 0..n {
                for r in 0..n {
                    for s in 0..n {
                        pa[((p * n + q) * n + r) * n + s] = ga[((p * n + r) * n + q) * n + s];
                    }
                }
            }
        }
        let kf: Vec<f64> = (0..n * n).map(|ab| fi[(active[ab / n], active[ab % n])]).collect();
        let mut hba = kf.clone();
        for m in 0..n {
            for q in 0..n {
                let exchange: f64 = (0..n).map(|b| ga[((m * n + b) * n + b) * n + q]).sum();
                hba[m * n + q] -= 0.5 * exchange;
            }
        }
        Self { core, active, virtuals, eps, fi, factors, tensors, n, ga, pa, kf, hba, zero_norm, occupied }
    }

    /// Chemist `(pq|rs)`; each pair must contain an inactive or active orbital.
    #[inline]
    pub fn eri(&self, p: usize, q: usize, r: usize, s: usize) -> f64 {
        let (p, q) = if self.occupied[p] { (p, q) } else { (q, p) };
        let (r, s) = if self.occupied[r] { (r, s) } else { (s, r) };
        self.factors.eri(p, q, r, s)
    }

    /// Physicist `<pq|rs> = (pr|qs)`.
    #[inline]
    pub fn ph(&self, p: usize, q: usize, r: usize, s: usize) -> f64 {
        self.eri(p, r, q, s)
    }

    /// `hp_{m a} = F^I_{ma} - sum_b (mb|ba)` for any `m`, active `a` (local).
    pub fn h_prime(&self, m: usize, a_local: usize) -> f64 {
        let a = self.active[a_local];
        let exchange: f64 = self.active.iter().map(|&b| self.eri(m, b, b, a)).sum();
        self.fi[(m, a)] - exchange
    }

    /// `-N / (Delta eps + Q / N)`, zero below the norm threshold.
    #[inline]
    pub fn energy(&self, norm: f64, commutator: f64, delta: f64) -> f64 {
        if norm > self.zero_norm {
            -norm / (delta + commutator / norm)
        } else {
            0.0
        }
    }

    /// `-T / (Delta eps + Q / N)`: the QD-NEVPT2 coupling of one perturber,
    /// `T` its transition norm `<V bra|V ket>` and `N`, `Q`, `Delta eps` the
    /// ket root's own (Angeli et al. 2004 eq. 18); zero where [`Self::energy`] is.
    #[inline]
    pub fn coupling(&self, transition: f64, norm: f64, commutator: f64, delta: f64) -> f64 {
        if norm > self.zero_norm {
            -transition / (delta + commutator / norm)
        } else {
            0.0
        }
    }

    /// `x^T M y` over the active space, `M` flat `n x n`.
    #[inline]
    pub fn bilinear(&self, x: &[f64], m: &[f64], y: &[f64]) -> f64 {
        let n = self.n;
        let mut total = 0.0;
        for a in 0..n {
            let mut row = 0.0;
            for b in 0..n {
                row += m[a * n + b] * y[b];
            }
            total += x[a] * row;
        }
        total
    }
}

/// A class's energy and its couplings to each bra, summed over parallel parts.
pub type ClassParts = (f64, Vec<f64>);

/// Sum of two [`ClassParts`].
pub fn add_parts(mut a: ClassParts, b: ClassParts) -> ClassParts {
    a.0 += b.0;
    a.1.iter_mut().zip(&b.1).for_each(|(x, y)| *x += y);
    a
}

/// `w_mn = 1 - delta_mn / 2`.
#[inline]
pub fn pair_weight(m: usize, n: usize) -> f64 {
    if m == n { 0.5 } else { 1.0 }
}
