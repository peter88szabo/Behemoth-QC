//! Response occupations and orbital entanglement of a pCCD solution.
//!
//! # Occupations
//!
//! The response one-particle density is diagonal in the pairing basis
//! (`rdm.rs`); spin-summed,
//!
//! ```text
//! n_i = 2 (1 - sum_a lambda(i,a) t(i,a)),      n_a = 2 sum_i lambda(i,a) t(i,a)
//! ```
//!
//! with the frozen core at 2 and frozen virtuals at 0, so `sum_p n_p = N`.
//!
//! # Entropies and mutual information (PyBEST `OrbitalEntanglementRpCCD`)
//!
//! A seniority-zero state leaves one orbital empty or doubly occupied, so the
//! one-orbital density is `diag(1 - gamma_p, gamma_p)` (`gamma` per spin) and
//!
//! ```text
//! s_p = -(1 - gamma_p) ln(1 - gamma_p) - gamma_p ln gamma_p                 (max ln 2)
//! ```
//!
//! The two-orbital density in `{|00>, |22>, |02>, |20>}` is
//!
//! ```text
//! 1 - gamma_p - gamma_q + G_pqpq,   G_pqpq,
//! [[gamma_q - G_pqpq, G_ppqq(q,p)], [G_ppqq(p,q), gamma_p - G_pqpq]]
//! ```
//!
//! normalised to unit trace after negative eigenvalues of the 2x2 pair-transfer
//! block are set to zero, as PyBEST does: the response block is not symmetric
//! (`G_ppqq(p,q) != G_ppqq(q,p)`), so its eigenvalues are taken as they come,
//! real parts only. Then `s_pq = -tr rho ln rho` and
//!
//! ```text
//! I_pq = s_p + s_q - s_pq        (no factor 1/2; PyBEST's convention)
//! ```
//!
//! These are diagnostics of a *response* density, not the entanglement of a
//! normalised wave function (Nowak, Legeza, Boguslawski, JCP 154, 084111
//! (2021)); the most negative eigenvalue met is reported so that a broken
//! density is visible rather than clipped away silently.

use ndarray::Array2;

use super::rdm::response_density_matrices;
use super::result::PccdResult;

/// Occupations, entropies and mutual information over the pCCD window (the
/// correlated orbitals; frozen ones carry no entropy).
#[derive(Clone, Debug)]
pub struct PccdOrbitalEntanglement {
    /// Absolute MO index of window orbital 0 (the frozen-core count).
    pub first_orbital: usize,
    /// Reference-occupied orbitals in the window.
    pub occupied: usize,
    /// Spin-summed response occupations `n_p` of the window orbitals.
    pub occupations: Vec<f64>,
    /// Single-orbital entropies `s_p` (natural logarithm).
    pub single_orbital: Vec<f64>,
    /// Two-orbital entropies `s_pq`, zero on the diagonal.
    pub two_orbital: Array2<f64>,
    /// Mutual information `I_pq = s_p + s_q - s_pq`, zero on the diagonal.
    pub mutual_information: Array2<f64>,
    /// Most negative eigenvalue met in a one- or two-orbital density (0 if none).
    pub most_negative_eigenvalue: f64,
}

/// `-x ln x`, zero for `x <= 0` (PyBEST neglects negative values).
fn entropy_term(x: f64) -> f64 {
    if x > 0.0 {
        -x * x.ln()
    } else {
        0.0
    }
}

impl PccdResult {
    /// Spin-summed response occupations over every MO: 2 for the frozen core,
    /// `2 gamma_p` in the correlated window, 0 for frozen virtuals.
    pub fn response_occupations(&self) -> Vec<f64> {
        let densities = response_density_matrices(&self.amplitudes, &self.multipliers, self.active_occupied);
        let mut occupations = vec![0.0; self.orbitals.ncols()];
        occupations[..self.frozen_occupied].fill(2.0);
        for (window, gamma) in densities.one_particle.iter().enumerate() {
            occupations[self.frozen_occupied + window] = 2.0 * gamma;
        }
        occupations
    }

    /// Single- and two-orbital entropies and mutual information over the window.
    pub fn orbital_entanglement(&self) -> PccdOrbitalEntanglement {
        let densities = response_density_matrices(&self.amplitudes, &self.multipliers, self.active_occupied);
        let gamma = &densities.one_particle;
        let n = gamma.len();
        let mut most_negative = 0.0_f64;
        let single_orbital: Vec<f64> = gamma
            .iter()
            .map(|&g| {
                most_negative = most_negative.min(g).min(1.0 - g);
                entropy_term(1.0 - g) + entropy_term(g)
            })
            .collect();
        let mut two_orbital = Array2::<f64>::zeros((n, n));
        for p in 0..n {
            for q in p + 1..n {
                let g = densities.pqpq[(p, q)];
                let empty = 1.0 - gamma[p] - gamma[q] + g;
                let both = g;
                // 2x2 pair-transfer block [[a, b], [c, d]].
                let (a, d) = (gamma[q] - g, gamma[p] - g);
                let (b, c) = (densities.ppqq[(q, p)], densities.ppqq[(p, q)]);
                let mean = 0.5 * (a + d);
                let discriminant = 0.25 * (a - d) * (a - d) + b * c;
                let (first, second) = if discriminant >= 0.0 {
                    (mean + discriminant.sqrt(), mean - discriminant.sqrt())
                } else {
                    (mean, mean)
                };
                most_negative = most_negative.min(empty).min(both).min(first).min(second);
                let (first, second) = (first.max(0.0), second.max(0.0));
                let trace = empty + both + first + second;
                let entropy: f64 = [empty, both, first, second].iter().map(|&x| entropy_term(x / trace)).sum();
                two_orbital[(p, q)] = entropy;
                two_orbital[(q, p)] = entropy;
            }
        }
        let mutual_information = Array2::from_shape_fn((n, n), |(p, q)| {
            if p == q {
                0.0
            } else {
                single_orbital[p] + single_orbital[q] - two_orbital[(p, q)]
            }
        });
        PccdOrbitalEntanglement {
            first_orbital: self.frozen_occupied,
            occupied: self.active_occupied,
            occupations: gamma.iter().map(|g| 2.0 * g).collect(),
            single_orbital,
            two_orbital,
            mutual_information,
            most_negative_eigenvalue: most_negative,
        }
    }
}
