//! The general ERPA double commutator from one- and two-particle densities.
//!
//! # The formula
//!
//! For any Hamiltonian with one-body part `h` and two-body part `g` (chemists'
//! integrals, `H = sum h_pq E_pq + 1/2 sum g_pqrs (E_pq E_rs - delta_qr E_ps)`)
//! and **any** state with spin-summed densities `gamma`, `Gamma` (Behemoth
//! convention, `Gamma_pqrs = <E_pq E_rs> - delta_qr gamma_ps`):
//!
//! ```text
//! <[E_ab, [H, E_cd]]> = h_bc gamma_ad + h_da gamma_cb - delta_ad F_bc - delta_bc F_ad
//!                     + sum_rs g_bcrs Gamma_adrs + sum_rs g_dars Gamma_cbrs
//!                     - sum_pr g_pcra Gamma_pdrb + sum_pr g_dpra Gamma_cprb
//!                     + sum_ps g_pcbs Gamma_pdas - sum_ps g_dpbs Gamma_cpas
//!
//! F_mn = sum_q h_nq gamma_mq + sum_qrs g_nqrs Gamma_mqrs      (generalised Fock)
//! ```
//!
//! Derivation: with
//! `[E_pq, E_cd] = delta_qc E_pd - delta_pd E_cq` and, for the two-body
//! operator `e_pqrs = E_pq E_rs - delta_qr E_ps`,
//! `[e_pqrs, E_cd] = delta_qc e_pdrs + delta_sc e_pqrd - delta_pd e_cqrs - delta_rd e_pqcs`,
//! the inner commutator is
//! `[H, E_cd] = sum_p (h_pc E_pd - h_dp E_cp) + sum_prs (g_pcrs e_pdrs - g_dprs e_cprs)`
//! (the integral symmetries fold the four two-body terms into two); one more
//! commutator with `E_ab` and taking expectation values (`<E> = gamma`,
//! `<e> = Gamma`) gives the result above. Only the 1- and 2-RDM appear -- the
//! defining property of the ERPA.
//!
//! # Role
//!
//! This is the guide's "kernel generator": general in the densities, costing
//! `O(n^2)` per element, meant for the dense development path and as the
//! reference the production sector kernels are tested against. It is itself
//! tested against brute-force commutators of a determinant expansion
//! (`oracle_tests`).

use ndarray::{Array2, Array4};

/// `<[E_ab,[H,E_cd]]>` for one Hamiltonian and one state.
pub struct GeneralKernel<'a> {
    h: &'a Array2<f64>,
    g: &'a Array4<f64>,
    gamma: &'a Array2<f64>,
    gamma2: &'a Array4<f64>,
    /// Generalised Fock `F_mn` of this Hamiltonian and state.
    fock: Array2<f64>,
}

impl<'a> GeneralKernel<'a> {
    /// Precomputes the generalised Fock matrix (`O(n^5)`, small systems only).
    pub fn new(h: &'a Array2<f64>, g: &'a Array4<f64>, gamma: &'a Array2<f64>, gamma2: &'a Array4<f64>) -> Self {
        let n = h.nrows();
        let mut fock = Array2::<f64>::zeros((n, n));
        for m in 0..n {
            for nn in 0..n {
                let mut value = 0.0;
                for q in 0..n {
                    value += h[(nn, q)] * gamma[(m, q)];
                    for r in 0..n {
                        for s in 0..n {
                            value += g[(nn, q, r, s)] * gamma2[(m, q, r, s)];
                        }
                    }
                }
                fock[(m, nn)] = value;
            }
        }
        Self { h, g, gamma, gamma2, fock }
    }

    /// The generalised Fock matrix `F_mn` (for diagnostics: a stationary
    /// CASSCF has `F = F^T`).
    pub fn generalised_fock(&self) -> &Array2<f64> {
        &self.fock
    }

    /// `<[E_ab, [H, E_cd]]>`.
    pub fn double_commutator(&self, a: usize, b: usize, c: usize, d: usize) -> f64 {
        let (h, g, gamma, gamma2) = (self.h, self.g, self.gamma, self.gamma2);
        let n = h.nrows();
        let mut value = h[(b, c)] * gamma[(a, d)] + h[(d, a)] * gamma[(c, b)];
        if a == d {
            value -= self.fock[(b, c)];
        }
        if b == c {
            value -= self.fock[(a, d)];
        }
        for r in 0..n {
            for s in 0..n {
                value += g[(b, c, r, s)] * gamma2[(a, d, r, s)];
                value += g[(d, a, r, s)] * gamma2[(c, b, r, s)];
            }
        }
        for p in 0..n {
            for r in 0..n {
                value -= g[(p, c, r, a)] * gamma2[(p, d, r, b)];
                value += g[(d, p, r, a)] * gamma2[(c, p, r, b)];
            }
        }
        for p in 0..n {
            for s in 0..n {
                value += g[(p, c, b, s)] * gamma2[(p, d, a, s)];
                value -= g[(d, p, b, s)] * gamma2[(c, p, a, s)];
            }
        }
        value
    }
}
