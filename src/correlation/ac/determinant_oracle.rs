//! Brute-force determinant oracle for the ERPA kernels (tests only).
//!
//! Nothing here shares code with the AC formulas it checks. The reference
//! wavefunction is written out over **all** orbitals as a determinant
//! expansion, the operators `E_pq` are applied with explicit creation and
//! annihilation phases, and the Hamiltonian is the slow, independent xtb CASCI
//! one run over the full orbital space. Then
//!
//! ```text
//! <Psi|[E_ab,[H,E_cd]]|Psi> = <E_ba Psi| H E_cd Psi> - <E_ba Psi| E_cd H Psi>
//!                           - <H Psi| E_cd E_ab Psi> + <E_dc Psi| H E_ab Psi>
//! ```
//!
//! is evaluated literally, from the four operator products.
//!
//! # Embedding a CAS vector
//!
//! A CAS determinant `|D>` (bits over the active positions) is
//! `a+_{alpha t1} ... a+_{beta u1} ... |0>` in ascending active order -- the
//! convention of the xtb/CASSCF determinant type. The full-space state is
//! `(prod_i a+_{i alpha} a+_{i beta}) |D>` with the active positions mapped to
//! their MO indices. Every creation operator is applied explicitly, so the
//! relative signs are right whatever the MO numbering (inactive orbitals need
//! not precede active ones); the overall sign is irrelevant.

use std::collections::HashMap;

use anyhow::{ensure, Result};
use ndarray::{Array1, Array2, Array4};

use crate::correlation::xtb_correlation_methods::casci::determinant::apply_operator_string;
use crate::correlation::xtb_correlation_methods::casci::hamiltonian::CasciHamiltonian;
use crate::correlation::xtb_correlation_methods::casci::types::ActiveSpaceIntegrals;
use crate::correlation::xtb_correlation_methods::casci::Determinant;

/// A full-space determinant expansion and the operators acting on it.
pub(super) struct FullSpaceOracle {
    n_orbitals: usize,
    hamiltonian: CasciHamiltonian,
    index: HashMap<Determinant, usize>,
    /// `|Psi>` in the order of `hamiltonian.determinants`.
    psi: Array1<f64>,
}

impl FullSpaceOracle {
    /// Embeds `Phi_inactive ^ Psi_CAS` into the full space of `h`/`g` (MO basis,
    /// all orbitals, chemists' `g`). `cas_vector[k]` multiplies `cas_determinants[k]`.
    pub fn new(
        h: &Array2<f64>,
        g: &Array4<f64>,
        inactive: &[usize],
        active: &[usize],
        cas_determinants: &[Determinant],
        cas_vector: &[f64],
    ) -> Result<Self> {
        let n = h.nrows();
        ensure!(n <= 64, "the determinant oracle handles at most 64 orbitals");
        let first = cas_determinants.first().copied().unwrap_or(Determinant::new(0, 0));
        let n_alpha = inactive.len() + first.alpha_count();
        let n_beta = inactive.len() + first.beta_count();
        let integrals = ActiveSpaceIntegrals::new(n, n_alpha, n_beta, 0.0, h.clone(), g.clone())?;
        let hamiltonian = CasciHamiltonian::new(integrals)?;
        let index: HashMap<Determinant, usize> =
            hamiltonian.determinants.iter().enumerate().map(|(k, d)| (*d, k)).collect();

        let mut psi = Array1::<f64>::zeros(hamiltonian.determinants.len());
        let vacuum = Determinant::new(0, 0);
        for (det, &c) in cas_determinants.iter().zip(cas_vector) {
            // creations, written left to right: inactive alpha, inactive beta,
            // CAS alpha ascending, CAS beta ascending (spin-orbital index of a
            // beta orbital p is n + p).
            let mut creations: Vec<usize> = inactive.to_vec();
            creations.extend(inactive.iter().map(|&i| n + i));
            for (k, &t) in active.iter().enumerate() {
                if det.alpha_bits & (1_u64 << k) != 0 {
                    creations.push(t);
                }
            }
            for (k, &t) in active.iter().enumerate() {
                if det.beta_bits & (1_u64 << k) != 0 {
                    creations.push(n + t);
                }
            }
            let applied = apply_operator_string(vacuum, n, &creations, &[])
                .expect("creating distinct spin orbitals on the vacuum cannot fail");
            let position = index[&applied.determinant];
            psi[position] += f64::from(applied.phase) * c;
        }
        let norm = psi.dot(&psi).sqrt();
        ensure!((norm - 1.0).abs() < 1.0e-8, "embedded CAS vector has norm {norm}");
        Ok(Self { n_orbitals: n, hamiltonian, index, psi })
    }

    /// `E_pq v = sum_sigma a+_{p sigma} a_{q sigma} v`.
    pub fn apply_excitation(&self, p: usize, q: usize, vector: &Array1<f64>) -> Array1<f64> {
        let n = self.n_orbitals;
        let mut out = Array1::<f64>::zeros(vector.len());
        for (k, &det) in self.hamiltonian.determinants.iter().enumerate() {
            let c = vector[k];
            if c == 0.0 {
                continue;
            }
            for spin_offset in [0, n] {
                if let Some(applied) = apply_operator_string(det, n, &[p + spin_offset], &[q + spin_offset]) {
                    if let Some(&target) = self.index.get(&applied.determinant) {
                        out[target] += f64::from(applied.phase) * c;
                    }
                }
            }
        }
        out
    }

    pub fn apply_hamiltonian(&self, vector: &Array1<f64>) -> Array1<f64> {
        self.hamiltonian.apply_ci_vector(vector)
    }

    pub fn psi(&self) -> &Array1<f64> {
        &self.psi
    }

    /// `e_pq v = a+_p a_q v` for spin orbitals `p`, `q` (alpha `0..n`, beta
    /// `n..2n`); zero unless both have the same spin.
    pub fn apply_spin_orbital_excitation(&self, p: usize, q: usize, vector: &Array1<f64>) -> Array1<f64> {
        let n = self.n_orbitals;
        let mut out = Array1::<f64>::zeros(vector.len());
        if (p < n) != (q < n) {
            return out;
        }
        for (k, &det) in self.hamiltonian.determinants.iter().enumerate() {
            let c = vector[k];
            if c == 0.0 {
                continue;
            }
            if let Some(applied) = apply_operator_string(det, n, &[p], &[q]) {
                if let Some(&target) = self.index.get(&applied.determinant) {
                    out[target] += f64::from(applied.phase) * c;
                }
            }
        }
        out
    }

    /// Brute-force spin-orbital `gamma_pq = <e_pq>` and
    /// `Gamma_pqrs = <e_pq e_rs> - delta_qr gamma_ps` (Behemoth convention).
    pub fn spin_orbital_densities(&self) -> (Array2<f64>, Array4<f64>) {
        let m = 2 * self.n_orbitals;
        let phi: Vec<Array1<f64>> = (0..m * m).map(|k| self.apply_spin_orbital_excitation(k / m, k % m, &self.psi)).collect();
        let gamma = Array2::from_shape_fn((m, m), |(p, q)| self.psi.dot(&phi[p * m + q]));
        let mut gamma2 = Array4::<f64>::zeros((m, m, m, m));
        for ((p, q, r, s), value) in gamma2.indexed_iter_mut() {
            let mut v = phi[q * m + p].dot(&phi[r * m + s]);
            if q == r {
                v -= gamma[(p, s)];
            }
            *value = v;
        }
        (gamma, gamma2)
    }

    /// `<[e_ab,[H,e_cd]]>` by brute force for spin-orbital excitations.
    pub fn spin_orbital_double_commutators(&self, quadruples: &[(usize, usize, usize, usize)]) -> Vec<f64> {
        let m = 2 * self.n_orbitals;
        let phi: Vec<Array1<f64>> = (0..m * m).map(|k| self.apply_spin_orbital_excitation(k / m, k % m, &self.psi)).collect();
        let h_phi: Vec<Array1<f64>> = phi.iter().map(|v| self.apply_hamiltonian(v)).collect();
        let h_psi = self.apply_hamiltonian(&self.psi);
        quadruples
            .iter()
            .map(|&(a, b, c, d)| {
                let term1 = phi[b * m + a].dot(&h_phi[c * m + d]);
                let term2 = phi[b * m + a].dot(&self.apply_spin_orbital_excitation(c, d, &h_psi));
                let term3 = h_psi.dot(&self.apply_spin_orbital_excitation(c, d, &phi[a * m + b]));
                let term4 = phi[d * m + c].dot(&h_phi[a * m + b]);
                term1 - term2 - term3 + term4
            })
            .collect()
    }

    /// The full-space determinants, in the order of [`Self::psi`].
    pub fn determinants(&self) -> &[Determinant] {
        &self.hamiltonian.determinants
    }

    /// Brute-force spin-summed `gamma_pq = <E_pq>` and
    /// `Gamma_pqrs = <E_pq E_rs> - delta_qr gamma_ps` of `|Psi>`.
    pub fn densities(&self) -> (Array2<f64>, Array4<f64>) {
        let n = self.n_orbitals;
        let phi = self.single_excitations();
        let mut gamma = Array2::<f64>::zeros((n, n));
        for p in 0..n {
            for q in 0..n {
                gamma[(p, q)] = self.psi.dot(&phi[p * n + q]);
            }
        }
        let mut gamma2 = Array4::<f64>::zeros((n, n, n, n));
        for ((p, q, r, s), value) in gamma2.indexed_iter_mut() {
            // <Psi|E_pq E_rs|Psi> = <E_qp Psi | E_rs Psi>.
            let mut v = phi[q * n + p].dot(&phi[r * n + s]);
            if q == r {
                v -= gamma[(p, s)];
            }
            *value = v;
        }
        (gamma, gamma2)
    }

    /// `E_pq |Psi>` for all `p, q`, index `p * n + q`.
    pub fn single_excitations(&self) -> Vec<Array1<f64>> {
        let n = self.n_orbitals;
        (0..n * n).map(|k| self.apply_excitation(k / n, k % n, &self.psi)).collect()
    }

    /// All `<Psi|[E_ab,[H,E_cd]]|Psi>`, by brute force, for the given list of
    /// `(a, b, c, d)`.
    pub fn double_commutators(&self, quadruples: &[(usize, usize, usize, usize)]) -> Vec<f64> {
        let n = self.n_orbitals;
        let phi = self.single_excitations();
        let h_phi: Vec<Array1<f64>> = phi.iter().map(|v| self.apply_hamiltonian(v)).collect();
        let h_psi = self.apply_hamiltonian(&self.psi);
        quadruples
            .iter()
            .map(|&(a, b, c, d)| {
                let term1 = phi[b * n + a].dot(&h_phi[c * n + d]);
                let e_cd_h_psi = self.apply_excitation(c, d, &h_psi);
                let term2 = phi[b * n + a].dot(&e_cd_h_psi);
                let e_cd_e_ab_psi = self.apply_excitation(c, d, &phi[a * n + b]);
                let term3 = h_psi.dot(&e_cd_e_ab_psi);
                let term4 = phi[d * n + c].dot(&h_phi[a * n + b]);
                term1 - term2 - term3 + term4
            })
            .collect()
    }
}
