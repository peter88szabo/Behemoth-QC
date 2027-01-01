//! Brute-force particle-particle commutators over the N-2, N and N+2 electron
//! spaces (tests only).
//!
//! The particle-particle ERPA (pp-ERPA) matrices are double commutators of
//! pair annihilators `a_r a_s` and pair creators `a+_p a+_q` with `H`. Unlike
//! the particle-hole ones they leave the N-electron space: `a+_p a+_q |Psi>`
//! has N+2 electrons and `a_r a_s |Psi>` N-2. This oracle therefore keeps
//! states as sparse determinant maps that may span several `(n_alpha, n_beta)`
//! sectors, and applies `H` sector by sector with the independent xtb CASCI
//! Hamiltonian built over the full orbital space for each electron count.
//!
//! Spin orbitals follow the determinant code: spatial `p` is spin orbital `p`
//! for alpha and `n + p` for beta. Every quantity is evaluated literally from
//! operator products, e.g.
//!
//! ```text
//! <[X,[H,Y]]> = <X+ Psi|H Y Psi> - <X+ Psi|Y H Psi> - <H Psi|Y X Psi> + <Y+ Psi|H X Psi>
//! ```
//!
//! with `X = a_r a_s`, `Y = a+_p a+_q`. Nothing here shares code with the
//! pp-ERPA formulas it checks.

use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;

use anyhow::Result;
use ndarray::{Array1, Array2, Array4};

use super::determinant_oracle::FullSpaceOracle;
use crate::correlation::xtb_correlation_methods::casci::determinant::apply_operator_string;
use crate::correlation::xtb_correlation_methods::casci::hamiltonian::CasciHamiltonian;
use crate::correlation::xtb_correlation_methods::casci::types::ActiveSpaceIntegrals;
use crate::correlation::xtb_correlation_methods::casci::Determinant;

/// A state as `determinant -> coefficient`; may mix electron-number sectors.
type SparseState = HashMap<Determinant, f64>;

/// The full-CI Hamiltonian of one `(n_alpha, n_beta)` sector.
struct Sector {
    hamiltonian: CasciHamiltonian,
    index: HashMap<Determinant, usize>,
}

/// `|Psi>` (N electrons, all orbitals) and `H` in every sector it reaches.
pub(super) struct PpOracle {
    n_orbitals: usize,
    h: Array2<f64>,
    g: Array4<f64>,
    psi: SparseState,
    /// Built on first use.
    sectors: RefCell<HashMap<(usize, usize), Rc<Sector>>>,
}

impl PpOracle {
    /// `|Psi>` from a particle-hole oracle (the embedded CAS expansion) and the
    /// MO `h`, chemists' `g` it was built with.
    pub fn new(base: &FullSpaceOracle, h: &Array2<f64>, g: &Array4<f64>) -> Self {
        let psi = base
            .determinants()
            .iter()
            .zip(base.psi().iter())
            .filter(|(_, &c)| c != 0.0)
            .map(|(&d, &c)| (d, c))
            .collect();
        Self { n_orbitals: h.nrows(), h: h.clone(), g: g.clone(), psi, sectors: RefCell::new(HashMap::new()) }
    }

    pub fn spin_orbitals(&self) -> usize {
        2 * self.n_orbitals
    }

    /// `(a+_{c1} a+_{c2} ...)(a_{a1} a_{a2} ...) |state>` (spin-orbital indices,
    /// operators written left to right).
    fn apply(&self, state: &SparseState, creations: &[usize], annihilations: &[usize]) -> SparseState {
        let mut out = SparseState::new();
        for (&det, &c) in state {
            if let Some(applied) = apply_operator_string(det, self.n_orbitals, creations, annihilations) {
                *out.entry(applied.determinant).or_insert(0.0) += f64::from(applied.phase) * c;
            }
        }
        out
    }

    fn sector(&self, n_alpha: usize, n_beta: usize) -> Rc<Sector> {
        let mut sectors = self.sectors.borrow_mut();
        sectors
            .entry((n_alpha, n_beta))
            .or_insert_with(|| {
                let integrals =
                    ActiveSpaceIntegrals::new(self.n_orbitals, n_alpha, n_beta, 0.0, self.h.clone(), self.g.clone())
                        .expect("sector integrals");
                let hamiltonian = CasciHamiltonian::new(integrals).expect("sector Hamiltonian");
                let index = hamiltonian.determinants.iter().enumerate().map(|(k, d)| (*d, k)).collect();
                Rc::new(Sector { hamiltonian, index })
            })
            .clone()
    }

    /// `H |state>`, sector by sector.
    fn hamiltonian(&self, state: &SparseState) -> SparseState {
        let mut by_sector: HashMap<(usize, usize), Vec<(Determinant, f64)>> = HashMap::new();
        for (&det, &c) in state {
            by_sector.entry((det.alpha_count(), det.beta_count())).or_default().push((det, c));
        }
        let mut out = SparseState::new();
        for ((n_alpha, n_beta), entries) in by_sector {
            let sector = self.sector(n_alpha, n_beta);
            let mut dense = Array1::<f64>::zeros(sector.hamiltonian.determinants.len());
            for (det, c) in entries {
                dense[sector.index[&det]] += c;
            }
            let applied = sector.hamiltonian.apply_ci_vector(&dense);
            for (k, &value) in applied.iter().enumerate() {
                if value != 0.0 {
                    *out.entry(sector.hamiltonian.determinants[k]).or_insert(0.0) += value;
                }
            }
        }
        out
    }

    fn dot(a: &SparseState, b: &SparseState) -> f64 {
        let (small, large) = if a.len() <= b.len() { (a, b) } else { (b, a) };
        small.iter().map(|(det, &c)| c * large.get(det).copied().unwrap_or(0.0)).sum()
    }

    /// `<[a_r a_s, [H, a+_p a+_q]]>`, spin-orbital indices, in exactly the
    /// operator order of JPCL 2024 SI eq S.1.
    pub fn pp_double_commutator(&self, p: usize, q: usize, r: usize, s: usize) -> f64 {
        let h_psi = self.hamiltonian(&self.psi);
        let y_psi = self.apply(&self.psi, &[p, q], &[]); // a+_p a+_q Psi
        let x_dagger_psi = self.apply(&self.psi, &[s, r], &[]); // (a_r a_s)+ Psi = a+_s a+_r Psi
        let x_psi = self.apply(&self.psi, &[], &[r, s]); // a_r a_s Psi
        let y_dagger_psi = self.apply(&self.psi, &[], &[q, p]); // (a+_p a+_q)+ Psi = a_q a_p Psi

        let term1 = Self::dot(&x_dagger_psi, &self.hamiltonian(&y_psi));
        let term2 = Self::dot(&x_dagger_psi, &self.apply(&h_psi, &[p, q], &[]));
        let term3 = Self::dot(&h_psi, &self.apply(&x_psi, &[p, q], &[]));
        let term4 = Self::dot(&y_dagger_psi, &self.hamiltonian(&x_psi));
        term1 - term2 - term3 + term4
    }

    /// `<[a_r a_s, a+_p a+_q]>`, the metric in the same operator order.
    pub fn pp_metric(&self, p: usize, q: usize, r: usize, s: usize) -> f64 {
        let y_psi = self.apply(&self.psi, &[p, q], &[]);
        let x_dagger_psi = self.apply(&self.psi, &[s, r], &[]);
        let x_psi = self.apply(&self.psi, &[], &[r, s]);
        let y_dagger_psi = self.apply(&self.psi, &[], &[q, p]);
        Self::dot(&x_dagger_psi, &y_psi) - Self::dot(&y_dagger_psi, &x_psi)
    }

    /// All `A_IJ = <[a_r a_s, [H, a+_p a+_q]]>` and `S_IJ = <[a_r a_s, a+_p a+_q]>`
    /// for `I = (p, q)`, `J = (r, s)` from `pairs`, with every pair state and
    /// its `H` image built once. With `c_K = a+_a a+_b Psi`, `d_K = a_a a_b Psi`
    /// (`K = (a, b)`) and `X+ = a+_s a+_r = -a+_r a+_s`, `Y+ = a_q a_p = -a_p a_q`:
    ///
    /// ```text
    /// <X H Y>   = -<c_J | H c_I>          <X Y H> = -<c_J | a+_p a+_q H Psi>
    /// <H Y X>   = -<a_p a_q H Psi | d_J>  <Y H X> = -<d_I | H d_J>
    /// <X Y>     = -<c_J | c_I>            <Y X>   = -<d_I | d_J>
    /// ```
    ///
    /// [`Self::pp_double_commutator`] / [`Self::pp_metric`] evaluate the same
    /// elements literally; the tests compare both routes.
    pub fn pp_matrices(&self, pairs: &[(usize, usize)]) -> (Array2<f64>, Array2<f64>) {
        let h_psi = self.hamiltonian(&self.psi);
        let created: Vec<SparseState> = pairs.iter().map(|&(a, b)| self.apply(&self.psi, &[a, b], &[])).collect();
        let removed: Vec<SparseState> = pairs.iter().map(|&(a, b)| self.apply(&self.psi, &[], &[a, b])).collect();
        let h_created: Vec<SparseState> = created.iter().map(|v| self.hamiltonian(v)).collect();
        let h_removed: Vec<SparseState> = removed.iter().map(|v| self.hamiltonian(v)).collect();
        let created_on_h: Vec<SparseState> = pairs.iter().map(|&(a, b)| self.apply(&h_psi, &[a, b], &[])).collect();
        let removed_from_h: Vec<SparseState> = pairs.iter().map(|&(a, b)| self.apply(&h_psi, &[], &[a, b])).collect();
        let k = pairs.len();
        let mut a = Array2::<f64>::zeros((k, k));
        let mut s = Array2::<f64>::zeros((k, k));
        for i in 0..k {
            for j in 0..k {
                let xhy = -Self::dot(&created[j], &h_created[i]);
                let xyh = -Self::dot(&created[j], &created_on_h[i]);
                let hyx = -Self::dot(&removed_from_h[i], &removed[j]);
                let yhx = -Self::dot(&removed[i], &h_removed[j]);
                a[(i, j)] = xhy - xyh - hyx + yhx;
                s[(i, j)] = -Self::dot(&created[j], &created[i]) + Self::dot(&removed[i], &removed[j]);
            }
        }
        (a, s)
    }

    /// `<[H, [X, Y]]>` for `X = a_r a_s`, `Y = a+_p a+_q`, all `I = (p, q)`,
    /// `J = (r, s)` from `pairs`.
    ///
    /// Rowe's symmetrised double commutator, which the ERPA literature (and
    /// JPCL SI eq S.2) uses, is `[X, H, Y] = 1/2 ([X,[H,Y]] + [[X,H],Y])`. By the
    /// Jacobi identity `[X,[H,Y]] - [[X,H],Y] = [H,[X,Y]]`, so
    ///
    /// ```text
    /// <[X, H, Y]> = <[X,[H,Y]]> - 1/2 <[H,[X,Y]]>
    /// ```
    ///
    /// The correction vanishes when `|Psi>` is an eigenstate of `H`, and for a
    /// converged CASSCF it is of the order of the orbital gradient (`[X,Y]` is a
    /// number plus a one-body operator).
    pub fn pp_hamiltonian_metric_commutators(&self, pairs: &[(usize, usize)]) -> Array2<f64> {
        let h_psi = self.hamiltonian(&self.psi);
        let k = pairs.len();
        let mut out = Array2::<f64>::zeros((k, k));
        for (i, &(p, q)) in pairs.iter().enumerate() {
            let created = self.apply(&self.psi, &[p, q], &[]);
            // (a+_p a+_q)+ = a_q a_p
            let removed_dagger = self.apply(&self.psi, &[], &[q, p]);
            for (j, &(r, s)) in pairs.iter().enumerate() {
                // C = X Y - Y X;   C+ = Y+ X+ - X+ Y+
                let xy = self.apply(&created, &[], &[r, s]);
                let yx = self.apply(&self.apply(&self.psi, &[], &[r, s]), &[p, q], &[]);
                let x_dagger = self.apply(&self.psi, &[s, r], &[]);
                let y_dagger_x_dagger = self.apply(&x_dagger, &[], &[q, p]);
                let x_dagger_y_dagger = self.apply(&removed_dagger, &[s, r], &[]);
                let h_c = Self::dot(&h_psi, &xy) - Self::dot(&h_psi, &yx);
                let c_h = Self::dot(&y_dagger_x_dagger, &h_psi) - Self::dot(&x_dagger_y_dagger, &h_psi);
                out[(i, j)] = h_c - c_h;
            }
        }
        out
    }

    /// Spin-orbital `gamma_pq = <a+_q a_p>` and `Gamma_pqrs = <a+_r a+_s a_q a_p>`
    /// (the JPCL SI eq S.3 convention).
    pub fn spin_orbital_densities(&self) -> (Array2<f64>, Array4<f64>) {
        let m = self.spin_orbitals();
        let mut gamma = Array2::<f64>::zeros((m, m));
        for p in 0..m {
            for q in 0..m {
                gamma[(p, q)] = Self::dot(&self.psi, &self.apply(&self.psi, &[q], &[p]));
            }
        }
        // <a+_r a+_s a_q a_p> = <(a_s a_r) Psi | (a_q a_p) Psi>.
        let pair_removed: Vec<SparseState> =
            (0..m * m).map(|k| self.apply(&self.psi, &[], &[k / m, k % m])).collect();
        let mut gamma2 = Array4::<f64>::zeros((m, m, m, m));
        for ((p, q, r, s), value) in gamma2.indexed_iter_mut() {
            *value = Self::dot(&pair_removed[s * m + r], &pair_removed[q * m + p]);
        }
        (gamma, gamma2)
    }
}
