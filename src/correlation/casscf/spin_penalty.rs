//! Total spin in the determinant CI space, and a level shift that keeps the
//! CI roots at the requested spin.
//!
//! The CAS space here is a determinant space at fixed `M_s`, so it contains
//! every spin state compatible with that `M_s`: an `M_s = 0` calculation holds
//! singlets, triplets, quintets. For a ground state that is usually harmless.
//! For state-averaged CASSCF it is not: the second-lowest `M_s = 0` root of a
//! singlet molecule is often the `M_s = 0` component of a triplet, and
//! averaging it in silently changes the orbitals being optimised.
//!
//! PySCF's remedy, `fci.addons.fix_spin_`, is the one used here: add
//!
//! ```text
//! shift * (S^2 - S(S+1))        target is the lowest spin for this M_s
//! shift * (S^2 - S(S+1))^2      otherwise
//! ```
//!
//! to the Hamiltonian inside the CI solver. Wrong-spin states are pushed up by
//! at least `shift * 2`; the requested ones are untouched. The energies
//! reported are `<c|H|c>` without the penalty. OpenMolcas avoids the issue
//! altogether with spin-adapted CSFs, which is exact but a much larger change.
//!
//! # S^2 in the string basis
//!
//! ```text
//! S^2 = S_- S_+ + S_z (S_z + 1)
//! S_- S_+ = sum_p n_{p beta} (1 - n_{p alpha})  -  sum_{p != q} E^alpha_{qp} E^beta_{pq}
//! ```
//!
//! The off-diagonal part moves an alpha electron `p -> q` and a beta electron
//! `q -> p` together; both factors are single excitations within one spin
//! channel, so the per-string tables of [`super::strings`] apply directly.

use anyhow::{ensure, Result};
use ndarray::{Array1, Array2};

use super::ci::{DirectCasHamiltonian, DirectCasSolution};
use super::strings::ExcitationTable;
use crate::correlation::xtb_correlation_methods::casci::ActiveSpaceIntegrals;
use crate::numeric::davidson::{DavidsonOperator, DavidsonOptions};

/// The level shift PySCF's `fix_spin` uses by default.
pub const DEFAULT_SPIN_SHIFT: f64 = 0.2;

/// Penalty settings.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpinPenalty {
    /// Energy per unit of `S^2 - S(S+1)` (or its square), Eh.
    pub shift: f64,
    /// Requested total spin `S`; `None` means the lowest compatible with `M_s`.
    pub target_spin: Option<f64>,
}

impl Default for SpinPenalty {
    fn default() -> Self {
        Self {
            shift: DEFAULT_SPIN_SHIFT,
            target_spin: None,
        }
    }
}

/// `S^2` on CI vectors of one `(n_alpha, n_beta)` space.
pub struct SpinSquared {
    alpha: ExcitationTable,
    beta: ExcitationTable,
    n_orbitals: usize,
    diagonal: Array1<f64>,
    /// `M_s = (n_alpha - n_beta) / 2`.
    pub projection: f64,
}

impl SpinSquared {
    pub fn new(n_orbitals: usize, n_alpha: usize, n_beta: usize) -> Result<Self> {
        let alpha = ExcitationTable::build(n_orbitals, n_alpha)?;
        let beta = ExcitationTable::build(n_orbitals, n_beta)?;
        let projection = 0.5 * (n_alpha as f64 - n_beta as f64);
        let base = projection * (projection + 1.0);
        let n_beta_strings = beta.len();
        let mut diagonal = Array1::<f64>::zeros(alpha.len() * n_beta_strings);
        for (a, &alpha_string) in alpha.strings.iter().enumerate() {
            for (b, &beta_string) in beta.strings.iter().enumerate() {
                // n_{p beta} (1 - n_{p alpha}): beta-only occupied orbitals.
                let unpaired_beta = (beta_string & !alpha_string).count_ones() as f64;
                diagonal[a * n_beta_strings + b] = base + unpaired_beta;
            }
        }
        Ok(Self {
            alpha,
            beta,
            n_orbitals,
            diagonal,
            projection,
        })
    }

    pub fn dimension(&self) -> usize {
        self.diagonal.len()
    }

    pub fn diagonal(&self) -> &Array1<f64> {
        &self.diagonal
    }

    /// `S^2 c`.
    pub fn apply(&self, vector: &[f64]) -> Vec<f64> {
        let n_beta = self.beta.len();
        let mut out: Vec<f64> = vector
            .iter()
            .zip(self.diagonal.iter())
            .map(|(c, d)| c * d)
            .collect();
        for p in 0..self.n_orbitals {
            for q in 0..self.n_orbitals {
                if p == q {
                    continue;
                }
                // alpha p -> q is E^alpha_{qp}; beta q -> p is E^beta_{pq}.
                let alpha_moves = self.alpha.pair(q, p);
                let beta_moves = self.beta.pair(p, q);
                if alpha_moves.is_empty() || beta_moves.is_empty() {
                    continue;
                }
                for &(a_from, a_to, a_phase) in alpha_moves {
                    for &(b_from, b_to, b_phase) in beta_moves {
                        let phase = (a_phase * b_phase) as f64;
                        out[a_to as usize * n_beta + b_to as usize] -=
                            phase * vector[a_from as usize * n_beta + b_from as usize];
                    }
                }
            }
        }
        out
    }

    /// `<c|S^2|c>` for a normalised vector.
    pub fn expectation(&self, vector: &[f64]) -> f64 {
        self.apply(vector)
            .iter()
            .zip(vector)
            .map(|(a, b)| a * b)
            .sum()
    }
}

/// `S` from `<S^2> = S(S+1)`.
pub fn spin_from_expectation(value: f64) -> f64 {
    0.5 * ((1.0 + 4.0 * value.max(0.0)).sqrt() - 1.0)
}

/// The penalised operator the Davidson solver sees.
pub(super) struct PenalisedHamiltonian<'a> {
    hamiltonian: &'a DirectCasHamiltonian,
    spin: &'a SpinSquared,
    shift: f64,
    target: f64,
    squared: bool,
}

impl DavidsonOperator for PenalisedHamiltonian<'_> {
    fn dimension(&self) -> usize {
        self.spin.dimension()
    }

    fn apply(&self, vector: &Array1<f64>) -> Result<Array1<f64>> {
        let mut out = self.hamiltonian.apply(vector)?;
        let values = vector.as_slice().expect("contiguous CI vector");
        let mut deviation = self.spin.apply(values);
        for (d, c) in deviation.iter_mut().zip(values) {
            *d -= self.target * c;
        }
        if self.squared {
            let mut twice = self.spin.apply(&deviation);
            for (t, d) in twice.iter_mut().zip(&deviation) {
                *t -= self.target * d;
            }
            deviation = twice;
        }
        for (o, d) in out.iter_mut().zip(&deviation) {
            *o += self.shift * d;
        }
        Ok(out)
    }

    fn diagonal(&self) -> Result<Array1<f64>> {
        let mut diagonal = self.hamiltonian.diagonal()?;
        for (h, s) in diagonal.iter_mut().zip(self.spin.diagonal()) {
            let deviation = s - self.target;
            *h += self.shift * if self.squared { deviation * deviation } else { deviation };
        }
        Ok(diagonal)
    }
}

/// `H + shift (S^2 - S(S+1))` (or its square) for `penalty`.
pub(super) fn penalised_operator<'a>(
    hamiltonian: &'a DirectCasHamiltonian,
    spin: &'a SpinSquared,
    penalty: SpinPenalty,
) -> Result<PenalisedHamiltonian<'a>> {
    let lowest_spin = spin.projection.abs();
    let target_spin = penalty.target_spin.unwrap_or(lowest_spin);
    ensure!(
        target_spin + 1.0e-9 >= lowest_spin,
        "target spin {target_spin} is below |M_s| = {lowest_spin}"
    );
    let target = target_spin * (target_spin + 1.0);
    // PySCF's rule: when the target is the lowest spin this M_s allows, every
    // other state has S^2 above it and a linear penalty suffices.
    let squared = target > lowest_spin * (lowest_spin + 1.0) + 0.1;
    Ok(PenalisedHamiltonian { hamiltonian, spin, shift: penalty.shift, target, squared })
}

/// Lowest `n_roots` of `H + penalty`, reported with their true energies.
pub fn solve_direct_with_spin_penalty(
    integrals: &ActiveSpaceIntegrals,
    n_roots: usize,
    low_memory: bool,
    options: DavidsonOptions,
    penalty: SpinPenalty,
    guess: Option<&Array2<f64>>,
) -> Result<DirectCasSolution> {
    use crate::correlation::xtb_correlation_methods::casci::determinant::generate_determinants;
    use crate::numeric::davidson::davidson_lowest_from;
    use crate::numeric::davidson_lowmem::davidson_lowmem;

    let hamiltonian = DirectCasHamiltonian::new(integrals)?;
    let spin = SpinSquared::new(integrals.n_orbitals, integrals.n_alpha, integrals.n_beta)?;
    ensure!(n_roots <= spin.dimension(), "asked for {n_roots} roots of a {}-determinant space", spin.dimension());
    let operator = penalised_operator(&hamiltonian, &spin, penalty)?;
    let solved = if low_memory {
        davidson_lowmem(&operator, n_roots, options)?
    } else {
        davidson_lowest_from(&operator, n_roots, options, guess)?
    };
    let vectors: Array2<f64> = solved.eigenvectors;
    let mut energies = Vec::with_capacity(n_roots);
    for root in 0..n_roots {
        let vector = vectors.column(root).to_owned();
        let sigma = hamiltonian.apply(&vector)?;
        energies.push(sigma.dot(&vector));
    }
    let determinants =
        generate_determinants(integrals.n_orbitals, integrals.n_alpha, integrals.n_beta)?;
    Ok(DirectCasSolution {
        energies,
        vectors,
        determinants,
        iterations: solved.iterations,
        converged: solved.converged,
    })
}
