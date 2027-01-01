//! A direct CI Hamiltonian for the active space, built on string addressing.
//!
//! # Why CASSCF needs its own
//!
//! The shared CASCI solver evaluates `<I|H|J>` through the general
//! operator-string machinery, with a hash lookup and an allocation per matrix
//! element. For a single CASCI that is irrelevant. A CASSCF macro-iteration
//! solves the CI problem tens of times, so it is the whole cost of the method:
//! measured at 0.91 s for a 400-determinant CAS(6,6), which made N2/STO-3G
//! take fifty seconds.
//!
//! This builds `sigma = H c` from the same per-string tables the density
//! matrices use, replacing a hash lookup per excitation with an array index.
//! The shared CASCI solver is left alone.
//!
//! # The working equation
//!
//! With `e_pqrs = E_pq E_rs - delta_qr E_ps`,
//!
//! ```text
//! H = E_core + sum_pq h_pq E_pq + (1/2) sum_pqrs (pq|rs) e_pqrs
//!   = E_core + sum_pq k_pq E_pq + (1/2) sum_pqrs (pq|rs) E_pq E_rs
//! ```
//!
//! after folding the `delta_qr` term into
//! `k_pq = h_pq - (1/2) sum_r (pr|rq)`. Then
//!
//! ```text
//! D^rs  = E_rs c
//! G^pq  = sum_rs (pq|rs) D^rs
//! sigma = E_core c + sum_pq k_pq D^pq + (1/2) sum_pq E_pq G^pq
//! ```
//!
//! # Scaling, and where this stops being the right algorithm
//!
//! Forming `G` is `n_act^4 * n_det`, and holding every `D^rs` is
//! `n_act^2 * n_det` doubles: fine at CAS(6,6) (14 400 doubles), about 1 GB at
//! CAS(12,12), and out of reach at CAS(14,14). Efficient CI codes avoid both by
//! factorising over alpha and beta strings (Olsen's algorithm). This is the
//! straightforward formulation, and it is the right one for the active spaces
//! CASSCF is actually run at; the limit is documented rather than discovered.

use anyhow::{ensure, Result};
use ndarray::{Array1, Array2};

use super::strings::ExcitationTable;

/// Beta strings processed per pass.
///
/// PySCF uses 160 for the same reason: large enough that the inner loops are
/// worth vectorising, small enough that the intermediate stays in cache and
/// never scales with the determinant count.
pub(super) const BETA_BLOCK: usize = 160;
use crate::correlation::xtb_correlation_methods::casci::ActiveSpaceIntegrals;
use crate::numeric::davidson::DavidsonOperator;

/// The active-space Hamiltonian as an operator on CI vectors.
pub struct DirectCasHamiltonian {
    pub(super) alpha: ExcitationTable,
    pub(super) beta: ExcitationTable,
    pub(super) n_orbitals: usize,
    n_determinants: usize,
    pub(super) core_energy: f64,
    /// The unmodified `h_pq`, kept for the diagonal.
    one_body: Array2<f64>,
    /// `k_pq = h_pq - (1/2) sum_r (pr|rq)`.
    modified_one_body: Array2<f64>,
    /// `(pq|rs)`, flattened over the two pairs, for the diagonal.
    two_body: Vec<f64>,
    /// `(1/2)(pq|rs)` over **triangular** pair indices, so the sigma
    /// contraction is one matrix multiply of half the dimension in each
    /// direction.
    ///
    /// For real orbitals `(pq|rs) = (qp|rs)`, so
    /// `sum_rs (pq|rs) t1[rs] = sum_{r>s} (pq|rs)(t1[rs] + t1[sr])
    ///  + sum_r (pq|rr) t1[rr]`
    /// and `E_pq` and `E_qp` can share one row of the intermediate. Both
    /// dimensions of the matrix multiply halve, which is a factor of four on
    /// the dominant cost. PySCF's production kernel packs the same way
    /// (`nnorb = norb*(norb+1)/2`).
    two_body_matrix: Array2<f64>,
    /// `tril_index[p * n + q]` is the packed index of the pair `(p, q)`.
    pub(super) tril_index: Vec<usize>,
    /// Number of packed pairs, `n (n + 1) / 2`.
    pub(super) n_pairs: usize,
    diagonal: Array1<f64>,
    /// `two_body_matrix` with the one-electron term folded in, for the
    /// threaded kernel ([`super::ci_sigma_parallel`]); `None` with no electrons.
    absorbed_matrix: Option<Vec<f64>>,
    /// Use the threaded kernel (default) rather than `apply_into`.
    pub parallel_sigma: bool,
}

impl DirectCasHamiltonian {
    pub fn new(integrals: &ActiveSpaceIntegrals) -> Result<Self> {
        let n = integrals.n_orbitals;
        ensure!(n > 0, "active space has no orbitals");
        let alpha = ExcitationTable::build(n, integrals.n_alpha)?;
        let beta = ExcitationTable::build(n, integrals.n_beta)?;
        let n_determinants = alpha.len() * beta.len();

        let mut modified_one_body = integrals.one_body.clone();
        for p in 0..n {
            for q in 0..n {
                let mut correction = 0.0;
                for r in 0..n {
                    correction += integrals.two_body[(p, r, r, q)];
                }
                modified_one_body[(p, q)] -= 0.5 * correction;
            }
        }
        let mut two_body = vec![0.0; n * n * n * n];
        for p in 0..n {
            for q in 0..n {
                for r in 0..n {
                    for s in 0..n {
                        two_body[((p * n + q) * n + r) * n + s] = integrals.two_body[(p, q, r, s)];
                    }
                }
            }
        }

        let n_pairs = n * (n + 1) / 2;
        let mut tril_index = vec![0usize; n * n];
        for p in 0..n {
            for q in 0..n {
                let (high, low) = if p >= q { (p, q) } else { (q, p) };
                tril_index[p * n + q] = high * (high + 1) / 2 + low;
            }
        }
        let mut two_body_matrix = Array2::<f64>::zeros((n_pairs, n_pairs));
        for p in 0..n {
            for q in 0..=p {
                for r in 0..n {
                    for s in 0..=r {
                        two_body_matrix[(tril_index[p * n + q], tril_index[r * n + s])] =
                            0.5 * integrals.two_body[(p, q, r, s)];
                    }
                }
            }
        }

        let absorbed_matrix = super::ci_sigma_parallel::absorbed_pair_matrix(
            &two_body_matrix,
            &modified_one_body,
            &tril_index,
            n,
            integrals.n_alpha + integrals.n_beta,
        );
        let mut hamiltonian = Self {
            alpha,
            beta,
            n_orbitals: n,
            n_determinants,
            core_energy: integrals.core_energy,
            one_body: integrals.one_body.clone(),
            modified_one_body,
            two_body,
            two_body_matrix,
            tril_index,
            n_pairs,
            diagonal: Array1::zeros(n_determinants),
            absorbed_matrix,
            parallel_sigma: true,
        };
        hamiltonian.diagonal = hamiltonian.build_diagonal();
        Ok(hamiltonian)
    }

    pub fn dimension(&self) -> usize {
        self.n_determinants
    }

    /// The same operator with the original single-threaded kernel.
    pub fn with_serial_sigma(mut self) -> Self {
        self.parallel_sigma = false;
        self
    }

    /// `t += phase * E_rs |source>`, using the addressing tables.
    fn excite(&self, source: &[f64], r: usize, s: usize, target: &mut [f64]) {
        let n_beta = self.beta.len();
        for &(from_string, to_string, phase) in self.alpha.pair(r, s) {
            let phase = phase as f64;
            let from = from_string as usize * n_beta;
            let to = to_string as usize * n_beta;
            for b in 0..n_beta {
                target[to + b] += phase * source[from + b];
            }
        }
        for &(from_string, to_string, phase) in self.beta.pair(r, s) {
            let phase = phase as f64;
            let (from, to) = (from_string as usize, to_string as usize);
            for a in 0..self.alpha.len() {
                target[a * n_beta + to] += phase * source[a * n_beta + from];
            }
        }
    }

    /// The Hamiltonian diagonal, for Davidson's preconditioner.
    ///
    /// Straight from Slater's rules rather than by applying the operator to
    /// each unit vector: the latter is exact but costs `n_det` sigma builds,
    /// which for a 400-determinant space is already more expensive than the
    /// whole CI solve it is meant to precondition.
    ///
    /// ```text
    /// H_II = E_core + sum_{p in A} h_pp + sum_{p in B} h_pp
    ///      + (1/2) sum_{p,q in A} [ (pp|qq) - (pq|qp) ]
    ///      + (1/2) sum_{p,q in B} [ (pp|qq) - (pq|qp) ]
    ///      +       sum_{p in A} sum_{q in B} (pp|qq)
    /// ```
    ///
    /// The exchange term is absent between opposite spins, which is the whole
    /// content of the last line.
    fn build_diagonal(&self) -> Array1<f64> {
        let n = self.n_orbitals;
        let n_beta = self.beta.len();
        let occupied = |bits: u64| -> Vec<usize> {
            (0..n).filter(|&p| bits & (1_u64 << p) != 0).collect()
        };
        let alpha_occupied: Vec<Vec<usize>> =
            self.alpha.strings.iter().map(|&s| occupied(s)).collect();
        let beta_occupied: Vec<Vec<usize>> =
            self.beta.strings.iter().map(|&s| occupied(s)).collect();

        let same_spin = |orbitals: &[usize]| -> f64 {
            let mut value = 0.0;
            for &p in orbitals {
                value += self.one_body[(p, p)];
            }
            for &p in orbitals {
                for &q in orbitals {
                    value += 0.5
                        * (self.two_body[((p * n + p) * n + q) * n + q]
                            - self.two_body[((p * n + q) * n + q) * n + p]);
                }
            }
            value
        };

        let mut diagonal = Array1::zeros(self.n_determinants);
        for (a, alpha) in alpha_occupied.iter().enumerate() {
            let alpha_part = same_spin(alpha);
            for (b, beta) in beta_occupied.iter().enumerate() {
                let mut value = self.core_energy + alpha_part + same_spin(beta);
                for &p in alpha {
                    for &q in beta {
                        value += self.two_body[((p * n + p) * n + q) * n + q];
                    }
                }
                diagonal[a * n_beta + b] = value;
            }
        }
        diagonal
    }

    /// `sigma = H c`, blocked over beta strings.
    ///
    /// The intermediate `t1` is built for **one alpha string and one block of
    /// beta strings at a time**, so it is `n_act^2 * block` doubles and does
    /// not scale with the determinant count at all. Building it for every
    /// determinant at once — which is what the pedagogical formulation and
    /// PySCF's `fci_slow` both do — is `n_act^2 * n_det`: fine at CAS(6,6),
    /// about a gigabyte at CAS(12,12), and 18 GB at CAS(14,14). This is the
    /// structure of PySCF's production `FCIcontract_2e_spin1`.
    ///
    /// The two index directions are adjoint to each other and it is easy to
    /// use the wrong one. Building `t1` needs `<a|E_pq|Ja>`, which is the
    /// stored excitation `Ja -> a` with `(p,q)` **swapped**; scattering back
    /// needs `a -> target` with `(p,q)` as stored.
    fn apply_into(&self, vector: &[f64], out: &mut [f64]) {
        let n = self.n_orbitals;
        let n_alpha = self.alpha.len();
        let n_beta = self.beta.len();
        let pairs = self.n_pairs;
        let block = BETA_BLOCK.min(n_beta.max(1));

        for (index, value) in out.iter_mut().enumerate() {
            *value = self.core_energy * vector[index];
        }

        // One-electron term, applied directly. It is `sum_pq k_pq E_pq c`,
        // a single scatter with no intermediate at all -- folding it into the
        // two-electron intermediate instead would send it through `E_pq` a
        // second time on the way out.
        for a in 0..n_alpha {
            for excitation in &self.alpha.rows[a] {
                let k = self.modified_one_body[(excitation.p as usize, excitation.q as usize)];
                if k == 0.0 {
                    continue;
                }
                let scale = k * excitation.phase as f64;
                let target = excitation.target as usize;
                for b in 0..n_beta {
                    out[target * n_beta + b] += scale * vector[a * n_beta + b];
                }
            }
        }
        for b in 0..n_beta {
            for excitation in &self.beta.rows[b] {
                let k = self.modified_one_body[(excitation.p as usize, excitation.q as usize)];
                if k == 0.0 {
                    continue;
                }
                let scale = k * excitation.phase as f64;
                let target = excitation.target as usize;
                for a in 0..n_alpha {
                    out[a * n_beta + target] += scale * vector[a * n_beta + b];
                }
            }
        }

        let mut t1 = vec![0.0f64; pairs * block];
        let mut vt1 = vec![0.0f64; pairs * block];

        let mut start = 0usize;
        while start < n_beta {
            let width = block.min(n_beta - start);
            for a in 0..n_alpha {
                t1[..pairs * width].iter_mut().for_each(|v| *v = 0.0);

                // Alpha: <a|E_pq|Ja> is the stored Ja -> a with p,q swapped.
                for excitation in &self.alpha.rows[a] {
                    let source = excitation.target as usize;
                    // Adjoint: the stored `Ja -> a` with (p,q) swapped, then
                    // packed -- E_pq and E_qp share a row.
                    let pair = self.tril_index[excitation.q as usize * n + excitation.p as usize];
                    let phase = excitation.phase as f64;
                    let row = &mut t1[pair * width..pair * width + width];
                    let source_row = &vector[source * n_beta + start..source * n_beta + start + width];
                    for (target, value) in row.iter_mut().zip(source_row) {
                        *target += phase * value;
                    }
                }
                // Beta: same adjoint, within this block's rows.
                for offset in 0..width {
                    let b = start + offset;
                    for excitation in &self.beta.rows[b] {
                        let source = excitation.target as usize;
                        let pair =
                            self.tril_index[excitation.q as usize * n + excitation.p as usize];
                        t1[pair * width + offset] +=
                            excitation.phase as f64 * vector[a * n_beta + source];
                    }
                }

                // vt1[pq] = sum_rs (1/2)(pq|rs) t1[rs], as one matrix multiply.
                {
                    let t1_view = ndarray::ArrayView2::from_shape((pairs, width), &t1[..pairs * width])
                        .expect("t1 is pairs x width");
                    let product = self.two_body_matrix.dot(&t1_view);
                    vt1[..pairs * width].copy_from_slice(
                        product.as_slice().expect("dot product is contiguous"),
                    );
                }

                // Scatter back: a -> target, with (p,q) as stored.
                for excitation in &self.alpha.rows[a] {
                    let target = excitation.target as usize;
                    let pair = self.tril_index[excitation.p as usize * n + excitation.q as usize];
                    let phase = excitation.phase as f64;
                    let row = &vt1[pair * width..pair * width + width];
                    let out_row =
                        &mut out[target * n_beta + start..target * n_beta + start + width];
                    for (destination, value) in out_row.iter_mut().zip(row) {
                        *destination += phase * value;
                    }
                }
                for offset in 0..width {
                    let b = start + offset;
                    for excitation in &self.beta.rows[b] {
                        let target = excitation.target as usize;
                        let pair =
                            self.tril_index[excitation.p as usize * n + excitation.q as usize];
                        out[a * n_beta + target] +=
                            excitation.phase as f64 * vt1[pair * width + offset];
                    }
                }
            }
            start += width;
        }
    }
}

impl DavidsonOperator for DirectCasHamiltonian {
    fn dimension(&self) -> usize {
        self.n_determinants
    }

    fn apply(&self, vector: &Array1<f64>) -> Result<Array1<f64>> {
        let mut out = vec![0.0; self.n_determinants];
        let contiguous;
        let slice = match vector.as_slice() {
            Some(slice) => slice,
            None => {
                contiguous = vector.to_owned();
                contiguous.as_slice().expect("owned arrays are contiguous")
            }
        };
        match (&self.absorbed_matrix, self.parallel_sigma) {
            (Some(absorbed), true) => self.apply_parallel(absorbed, slice, &mut out),
            _ => self.apply_into(slice, &mut out),
        }
        Ok(Array1::from(out))
    }

    fn diagonal(&self) -> Result<Array1<f64>> {
        Ok(self.diagonal.clone())
    }
}

/// Lowest `n_roots` eigenpairs of the active-space Hamiltonian.
///
/// Returns the same shape the shared CASCI solver does, so the CASSCF driver
/// does not care which produced it.
pub fn solve_direct(
    integrals: &ActiveSpaceIntegrals,
    n_roots: usize,
    low_memory: bool,
    options: crate::numeric::davidson::DavidsonOptions,
) -> Result<DirectCasSolution> {
    solve_direct_from(integrals, n_roots, low_memory, options, None)
}

/// As [`solve_direct`], with Davidson started from `guess` (ignored by the
/// low-memory solver).
pub fn solve_direct_from(
    integrals: &ActiveSpaceIntegrals,
    n_roots: usize,
    low_memory: bool,
    options: crate::numeric::davidson::DavidsonOptions,
    guess: Option<&Array2<f64>>,
) -> Result<DirectCasSolution> {
    use crate::correlation::xtb_correlation_methods::casci::determinant::generate_determinants;
    use crate::numeric::davidson::davidson_lowest_from;
    use crate::numeric::davidson_lowmem::davidson_lowmem;

    let hamiltonian = DirectCasHamiltonian::new(integrals)?;
    ensure!(
        n_roots <= hamiltonian.dimension(),
        "asked for {n_roots} roots but the active space has {} determinants",
        hamiltonian.dimension()
    );
    let solved = if low_memory {
        davidson_lowmem(&hamiltonian, n_roots, options)?
    } else {
        davidson_lowest_from(&hamiltonian, n_roots, options, guess)?
    };
    let determinants =
        generate_determinants(integrals.n_orbitals, integrals.n_alpha, integrals.n_beta)?;
    Ok(DirectCasSolution {
        energies: solved.eigenvalues.to_vec(),
        vectors: solved.eigenvectors,
        determinants,
        iterations: solved.iterations,
        converged: solved.converged,
    })
}

/// The result of a direct CI solve.
pub struct DirectCasSolution {
    pub energies: Vec<f64>,
    /// Columns are roots.
    pub vectors: Array2<f64>,
    pub determinants: Vec<crate::correlation::xtb_correlation_methods::casci::Determinant>,
    pub iterations: usize,
    pub converged: bool,
}
