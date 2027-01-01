//! Fitted exchange from an arbitrary low-rank transition density.
//!
//! The ground-state builder contracts exchange against an occupied-orbital
//! density `C_occ C_occ^T`. Linear response instead needs exchange against a
//! transition density that is neither symmetric nor idempotent. Both are the
//! same contraction once the density is written as a low-rank product
//! `T = L R^T`:
//!
//! ```text
//! K_mu,nu = sum_lambda,sigma (mu lambda | nu sigma) T_lambda,sigma
//!         = sum_k sum_Q W_L(k,mu,Q) W_R(k,nu,Q)
//!
//! W_X(k,mu,Q) = sum_lambda X_lambda,k B(mu lambda, Q)
//! ```
//!
//! Setting `L = R = C_occ` reproduces the ground-state expression exactly, and
//! that identity is how this kernel is regression tested: it is checked against
//! the separately validated `build_exchange` rather than against a hand-written
//! reference.
//!
//! The index convention is the one `tddft::operator::transition_exchange` uses,
//! `K_mu,nu = sum (mu lambda | nu sigma) T_lambda,sigma`, so a caller can swap
//! the exact contraction for this one without transposing anything.
//!
//! The raw three-centre domain and its metric factor are used rather than the
//! prepared exchange tensor. Whitening commutes with the left transform, so the
//! result is identical, and the raw domain exists for every memory
//! configuration while the prepared tensor has two different layouts.

use super::*;

/// `B` rows for one set of left factors, whitened by the Coulomb metric.
fn whitened_left_to_ao(
    provider: &InCoreRiJk,
    factors: &Array2<f64>,
    columns: &[usize],
) -> Result<Array2<f64>> {
    let raw = transform_three_center_left_to_ao(
        &provider.three_center,
        factors,
        columns,
        provider.max_memory_mb,
    )?;
    provider.metric.whiten_rows(&raw)
}

impl InCoreRiJk {
    /// Fitted exchange for the transition density `left * right^T`.
    ///
    /// `left` and `right` are AO-by-factor matrices with the same factor count.
    /// For a restricted TDA trial vector `X`, the half transition density is
    /// `C_occ X C_vir^T`, so the cheaper factorization keeps `C_occ` on the
    /// left and puts `C_vir X^T` on the right: the cost then scales with the
    /// number of occupied orbitals rather than the much larger number of
    /// virtuals.
    ///
    /// The caller applies any exact-exchange fraction, matching the convention
    /// of [`InCoreRiJk::build`].
    pub fn build_transition_exchange(
        &self,
        left: &Array2<f64>,
        right: &Array2<f64>,
    ) -> Result<Array2<f64>> {
        let nao = self.number_of_aos();
        if left.nrows() != nao || right.nrows() != nao {
            bail!(
                "RI-JK transition exchange factors have {} and {} AO rows, expected {nao}",
                left.nrows(),
                right.nrows()
            );
        }
        if left.ncols() != right.ncols() {
            bail!(
                "RI-JK transition exchange factors have {} and {} columns; a low-rank density \
                 needs one column per factor on both sides",
                left.ncols(),
                right.ncols()
            );
        }
        let factors = left.ncols();
        if factors == 0 {
            return Ok(Array2::<f64>::zeros((nao, nao)));
        }

        let rank = self.metric_rank();
        let naux = self.number_of_auxiliaries();
        let workers = rayon::current_num_threads();
        let bytes = crate::integrals::ri_jk_gradient::checked_storage_bytes(&[
            // Both whitened factor blocks, each held in full.
            &[2, factors, nao, rank],
            // The untransformed rows before whitening.
            &[1, factors, nao, naux],
            // One accumulator per reduction task, plus worker scratch.
            &[
                deterministic_reduction_task_count(factors) + workers,
                1,
                nao,
                nao,
            ],
        ])?;
        let budget = MemoryBudget::from_megabytes(self.max_memory_mb)?;
        if bytes > budget.max_bytes() {
            bail!(
                "RI-JK transition exchange needs approximately {} MiB, exceeding \
                 max_memory_mb={}",
                bytes.div_ceil(1024 * 1024),
                self.max_memory_mb
            );
        }

        let _blas = SingleThreadedBlas::acquire();
        let columns: Vec<usize> = (0..factors).collect();
        let whitened_left = whitened_left_to_ao(self, left, &columns)?;
        let whitened_right = whitened_left_to_ao(self, right, &columns)?;

        // Fixed task striding keeps the accumulation order independent of how
        // many workers happen to run, matching `build_exchange`.
        let task_count = deterministic_reduction_task_count(factors);
        let partials = (0..task_count)
            .into_par_iter()
            .map(|task| {
                let linalg = LinAlg::new(Backend::Auto)?;
                let mut partial = Array2::<f64>::zeros((nao, nao));
                for factor in (task..factors).step_by(task_count) {
                    let rows = factor * nao..(factor + 1) * nao;
                    let left_slab = whitened_left.slice(s![rows.clone(), ..]);
                    let right_slab = whitened_right.slice(s![rows, ..]);
                    partial += &linalg.matmul_views(left_slab, right_slab.t());
                }
                Ok::<_, anyhow::Error>(partial)
            })
            .collect::<Result<Vec<_>>>()?;
        let mut exchange = Array2::<f64>::zeros((nao, nao));
        for partial in partials {
            exchange += &partial;
        }
        Ok(exchange)
    }
}


/// Fitted transition exchange with the fixed left factor prepared once.
///
/// In a Davidson solve the left factor is the occupied coefficient block and
/// never changes, while the right factor changes with every trial vector.
/// Whitening commutes with the left transform, so
///
/// ```text
/// K = sum_k sum_Q W_L(k,mu,Q) W_R(k,nu,Q) = sum_k A_L(k) M^-1 A_R(k)^T
/// ```
///
/// with `A` the raw (unwhitened) transforms. Holding `Y_L = A_L M^-1` means a
/// trial vector costs one raw transform and one Gram product, both ordinary
/// parallel matrix products; no metric solve is repeated per vector. The
/// unprepared [`InCoreRiJk::build_transition_exchange`] performs two
/// triangular solves of `k * nao` rows against `naux^2` per call, and in a
/// ten-root solve that was the largest single term of the response time.
pub struct PreparedTransitionExchange {
    /// `A_L M^-1`, rows `(k, mu)` with `mu` fastest, columns over auxiliaries.
    left_solved: Array2<f64>,
    factors: usize,
}

impl InCoreRiJk {
    /// Prepares the fixed left factor of `T = left * right^T` for repeated use.
    pub fn prepare_transition_exchange(
        &self,
        left: &Array2<f64>,
    ) -> Result<PreparedTransitionExchange> {
        let nao = self.number_of_aos();
        if left.nrows() != nao {
            bail!(
                "RI-JK transition exchange left factor has {} AO rows, expected {nao}",
                left.nrows()
            );
        }
        let factors = left.ncols();
        let columns: Vec<usize> = (0..factors).collect();
        let _blas = SingleThreadedBlas::acquire();
        let raw = transform_three_center_left_to_ao(
            &self.three_center,
            left,
            &columns,
            self.max_memory_mb,
        )?;
        let left_solved = self.metric.apply_inverse_right_owned(raw)?;
        // Keep the strided metric solve, if any, out of the Davidson
        // inner loop. Row-major slabs can be contracted into K directly.
        let left_solved = if left_solved.is_standard_layout() {
            left_solved
        } else {
            left_solved.as_standard_layout().into_owned()
        };
        Ok(PreparedTransitionExchange {
            left_solved,
            factors,
        })
    }
}

impl PreparedTransitionExchange {
    /// Exchange for every `right` factor of a block, sharing one transform.
    ///
    /// The right factors are stacked column-wise so the three-centre transform
    /// runs once over `factors * block` columns; the Gram products are then
    /// formed per vector from row slabs of that one result.
    pub fn apply_block(
        &self,
        provider: &InCoreRiJk,
        rights: &[Array2<f64>],
    ) -> Result<Vec<Array2<f64>>> {
        let nao = provider.number_of_aos();
        let block = rights.len();
        if block == 0 {
            return Ok(Vec::new());
        }
        for right in rights {
            if right.dim() != (nao, self.factors) {
                bail!(
                    "RI-JK transition exchange right factor has shape {:?}, expected ({nao}, {})",
                    right.dim(),
                    self.factors
                );
            }
        }
        if self.factors == 0 {
            return Ok(vec![Array2::<f64>::zeros((nao, nao)); block]);
        }
        let stacked;
        let coefficients = if block == 1 {
            &rights[0]
        } else {
            stacked = ndarray::concatenate(
                ndarray::Axis(1),
                &rights.iter().map(|r| r.view()).collect::<Vec<_>>(),
            )?;
            &stacked
        };
        let columns: Vec<usize> = (0..self.factors * block).collect();
        let _blas = SingleThreadedBlas::acquire();
        let raw = transform_three_center_left_to_ao(
            &provider.three_center,
            coefficients,
            &columns,
            provider.max_memory_mb,
        )?;
        // Rows of `raw` run (vector, factor, mu): the factor index of vector v
        // occupies rows [(v*factors + k)*nao, +nao).
        let factors = self.factors;
        let task_count = deterministic_reduction_task_count(factors);
        let naux = raw.ncols();
        if self.left_solved.dim() != (factors * nao, naux) {
            bail!("RI-JK transition exchange provider dimensions changed");
        }
        let left = self.left_solved.as_slice().unwrap();
        let right = raw.as_slice().unwrap();
        let slab = nao * naux;
        (0..block)
            .map(|vector| {
                let partials = (0..task_count)
                    .into_par_iter()
                    .map(|task| {
                        let mut partial = Array2::<f64>::zeros((nao, nao));
                        for factor in (task..factors).step_by(task_count) {
                            // K += (L V^-1) R^T for each occupied factor.
                            // beta=1 avoids a temporary square AO matrix.
                            let i = factor * slab;
                            let j = (vector * factors + factor) * slab;
                            crate::numeric::tensor_contractions::row_major_gemm(
                                false,
                                true,
                                nao,
                                nao,
                                naux,
                                1.,
                                &left[i..i + slab],
                                naux,
                                &right[j..j + slab],
                                naux,
                                1.,
                                partial.as_slice_mut().unwrap(),
                                nao,
                            );
                        }
                        partial
                    })
                    .collect::<Vec<_>>();
                let mut exchange = Array2::<f64>::zeros((nao, nao));
                for partial in partials {
                    exchange += &partial;
                }
                Ok(exchange)
            })
            .collect()
    }

    /// Exchange for one right factor.
    pub fn apply(&self, provider: &InCoreRiJk, right: &Array2<f64>) -> Result<Array2<f64>> {
        self.apply_block(provider, std::slice::from_ref(right))
            .map(|mut v| v.remove(0))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hamiltonian::hartree_fock::{RhfBasisRepresentation, RhfEriAlgorithm, RhfOptions};
    use crate::molecule::Molecule;
    use crate::molecule_integrals::PackedAoEri;
    use ndarray::Array2;

    const WATER: &str = "3
water
O 0.000000 0.000000 0.117300
H 0.000000 0.757200 -0.469200
H 0.000000 -0.757200 -0.469200
";

    fn canonical_pair(first: usize, second: usize) -> usize {
        let (high, low) = if first >= second {
            (first, second)
        } else {
            (second, first)
        };
        high * (high + 1) / 2 + low
    }

    /// `K_mu,nu = sum (mu lambda | nu sigma) T_lambda,sigma` from exact packed
    /// integrals, written out directly so the comparison does not depend on the
    /// response engine's own contraction.
    fn exact_transition_exchange(transition: &Array2<f64>, eris: &PackedAoEri) -> Array2<f64> {
        let nao = eris.number_of_aos();
        let mut exchange = Array2::<f64>::zeros((nao, nao));
        for mu in 0..nao {
            for nu in 0..nao {
                let mut value = 0.0;
                for lambda in 0..nao {
                    for sigma in 0..nao {
                        value += transition[(lambda, sigma)]
                            * eris.get_pair(canonical_pair(mu, lambda), canonical_pair(nu, sigma));
                    }
                }
                exchange[(mu, nu)] = value;
            }
        }
        exchange
    }

    fn maximum_difference(left: &Array2<f64>, right: &Array2<f64>) -> f64 {
        left.iter()
            .zip(right.iter())
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0_f64, f64::max)
    }

    /// The ground-state exchange builder is a special case of this kernel at
    /// `L = R = C_occ`. Reproducing it is a free oracle: `build_exchange` is
    /// separately validated against exact integrals, so agreement here inherits
    /// that validation without restating it. This is an algebraic identity
    /// between two routes through the same fitted tensor, not a fitting
    /// comparison, so the tolerance is numerical noise rather than fitting
    /// error.
    #[test]
    fn transition_exchange_reproduces_ground_state_exchange_at_equal_factors() {
        let representation = RhfBasisRepresentation::Spherical;
        let mut molecule = Molecule::new(WATER).basis("def2-svp");
        let rhf = molecule
            .hartree_fock_closed_shell(&RhfOptions {
                basis_representation: representation,
                eri_algorithm: RhfEriAlgorithm::HybridObaraSaika,
                verbosity: 0,
                ..RhfOptions::default()
            })
            .unwrap();
        let provider = InCoreRiJk::new(&molecule, "def2-universal-jkfit", representation).unwrap();

        let occupied_columns: Vec<usize> = (0..rhf.occupied_orbitals).collect();
        let ground_state = provider
            .build_exchange(&rhf.molecular_orbitals, &occupied_columns)
            .unwrap();
        let occupied = rhf
            .molecular_orbitals
            .slice(s![.., 0..rhf.occupied_orbitals])
            .to_owned();
        let general = provider
            .build_transition_exchange(&occupied, &occupied)
            .unwrap();

        let difference = maximum_difference(&ground_state, &general);
        assert!(
            difference < 1.0e-11,
            "general kernel differs from the ground-state builder by {difference:e}"
        );
    }

    /// The response case the kernel exists for: a transition density that is
    /// neither symmetric nor idempotent. Compared against exact integrals, so
    /// this measures fitting error and simultaneously pins the index
    /// convention; a transposed contraction would not agree at all for an
    /// unsymmetric density.
    #[test]
    fn transition_exchange_tracks_exact_integrals_for_an_unsymmetric_density() {
        let representation = RhfBasisRepresentation::Spherical;
        let mut molecule = Molecule::new(WATER).basis("def2-svp");
        let rhf = molecule
            .hartree_fock_closed_shell(&RhfOptions {
                basis_representation: representation,
                eri_algorithm: RhfEriAlgorithm::HybridObaraSaika,
                verbosity: 0,
                ..RhfOptions::default()
            })
            .unwrap();
        let eris = rhf
            .packed_ao_electron_repulsion_integrals
            .as_ref()
            .expect("the conventional RHF calculation retains packed ERIs");
        let provider = InCoreRiJk::new(&molecule, "def2-universal-jkfit", representation).unwrap();

        let occupied_count = rhf.occupied_orbitals;
        let number_of_mos = rhf.molecular_orbitals.ncols();
        let left = rhf
            .molecular_orbitals
            .slice(s![.., 0..occupied_count])
            .to_owned();
        // A deterministic, clearly unsymmetric right factor: virtual orbitals
        // mixed with varying weights so no accidental symmetry can hide an
        // index error.
        let virtuals = rhf
            .molecular_orbitals
            .slice(s![.., occupied_count..number_of_mos])
            .to_owned();
        let mut amplitudes = Array2::<f64>::zeros((virtuals.ncols(), occupied_count));
        for (index, value) in amplitudes.iter_mut().enumerate() {
            *value = ((index % 7) as f64 - 3.0) / 11.0;
        }
        let right = virtuals.dot(&amplitudes);
        assert_eq!(right.nrows(), left.nrows());

        let transition = left.dot(&right.t());
        let asymmetry = maximum_difference(&transition, &transition.t().to_owned());
        assert!(
            asymmetry > 1.0e-3,
            "the test density must be clearly unsymmetric; asymmetry = {asymmetry:e}"
        );

        let exact = exact_transition_exchange(&transition, eris);
        let fitted = provider.build_transition_exchange(&left, &right).unwrap();
        let difference = maximum_difference(&exact, &fitted);
        let scale = exact.iter().map(|value| value.abs()).fold(0.0_f64, f64::max);
        assert!(
            difference < 5.0e-3 * scale,
            "fitted transition exchange differs from exact by {difference:e} on a scale of {scale:e}"
        );
    }

    /// The response operator forms J by calling the same Fock builder the SCF
    /// uses, with a zero core matrix and no exact exchange. The fitted path
    /// calls `build_coulomb` instead. Those two must share the off-diagonal
    /// packing convention or every fitted response would carry a factor error
    /// that no fitting-accuracy test would recognize as a bug.
    #[test]
    fn fitted_coulomb_matches_the_exact_fock_builder_convention() {
        use crate::hamiltonian::hartree_fock::build_fock_matrix_with_exact_exchange_fraction;

        let representation = RhfBasisRepresentation::Spherical;
        let mut molecule = Molecule::new(WATER).basis("def2-svp");
        let rhf = molecule
            .hartree_fock_closed_shell(&RhfOptions {
                basis_representation: representation,
                eri_algorithm: RhfEriAlgorithm::HybridObaraSaika,
                verbosity: 0,
                ..RhfOptions::default()
            })
            .unwrap();
        let eris = rhf
            .packed_ao_electron_repulsion_integrals
            .as_ref()
            .expect("the conventional RHF calculation retains packed ERIs");
        let provider = InCoreRiJk::new(&molecule, "def2-universal-jkfit", representation).unwrap();

        let nao = provider.number_of_aos();
        let zero = Array2::<f64>::zeros((nao, nao));
        let exact =
            build_fock_matrix_with_exact_exchange_fraction(&zero, &rhf.density, eris, 0.0).unwrap();
        let (fitted, _energy) = provider.build_coulomb(&rhf.density).unwrap();

        let difference = maximum_difference(&exact, &fitted);
        let scale = exact.iter().map(|value| value.abs()).fold(0.0_f64, f64::max);
        // A convention mismatch would be a factor of two, not a fitting error.
        assert!(
            difference < 1.0e-2 * scale,
            "fitted Coulomb differs from the exact Fock builder by {difference:e} on a scale of \
             {scale:e}; a factor-of-two packing mismatch would look like this"
        );
    }

    /// The prepared route replaces two per-vector whitening solves with one
    /// metric inverse applied once to the left factor. Algebraically identical
    /// to the unprepared kernel, so agreement is required to numerical noise,
    /// and it is checked on a block so the stacked transform's row bookkeeping
    /// is exercised for more than one vector.
    #[test]
    fn prepared_transition_exchange_matches_the_unprepared_kernel_on_a_block() {
        let representation = RhfBasisRepresentation::Spherical;
        let mut molecule = Molecule::new(WATER).basis("def2-svp");
        let rhf = molecule
            .hartree_fock_closed_shell(&RhfOptions {
                basis_representation: representation,
                eri_algorithm: RhfEriAlgorithm::HybridObaraSaika,
                verbosity: 0,
                ..RhfOptions::default()
            })
            .unwrap();
        let provider = InCoreRiJk::new(&molecule, "def2-universal-jkfit", representation).unwrap();
        let occupied_count = rhf.occupied_orbitals;
        let number_of_mos = rhf.molecular_orbitals.ncols();
        let left = rhf.molecular_orbitals.slice(s![.., 0..occupied_count]).to_owned();
        let virtuals = rhf
            .molecular_orbitals
            .slice(s![.., occupied_count..number_of_mos])
            .to_owned();
        let rights: Vec<Array2<f64>> = (0..3)
            .map(|vector| {
                let mut amplitudes = Array2::<f64>::zeros((virtuals.ncols(), occupied_count));
                for (index, value) in amplitudes.iter_mut().enumerate() {
                    *value = (((index + 5 * vector) % 7) as f64 - 3.0) / 11.0;
                }
                virtuals.dot(&amplitudes)
            })
            .collect();
        let prepared = provider.prepare_transition_exchange(&left).unwrap();
        let block = prepared.apply_block(&provider, &rights).unwrap();
        for (right, fast) in rights.iter().zip(&block) {
            let reference = provider.build_transition_exchange(&left, right).unwrap();
            let scale = reference.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
            let difference = maximum_difference(&reference, fast);
            assert!(
                difference < 1.0e-10 * scale.max(1.0),
                "prepared kernel differs from the unprepared one by {difference:e} on a scale of {scale:e}"
            );
        }
    }

    #[test]
    fn transition_exchange_rejects_mismatched_factor_shapes() {
        let representation = RhfBasisRepresentation::Spherical;
        let molecule = Molecule::new(WATER).basis("def2-svp");
        let provider = InCoreRiJk::new(&molecule, "def2-universal-jkfit", representation).unwrap();
        let nao = provider.number_of_aos();
        let left = Array2::<f64>::zeros((nao, 3));
        assert!(provider
            .build_transition_exchange(&left, &Array2::<f64>::zeros((nao, 2)))
            .is_err());
        assert!(provider
            .build_transition_exchange(&left, &Array2::<f64>::zeros((nao + 1, 3)))
            .is_err());
    }
}
