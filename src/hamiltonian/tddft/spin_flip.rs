//! Spin-flip TDA: excited states from a high-spin reference.
//!
//! Ordinary linear-response TDDFT treats the ground state as the reference and
//! every excited state as a root of the response equation. That asymmetry is
//! usually harmless and occasionally fatal. It is fatal wherever the ground
//! state stops being a single closed-shell determinant: bond dissociation,
//! diradicals, and -- the case that motivates this module -- the region around
//! an `S_1/S_0` conical intersection, where the response equation cannot
//! describe the ground state's own near-degeneracy and the intersection comes
//! out with the wrong dimensionality entirely.
//!
//! # The idea
//!
//! Start from the high-spin triplet, `M_S = +1`, which *is* a single
//! determinant and is well described by an ordinary SCF. Then take excitations
//! that flip one spin, `alpha occupied -> beta virtual`, landing on `M_S = 0`.
//!
//! ```text
//!   reference (M_S = 1)          spin-flip targets (M_S = 0)
//!        --  --                        --  a-b        --  ab
//!        a   a                         a              a
//!   ==>  the closed-shell ground state, the open-shell singlet and the
//!        M_S = 0 triplet all appear as single excitations from one reference
//! ```
//!
//! `S_0`, `S_1` and `T_1` therefore come out of **one** diagonalisation, on an
//! equal footing, each as a single excitation. Nothing is the reference and
//! nothing is privileged, which is precisely the defect that made linear
//! response unusable at intersections with the ground state.
//!
//! # The matrix
//!
//! With `i, j` alpha-occupied and `a, b` beta-virtual, the collinear spin-flip
//! TDA matrix is
//!
//! ```text
//! A_{ia,jb} = delta_ij delta_ab (eps_a^beta - eps_i^alpha) - c_x (ij|ab)
//! ```
//!
//! and the striking feature is what is **missing**: there is no Coulomb term.
//! The Coulomb integral of a spin-flip transition density would be
//! `(i^alpha a^beta | j^alpha b^beta)`, which carries `<alpha|beta> = 0` in
//! each half and vanishes identically. Only the exchange-like `(ij|ab)`
//! survives, where both index pairs are same-spin. A spin-flip excitation
//! therefore feels no Hartree field at all -- it is bound purely by exchange.
//!
//! Note the integral is `(ij|ab)` in chemists' notation, an `(oo|vv)` block
//! and not the `(ov|ov)` block ordinary response theory uses. That difference
//! is structural, not a rearrangement.
//!
//! # Exchange, and what this does not yet include
//!
//! `c_x` is the fraction of exact exchange. For a Hartree-Fock reference
//! `c_x = 1` and the matrix above is **SF-CIS** exactly, as introduced by
//! Krylov, <https://doi.org/10.1016/S0009-2614(01)00287-1> and
//! <https://doi.org/10.1016/S0009-2614(01)01316-1>.
//!
//! For a hybrid functional, collinear SF-TDDFT (Shao, Head-Gordon and Krylov,
//! *J. Chem. Phys.* **118**, 4807 (2003)) adds a second term built from the
//! spin-flip kernel
//!
//! ```text
//! f_xc^SF = (v_xc^alpha - v_xc^beta) / (rho_alpha - rho_beta)
//! ```
//!
//! which this module does **not** implement. Consequently a functional is
//! accepted here only through its exact-exchange fraction, and a pure
//! functional -- `c_x = 0` -- would leave the matrix diagonal, which is not a
//! description of anything. [`build_spin_flip_tda`] refuses that case rather
//! than returning orbital energy differences dressed up as excitation
//! energies.
//!
//! So: rigorous for Hartree-Fock, and for hybrids an exchange-only
//! approximation whose missing piece is named rather than hidden.
//!
//! # Spin contamination
//!
//! The `M_S = 0` determinants reached by a single spin flip are not spin
//! eigenfunctions individually, and the resulting states are mixtures whose
//! spin must be assigned rather than assumed. This module does not yet compute
//! `<S^2>`; until it does, assign states by inspecting the amplitudes and by
//! looking for the degeneracy a triplet shows against its own `M_S = +-1`
//! partners. Reporting a number here without deriving it would be worse than
//! reporting none.

use anyhow::{ensure, Context, Result};
use ndarray::{Array1, Array2, Array4};

use crate::numeric::linalg::{Backend, LinAlg};

/// One spin-flip configuration, `alpha occupied -> beta virtual`.
#[derive(Clone, Debug, PartialEq)]
pub struct SpinFlipConfiguration {
    /// Zero-based index into the alpha occupied orbitals.
    pub alpha_occupied: usize,
    /// Zero-based index into the **beta** orbital array, counting from zero at
    /// the first orbital rather than at the first virtual, so it can be used
    /// against `beta_orbital_energies` directly.
    pub beta_virtual: usize,
    /// `eps_a^beta - eps_i^alpha`, hartree.
    pub energy_gap: f64,
}

/// The assembled spin-flip TDA problem.
#[derive(Clone, Debug)]
pub struct SpinFlipMatrix {
    pub configurations: Vec<SpinFlipConfiguration>,
    /// The `A` matrix. There is no `B`: TDA by construction, and the spin-flip
    /// `B` block would in any case be built from the same vanishing Coulomb
    /// term.
    pub a: Array2<f64>,
    /// The exact-exchange fraction used.
    pub exact_exchange: f64,
}

/// Roots of the spin-flip problem, measured from the high-spin reference.
#[derive(Clone, Debug)]
pub struct SpinFlipResult {
    pub configurations: Vec<SpinFlipConfiguration>,
    /// Eigenvalues in hartree, relative to the `M_S = 1` reference energy.
    ///
    /// These are **not** excitation energies of the ground state. The lowest
    /// root is usually the closed-shell ground state lying *below* the
    /// reference, so the value is negative; excitation energies follow as
    /// differences between roots. [`SpinFlipResult::relative_to_lowest`] does
    /// that subtraction.
    pub energies: Vec<f64>,
    /// Column `k` is root `k`'s amplitude vector over `configurations`.
    pub amplitudes: Array2<f64>,
}

impl SpinFlipMatrix {
    /// Adds the collinear spin-flip exchange-correlation contribution.
    ///
    /// For a Hartree-Fock reference there is none and this is never called:
    /// exact exchange carries the whole interaction. For a Kohn-Sham
    /// reference the exchange fraction carries only `c_x` of it and this
    /// carries the rest, so omitting it would leave a pure functional with a
    /// diagonal matrix and a hybrid with a tenth of its binding.
    ///
    /// The contribution is built by
    /// [`crate::correlation::dft::spin_flip_kernel::lda_spin_flip_xc_matrix`]
    /// over the same configuration ordering.
    pub fn with_exchange_correlation(mut self, xc: &Array2<f64>) -> Result<Self> {
        ensure!(
            xc.dim() == self.a.dim(),
            "the exchange-correlation block is {:?} but the spin-flip matrix is {:?}",
            xc.dim(),
            self.a.dim()
        );
        ensure!(
            xc.iter().all(|value| value.is_finite()),
            "the spin-flip exchange-correlation block contains a non-finite value"
        );
        self.a += xc;
        Ok(self)
    }
}

impl SpinFlipResult {
    /// Root energies measured from the lowest root, which is the quantity to
    /// compare with an experimental excitation energy.
    pub fn relative_to_lowest(&self) -> Vec<f64> {
        match self.energies.first() {
            None => Vec::new(),
            Some(&lowest) => self.energies.iter().map(|value| value - lowest).collect(),
        }
    }

    /// The same, in electron-volts.
    pub fn relative_to_lowest_ev(&self) -> Vec<f64> {
        const HARTREE_TO_EV: f64 = 27.211_386_245_988;
        self.relative_to_lowest()
            .into_iter()
            .map(|value| value * HARTREE_TO_EV)
            .collect()
    }

    /// The largest-amplitude configuration of one root, for assigning it.
    pub fn dominant_configuration(&self, root: usize) -> Option<(&SpinFlipConfiguration, f64)> {
        let column = self.amplitudes.column(*&root);
        let (index, weight) = column
            .iter()
            .enumerate()
            .map(|(index, value)| (index, value * value))
            .max_by(|a, b| a.1.total_cmp(&b.1))?;
        Some((&self.configurations[index], weight))
    }
}

/// Builds the collinear spin-flip TDA matrix.
///
/// `alpha_orbital_energies` and `beta_orbital_energies` come from the
/// high-spin reference; `alpha_occupied` and `beta_occupied` are its electron
/// counts, so that `alpha_occupied - beta_occupied` is twice `M_S`.
///
/// `oo_vv` is the `(ij|ab)` block in chemists' notation with `i, j` alpha
/// occupied and `a, b` beta virtual, indexed
/// `[i][j][a][b]` with the virtual indices counted from the first beta
/// virtual.
pub fn build_spin_flip_tda(
    alpha_orbital_energies: &[f64],
    beta_orbital_energies: &[f64],
    alpha_occupied: usize,
    beta_occupied: usize,
    oo_vv: &Array4<f64>,
    exact_exchange: f64,
) -> Result<SpinFlipMatrix> {
    ensure!(
        alpha_occupied > beta_occupied,
        "a spin-flip calculation starts from a high-spin reference, so it needs more alpha \
         electrons than beta; got {alpha_occupied} alpha and {beta_occupied} beta"
    );
    ensure!(
        alpha_occupied <= alpha_orbital_energies.len(),
        "more alpha electrons than alpha orbitals"
    );
    ensure!(
        beta_occupied < beta_orbital_energies.len(),
        "a spin-flip calculation needs at least one beta virtual orbital"
    );
    ensure!(
        alpha_orbital_energies
            .iter()
            .chain(beta_orbital_energies.iter())
            .all(|value| value.is_finite()),
        "the spin-flip reference has a non-finite orbital energy"
    );
    ensure!(
        exact_exchange.is_finite() && exact_exchange > 0.0,
        "collinear spin-flip TDA is carried entirely by exact exchange, so a reference with \
         none of it -- a pure functional -- would leave the matrix diagonal and the roots equal \
         to orbital energy differences. Use Hartree-Fock or a hybrid functional, or implement \
         the spin-flip exchange-correlation kernel."
    );

    let beta_virtual = beta_orbital_energies.len() - beta_occupied;
    ensure!(
        oo_vv.dim() == (alpha_occupied, alpha_occupied, beta_virtual, beta_virtual),
        "the (oo|vv) block is {:?} but {alpha_occupied} alpha occupied and {beta_virtual} beta \
         virtual orbitals were given",
        oo_vv.dim()
    );
    ensure!(
        oo_vv.iter().all(|value| value.is_finite()),
        "the spin-flip integral block contains a non-finite value"
    );

    let dimension = alpha_occupied
        .checked_mul(beta_virtual)
        .context("spin-flip dimension overflow")?;
    let mut configurations = Vec::with_capacity(dimension);
    for occupied in 0..alpha_occupied {
        for virtual_local in 0..beta_virtual {
            let virtual_orbital = beta_occupied + virtual_local;
            configurations.push(SpinFlipConfiguration {
                alpha_occupied: occupied,
                beta_virtual: virtual_orbital,
                energy_gap: beta_orbital_energies[virtual_orbital]
                    - alpha_orbital_energies[occupied],
            });
        }
    }

    let mut a = Array2::<f64>::zeros((dimension, dimension));
    for i in 0..alpha_occupied {
        for va in 0..beta_virtual {
            let row = i * beta_virtual + va;
            for j in 0..alpha_occupied {
                for vb in 0..beta_virtual {
                    let column = j * beta_virtual + vb;
                    // No Coulomb term: a spin-flip transition density has zero
                    // spin overlap in each half of (ia|jb).
                    a[(row, column)] = -exact_exchange * oo_vv[(i, j, va, vb)];
                }
            }
        }
        for va in 0..beta_virtual {
            let row = i * beta_virtual + va;
            a[(row, row)] += configurations[row].energy_gap;
        }
    }

    Ok(SpinFlipMatrix {
        configurations,
        a,
        exact_exchange,
    })
}

/// Diagonalises the spin-flip TDA matrix.
///
/// `roots` caps how many of the lowest eigenvalues are returned; `None` keeps
/// them all. The matrix is symmetric by construction, so a symmetric
/// eigensolver is used and the eigenvalues come out ordered.
pub fn solve_spin_flip_tda(
    matrix: &SpinFlipMatrix,
    roots: Option<usize>,
) -> Result<SpinFlipResult> {
    let dimension = matrix.a.nrows();
    ensure!(dimension > 0, "the spin-flip matrix is empty");
    // Symmetry is a property of the construction, so a breach means the block
    // handed in was not a genuine (oo|vv) integral block.
    let mut worst_asymmetry = 0.0f64;
    for row in 0..dimension {
        for column in 0..row {
            worst_asymmetry =
                worst_asymmetry.max((matrix.a[(row, column)] - matrix.a[(column, row)]).abs());
        }
    }
    ensure!(
        worst_asymmetry < 1.0e-8,
        "the spin-flip matrix is asymmetric by {worst_asymmetry:.3e}; the (oo|vv) block does not \
         have the permutational symmetry a real integral block must have"
    );

    let linalg = LinAlg::new(Backend::Auto)?;
    let (eigenvalues, eigenvectors) = linalg.eigh(&matrix.a)?;
    let kept = roots.unwrap_or(dimension).min(dimension);
    ensure!(kept > 0, "at least one spin-flip root must be requested");

    let energies: Vec<f64> = eigenvalues.iter().take(kept).copied().collect();
    let mut amplitudes = Array2::<f64>::zeros((dimension, kept));
    for root in 0..kept {
        amplitudes
            .column_mut(root)
            .assign(&eigenvectors.column(root));
    }
    let _ = Array1::<f64>::zeros(0);

    Ok(SpinFlipResult {
        configurations: matrix.configurations.clone(),
        energies,
        amplitudes,
    })
}

/// Transforms an AO `(pq|rs)` tensor into the `(ij|ab)` block spin-flip needs.
///
/// `alpha_coefficients` and `beta_coefficients` are the reference's MO
/// coefficient matrices, `(n_ao, n_mo)`. Written as four successive
/// quarter-transformations rather than one eightfold loop, which turns an
/// `O(N^8)` contraction into `O(N^5)`.
pub fn spin_flip_integral_block(
    ao_eri: &Array4<f64>,
    alpha_coefficients: &Array2<f64>,
    beta_coefficients: &Array2<f64>,
    alpha_occupied: usize,
    beta_occupied: usize,
) -> Result<Array4<f64>> {
    let n = ao_eri.dim().0;
    ensure!(
        ao_eri.dim() == (n, n, n, n),
        "the AO integral tensor must be n^4, got {:?}",
        ao_eri.dim()
    );
    ensure!(
        alpha_coefficients.nrows() == n && beta_coefficients.nrows() == n,
        "the orbital coefficients do not match the AO basis"
    );
    ensure!(
        alpha_occupied <= alpha_coefficients.ncols(),
        "more alpha electrons than alpha orbitals"
    );
    ensure!(
        beta_occupied < beta_coefficients.ncols(),
        "a spin-flip block needs at least one beta virtual orbital"
    );
    let beta_virtual = beta_coefficients.ncols() - beta_occupied;

    // (pq|rs) -> (iq|rs)
    let mut step1 = Array4::<f64>::zeros((alpha_occupied, n, n, n));
    for i in 0..alpha_occupied {
        for q in 0..n {
            for r in 0..n {
                for s in 0..n {
                    let mut total = 0.0;
                    for p in 0..n {
                        total += alpha_coefficients[(p, i)] * ao_eri[(p, q, r, s)];
                    }
                    step1[(i, q, r, s)] = total;
                }
            }
        }
    }
    // (iq|rs) -> (ij|rs)
    let mut step2 = Array4::<f64>::zeros((alpha_occupied, alpha_occupied, n, n));
    for i in 0..alpha_occupied {
        for j in 0..alpha_occupied {
            for r in 0..n {
                for s in 0..n {
                    let mut total = 0.0;
                    for q in 0..n {
                        total += alpha_coefficients[(q, j)] * step1[(i, q, r, s)];
                    }
                    step2[(i, j, r, s)] = total;
                }
            }
        }
    }
    // (ij|rs) -> (ij|as)
    let mut step3 = Array4::<f64>::zeros((alpha_occupied, alpha_occupied, beta_virtual, n));
    for i in 0..alpha_occupied {
        for j in 0..alpha_occupied {
            for a in 0..beta_virtual {
                for s in 0..n {
                    let mut total = 0.0;
                    for r in 0..n {
                        total += beta_coefficients[(r, beta_occupied + a)] * step2[(i, j, r, s)];
                    }
                    step3[(i, j, a, s)] = total;
                }
            }
        }
    }
    // (ij|as) -> (ij|ab)
    let mut block =
        Array4::<f64>::zeros((alpha_occupied, alpha_occupied, beta_virtual, beta_virtual));
    for i in 0..alpha_occupied {
        for j in 0..alpha_occupied {
            for a in 0..beta_virtual {
                for b in 0..beta_virtual {
                    let mut total = 0.0;
                    for s in 0..n {
                        total += beta_coefficients[(s, beta_occupied + b)] * step3[(i, j, a, s)];
                    }
                    block[(i, j, a, b)] = total;
                }
            }
        }
    }
    Ok(block)
}

/// The `(ij|ab)` block from packed AO integrals, through the shared
/// transformation.
///
/// The general transformation takes **one** coefficient matrix and four
/// orbital ranges, while spin-flip needs alpha orbitals for the first index
/// pair and beta for the second. Stacking the two coefficient matrices
/// side by side, `[C_alpha | C_beta]`, turns "different matrices" into
/// "different column ranges of one matrix" and lets the validated,
/// memory-aware transformation do the work unchanged.
pub fn spin_flip_block_from_packed(
    ao_eris: &crate::molecule_integrals::PackedAoEri,
    alpha_coefficients: &Array2<f64>,
    beta_coefficients: &Array2<f64>,
    alpha_occupied: usize,
    beta_occupied: usize,
    max_memory_mb: usize,
) -> Result<Array4<f64>> {
    let (number_of_aos, alpha_orbitals) = alpha_coefficients.dim();
    let (beta_rows, beta_orbitals) = beta_coefficients.dim();
    ensure!(
        beta_rows == number_of_aos,
        "the alpha and beta coefficients live in different AO bases"
    );
    ensure!(
        alpha_occupied <= alpha_orbitals && beta_occupied < beta_orbitals,
        "the electron counts do not fit the orbital sets"
    );

    let mut combined = Array2::<f64>::zeros((number_of_aos, alpha_orbitals + beta_orbitals));
    combined
        .slice_mut(ndarray::s![.., ..alpha_orbitals])
        .assign(alpha_coefficients);
    combined
        .slice_mut(ndarray::s![.., alpha_orbitals..])
        .assign(beta_coefficients);

    let beta_first_virtual = alpha_orbitals + beta_occupied;
    let beta_end = alpha_orbitals + beta_orbitals;
    crate::integrals::ao_to_mo::transform_ao_eri_block_with_memory(
        ao_eris,
        &combined,
        0..alpha_occupied,
        0..alpha_occupied,
        beta_first_virtual..beta_end,
        beta_first_virtual..beta_end,
        max_memory_mb,
    )
}

/// `<S^2>` of one spin-flip state.
///
/// The `M_S = 0` determinants a single flip reaches are not spin
/// eigenfunctions, so the states are mixtures and their spin must be computed.
/// For `M_S = 0` the operator collapses to a norm,
///
/// ```text
/// <S^2> = <S_z^2> + <S_z> + <S_- S_+> = || S_+ Psi ||^2
/// ```
///
/// which is what makes this tractable without any sign bookkeeping. Writing
/// `S_+ = sum_pq S_pq a+_{p alpha} a_{q beta}` and pushing it through
/// `Phi_i^a = a+_{a beta} a_{i alpha} |Phi_0>`:
///
/// ```text
/// S_+ Phi_i^a = sum_p S_{p a} a+_{p alpha} a_{i alpha} |Phi_0>
///             - sum_pq S_pq a+_{p alpha} a_{i alpha} a+_{a beta} a_{q beta} |Phi_0>
/// ```
///
/// The result lands in four families of `M_S = 1` determinants, each with a
/// distinct occupation pattern and therefore mutually orthogonal:
///
/// | family | determinant | contributes |
/// |---|---|---|
/// | a | `\|Phi_0>` | `(sum_ia c_ia S_ia)^2` |
/// | b | `alpha: i -> p`, `p` virtual | `sum_ip (sum_a c_ia S_pa)^2` |
/// | c | `beta: q -> a`, `q` occupied | `sum_qa (sum_i c_ia S_iq)^2` |
/// | d | both at once | `(sum c^2) sum_pq S_pq^2` |
///
/// Because the families are orthogonal the norm is a sum of squares and every
/// fermionic sign cancels against itself, which is why none appears below.
///
/// Checked against the two-electron model: the symmetric combination of
/// `\|u_a g_b>` and `\|g_a u_b>` gives exactly 2 and the antisymmetric exactly
/// 0, the `M_S = 0` triplet and the open-shell singlet.
pub fn spin_squared_of_state(
    alpha_beta_overlap: &Array2<f64>,
    amplitudes: ndarray::ArrayView1<'_, f64>,
    configurations: &[SpinFlipConfiguration],
    alpha_occupied: usize,
    beta_occupied: usize,
    alpha_orbitals: usize,
) -> Result<f64> {
    ensure!(
        amplitudes.len() == configurations.len(),
        "the amplitude vector and the configuration list disagree in length"
    );
    let overlap = |p: usize, q: usize| alpha_beta_overlap[(p, q)];

    // (a) the reference determinant itself.
    let reference: f64 = configurations
        .iter()
        .zip(amplitudes.iter())
        .map(|(configuration, c)| c * overlap(configuration.alpha_occupied, configuration.beta_virtual))
        .sum();
    let mut total = reference * reference;

    // (b) one alpha electron promoted, beta untouched.
    for i in 0..alpha_occupied {
        for p in alpha_occupied..alpha_orbitals {
            let channel: f64 = configurations
                .iter()
                .zip(amplitudes.iter())
                .filter(|(configuration, _)| configuration.alpha_occupied == i)
                .map(|(configuration, c)| c * overlap(p, configuration.beta_virtual))
                .sum();
            total += channel * channel;
        }
    }

    // (c) one beta electron promoted into the flipped orbital, alpha
    // untouched. Grouped by the beta virtual, since that is what labels the
    // resulting determinant.
    let beta_virtuals: std::collections::BTreeSet<usize> = configurations
        .iter()
        .map(|configuration| configuration.beta_virtual)
        .collect();
    for &a in &beta_virtuals {
        for q in 0..beta_occupied {
            let channel: f64 = configurations
                .iter()
                .zip(amplitudes.iter())
                .filter(|(configuration, _)| configuration.beta_virtual == a)
                .map(|(configuration, c)| c * overlap(configuration.alpha_occupied, q))
                .sum();
            total += channel * channel;
        }
    }

    // (d) both promoted. Each term labels its own determinant, so the sum
    // factorises.
    let amplitude_norm: f64 = amplitudes.iter().map(|c| c * c).sum();
    let mut tail = 0.0;
    for p in alpha_occupied..alpha_orbitals {
        for q in 0..beta_occupied {
            tail += overlap(p, q).powi(2);
        }
    }
    total += amplitude_norm * tail;

    Ok(total)
}

/// Controls a spin-flip calculation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpinFlipOptions {
    /// Lowest roots to retain. `None` keeps the whole space.
    pub roots: Option<usize>,
    pub max_memory_mb: usize,
}

impl Default for SpinFlipOptions {
    fn default() -> Self {
        Self {
            roots: Some(6),
            max_memory_mb: crate::numeric::memory::default_max_memory_mb(),
        }
    }
}

/// Spin-flip states with their absolute energies.
#[derive(Clone, Debug)]
pub struct SpinFlipStates {
    /// The high-spin reference's own total energy, hartree.
    pub reference_energy: f64,
    /// Total energy of each state: `reference_energy + eigenvalue`.
    pub total_energies: Vec<f64>,
    /// `<S_z>` of the target block, which is zero here by construction: one
    /// flip from `M_S = 1` lands on `M_S = 0`. Recorded so a reader is not
    /// left to infer which spin projection these states belong to.
    pub magnetic_quantum_number: f64,
    /// `<S^2>` of each state, in the order of `total_energies`. A singlet sits
    /// near zero and a triplet near two; a value between them is a state the
    /// collinear approximation has left contaminated, and it is reported
    /// rather than rounded away.
    pub spin_squared: Vec<f64>,
    pub roots: SpinFlipResult,
}

impl SpinFlipStates {
    /// Energies measured from the lowest spin-flip state, in electron-volts.
    ///
    /// These are the excitation energies to compare with experiment or with
    /// another program, **provided** the lowest root really is the ground
    /// state -- which it is whenever the high-spin reference lies above the
    /// closed-shell singlet, the usual case.
    pub fn excitation_energies_ev(&self) -> Vec<f64> {
        self.roots.relative_to_lowest_ev()
    }

    /// The lowest state's total energy, the spin-flip estimate of the ground
    /// state.
    pub fn ground_state_energy(&self) -> Option<f64> {
        self.total_energies.first().copied()
    }

    /// The multiplicity each state is nearest to, from `S(S+1) = <S^2>`.
    ///
    /// A label, not a measurement: a badly contaminated state sits between two
    /// values and the rounding hides that, so read `spin_squared` alongside it.
    pub fn multiplicities(&self) -> Vec<usize> {
        self.spin_squared
            .iter()
            .map(|value| {
                let s = 0.5 * ((1.0 + 4.0 * value.max(0.0)).sqrt() - 1.0);
                (2.0 * s + 1.0).round().max(1.0) as usize
            })
            .collect()
    }
}

/// Runs a complete spin-flip TDA calculation on a molecule.
///
/// The molecule's charge and multiplicity must describe the **high-spin
/// reference**, not the state of interest: for a closed-shell singlet target,
/// pass the triplet. The whole point is that the triplet is a single
/// determinant while the target states are not.
///
/// `exact_exchange` is the fraction the reference carries; pass `1.0` for
/// Hartree-Fock, where the result is rigorous SF-CIS.
pub fn spin_flip_tda_from_unrestricted(
    molecule: &mut crate::molecule::Molecule,
    reference: &crate::hamiltonian::hartree_fock::UhfResult,
    exact_exchange: f64,
    options: SpinFlipOptions,
) -> Result<SpinFlipStates> {
    ensure!(
        reference.converged,
        "the high-spin reference must converge before a spin-flip calculation"
    );
    ensure!(
        reference.alpha_electrons > reference.beta_electrons,
        "a spin-flip calculation needs a high-spin reference; this one has {} alpha and {} beta \
         electrons. Set the molecule's multiplicity to the high-spin state -- the triplet for a \
         closed-shell singlet target -- rather than to the state you want.",
        reference.alpha_electrons,
        reference.beta_electrons
    );

    // The integrals must be built in the representation the orbitals live in.
    // A spherical wavefunction with Cartesian integrals is not a tighter or
    // looser approximation, it is a dimension mismatch -- and def2 basis sets
    // are defined spherical, so this is the ordinary case rather than the
    // exotic one.
    let ao_eris = match reference.basis_representation {
        crate::hamiltonian::hartree_fock::RhfBasisRepresentation::Spherical => molecule
            .prepare_hybrid_obara_saika_integrals(
                1.0e-14,
                crate::molecule_integrals::EriShellScreening::Schwarz,
            )
            .build_packed_eri_spherical(),
        crate::hamiltonian::hartree_fock::RhfBasisRepresentation::Cartesian => {
            molecule.build_packed_eri()
        }
    };
    let block = spin_flip_block_from_packed(
        &ao_eris,
        &reference.alpha_molecular_orbitals,
        &reference.beta_molecular_orbitals,
        reference.alpha_electrons,
        reference.beta_electrons,
        options.max_memory_mb,
    )?;
    let matrix = build_spin_flip_tda(
        &reference.alpha_orbital_energies,
        &reference.beta_orbital_energies,
        reference.alpha_electrons,
        reference.beta_electrons,
        &block,
        exact_exchange,
    )?;
    let roots = solve_spin_flip_tda(&matrix, options.roots)?;
    let total_energies: Vec<f64> = roots
        .energies
        .iter()
        .map(|value| reference.total_energy + value)
        .collect();

    // <S^2> needs the overlap between the two spin orbital sets, which is not
    // the identity once the reference is unrestricted.
    let alpha_beta_overlap = reference
        .alpha_molecular_orbitals
        .t()
        .dot(&reference.overlap)
        .dot(&reference.beta_molecular_orbitals);
    let alpha_orbitals = reference.alpha_molecular_orbitals.ncols();
    let spin_squared = (0..roots.energies.len())
        .map(|root| {
            spin_squared_of_state(
                &alpha_beta_overlap,
                roots.amplitudes.column(root),
                &roots.configurations,
                reference.alpha_electrons,
                reference.beta_electrons,
                alpha_orbitals,
            )
        })
        .collect::<Result<Vec<_>>>()?;

    Ok(SpinFlipStates {
        reference_energy: reference.total_energy,
        total_energies,
        magnetic_quantum_number: 0.0,
        spin_squared,
        roots,
    })
}

/// One transition between two spin-flip states.
#[derive(Clone, Debug, PartialEq)]
pub struct SpinFlipTransition {
    pub from: usize,
    pub to: usize,
    /// `E_to - E_from`, hartree.
    pub energy: f64,
    /// The electric transition dipole in atomic units.
    ///
    /// Its overall sign is arbitrary, because each eigenvector's phase is:
    /// compare magnitudes, or the relative signs of components within one
    /// transition, never the sign against another program's.
    pub dipole: [f64; 3],
    /// `|D|^2`, which is what a spectrum is built from and what ORCA prints as
    /// `D2`.
    pub dipole_strength: f64,
    /// `(2/3) dE |D|^2`, dimensionless.
    pub oscillator_strength: f64,
}

impl SpinFlipTransition {
    pub fn energy_ev(&self) -> f64 {
        self.energy * 27.211_386_245_988
    }

    /// Wavelength in nanometres, or `None` for a non-absorbing transition.
    pub fn wavelength_nanometres(&self) -> Option<f64> {
        let ev = self.energy_ev();
        (ev > 0.0).then(|| 1239.841_984_332_002_6 / ev)
    }
}

/// Transition dipoles from one spin-flip state to all the others.
///
/// # What these transitions are between
///
/// Every transition is between two **spin-flipped** states, which all share
/// the same `M_S`. The high-spin reference is only the vacuum the
/// configuration interaction is built on; it never appears as an endpoint. A
/// transition from it would change `M_S`, and the electric dipole operator
/// cannot do that.
///
/// The states in this manifold share `M_S` but differ in **total** spin, so a
/// transition between two of them is spin-forbidden and carries intensity only
/// through the spin contamination `<S^2>` records. Exact spin eigenfunctions
/// would give exactly zero. Oscillator strengths of `1e-5` to `1e-3` here are
/// forbidden transitions rather than weak allowed ones, and they track the
/// target's `<S^2>` rather than its orbital character.
///
/// # The matrix elements
///
/// Two spin-flip determinants differ by at most one alpha *hole* and one beta
/// *particle*, so a one-electron operator connects them only when they differ
/// in one orbital or none:
///
/// ```text
/// <Phi_i^a| mu |Phi_j^b> =
///     i = j, a = b :  mu_ref - mu^alpha_ii + mu^beta_aa
///     i = j, a != b:  mu^beta_ab
///     i != j, a = b: -mu^alpha_ij
///     otherwise    :  0
/// ```
///
/// The minus sign on the alpha row is not a convention: `i` and `j` label
/// *holes*, so connecting two spin-flip determinants means moving an electron
/// the opposite way round from the beta row, and Wick's theorem returns
/// `-mu^alpha_ji` for it.
///
/// # Why the reference dipole cancels
///
/// `mu_ref` is the high-spin determinant's own dipole and appears on every
/// diagonal element. For a transition between two *different* eigenvectors it
/// contributes `mu_ref * sum_k c_k^I c_k^J`, which is zero because the
/// eigenvectors are orthogonal. So a permanent dipole cannot leak into a
/// transition moment -- and if one did, it would mean the states handed in
/// were not orthogonal.
///
/// `alpha_dipoles` and `beta_dipoles` are the three Cartesian dipole matrices
/// in each spin's **molecular orbital** basis.
pub fn spin_flip_transitions(
    result: &SpinFlipResult,
    alpha_dipoles: [&Array2<f64>; 3],
    beta_dipoles: [&Array2<f64>; 3],
    from: usize,
) -> Result<Vec<SpinFlipTransition>> {
    let states = result.energies.len();
    ensure!(from < states, "state {from} is outside the {states} computed");
    let dimension = result.configurations.len();

    let mut transitions = Vec::with_capacity(states.saturating_sub(1));
    for to in 0..states {
        if to == from {
            continue;
        }
        let left = result.amplitudes.column(from);
        let right = result.amplitudes.column(to);

        let mut dipole = [0.0f64; 3];
        for axis in 0..3 {
            let (alpha, beta) = (alpha_dipoles[axis], beta_dipoles[axis]);
            let mut total = 0.0;
            for row in 0..dimension {
                let (i, a) = (
                    result.configurations[row].alpha_occupied,
                    result.configurations[row].beta_virtual,
                );
                for column in 0..dimension {
                    let (j, b) = (
                        result.configurations[column].alpha_occupied,
                        result.configurations[column].beta_virtual,
                    );
                    // The reference-dipole part of the diagonal is skipped
                    // entirely rather than added and cancelled: it is exactly
                    // zero for orthogonal eigenvectors, and leaving it out
                    // keeps a large number from being subtracted from itself.
                    let element = match (i == j, a == b) {
                        (true, true) => beta[(a, a)] - alpha[(i, i)],
                        (true, false) => beta[(a, b)],
                        (false, true) => -alpha[(i, j)],
                        (false, false) => continue,
                    };
                    total += left[row] * right[column] * element;
                }
            }
            dipole[axis] = total;
        }

        let dipole_strength: f64 = dipole.iter().map(|v| v * v).sum();
        let energy = result.energies[to] - result.energies[from];
        transitions.push(SpinFlipTransition {
            from,
            to,
            energy,
            dipole,
            dipole_strength,
            oscillator_strength: (2.0 / 3.0) * energy * dipole_strength,
        });
    }
    Ok(transitions)
}

/// Transition dipoles from the lowest spin-flip state, built from the
/// reference's own orbitals.
///
/// The convenience form: it transforms the AO dipole matrices into each spin's
/// molecular orbital basis and calls [`spin_flip_transitions`] for state zero,
/// which is the absorption spectrum a spin-flip calculation is usually run
/// for.
pub fn spin_flip_absorption(
    molecule: &mut crate::molecule::Molecule,
    reference: &crate::hamiltonian::hartree_fock::UhfResult,
    result: &SpinFlipResult,
) -> Result<Vec<SpinFlipTransition>> {
    let ao = crate::properties::dipolemoment::ao_dipole_matrices(
        molecule,
        reference.basis_representation,
    )?;
    let transform = |coefficients: &Array2<f64>, matrix: &Array2<f64>| {
        coefficients.t().dot(matrix).dot(coefficients)
    };
    let alpha: Vec<Array2<f64>> = ao
        .iter()
        .map(|matrix| transform(&reference.alpha_molecular_orbitals, matrix))
        .collect();
    let beta: Vec<Array2<f64>> = ao
        .iter()
        .map(|matrix| transform(&reference.beta_molecular_orbitals, matrix))
        .collect();
    spin_flip_transitions(
        result,
        [&alpha[0], &alpha[1], &alpha[2]],
        [&beta[0], &beta[1], &beta[2]],
        0,
    )
}

/// Runs spin-flip TDA on an unrestricted **Kohn-Sham** reference.
///
/// The Hartree-Fock form above is exact SF-CIS; this adds the collinear
/// spin-flip exchange-correlation kernel, which is what carries the
/// interaction a density functional replaces exchange with.
///
/// ```text
/// A = delta Deps  -  c_x (ij|ab)  +  (i a | f_xc^SF | j b)
/// ```
///
/// A pure functional has `c_x = 0` and the whole interaction is the kernel; a
/// hybrid splits it. LibXC returns the semilocal potential already scaled by
/// `1 - c_x`, so the two terms together are the complete interaction with
/// nothing double counted -- which is exactly why the exchange fraction must
/// be the functional's own rather than one the caller chooses.
///
/// Currently local functionals only: `f_xc^SF` for a gradient-corrected
/// functional carries additional terms in `grad rho` that are not implemented,
/// so a GGA or meta-GGA is refused rather than silently treated as an LDA.
pub fn spin_flip_tda_from_kohn_sham<F>(
    molecule: &mut crate::molecule::Molecule,
    reference: &crate::correlation::dft::UksResult,
    functional: &F,
    grid: &crate::correlation::dft::MolecularGrid,
    exact_exchange: f64,
    options: SpinFlipOptions,
) -> Result<SpinFlipStates>
where
    F: crate::correlation::dft::functionals::LdaKernelFunctional,
{
    ensure!(reference.range_separation.is_none(),
        "spin-flip response for range-separated references is not yet supported");
    ensure!(
        reference.converged,
        "the high-spin Kohn-Sham reference must converge before a spin-flip calculation"
    );
    ensure!(
        reference.alpha_electrons > reference.beta_electrons,
        "a spin-flip calculation needs a high-spin reference; this one has {} alpha and {} beta \
         electrons",
        reference.alpha_electrons,
        reference.beta_electrons
    );
    ensure!(
        (0.0..=1.0).contains(&exact_exchange),
        "the exact-exchange fraction must lie in [0, 1]; got {exact_exchange}"
    );

    let ao_eris = match reference.basis_representation {
        crate::hamiltonian::hartree_fock::RhfBasisRepresentation::Spherical => molecule
            .prepare_hybrid_obara_saika_integrals(
                1.0e-14,
                crate::molecule_integrals::EriShellScreening::Schwarz,
            )
            .build_packed_eri_spherical(),
        crate::hamiltonian::hartree_fock::RhfBasisRepresentation::Cartesian => {
            molecule.build_packed_eri()
        }
    };
    let block = spin_flip_block_from_packed(
        &ao_eris,
        &reference.alpha_molecular_orbitals,
        &reference.beta_molecular_orbitals,
        reference.alpha_electrons,
        reference.beta_electrons,
        options.max_memory_mb,
    )?;

    // The exchange half. A pure functional contributes nothing here, so the
    // matrix builder's "no exact exchange" refusal is bypassed by assembling
    // the two halves separately: the refusal exists to stop a *Hartree-Fock*
    // caller producing a diagonal matrix, and a Kohn-Sham caller supplying a
    // kernel is precisely the case where zero exchange is legitimate.
    let beta_virtual = reference.beta_orbital_energies.len() - reference.beta_electrons;
    let dimension = reference.alpha_electrons * beta_virtual;
    let mut configurations = Vec::with_capacity(dimension);
    for occupied in 0..reference.alpha_electrons {
        for virtual_local in 0..beta_virtual {
            let virtual_orbital = reference.beta_electrons + virtual_local;
            configurations.push(SpinFlipConfiguration {
                alpha_occupied: occupied,
                beta_virtual: virtual_orbital,
                energy_gap: reference.beta_orbital_energies[virtual_orbital]
                    - reference.alpha_orbital_energies[occupied],
            });
        }
    }
    let mut a = Array2::<f64>::zeros((dimension, dimension));
    for i in 0..reference.alpha_electrons {
        for va in 0..beta_virtual {
            let row = i * beta_virtual + va;
            for j in 0..reference.alpha_electrons {
                for vb in 0..beta_virtual {
                    a[(row, j * beta_virtual + vb)] = -exact_exchange * block[(i, j, va, vb)];
                }
            }
            a[(row, row)] += configurations[row].energy_gap;
        }
    }
    let matrix = SpinFlipMatrix {
        configurations,
        a,
        exact_exchange,
    };

    // The exchange-correlation half.
    let occupied_block = reference
        .alpha_molecular_orbitals
        .slice(ndarray::s![.., ..reference.alpha_electrons])
        .to_owned();
    let virtual_block = reference
        .beta_molecular_orbitals
        .slice(ndarray::s![.., reference.beta_electrons..])
        .to_owned();
    let xc = crate::correlation::dft::spin_flip_kernel::lda_spin_flip_xc_matrix(
        molecule,
        reference.basis_representation,
        grid,
        functional,
        &reference.alpha_density,
        &reference.beta_density,
        &occupied_block,
        &virtual_block,
    )?;
    let matrix = matrix.with_exchange_correlation(&xc)?;

    let roots = solve_spin_flip_tda(&matrix, options.roots)?;
    let total_energies: Vec<f64> = roots
        .energies
        .iter()
        .map(|value| reference.total_energy + value)
        .collect();
    let alpha_beta_overlap = reference
        .alpha_molecular_orbitals
        .t()
        .dot(&reference.overlap)
        .dot(&reference.beta_molecular_orbitals);
    let alpha_orbitals = reference.alpha_molecular_orbitals.ncols();
    let spin_squared = (0..roots.energies.len())
        .map(|root| {
            spin_squared_of_state(
                &alpha_beta_overlap,
                roots.amplitudes.column(root),
                &roots.configurations,
                reference.alpha_electrons,
                reference.beta_electrons,
                alpha_orbitals,
            )
        })
        .collect::<Result<Vec<_>>>()?;

    Ok(SpinFlipStates {
        reference_energy: reference.total_energy,
        total_energies,
        magnetic_quantum_number: 0.0,
        spin_squared,
        roots,
    })
}
