//! Dense ERPA kernels `K_+-^(0)` and `K_+-^(1)` over the pair space.
//!
//! # The adiabatic path (Dyall)
//!
//! `H^alpha = H^(0) + alpha V`, `V = H - H^(0)`, with the Dyall zeroth-order
//! Hamiltonian
//!
//! ```text
//! H^(0) = sum_{p,q in inactive+virtual} f_pq E_pq                   (diagonal: eps)
//!       + sum_{t,u active} F^I_tu E_tu + 1/2 sum_{tuvw active} (tu|vw) e_tuvw
//! ```
//!
//! i.e. one-body `h^(0)` = the inactive+virtual block of `f = F^I + F^A` and the
//! active block of the inactive Fock `F^I`, nothing between groups; two-body
//! `g^(0)` = the all-active integrals only. The CAS reference is an eigenfunction
//! of `H^(0)` when the inactive-virtual block of `f` vanishes (converged CASSCF).
//! For a fixed reference density the ERPA kernels are linear in alpha, so the
//! two halves are built by the same general formula:
//!
//! ```text
//! A_IJ  =  1/2 <[E_qp, [H, E_rs]]>,      B_IJ = -1/2 <[E_qp, [H, E_sr]]>
//!          (I = (p,q), J = (r,s); the 1/2 from d_I = E_qp / sqrt 2)
//! K_+-  =  M^-1/2 (A +- B) M^-1/2,       M = diag(m_I)
//! K_+-^(0) from (h^(0), g^(0)),          K_+-^(1) from (h - h^(0), g - g^(0)).
//! ```
//!
//! The sign of `B` belongs to the excitation operator
//! `Q+ = sum_I (X_I d_I+ - Y_I d_I)`; for an RHF reference `K_+-` are then
//! exactly the singlet TDHF `A +- B`.
//!
//! # Role and cost
//!
//! `O(n_pairs^2 n^2)` work and `O(n^4)` memory (the dense integrals and the
//! completed 2-RDM): this is the development and test path (guide Algorithm A).
//! The production kernels are built sector by sector from factors.

use anyhow::{ensure, Result};
use ndarray::{Array2, Array4};

use super::kernel_general::GeneralKernel;
use super::pair_space::PairSpace;
use super::rdm_completion::CompletedRdms;
use super::reference::AcReference;

/// Which part of the adiabatic-connection Hamiltonian.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HamiltonianPiece {
    /// The full electronic Hamiltonian `H`.
    Full,
    /// The Dyall zeroth-order Hamiltonian `H^(0)`.
    ZerothOrder,
    /// The perturbation `V = H - H^(0)`.
    Perturbation,
}

/// `(h, g)` of one piece in the AC orbital basis, from the full MO integrals.
///
/// `full_integrals` are the dense chemists' integrals `(pq|rs)` over all MOs.
pub fn hamiltonian_piece(
    reference: &AcReference,
    full_integrals: &Array4<f64>,
    piece: HamiltonianPiece,
) -> (Array2<f64>, Array4<f64>) {
    let n = reference.number_of_orbitals();
    let mut is_active = vec![false; n];
    for &t in &reference.active {
        is_active[t] = true;
    }
    let mut is_inactive = vec![false; n];
    for &i in &reference.inactive {
        is_inactive[i] = true;
    }
    // Dyall one-body part, block diagonal by orbital subset (JPCL 2024 SI eq
    // S.6, `delta_{Ip Iq} h_eff`): F^I on the active block, f on the inactive
    // block and on the virtual block, zero between any two subsets -- the
    // inactive-virtual coupling f_ia is part of the perturbation. (It vanishes
    // for a converged single-state CASSCF, not for a root of a state average.)
    let mut h_zero = Array2::<f64>::zeros((n, n));
    for p in 0..n {
        for q in 0..n {
            let same_outer = !is_active[p] && !is_active[q] && is_inactive[p] == is_inactive[q];
            h_zero[(p, q)] = match (is_active[p], is_active[q]) {
                (true, true) => reference.inactive_fock[(p, q)],
                (false, false) if same_outer => reference.fock[(p, q)],
                _ => 0.0,
            };
        }
    }
    let mut g_zero = Array4::<f64>::zeros((n, n, n, n));
    for ((p, q, r, s), value) in g_zero.indexed_iter_mut() {
        if is_active[p] && is_active[q] && is_active[r] && is_active[s] {
            *value = full_integrals[(p, q, r, s)];
        }
    }
    match piece {
        HamiltonianPiece::Full => (reference.core_hamiltonian.clone(), full_integrals.clone()),
        HamiltonianPiece::ZerothOrder => (h_zero, g_zero),
        HamiltonianPiece::Perturbation => (&reference.core_hamiltonian - &h_zero, full_integrals - &g_zero),
    }
}

/// The normalised kernels of one Hamiltonian piece.
#[derive(Debug, Clone)]
pub struct PieceKernels {
    /// `K_+ = M^-1/2 (A + B) M^-1/2`.
    pub plus: Array2<f64>,
    /// `K_- = M^-1/2 (A - B) M^-1/2`.
    pub minus: Array2<f64>,
    /// Largest `|K - K^T|` over both matrices. For a converged CASSCF both
    /// kernels are symmetric (generalised Brillouin theorem); a CASCI on
    /// non-optimised orbitals is not, and this measures by how much.
    pub asymmetry: f64,
}

/// `K_+-^(0)` and `K_+-^(1)` over the pair space.
#[derive(Debug, Clone)]
pub struct DenseKernels {
    pub zeroth: PieceKernels,
    pub first: PieceKernels,
}

/// Dense kernels of one piece over `pairs`.
pub fn piece_kernels(
    reference: &AcReference,
    pairs: &PairSpace,
    full_integrals: &Array4<f64>,
    piece: HamiltonianPiece,
) -> Result<PieceKernels> {
    let n = reference.number_of_orbitals();
    ensure!(
        full_integrals.dim() == (n, n, n, n),
        "dense integrals are {:?}, expected {n}^4",
        full_integrals.dim()
    );
    let (h, g) = hamiltonian_piece(reference, full_integrals, piece);
    let rdms = CompletedRdms::new(reference);
    let gamma = rdms.dense_one_particle();
    let gamma2 = rdms.dense_two_particle();
    let kernel = GeneralKernel::new(&h, &g, &gamma, &gamma2);
    let half = reference.convention.density_scale();

    let dimension = pairs.len();
    let mut plus = Array2::<f64>::zeros((dimension, dimension));
    let mut minus = Array2::<f64>::zeros((dimension, dimension));
    for (i, left) in pairs.pairs.iter().enumerate() {
        for (j, right) in pairs.pairs.iter().enumerate() {
            // A_IJ = 1/2 <[E_qp,[H,E_rs]]>, B_IJ = -1/2 <[E_qp,[H,E_sr]]>.
            let a = half * kernel.double_commutator(left.q, left.p, right.p, right.q);
            let b = -half * kernel.double_commutator(left.q, left.p, right.q, right.p);
            let scale = 1.0 / (left.metric * right.metric).sqrt();
            plus[(i, j)] = (a + b) * scale;
            minus[(i, j)] = (a - b) * scale;
        }
    }
    let asymmetry = max_asymmetry(&plus).max(max_asymmetry(&minus));
    Ok(PieceKernels { plus, minus, asymmetry })
}

/// `K_+-^(0)` (Dyall `H^(0)`) and `K_+-^(1)` (`V = H - H^(0)`).
pub fn dense_kernels(reference: &AcReference, pairs: &PairSpace, full_integrals: &Array4<f64>) -> Result<DenseKernels> {
    Ok(DenseKernels {
        zeroth: piece_kernels(reference, pairs, full_integrals, HamiltonianPiece::ZerothOrder)?,
        first: piece_kernels(reference, pairs, full_integrals, HamiltonianPiece::Perturbation)?,
    })
}

fn max_asymmetry(matrix: &Array2<f64>) -> f64 {
    let mut largest = 0.0_f64;
    for ((i, j), value) in matrix.indexed_iter() {
        largest = largest.max((value - matrix[(j, i)]).abs());
    }
    largest
}
