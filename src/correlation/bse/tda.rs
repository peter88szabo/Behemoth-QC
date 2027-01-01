//! The Bethe-Salpeter equation in the Tamm-Dancoff approximation.
//!
//! # What TDA drops, and why it is the right first version
//!
//! The full Bethe-Salpeter problem couples resonant and antiresonant blocks,
//! `[[A, B], [-B, -A]]`, and needs the non-Hermitian solve that the direct-RPA
//! screening already does. The Tamm-Dancoff approximation sets `B = 0` and
//! keeps `A` alone, which is an ordinary symmetric eigenproblem.
//!
//! For neutral excitations of a molecule this is not much of an approximation:
//! `B` shifts singlet energies by hundredths of an electronvolt and, unlike in
//! TDDFT, BSE's `A` already carries the screened interaction that dominates
//! the physics. It is also the version that cannot fail: the full problem can
//! produce imaginary roots when the reference has a triplet instability,
//! whereas a symmetric `A` always has real eigenvalues.
//!
//! # The matrix
//!
//! ```text
//! A_ia,jb = (e_a^QP - e_i^QP) d_ij d_ab  +  c (ia|jb)  -  W_ij,ab(0)
//! ```
//!
//! with `c = 2` for singlets and `c = 0` for triplets, and
//! `W_ij,ab(0) = (ij|ab) - 4 sum_m rho_ij^m rho_ab^m Om_m/(Om_m^2 + eta^2)`.
//!
//! Two things are worth stating because getting either wrong produces a
//! plausible spectrum rather than an error:
//!
//! * **The diagonal uses quasiparticle energies, not mean-field ones.** That
//!   substitution is the entire reason BSE@GW improves on TDHF; using the
//!   reference's eigenvalues silently gives a much worse spectrum.
//! * **The exchange integral `(ij|ab)` is present for both spins.** It is the
//!   Coulomb term `2(ia|jb)` that distinguishes singlet from triplet, not the
//!   exchange one. A triplet calculation that dropped `(ij|ab)` instead would
//!   return the singlet spectrum shifted.

use anyhow::{bail, ensure, Result};
use ndarray::Array2;

use crate::correlation::gw::{GwIntegrals, OrbitalWindow};
use crate::numeric::davidson::{davidson_lowest_dense, DavidsonOptions};
use crate::numeric::linalg::{Backend, LinAlg};

/// Which spin channel of the neutral excitation spectrum to solve for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BseSpin {
    /// `c = 2`: the Coulomb term is present.
    Singlet,
    /// `c = 0`: the Coulomb term is absent, leaving exchange and screening.
    Triplet,
}

impl BseSpin {
    /// The factor multiplying `(ia|jb)`.
    pub(super) fn coulomb_factor(self) -> f64 {
        match self {
            BseSpin::Singlet => 2.0,
            BseSpin::Triplet => 0.0,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            BseSpin::Singlet => "singlet",
            BseSpin::Triplet => "triplet",
        }
    }
}

/// Builds the Tamm-Dancoff `A` matrix of the Bethe-Salpeter equation.
///
/// `quasiparticle_energies` are indexed by the *screening* window's active
/// orbitals, `kernel` is the output of
/// [`super::static_kernel::static_screened_kernel`], and `window` is the
/// screening window.
pub fn bse_tda_matrix(
    integrals: &dyn GwIntegrals,
    quasiparticle_energies: &[f64],
    window: &OrbitalWindow,
    kernel: &Array2<f64>,
    spin: BseSpin,
) -> Result<Array2<f64>> {
    let occupied = window.active_occupied_count();
    let virtuals = window.active_virtual_count();
    let pairs = window.particle_hole_dimension();

    ensure!(
        quasiparticle_energies.len() == window.active_orbital_count(),
        "the quasiparticle energies cover {} orbitals but the screening window has {}",
        quasiparticle_energies.len(),
        window.active_orbital_count()
    );
    ensure!(
        kernel.dim() == (pairs, pairs),
        "the static kernel is {:?} but this window has {pairs} particle-hole pairs",
        kernel.dim()
    );

    let coulomb_block = integrals.occupied_virtual_pairs(0, 0)?;
    ensure!(
        coulomb_block.dim() == (occupied, virtuals, occupied, virtuals),
        "the (ia|jb) block came back as {:?}",
        coulomb_block.dim()
    );
    let exchange_block = integrals.occupied_occupied_virtual_virtual(0, 0)?;
    ensure!(
        exchange_block.dim() == (occupied, occupied, virtuals, virtuals),
        "the (ij|ab) block came back as {:?}",
        exchange_block.dim()
    );

    let coulomb = spin.coulomb_factor();
    let mut matrix = kernel.clone();

    for i in 0..occupied {
        for a in 0..virtuals {
            let ia = i * virtuals + a;
            for j in 0..occupied {
                for b in 0..virtuals {
                    let jb = j * virtuals + b;
                    matrix[(ia, jb)] += coulomb * coulomb_block[(i, a, j, b)]
                        - exchange_block[(i, j, a, b)];
                }
            }
            matrix[(ia, ia)] += quasiparticle_energies[occupied + a] - quasiparticle_energies[i];
        }
    }
    Ok(matrix)
}

/// A solved Tamm-Dancoff Bethe-Salpeter problem.
#[derive(Clone, Debug)]
pub struct BseTdaSolution {
    /// Excitation energies in hartree, ascending.
    pub excitations: Vec<f64>,
    /// Transition amplitudes `X`, one row per state.
    pub amplitudes: Array2<f64>,
    pub spin: BseSpin,
}

/// Diagonalises the Tamm-Dancoff `A` matrix.
///
/// A negative eigenvalue means the reference is unstable with respect to this
/// spin channel -- the ground state chosen is not a minimum -- and is reported
/// rather than silently returned as an excitation energy, because an
/// "excitation" to a lower state is not one.
/// Below this ratio of requested roots to problem size, Davidson wins.
///
/// Davidson costs roughly `O(nS^2 * roots * iterations)` against the dense
/// solve's `O(nS^3)`, and carries a subspace several times the root count. A
/// quarter is a conservative crossover: at ten roots out of a few thousand
/// pairs -- the ordinary BSE request -- it is not close.
const DAVIDSON_ROOT_FRACTION: usize = 4;

/// [`solve_bse_tda`] returning only the lowest `roots` states.
///
/// # Why this is worth a separate path
///
/// A BSE spectrum is read from its lowest handful of roots, but the
/// particle-hole dimension is `n_occ * n_virt` -- thousands for a small
/// molecule. Diagonalising densely computes every one of them and throws
/// almost all away.
///
/// The instability guard survives the change: Davidson returns the *lowest*
/// roots, which is exactly what the guard inspects.
pub fn solve_bse_tda_roots(
    matrix: &Array2<f64>,
    spin: BseSpin,
    roots: Option<usize>,
) -> Result<BseTdaSolution> {
    let dimension = matrix.nrows();
    let wanted = match roots {
        Some(count) if count > 0 && count * DAVIDSON_ROOT_FRACTION < dimension => count,
        _ => return solve_bse_tda(matrix, spin),
    };

    let solution = davidson_lowest_dense(matrix, wanted, DavidsonOptions::default())?;
    if !solution.converged {
        // Falling back rather than reporting unconverged roots: the dense
        // solve always works and this is a performance path, not a method.
        return solve_bse_tda(matrix, spin);
    }

    if let Some((index, &lowest)) = solution
        .eigenvalues
        .iter()
        .enumerate()
        .min_by(|left, right| left.1.total_cmp(right.1))
    {
        if lowest < 0.0 {
            bail!(
                "the Tamm-Dancoff Bethe-Salpeter matrix has a negative eigenvalue \
                 ({lowest:.6} Eh at root {index}), so the reference is unstable in the {} \
                 channel and its excitation spectrum is not meaningful",
                spin.label()
            );
        }
    }

    let mut amplitudes = Array2::<f64>::zeros((wanted, dimension));
    for m in 0..wanted {
        for ia in 0..dimension {
            amplitudes[(m, ia)] = solution.eigenvectors[(ia, m)];
        }
    }
    Ok(BseTdaSolution {
        excitations: solution.eigenvalues.to_vec(),
        amplitudes,
        spin,
    })
}

pub fn solve_bse_tda(matrix: &Array2<f64>, spin: BseSpin) -> Result<BseTdaSolution> {
    let linalg = LinAlg::new(Backend::Auto)?;
    let (values, vectors) = linalg.eigh_divide_conquer(matrix)?;

    if let Some((index, &lowest)) = values
        .iter()
        .enumerate()
        .min_by(|left, right| left.1.total_cmp(right.1))
    {
        if lowest < 0.0 {
            bail!(
                "the Tamm-Dancoff Bethe-Salpeter matrix has a negative eigenvalue \
                 ({lowest:.6} Eh at root {index}), so the reference is unstable in the {} \
                 channel and its excitation spectrum is not meaningful",
                spin.label()
            );
        }
    }

    // `eigh` returns eigenvectors as columns; the rest of Behemoth's response
    // code indexes amplitudes by state first, as `Screening` does.
    let dimension = values.len();
    let mut amplitudes = Array2::<f64>::zeros((dimension, dimension));
    for m in 0..dimension {
        for ia in 0..dimension {
            amplitudes[(m, ia)] = vectors[(ia, m)];
        }
    }
    Ok(BseTdaSolution {
        excitations: values.to_vec(),
        amplitudes,
        spin,
    })
}
