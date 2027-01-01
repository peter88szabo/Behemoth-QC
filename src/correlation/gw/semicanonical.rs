//! Turning an open-shell determinant with shared spatial orbitals into a
//! spin-resolved, canonical one.
//!
//! # The problem
//!
//! An ROHF or ROKS determinant has one set of spatial orbitals and two
//! occupations. That makes it a perfectly good unrestricted determinant --
//! `C_alpha = C_beta`, different occupations -- which is why QuAcK needs no
//! `RO`-prefixed GW routines.
//!
//! What it does *not* have is a canonical spin-resolved Fock matrix. The
//! orbitals diagonalise the *effective* Fock that the ROHF equations are
//! solved with, not `F_alpha` or `F_beta` individually, so
//! `(C^T F_sigma C)` has off-diagonal elements. A GW self-energy built only
//! from the diagonal would then be solving the wrong equation: it assumes the
//! reference is an eigenbasis of the one-particle Hamiltonian, and here it is
//! not.
//!
//! Taking the diagonal anyway -- the obvious shortcut -- is not a small
//! approximation. The off-diagonal `F_sigma` elements between an open-shell
//! orbital and the closed shell are of the same order as the exchange
//! splitting they describe.
//!
//! # Semicanonicalization
//!
//! Diagonalise `F_sigma` separately inside the occupied-occupied and
//! virtual-virtual blocks:
//!
//! ```text
//! C_sigma = C . blockdiag(U_occ^sigma, U_vir^sigma),
//! eps_sigma = eigenvalues of each block
//! ```
//!
//! The rotations are unitary *within* the occupied space and *within* the
//! virtual space, so:
//!
//! * the determinant is unchanged, up to a phase;
//! * `P_alpha` and `P_beta` are unchanged, hence so are `F_alpha` and
//!   `F_beta`, so the construction is self-consistent rather than iterative;
//! * `F_sigma` becomes block-diagonal, which is all a diagonal self-energy
//!   needs -- the remaining occupied-virtual block never enters it.
//!
//! This is the same convention ROHF-MP2 and ROHF-CCSD(T) use, and for the same
//! reason.
//!
//! # What it is not
//!
//! The two spins are rotated *differently*, so after this the coefficients are
//! genuinely spin-resolved: `C_alpha != C_beta`. An ROHF reference therefore
//! reaches GW through the unrestricted path, not through
//! [`super::reference::GwReference::try_restricted_open_shell`], which shares
//! one matrix and is only appropriate before this step.

use anyhow::{ensure, Result};
use ndarray::{s, Array2};

use crate::numeric::linalg::{Backend, LinAlg};

/// Spin-resolved orbitals and energies from shared spatial orbitals.
#[derive(Clone, Debug)]
pub struct SemicanonicalOrbitals {
    /// `C_alpha` and `C_beta`, no longer equal.
    pub coefficients: [Array2<f64>; 2],
    /// The diagonal of `F_sigma` in each new basis, occupied then virtual.
    pub orbital_energies: [Vec<f64>; 2],
}

/// Semicanonicalizes one spin channel.
fn semicanonicalize_channel(
    coefficients: &Array2<f64>,
    fock: &Array2<f64>,
    occupied: usize,
    core: usize,
    linalg: &LinAlg,
) -> Result<(Array2<f64>, Vec<f64>)> {
    let orbitals = coefficients.ncols();
    ensure!(
        occupied > 0 && occupied < orbitals,
        "semicanonicalization needs a non-empty occupied and virtual space; got {occupied} of \
         {orbitals}"
    );

    // F in the current molecular-orbital basis.
    let in_orbitals = coefficients.t().dot(&fock.dot(coefficients));

    let mut rotation = Array2::<f64>::zeros((orbitals, orbitals));
    let mut energies = vec![0.0; orbitals];

    ensure!(core <= occupied, "frozen core exceeds the occupied space");
    for (start, end) in [(0, core), (core, occupied), (occupied, orbitals)] {
        if start == end {
            continue;
        }
        // A 1x1 slice may have two zero strides in ndarray. Keep the
        // spatial orbital and its phase instead of sending it to LAPACK.
        if end == start + 1 {
            rotation[(start, start)] = 1.0;
            energies[start] = in_orbitals[(start, start)];
            continue;
        }
        let block = in_orbitals.slice(s![start..end, start..end]).to_owned();
        let (values, vectors) = linalg.eigh(&block)?;
        rotation
            .slice_mut(s![start..end, start..end])
            .assign(&vectors);
        energies[start..end].copy_from_slice(values.as_slice().expect("eigh returns contiguous"));
    }

    Ok((coefficients.dot(&rotation), energies))
}

/// Semicanonicalizes a determinant given as shared orbitals plus two Fock
/// matrices.
///
/// `fock` are the **spin** Fock matrices in the atomic-orbital basis, not the
/// effective one the ROHF equations were solved with.
pub fn semicanonicalize(
    coefficients: &Array2<f64>,
    fock: [&Array2<f64>; 2],
    occupied: [usize; 2],
) -> Result<SemicanonicalOrbitals> {
    semicanonicalize_with_core(coefficients, fock, occupied, 0)
}

/// Keep the first `core` *common spatial orbitals* in a separate block
/// for both spins. Both channels then share the same frozen projector
/// even when their occupied Fock blocks mix core and valence orbitals.
/// Energies in hartree are ordered within each retained block.
/// A zero core reproduces the unrestricted occupied-space convention.
pub fn semicanonicalize_with_core(
    coefficients: &Array2<f64>,
    fock: [&Array2<f64>; 2],
    occupied: [usize; 2],
    core: usize,
) -> Result<SemicanonicalOrbitals> {
    let linalg = LinAlg::new(Backend::Auto)?;
    let (alpha_coefficients, alpha_energies) =
        semicanonicalize_channel(coefficients, fock[0], occupied[0], core, &linalg)?;
    let (beta_coefficients, beta_energies) =
        semicanonicalize_channel(coefficients, fock[1], occupied[1], core, &linalg)?;
    Ok(SemicanonicalOrbitals {
        coefficients: [alpha_coefficients, beta_coefficients],
        orbital_energies: [alpha_energies, beta_energies],
    })
}
