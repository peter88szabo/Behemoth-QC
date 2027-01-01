//! How the dispersion energy responds to the density moving.
//!
//! # Why a post-diagonalization term still needs a response
//!
//! TASI's dispersion is evaluated *after* the eigenproblem, so it does not
//! change the orbitals. It does, however, depend on them: the TS volume scales
//! come from the atomic populations. Moving a nucleus therefore changes the
//! dispersion twice -- directly through the interatomic distances, and
//! indirectly because the density follows the nucleus. Only the first is in
//! the pair sum's own gradient.
//!
//! # Turning it into a density
//!
//! Write the dependence as `E_disp(h)` with `h_A = sum_{mu in A} P_mu mu`, and
//! let `Lambda` be the diagonal AO matrix of `dE/dh_A`. The missing gradient is
//! `tr[Lambda dP]`. First-order perturbation theory for `H C = S C eps` gives
//! `dC = C U` with
//!
//! ```text
//! U_ji = [ (C^dag dH C)_ji - eps_i (C^dag dS C)_ji ] / (eps_i - eps_j),  j != i
//! U_ii = -(1/2) (C^dag dS C)_ii
//! ```
//!
//! Substituting and collecting terms turns `tr[Lambda dP]` into contractions
//! against `dH` and `dS` alone -- that is, into an *effective* density and
//! energy-weighted density. Adding those to `P` and `W` makes the existing
//! gradient loop produce the response at no extra cost, with no finite
//! differences and no second diagonalization.
//!
//! This mirrors the molecular
//! [`crate::hamiltonian::tasi_eht_hamiltonian::dispersion_response`], with two
//! changes forced by the periodic case: the coefficients are complex, and the
//! occupations are fractional, so the `(n_i - n_j)` weighting cannot be
//! replaced by an occupied/virtual split.
//!
//! # Degeneracies
//!
//! The `1 / (eps_i - eps_j)` is finite only because its numerator carries
//! `(n_i - n_j)`, which vanishes whenever two degenerate bands are equally
//! occupied. Bands that are degenerate *and* differently occupied would make
//! the response undefined; with Fermi smearing that cannot happen, because
//! equal energies give equal occupations by construction.

use ndarray::Array2;

use super::energy::KPointBands;
use crate::numeric::complex_linalg::Complex;

/// Effective matrices to add to `P` and subtract from `W` at one `k` point.
pub(super) struct ResponseAtK {
    /// Added to the density before the real-space back-transform.
    pub density: Array2<Complex>,
    /// Subtracted from the energy-weighted density.
    pub weighted: Array2<Complex>,
}

/// Build the dispersion response at every sampled `k`.
///
/// `population_derivative` is `dE_disp/dh_A`, one entry per atom.
pub(super) fn dispersion_response(
    bands: &[KPointBands],
    ao_to_atom: &[usize],
    population_derivative: &[f64],
) -> Vec<ResponseAtK> {
    bands
        .iter()
        .map(|at_k| {
            let (nao, nband) = at_k.coefficients.dim();
            // Lambda in the AO basis is diagonal, so C^dag Lambda C is formed
            // by scaling rows rather than by two matrix products.
            let mut scaled = Array2::<Complex>::zeros((nao, nband));
            for mu in 0..nao {
                let weight = population_derivative[ao_to_atom[mu]];
                if weight == 0.0 {
                    continue;
                }
                for band in 0..nband {
                    scaled[(mu, band)] = at_k.coefficients[(mu, band)] * weight;
                }
            }
            let adjoint = at_k.coefficients.t().mapv(|z: Complex| z.conj());
            let lambda = adjoint.dot(&scaled);

            let mut density_mo = Array2::<Complex>::zeros((nband, nband));
            let mut weighted_mo = Array2::<Complex>::zeros((nband, nband));
            for i in 0..nband {
                for j in 0..nband {
                    let (ni, nj) = (at_k.occupations[i], at_k.occupations[j]);
                    let (ei, ej) = (at_k.energies[i], at_k.energies[j]);
                    let gap = ei - ej;
                    // Equal occupations contribute nothing, which is also what
                    // keeps the quotient finite at a degeneracy.
                    if (ni - nj).abs() > 1.0e-14 && gap.abs() > 1.0e-10 {
                        density_mo[(i, j)] = lambda[(i, j)] * ((ni - nj) / gap);
                    }
                    weighted_mo[(i, j)] = lambda[(i, j)] * (-0.5 * (ni + nj))
                        + density_mo[(i, j)] * (-0.5 * (ei + ej));
                }
            }
            ResponseAtK {
                density: at_k.coefficients.dot(&density_mo).dot(&adjoint),
                weighted: at_k.coefficients.dot(&weighted_mo).dot(&adjoint),
            }
        })
        .collect()
}
