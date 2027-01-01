//! The spin-flip particle-hole response of an unrestricted reference.
//!
//! The spin-conserving unrestricted manifold holds the singlet and only the
//! `M_s = 0` component of the triplet. The `M_s = +-1` components live in the
//! spin-flip manifold, `i_alpha -> a_beta` and `i_beta -> a_alpha`, and an
//! RPAx correlation energy built from the spin-conserving manifold alone is
//! short by exactly those: on closed-shell water/cc-pVDZ the antisymmetrized
//! unrestricted RPAx-ACFD gave `1/2 (S + T)` = -0.155546710 Eh where the
//! restricted one gives `1/2 S + 3/2 T` = -0.277587733 Eh (2026-10-03).
//!
//! Port of QuAcK's `phULR_A` / `phULR_B` with `ispin = 2`. A spin-flip
//! transition density integrates to zero spin, so there is no Coulomb term;
//! what remains is exchange:
//!
//! ```text
//! A(ia_ab, jb_ab) = (e_a(b) - e_i(a)) d_ij d_ab - (i_a j_a | a_b b_b)
//! A(ia_ba, jb_ba) = (e_a(a) - e_i(b)) d_ij d_ab - (i_b j_b | a_a b_a)
//! B(ia_ab, jb_ba) = -(i_a b_a | j_b a_b)
//! B(ia_ba, jb_ab) = -(j_a a_a | i_b b_b)
//! ```
//!
//! Rows are every `alpha -> beta` pair (`i * nv_beta + a`) followed by every
//! `beta -> alpha` pair. The gaps are not required to be positive: across the
//! open shell a spin-flip gap can be small or negative, and the response
//! solver's stability check is the place that reports it, as in QuAcK.

use anyhow::{ensure, Result};
use ndarray::Array2;

use super::integrals::GwIntegrals;
use super::orbital_window::OrbitalWindow;

/// `A`, `B` and the diagonal gaps of the spin-flip manifold.
pub(crate) fn unrestricted_spin_flip_response(
    integrals: &dyn GwIntegrals,
    orbital_energies: &[Vec<f64>; 2],
    windows: &[OrbitalWindow; 2],
) -> Result<(Array2<f64>, Array2<f64>, Vec<f64>)> {
    for spin in 0..2 {
        ensure!(
            orbital_energies[spin].len() == windows[spin].total_orbitals(),
            "spin channel {spin} has {} orbital energies for {} orbitals",
            orbital_energies[spin].len(),
            windows[spin].total_orbitals()
        );
    }
    let occupied = [windows[0].active_occupied(), windows[1].active_occupied()];
    let virtuals = [windows[0].active_virtual(), windows[1].active_virtual()];
    let (oa, ob) = (occupied[0].len(), occupied[1].len());
    let (va, vb) = (virtuals[0].len(), virtuals[1].len());
    let alpha_beta = oa * vb;
    let dimension = alpha_beta + ob * va;

    // Diagonal gaps: alpha occupied -> beta virtual, then beta -> alpha.
    let mut gaps = Vec::with_capacity(dimension);
    for i in occupied[0].clone() {
        for a in virtuals[1].clone() {
            gaps.push(orbital_energies[1][a] - orbital_energies[0][i]);
        }
    }
    for i in occupied[1].clone() {
        for a in virtuals[0].clone() {
            gaps.push(orbital_energies[0][a] - orbital_energies[1][i]);
        }
    }

    let mut a = Array2::<f64>::zeros((dimension, dimension));
    let mut b = Array2::<f64>::zeros((dimension, dimension));

    // A, alpha -> beta block: -(i_a j_a | a_b b_b).
    let exchange_ab = integrals.occupied_occupied_virtual_virtual(0, 1)?;
    ensure!(
        exchange_ab.dim() == (oa, oa, vb, vb),
        "the (alpha alpha | beta beta) occupied-virtual block is {:?}, expected {:?}",
        exchange_ab.dim(),
        (oa, oa, vb, vb)
    );
    for i in 0..oa {
        for x in 0..vb {
            for j in 0..oa {
                for y in 0..vb {
                    a[(i * vb + x, j * vb + y)] = -exchange_ab[(i, j, x, y)];
                }
            }
        }
    }
    // A, beta -> alpha block: -(i_b j_b | a_a b_a).
    let exchange_ba = integrals.occupied_occupied_virtual_virtual(1, 0)?;
    ensure!(
        exchange_ba.dim() == (ob, ob, va, va),
        "the (beta beta | alpha alpha) occupied-virtual block is {:?}, expected {:?}",
        exchange_ba.dim(),
        (ob, ob, va, va)
    );
    for i in 0..ob {
        for x in 0..va {
            for j in 0..ob {
                for y in 0..va {
                    a[(alpha_beta + i * va + x, alpha_beta + j * va + y)] =
                        -exchange_ba[(i, j, x, y)];
                }
            }
        }
    }
    // B couples the two blocks through (i_a b_a | j_b a_b), stored [i, b, j, a].
    let mixed = integrals.occupied_virtual_pairs(0, 1)?;
    ensure!(
        mixed.dim() == (oa, va, ob, vb),
        "the (alpha | beta) occupied-virtual block is {:?}, expected {:?}",
        mixed.dim(),
        (oa, va, ob, vb)
    );
    for i in 0..oa {
        for x in 0..vb {
            let row = i * vb + x;
            for j in 0..ob {
                for y in 0..va {
                    let column = alpha_beta + j * va + y;
                    // Row (i_a -> x_b), column (j_b -> y_a): -(i y | j x).
                    let value = -mixed[(i, y, j, x)];
                    b[(row, column)] = value;
                    b[(column, row)] = value;
                }
            }
        }
    }

    for (pair, gap) in gaps.iter().enumerate() {
        a[(pair, pair)] += gap;
    }
    Ok((a, b, gaps))
}
