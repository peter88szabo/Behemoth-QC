//! The open-shell Tamm-Dancoff Bethe-Salpeter matrix.
//!
//! # There is no singlet and no triplet here
//!
//! A closed-shell reference has a spin-adapted basis, so its excitations sort
//! cleanly into singlets and triplets and the two are solved separately. An
//! unrestricted reference has neither: `alpha -> alpha` and `beta -> beta`
//! excitations mix through the Coulomb term, and the eigenvectors come out as
//! whatever combination the reference supports. These are the
//! **spin-conserved** excitations, and `<S^2>` of each is a property to be
//! computed afterwards, not a label to be assigned beforehand.
//!
//! Spin-flip excitations (`alpha -> beta`) are a separate block that this file
//! does not build.
//!
//! # The matrix
//!
//! With `sigma` and `tau` running over the two spin channels:
//!
//! ```text
//! A^(st)_ia,jb = (e_a^s - e_i^s) d_ij d_ab d_st
//!              + (ia^s|jb^t)
//!              - d_st (ij^s|ab^s)
//!              + d_st 2 sum_m rho^s_ij rho^s_ab Om_m/(Om_m^2 + eta^2)
//! ```
//!
//! Note the Coulomb term has **no factor of two** and is present for *both*
//! same- and opposite-spin blocks, while exchange and screening appear only on
//! the diagonal blocks. The closed-shell singlet factor of two is precisely
//! the sum over `tau` performed in advance; doing both is a double count.

use anyhow::{ensure, Result};
use ndarray::Array2;

use crate::correlation::gw::{GwIntegrals, OrbitalWindow};
use crate::numeric::linalg::{Backend, LinAlg};

/// Builds the spin-conserved Tamm-Dancoff `A` matrix.
///
/// `quasiparticle_energies` are per spin, indexed by each channel's screening
/// window; `windows` are those screening windows; `kernel` is the output of
/// [`super::static_kernel_unrestricted::unrestricted_static_screened_kernel`].
pub fn unrestricted_bse_tda_matrix(
    integrals: &dyn GwIntegrals,
    quasiparticle_energies: [&[f64]; 2],
    windows: [&OrbitalWindow; 2],
    kernel: &Array2<f64>,
) -> Result<Array2<f64>> {
    let alpha_pairs = windows[0].particle_hole_dimension();
    let total_pairs = alpha_pairs + windows[1].particle_hole_dimension();
    ensure!(
        kernel.dim() == (total_pairs, total_pairs),
        "the static kernel is {:?} but the combined particle-hole space is {total_pairs}",
        kernel.dim()
    );
    for spin in 0..2 {
        ensure!(
            quasiparticle_energies[spin].len() == windows[spin].active_orbital_count(),
            "the spin-{spin} quasiparticle energies cover {} orbitals but its screening window \
             has {}",
            quasiparticle_energies[spin].len(),
            windows[spin].active_orbital_count()
        );
    }

    let mut matrix = kernel.clone();

    // Coulomb couples every spin pair; exchange and the diagonal only match.
    for bra in 0..2 {
        let bra_occupied = windows[bra].active_occupied_count();
        let bra_virtuals = windows[bra].active_virtual_count();
        let bra_offset = bra * alpha_pairs;

        for ket in 0..2 {
            let ket_occupied = windows[ket].active_occupied_count();
            let ket_virtuals = windows[ket].active_virtual_count();
            let ket_offset = ket * alpha_pairs;

            let coulomb = integrals.occupied_virtual_pairs(bra, ket)?;
            ensure!(
                coulomb.dim() == (bra_occupied, bra_virtuals, ket_occupied, ket_virtuals),
                "the ({bra},{ket}) (ia|jb) block came back as {:?}",
                coulomb.dim()
            );

            for i in 0..bra_occupied {
                for a in 0..bra_virtuals {
                    let ia = bra_offset + i * bra_virtuals + a;
                    for j in 0..ket_occupied {
                        for b in 0..ket_virtuals {
                            let jb = ket_offset + j * ket_virtuals + b;
                            matrix[(ia, jb)] += coulomb[(i, a, j, b)];
                        }
                    }
                }
            }
        }

        // Exchange and the orbital-energy diagonal: same spin only.
        let exchange = integrals.occupied_occupied_virtual_virtual(bra, bra)?;
        ensure!(
            exchange.dim() == (bra_occupied, bra_occupied, bra_virtuals, bra_virtuals),
            "the ({bra},{bra}) (ij|ab) block came back as {:?}",
            exchange.dim()
        );
        for i in 0..bra_occupied {
            for a in 0..bra_virtuals {
                let ia = bra_offset + i * bra_virtuals + a;
                for j in 0..bra_occupied {
                    for b in 0..bra_virtuals {
                        let jb = bra_offset + j * bra_virtuals + b;
                        matrix[(ia, jb)] -= exchange[(i, j, a, b)];
                    }
                }
                matrix[(ia, ia)] += quasiparticle_energies[bra][bra_occupied + a]
                    - quasiparticle_energies[bra][i];
            }
        }
    }
    Ok(matrix)
}

/// A solved open-shell Tamm-Dancoff problem.
#[derive(Clone, Debug)]
pub struct UnrestrictedBseTdaSolution {
    /// Excitation energies in hartree, ascending.
    pub excitations: Vec<f64>,
    /// Transition amplitudes, one row per state, spanning both spin blocks.
    pub amplitudes: Array2<f64>,
    /// Where the beta block starts in the pair index.
    pub alpha_pairs: usize,
}

impl UnrestrictedBseTdaSolution {
    /// Fraction of a state's weight carried by the alpha channel.
    ///
    /// Not a spin quantum number, but the cheapest useful diagnostic of one:
    /// a state near 0.5 is genuinely mixed, one near 0 or 1 is localised in a
    /// single channel and is usually the sign of a spin-contaminated
    /// reference rather than of physics.
    pub fn alpha_weight(&self, state: usize) -> Option<f64> {
        if state >= self.amplitudes.nrows() {
            return None;
        }
        let row = self.amplitudes.row(state);
        let total: f64 = row.iter().map(|value| value * value).sum();
        if total == 0.0 {
            return Some(0.0);
        }
        let alpha: f64 = row
            .iter()
            .take(self.alpha_pairs)
            .map(|value| value * value)
            .sum();
        Some(alpha / total)
    }
}

/// Diagonalises the open-shell Tamm-Dancoff matrix.
pub fn solve_unrestricted_bse_tda(
    matrix: &Array2<f64>,
    alpha_pairs: usize,
) -> Result<UnrestrictedBseTdaSolution> {
    let linalg = LinAlg::new(Backend::Auto)?;
    let (values, vectors) = linalg.eigh_divide_conquer(matrix)?;

    if let Some((index, &lowest)) = values
        .iter()
        .enumerate()
        .min_by(|left, right| left.1.total_cmp(right.1))
    {
        ensure!(
            lowest >= 0.0,
            "the open-shell Tamm-Dancoff Bethe-Salpeter matrix has a negative eigenvalue \
             ({lowest:.6} Eh at root {index}), so the unrestricted reference is not a minimum \
             and its excitation spectrum is not meaningful"
        );
    }

    let dimension = values.len();
    let mut amplitudes = Array2::<f64>::zeros((dimension, dimension));
    for m in 0..dimension {
        for ia in 0..dimension {
            amplitudes[(m, ia)] = vectors[(ia, m)];
        }
    }
    Ok(UnrestrictedBseTdaSolution {
        excitations: values.to_vec(),
        amplitudes,
        alpha_pairs,
    })
}
