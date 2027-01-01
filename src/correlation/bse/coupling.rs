//! The `B` block that the Tamm-Dancoff approximation discards.
//!
//! # The matrix
//!
//! ```text
//! B_ia,jb = c (ia|jb) - (ib|ja) + 4 sum_m rho(i,b,m) rho(a,j,m) Om_m/(Om_m^2 + eta^2)
//! ```
//!
//! with `c = 2` for singlets and `c = 0` for triplets, as in `A`.
//!
//! # Two things that differ from `A`, and both matter
//!
//! **The exchange integral is `(ib|ja)`, not `(ij|ab)`.** The virtual indices
//! are crossed. This needs no new integral block -- it is the same `(ia|jb)`
//! array read at `[i][b][j][a]` -- but reading it at `[i][a][j][b]` by
//! analogy with `A` gives a symmetric-looking matrix and a wrong spectrum.
//!
//! **The screening kernel reads the occupied-virtual corner of `rho`.** `A`
//! contracts `rho(i,j,m) rho(a,b,m)`, occupied-occupied against
//! virtual-virtual; `B` contracts `rho(i,b,m) rho(a,j,m)`, both mixed. So the
//! two together read essentially all of `rho`, which is the concrete reason a
//! full BSE calculation cannot stream the excitation densities the way the GW
//! self-energy could.

use anyhow::{ensure, Result};
use ndarray::{Array2, Array3};

use super::tda::BseSpin;
use crate::correlation::gw::{GwIntegrals, OrbitalWindow};

/// Builds the closed-shell `B` block.
pub fn bse_coupling_matrix<S: ndarray::Data<Elem = f64>>(
    integrals: &dyn GwIntegrals,
    window: &OrbitalWindow,
    density: &ndarray::ArrayBase<S, ndarray::Ix3>,
    excitations: &[f64],
    broadening: f64,
    spin: BseSpin,
) -> Result<Array2<f64>> {
    let occupied = window.active_occupied_count();
    let virtuals = window.active_virtual_count();
    let orbitals = window.active_orbital_count();
    let pairs = window.particle_hole_dimension();
    let states = excitations.len();

    ensure!(
        density.dim() == (orbitals, orbitals, states),
        "the excitation densities are {:?} but this window has {orbitals} active orbitals and \
         {states} excitations",
        density.dim()
    );
    ensure!(
        broadening >= 0.0,
        "the kernel broadening must not be negative, got {broadening}"
    );

    let coulomb_block = integrals.occupied_virtual_pairs(0, 0)?;
    ensure!(
        coulomb_block.dim() == (occupied, virtuals, occupied, virtuals),
        "the (ia|jb) block came back as {:?}",
        coulomb_block.dim()
    );

    let weights = pole_weights(excitations, broadening);
    let coulomb = match spin {
        BseSpin::Singlet => 2.0,
        BseSpin::Triplet => 0.0,
    };

    let mut matrix = Array2::<f64>::zeros((pairs, pairs));
    for i in 0..occupied {
        for a in 0..virtuals {
            let ia = i * virtuals + a;
            for j in 0..occupied {
                for b in 0..virtuals {
                    let jb = j * virtuals + b;
                    // `(ib|ja)`: the same block, virtual indices crossed.
                    let mut value =
                        coulomb * coulomb_block[(i, a, j, b)] - coulomb_block[(i, b, j, a)];
                    let mut chi = 0.0;
                    for (m, &weight) in weights.iter().enumerate() {
                        chi += density[(i, occupied + b, m)]
                            * density[(occupied + a, j, m)]
                            * weight;
                    }
                    value += 4.0 * chi;
                    matrix[(ia, jb)] = value;
                }
            }
        }
    }
    Ok(matrix)
}

/// Builds the open-shell `B` block over the combined particle-hole space.
///
/// As in `A`, the Coulomb term couples both spin pairs while exchange and the
/// screening kernel are block diagonal, and the kernel carries a factor two
/// rather than four because the spin sum is explicit.
pub fn unrestricted_bse_coupling_matrix(
    integrals: &dyn GwIntegrals,
    windows: [&OrbitalWindow; 2],
    densities: &[Array3<f64>; 2],
    excitations: &[f64],
    broadening: f64,
) -> Result<Array2<f64>> {
    ensure!(
        broadening >= 0.0,
        "the kernel broadening must not be negative, got {broadening}"
    );
    let alpha_pairs = windows[0].particle_hole_dimension();
    let total_pairs = alpha_pairs + windows[1].particle_hole_dimension();
    let weights = pole_weights(excitations, broadening);

    let mut matrix = Array2::<f64>::zeros((total_pairs, total_pairs));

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
                            if bra == ket {
                                // Exchange and screening: same spin only.
                                matrix[(ia, jb)] -= coulomb[(i, b, j, a)];
                                let density = &densities[bra];
                                let mut chi = 0.0;
                                for (m, &weight) in weights.iter().enumerate() {
                                    chi += density[(i, bra_occupied + b, m)]
                                        * density[(bra_occupied + a, j, m)]
                                        * weight;
                                }
                                matrix[(ia, jb)] += 2.0 * chi;
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(matrix)
}

/// `Om / (Om^2 + eta^2)`, the real part of `1/(Om - i eta)`.
fn pole_weights(excitations: &[f64], broadening: f64) -> Vec<f64> {
    let eta_squared = broadening * broadening;
    excitations
        .iter()
        .map(|&omega| {
            let denominator = omega * omega + eta_squared;
            if denominator == 0.0 {
                0.0
            } else {
                omega / denominator
            }
        })
        .collect()
}
