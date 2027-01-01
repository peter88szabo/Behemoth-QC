//! The statically screened BSE kernel for an open-shell reference.
//!
//! # Two differences from the closed-shell kernel, both easy to get wrong
//!
//! **The factor is two, not four.** The closed-shell kernel carries `4`: one
//! two from the spin sum, one from the pair of poles at `+Om` and `-Om`. An
//! unrestricted calculation sums over spin explicitly, through the two blocks
//! of the particle-hole index, so only the pole factor survives. Carrying the
//! four over produces a kernel twice too strong and a spectrum that is
//! plausible but wrong by an electronvolt or so.
//!
//! **The kernel is block diagonal in spin.** `W_ij,ab` connects an occupied
//! pair to a virtual pair *of the same spin*: the screened interaction is
//! spin-independent, but the orbital-pair densities `rho^sigma(i,j,m)` are
//! not. So the alpha-beta and beta-alpha corners of the `nSt x nSt` kernel are
//! exactly zero, and the Coulomb term in the `A` matrix is the only thing that
//! couples the two channels.
//!
//! The excitations `Om_m` are shared: there is one screening for both spins,
//! built from the combined particle-hole space, exactly as in the GW step.

use anyhow::{ensure, Result};
use ndarray::{Array2, Array3};

use crate::correlation::gw::OrbitalWindow;

/// `+2 sum_m rho^s(i,j,m) rho^s(a,b,m) Om_m / (Om_m^2 + eta^2)`, block
/// diagonal in spin and indexed in the combined particle-hole order.
///
/// `densities` are the two spin channels' `rho^s(p,q,m)` over their screening
/// windows, and `windows` are those screening windows.
pub fn unrestricted_static_screened_kernel(
    densities: &[Array3<f64>; 2],
    excitations: &[f64],
    windows: [&OrbitalWindow; 2],
    broadening: f64,
) -> Result<Array2<f64>> {
    ensure!(
        broadening >= 0.0,
        "the kernel broadening must not be negative, got {broadening}"
    );
    let states = excitations.len();
    let alpha_pairs = windows[0].particle_hole_dimension();
    let total_pairs = alpha_pairs + windows[1].particle_hole_dimension();

    let eta_squared = broadening * broadening;
    let weights: Vec<f64> = excitations
        .iter()
        .map(|&omega| {
            let denominator = omega * omega + eta_squared;
            if denominator == 0.0 {
                0.0
            } else {
                omega / denominator
            }
        })
        .collect();

    let mut kernel = Array2::<f64>::zeros((total_pairs, total_pairs));

    for spin in 0..2 {
        let window = windows[spin];
        let occupied = window.active_occupied_count();
        let virtuals = window.active_virtual_count();
        let orbitals = window.active_orbital_count();
        let density = &densities[spin];
        ensure!(
            density.dim() == (orbitals, orbitals, states),
            "the spin-{spin} excitation densities are {:?} but its screening window has \
             {orbitals} active orbitals and there are {states} excitations",
            density.dim()
        );

        // Same contraction as the closed-shell kernel, one spin at a time.
        let mut occupied_block = Array2::<f64>::zeros((occupied * occupied, states));
        for i in 0..occupied {
            for j in 0..occupied {
                for (m, weight) in weights.iter().enumerate() {
                    occupied_block[(i * occupied + j, m)] = density[(i, j, m)] * weight;
                }
            }
        }
        let mut virtual_block = Array2::<f64>::zeros((virtuals * virtuals, states));
        for a in 0..virtuals {
            for b in 0..virtuals {
                for m in 0..states {
                    virtual_block[(a * virtuals + b, m)] =
                        density[(occupied + a, occupied + b, m)];
                }
            }
        }
        let chi = occupied_block.dot(&virtual_block.t());

        let offset = spin * alpha_pairs;
        for i in 0..occupied {
            for a in 0..virtuals {
                let ia = offset + i * virtuals + a;
                for j in 0..occupied {
                    for b in 0..virtuals {
                        let jb = offset + j * virtuals + b;
                        kernel[(ia, jb)] = 2.0 * chi[(i * occupied + j, a * virtuals + b)];
                    }
                }
            }
        }
    }
    Ok(kernel)
}
