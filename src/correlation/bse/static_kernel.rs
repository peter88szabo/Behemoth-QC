//! The statically screened interaction `W_ij,ab(omega = 0)`.
//!
//! # What "static" means here
//!
//! The Bethe-Salpeter kernel is `-W(omega)`, and `W` depends on frequency
//! through the same RPA screening that GW used. Evaluating it at `omega = 0`
//! and treating it as frequency independent is the *static screening
//! approximation*, and it is what essentially every production BSE code does:
//! it turns the Bethe-Salpeter equation into an ordinary Hermitian
//! eigenproblem of the same shape as TDDFT, rather than a non-linear one.
//!
//! The approximation is not free -- it is the reason BSE@GW systematically
//! misplaces states with strong double-excitation character -- but the
//! dynamical correction is a perturbation on top of this, so this is the
//! object to build first.
//!
//! # The formula, and where its factors come from
//!
//! ```text
//! W_ij,ab(0) = (ij|ab) - 4 sum_m rho(i,j,m) rho(a,b,m) Om_m / (Om_m^2 + eta^2)
//! ```
//!
//! The correlation part is what this file computes, with the sign QuAcK's
//! `RGW_phBSE_static_kernel_A` uses: it returns the quantity that is **added**
//! to the `A` matrix, which is `-W`'s correlation piece, namely
//! `+4 sum_m rho rho Om / (Om^2 + eta^2)`.
//!
//! The factor four is two independent twos. One is the spin sum, the same one
//! that appears in the GW self-energy. The other is the pair of poles at
//! `+Om_m` and `-Om_m`: at `omega = 0` both contribute `-1/Om_m`, so they add
//! rather than cancel.
//!
//! `eta` regularises the `Om_m -> 0` limit and is normally zero. It enters as
//! `Om/(Om^2 + eta^2)` rather than `1/Om`, which is the real part of
//! `1/(Om - i eta)`; at `eta = 0` the two agree exactly.
//!
//! # Which blocks of `rho` this reads
//!
//! `rho(i,j,m)` and `rho(a,b,m)` -- the occupied-occupied and virtual-virtual
//! corners. This is exactly the part of `rho` that GW's own total-energy path
//! never touches, which is why the excitation densities have to be retained in
//! full for BSE even though `Ec^GM` needed only the occupied-virtual block.

use anyhow::{ensure, Result};
use ndarray::{s, Array2, ArrayBase, Data, Ix3};

use crate::correlation::gw::OrbitalWindow;

/// `+4 sum_m rho(i,j,m) rho(a,b,m) Om_m / (Om_m^2 + eta^2)`, indexed
/// `(ia, jb)` in the composite particle-hole order.
///
/// This is the correlation part of `-W_ij,ab(0)`: add it to the `A` matrix.
///
/// `density` is the full `rho(p,q,m)` over the screening window's active
/// orbitals, `excitations` are its `Om_m`, and `window` is the screening
/// window whose particle-hole space the result is indexed in.
/// A view into a wider Green's-function window is sufficient. Energies,
/// broadening and the returned matrix elements are in Hartree.
pub fn static_screened_kernel<S: Data<Elem = f64>>(
    density: &ArrayBase<S, Ix3>,
    excitations: &[f64],
    window: &OrbitalWindow,
    broadening: f64,
) -> Result<Array2<f64>> {
    let occupied = window.active_occupied_count();
    let virtuals = window.active_virtual_count();
    let orbitals = window.active_orbital_count();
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

    // Weight the small occupied block once, then borrow virtual panels.
    let eta_squared = broadening * broadening;
    let weights: Vec<f64> = excitations
        .iter()
        .map(|&omega| {
            let denominator = omega * omega + eta_squared;
            // A vanishing excitation with no broadening contributes nothing
            // rather than an infinity: `rho` vanishes with it.
            if denominator == 0.0 {
                0.0
            } else {
                omega / denominator
            }
        })
        .collect();

    let mut occupied_block = Array2::<f64>::zeros((occupied * occupied, states));
    for i in 0..occupied {
        for j in 0..occupied {
            for (m, weight) in weights.iter().enumerate() {
                occupied_block[(i * occupied + j, m)] = density[(i, j, m)] * weight;
            }
        }
    }

    Ok(contract_virtual_panels(density, &occupied_block, occupied, 4.0))
}

/// Contract dimensionless occupied weights [ij,m] with rho[a,b,m] in
/// hartree. The caller supplies the spin/time factor (4 for ordinary
/// spectral screening).
/// Only one virtual panel is materialized at a time, even when rho is a
/// strided slice of a wider Green-function window.
pub(super) fn contract_virtual_panels<S: Data<Elem = f64>>(
    density: &ArrayBase<S, Ix3>,
    occupied_block: &Array2<f64>,
    occupied: usize,
    factor: f64,
) -> Array2<f64> {
    let virtuals = density.dim().0 - occupied;
    let pairs = occupied * virtuals;
    // Restrict W intermediates to the required blocks, as in MolGW
    // m_build_bse. Here a fixed a leaves only o² v extra values live.
    let mut kernel = Array2::<f64>::zeros((pairs, pairs));
    let mut chi = Array2::<f64>::zeros((occupied * occupied, virtuals));
    for a in 0..virtuals {
        let panel = density.slice(s![occupied + a, occupied.., ..]);
        ndarray::linalg::general_mat_mul(1.0, occupied_block, &panel.t(), 0.0, &mut chi);
        for i in 0..occupied {
            let ia = i * virtuals + a;
            for j in 0..occupied {
                for b in 0..virtuals {
                    let jb = j * virtuals + b;
                    kernel[(ia, jb)] = factor * chi[(i * occupied + j, b)];
                }
            }
        }
    }
    kernel
}
