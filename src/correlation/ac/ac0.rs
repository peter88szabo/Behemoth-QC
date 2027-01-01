//! AC0: the linearised adiabatic-connection integrand, analytically.
//!
//! # Formula
//!
//! `E_AC0 = 1/2 W'(0)` with `W(alpha) = Tr{(G^alpha - G^0) g}'`. Differentiating
//! the covariance at alpha = 0 (the Sylvester equation of guide eq. 5.2,
//! `(G0 K+0) G1 + G1 (K+0 G0) = K-1 - G0 K+1 G0`) and solving it in the basis of
//! the alpha = 0 modes `U = X+Y`, `V = X-Y` (`U^T V = 1`) gives
//!
//! ```text
//! G1 = U [ (V^T K_-^(1) V - U^T K_+^(1) U)_{mu nu} / (Omega_mu + Omega_nu) ] U^T
//! E_AC0 = 1/2 sum_{mu nu} (U^T g' U)_{mu nu} (V^T K_-^(1) V - U^T K_+^(1) U)_{mu nu} / (Omega_mu + Omega_nu)
//! ```
//!
//! `g'` is the pair Coulomb matrix with the active-active x active-active block
//! removed (the energy prime). No individual eigenvector is differentiated, so
//! near-degenerate modes are harmless as long as `Omega_mu + Omega_nu` stays
//! positive. On an RHF reference (`U = V = 1`, `Omega = eps_a - eps_i`) this is
//! closed-shell MP2 term by term; it is checked against MP2, against the
//! finite-difference slope of the dense integrand, and against GammCor.
//!
//! # Cost
//!
//! `U`, `V` are block diagonal (`zero_coupling`), so the congruences
//! `U^T M U` cost `n_pairs^2 x` (block size); the double sum is `n_pairs^2`.
//! The `n_pairs x n_pairs` matrices `K^(1)` and `g` are the memory bound.
//!
//! # Sector decomposition
//!
//! Every mode lives inside one sector, so the double sum splits exactly by
//! (sector of mu, sector of nu) -- the same blocks GammCor prints, which makes a
//! disagreement with a reference code attributable to one sector pair.

use std::collections::BTreeMap;

use anyhow::{ensure, Result};
use ndarray::Array2;

use super::integrand::primed_out;
use super::pair_space::{PairSpace, Sector};
use super::mode_basis::{congruence, ModeBasis, ModeKernels};
use super::zero_coupling::{BlockModes, ZeroCoupling};

/// The AC0 correlation energy and its split by sector pairs.
#[derive(Debug, Clone)]
pub struct Ac0Energy {
    pub correlation: f64,
    /// Contribution of each unordered pair of sectors (both orders summed).
    pub sectors: BTreeMap<(SectorKey, SectorKey), f64>,
}

/// Ordering key for [`Sector`] in the decomposition map.
pub type SectorKey = u8;

pub fn sector_key(sector: Sector) -> SectorKey {
    match sector {
        Sector::Aa => 0,
        Sector::Oa => 1,
        Sector::Av => 2,
        Sector::Ov => 3,
    }
}

/// `E_AC0` from the alpha = 0 modes, the first-order kernels and `g`.
pub fn ac0_energy(
    zero: &ZeroCoupling,
    pairs: &PairSpace,
    first_plus: &Array2<f64>,
    first_minus: &Array2<f64>,
    pair_coulomb: &Array2<f64>,
) -> Result<Ac0Energy> {
    let n = pairs.len();
    ensure!(
        first_plus.dim() == (n, n) && first_minus.dim() == (n, n) && pair_coulomb.dim() == (n, n),
        "AC0 inputs must be {n} x {n}"
    );
    ac0_energy_from_modes(zero, pairs, &ModeKernels::new(zero, first_plus, first_minus), pair_coulomb)
}

/// `E_AC0` from the first-order kernels already in the mode basis
/// (`mode_basis::ModeKernels`, shared with ACn).
pub fn ac0_energy_from_modes(zero: &ZeroCoupling, pairs: &PairSpace, modes: &ModeKernels, pair_coulomb: &Array2<f64>) -> Result<Ac0Energy> {
    let n = pairs.len();
    ensure!(modes.minus.dim() == (n, n) && pair_coulomb.dim() == (n, n), "AC0 inputs must be {n} x {n}");
    // The energy prime: drop the all-active block of g.
    let mut primed = pair_coulomb.clone();
    for i in 0..n {
        for j in 0..n {
            if primed_out(pairs, i, j) {
                primed[(i, j)] = 0.0;
            }
        }
    }
    let g_modes = congruence(zero, &primed, ModeBasis::U);

    let mut mode_sector = vec![0; n];
    for block in &zero.blocks {
        let key = match block {
            BlockModes::Dense { sector, .. } => sector_key(*sector),
            BlockModes::Diagonal { .. } => sector_key(Sector::Ov),
        };
        for k in 0..block.len() {
            mode_sector[block.start() + k] = key;
        }
    }

    let omega = &zero.omega;
    let mut correlation = 0.0;
    let mut sectors = BTreeMap::new();
    for mu in 0..n {
        for nu in 0..n {
            let term = 0.5 * g_modes[(mu, nu)] * (modes.minus[(mu, nu)] - modes.plus[(mu, nu)]) / (omega[mu] + omega[nu]);
            correlation += term;
            let (a, b) = (mode_sector[mu], mode_sector[nu]);
            *sectors.entry((a.min(b), a.max(b))).or_insert(0.0) += term;
        }
    }
    Ok(Ac0Energy { correlation, sectors })
}
