//! The pCCD orbital gradient, from the response density matrices.
//!
//! ```text
//! g(u,t) = 8 sum_p <up|tp> Gamma_pqpq(u,p)
//!        + 4 sum_p <ut|pp> [ sym(Gamma_ppqq) - Gamma_pqpq ](u,p)
//!        + 4 h(u,t) gamma(u)
//! g <- g^T - g
//! ```
//!
//! # Sign convention
//!
//! The expression above is PyBEST's, which antisymmetrises the other way round
//! because its rotation is the opposite sense from `C exp(kappa)` used here.
//! Taking `g^T - g` makes the returned matrix the true derivative
//! `dE/dkappa(p,q)` for `C -> C exp(kappa)`, which is what the
//! finite-difference test measures and what lets the optimiser step along
//! `-g/H`. Getting this backwards produces a gradient that is exactly right in
//! magnitude and uphill in direction -- the line search then rejects every
//! step and the optimisation stalls at the starting point while reporting a
//! large gradient, which looks like a convergence problem rather than a sign
//! error.
//!
//! # Why this is the total derivative, not a partial one
//!
//! pCCD is not variational in its amplitudes, so `dE/dt` is nonzero and a naive
//! partial derivative with respect to the orbitals would be wrong by a
//! `dE/dt * dt/dkappa` term. The Lambda multipliers are chosen precisely to
//! annihilate it: the Lagrangian is stationary in `t`, so the gradient built
//! from the *response* density matrices is the full derivative of the converged
//! energy. Building it from the ordinary (PS2-like) densities instead gives a
//! different, wrong number -- which is why `rdm.rs` takes `z` and not only `t`.
//!
//! # Cost
//!
//! QuAcK writes this as a five-deep `p,q,r,s,t` loop over a dense `N^4` 2-RDM.
//! With the density block-sparse the same object is two contractions of `N^3`
//! integrals against `N^2` densities, plus an `N^2` one-electron term. The
//! `N^3` integral tensors are the only things in a pCCD calculation larger than
//! `N^2`, and they are needed only here.

use anyhow::{ensure, Result};
use ndarray::Array2;

use super::integral_assembly::PccdGradientIntegrals;
use super::integral_set::PccdIntegralSet;
use super::rdm::PccdDensityMatrices;

/// Builds the antisymmetric orbital gradient `g(u,t)`.
pub(super) fn orbital_gradient(
    integrals: &PccdIntegralSet,
    gradient_integrals: &PccdGradientIntegrals,
    densities: &PccdDensityMatrices,
) -> Result<Array2<f64>> {
    let orbitals = integrals.orbitals();
    ensure!(
        gradient_integrals.pair_hop.dim() == (orbitals, orbitals, orbitals),
        "the pCCD gradient integrals are {:?} for {orbitals} orbitals",
        gradient_integrals.pair_hop.dim()
    );
    ensure!(
        densities.pqpq.dim() == (orbitals, orbitals),
        "the pCCD density matrices are {:?} for {orbitals} orbitals",
        densities.pqpq.dim()
    );

    let averaged = densities.averaged();
    let mut gradient = Array2::<f64>::zeros((orbitals, orbitals));

    for u in 0..orbitals {
        for t in 0..orbitals {
            let mut value = 0.0;
            for p in 0..orbitals {
                value += 8.0 * gradient_integrals.pair_hop[(u, t, p)] * densities.pqpq[(u, p)];
                value += 4.0 * gradient_integrals.pair_open[(u, t, p)] * averaged[(u, p)];
            }
            value += 4.0 * integrals.one_electron[(u, t)] * densities.one_particle[u];
            gradient[(u, t)] = value;
        }
    }

    // The rotation generator is antisymmetric, so only the antisymmetric part
    // of the derivative is a direction; this is what makes g(p,p) vanish. The
    // order is `g^T - g`, not `g - g^T`: see the sign convention note above.
    let transposed = gradient.t().to_owned();
    gradient = transposed - gradient;
    Ok(gradient)
}

/// Largest absolute gradient element, the convergence measure.
pub(super) fn gradient_norm(gradient: &Array2<f64>) -> f64 {
    gradient.iter().fold(0.0f64, |acc, g| acc.max(g.abs()))
}
