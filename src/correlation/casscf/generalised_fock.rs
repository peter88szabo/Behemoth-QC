//! The generalised Fock matrix and the orbital gradient.
//!
//! Helgaker, Jorgensen and Olsen, *Molecular Electronic-Structure Theory*,
//! chapter 12. The same decomposition PySCF's `mc.get_grad()` uses, so the
//! pieces can be compared term by term and not only through the final number.
//!
//! ```text
//! F^I_mn = h_mn + sum_i [ 2 (mn|ii) - (mi|in) ]                inactive Fock
//! F^A_mn = sum_uv gamma_uv [ (mn|uv) - (1/2)(mu|vn) ]          active Fock
//!
//! F_in = 2 ( F^I_in + F^A_in )                                 i inactive
//! F_un = sum_v gamma_uv F^I_nv + sum_vwx Gamma_uvwx (nv|wx)    u active
//! F_an = 0                                                     a virtual
//!
//! g = 2 ( F^T - F )
//! ```
//!
//! # The sign
//!
//! Textbooks write `g = 2(F - F^T)`, for a rotation defined the other way
//! round. Behemoth steps orbitals as `C -> C exp(kappa)`
//! ([`crate::solver::orbital_rotation`]), so the derivative with respect to
//! that `kappa` is `2(F^T - F)`. pCCD's orbital gradient carries the same
//! correction and the same warning: getting it backwards produces a gradient
//! that is exactly right in magnitude and uphill in direction, so the line
//! search rejects every step and the optimisation stalls at the starting point
//! while reporting a large gradient -- which reads as a convergence problem
//! rather than a sign error. The finite-difference test is what distinguishes
//! them.
//!
//! # Why the gradient is antisymmetric
//!
//! The orbitals are stepped as `C -> C exp(kappa)` with `kappa` antisymmetric,
//! so only the antisymmetric part of `dE/dC` is a direction the parameterisation
//! can move along. `F - F^T` projects onto it. The symmetric part is not an
//! error term to be recovered; it corresponds to a change of orbital norm,
//! which the exponential parameterisation excludes by construction.
//!
//! # Which integrals this needs
//!
//! Not the active-space Hamiltonian: that has the inactive orbitals folded away
//! into a scalar and a one-body term, which is exactly the information the
//! orbital gradient is about. What is needed is the block `(n v|w x)` with `n`
//! running over *all* molecular orbitals and `v, w, x` active -- a
//! `n_mo * n_act^3` object, which is small even when the CI space is not.

use anyhow::{ensure, Result};
use ndarray::{Array2, Array4};

use super::packed_contraction::coulomb_batch;
use crate::hamiltonian::hartree_fock::build_fock_matrix_with_exact_exchange_fraction;
use super::integral_source::CasscfIntegralSource;
use crate::molecule_integrals::PackedAoEri;

/// Everything the orbital gradient needs that is not a density matrix.
pub struct OrbitalGradientInput<'a> {
    /// AO to MO coefficients, `n_ao * n_mo`.
    pub molecular_orbitals: &'a Array2<f64>,
    /// One-electron Hamiltonian in the AO basis.
    pub core_hamiltonian: &'a Array2<f64>,
    pub ao_eris: &'a dyn CasscfIntegralSource,
    /// Doubly occupied orbitals outside the active space.
    pub inactive: &'a [usize],
    /// Active orbitals, in the order the density matrices use.
    pub active: &'a [usize],
}

/// The generalised Fock matrix and the gradient built from it.
pub struct OrbitalGradient {
    /// `F_mn`, not symmetric.
    pub generalised_fock: Array2<f64>,
    /// `g = 2 (F^T - F)`, antisymmetric; the derivative for `C -> C exp(kappa)`.
    pub gradient: Array2<f64>,
    /// Diagonal of the orbital Hessian, `d^2 E / d kappa_pq^2`.
    ///
    /// Only the entries for rotations between different orbital classes are
    /// meaningful; the rest are zero, as their curvature is.
    pub hessian_diagonal: Array2<f64>,
    /// `F^I` in the MO basis (`h` plus the inactive-density `J - K/2`).
    pub inactive_fock: Array2<f64>,
    /// `F^A` in the MO basis (the active-density `J - K/2`, no `h`).
    pub active_fock: Array2<f64>,
}

impl OrbitalGradient {
    /// Largest absolute element, the usual convergence measure.
    pub fn max_abs(&self) -> f64 {
        self.gradient
            .iter()
            .fold(0.0_f64, |worst, value| worst.max(value.abs()))
    }
}

/// `C^T A C` for an AO-basis matrix.
fn to_molecular_basis(ao_matrix: &Array2<f64>, coefficients: &Array2<f64>) -> Array2<f64> {
    coefficients.t().dot(ao_matrix).dot(coefficients)
}

/// The block `(n v | w x)`: one general index, three active.
///
/// Built from `n_act (n_act + 1)/2` batched Coulomb matrices rather than
/// `n_act^2` independent sweeps of the integral tensor; see
/// [`super::packed_contraction`] for why the two are the same quantity and
/// why half of them are duplicates.
pub(super) fn general_active_integrals(
    coefficients: &Array2<f64>,
    active: &[usize],
    eris: &dyn CasscfIntegralSource,
) -> Result<Array4<f64>> {
    let n_ao = coefficients.nrows();
    let n_mo = coefficients.ncols();
    let n_act = active.len();

    // D^{wx} = (C_w C_x^T + C_x C_w^T)/2, the part of C_w C_x^T that the
    // integrals' kappa <-> lambda symmetry does not annihilate.
    let mut densities = Vec::with_capacity(n_act * (n_act + 1) / 2);
    for (w_local, &w) in active.iter().enumerate() {
        for &x in active.iter().take(w_local + 1) {
            let mut density = Array2::<f64>::zeros((n_ao, n_ao));
            for mu in 0..n_ao {
                for nu in 0..n_ao {
                    density[(mu, nu)] = 0.5
                        * (coefficients[(mu, w)] * coefficients[(nu, x)]
                            + coefficients[(mu, x)] * coefficients[(nu, w)]);
                }
            }
            densities.push(density);
        }
    }
    let half = eris.coulomb_batch(&densities)?;

    let mut active_coefficients = Array2::<f64>::zeros((n_ao, n_act));
    for (local, &orbital) in active.iter().enumerate() {
        active_coefficients
            .column_mut(local)
            .assign(&coefficients.column(orbital));
    }

    let mut out = Array4::<f64>::zeros((n_mo, n_act, n_act, n_act));
    let mut index = 0;
    for w_local in 0..n_act {
        for x_local in 0..=w_local {
            // (n v | w x) = C^T half^{wx} C_act.
            let block = coefficients
                .t()
                .dot(&half[index])
                .dot(&active_coefficients);
            for n in 0..n_mo {
                for v_local in 0..n_act {
                    let value = block[(n, v_local)];
                    out[(n, v_local, w_local, x_local)] = value;
                    out[(n, v_local, x_local, w_local)] = value;
                }
            }
            index += 1;
        }
    }
    Ok(out)
}

/// Builds the generalised Fock matrix and the orbital gradient.
///
/// Builds the density-independent integrals itself; a caller that already has
/// them for these orbitals (the drivers do, from the CI step) should use
/// [`orbital_gradient_with_integrals`].
pub fn orbital_gradient(
    input: &OrbitalGradientInput,
    one_particle: &Array2<f64>,
    two_particle: &Array4<f64>,
) -> Result<OrbitalGradient> {
    let integrals = super::orbital_integrals::OrbitalIntegrals::build(
        input.molecular_orbitals,
        input.core_hamiltonian,
        0.0,
        input.ao_eris,
        input.inactive,
        input.active,
    )?;
    orbital_gradient_with_integrals(input, &integrals, one_particle, two_particle)
}

/// The gradient from the CI step's integrals when there are any, otherwise
/// from integrals built here.
pub fn orbital_gradient_reusing(
    input: &OrbitalGradientInput,
    integrals: Option<&super::orbital_integrals::OrbitalIntegrals>,
    one_particle: &Array2<f64>,
    two_particle: &Array4<f64>,
) -> Result<OrbitalGradient> {
    match integrals {
        Some(integrals) => orbital_gradient_with_integrals(input, integrals, one_particle, two_particle),
        None => orbital_gradient(input, one_particle, two_particle),
    }
}

/// As [`orbital_gradient`], with the inactive Fock and `(n v|w x)` supplied.
pub fn orbital_gradient_with_integrals(
    input: &OrbitalGradientInput,
    integrals: &super::orbital_integrals::OrbitalIntegrals,
    one_particle: &Array2<f64>,
    two_particle: &Array4<f64>,
) -> Result<OrbitalGradient> {
    let coefficients = input.molecular_orbitals;
    let (n_ao, n_mo) = coefficients.dim();
    let n_act = input.active.len();
    ensure!(
        one_particle.dim() == (n_act, n_act),
        "one-particle density is {:?} but the active space has {n_act} orbitals",
        one_particle.dim()
    );
    ensure!(
        input.core_hamiltonian.dim() == (n_ao, n_ao),
        "core Hamiltonian does not match the AO dimension"
    );
    ensure!(
        integrals.inactive_fock.dim() == (n_mo, n_mo) && integrals.general.dim() == (n_mo, n_act, n_act, n_act),
        "supplied orbital integrals do not match these orbitals"
    );

    // Active density from the one-particle density matrix.
    let mut active_density = Array2::<f64>::zeros((n_ao, n_ao));
    for (u_local, &u) in input.active.iter().enumerate() {
        for (v_local, &v) in input.active.iter().enumerate() {
            let g = one_particle[(u_local, v_local)];
            if g == 0.0 {
                continue;
            }
            for mu in 0..n_ao {
                for nu in 0..n_ao {
                    active_density[(mu, nu)] += g * coefficients[(mu, u)] * coefficients[(nu, v)];
                }
            }
        }
    }

    // `h + J - K/2` for one symmetric AO density is precisely the restricted
    // Fock matrix; the SCF builder traverses only the unique integrals and is
    // parallel, so the active Fock is built with a zero one-electron part.
    let active_fock_ao = input.ao_eris.fock(&Array2::<f64>::zeros((n_ao, n_ao)), &active_density)?;

    let inactive_fock = integrals.inactive_fock.clone();
    let active_fock = to_molecular_basis(&active_fock_ao, coefficients);
    let general = &integrals.general;

    let mut fock = Array2::<f64>::zeros((n_mo, n_mo));
    for &i in input.inactive {
        for n in 0..n_mo {
            fock[(i, n)] = 2.0 * (inactive_fock[(i, n)] + active_fock[(i, n)]);
        }
    }
    // `Q_{n u} = sum_vwx Gamma_uvwx (n v | w x)`, kept rather than folded
    // straight into the generalised Fock: it is the two-electron part of the
    // active-orbital Hessian diagonal as well as of the gradient, and it is
    // the expensive term in both.
    let mut q_matrix = Array2::<f64>::zeros((n_mo, n_act));
    for u_local in 0..n_act {
        for n in 0..n_mo {
            let mut value = 0.0;
            for v_local in 0..n_act {
                for w_local in 0..n_act {
                    for x_local in 0..n_act {
                        let gamma2 = two_particle[(u_local, v_local, w_local, x_local)];
                        if gamma2 == 0.0 {
                            continue;
                        }
                        value += gamma2 * general[(n, v_local, w_local, x_local)];
                    }
                }
            }
            q_matrix[(n, u_local)] = value;
        }
    }
    for (u_local, &u) in input.active.iter().enumerate() {
        for n in 0..n_mo {
            let mut value = q_matrix[(n, u_local)];
            for (v_local, &v) in input.active.iter().enumerate() {
                value += one_particle[(u_local, v_local)] * inactive_fock[(n, v)];
            }
            fock[(u, n)] = value;
        }
    }

    let mut gradient = Array2::<f64>::zeros((n_mo, n_mo));
    for m in 0..n_mo {
        for n in 0..n_mo {
            gradient[(m, n)] = 2.0 * (fock[(n, m)] - fock[(m, n)]);
        }
    }

    let hessian_diagonal = orbital_hessian_diagonal(
        input,
        one_particle,
        &inactive_fock,
        &active_fock,
        &q_matrix,
    );

    Ok(OrbitalGradient {
        generalised_fock: fock,
        gradient,
        hessian_diagonal,
        inactive_fock,
        active_fock,
    })
}

/// Diagonal of the orbital Hessian, by orbital class.
///
/// The three classes have genuinely different curvature, which is the whole
/// reason this is worth computing rather than approximating. An
/// inactive-virtual rotation moves a full pair of electrons into an empty
/// orbital and its curvature is the bare orbital-energy difference; a rotation
/// touching an active orbital is weighted by how occupied that orbital is
/// (`gamma_pp`, anywhere between 0 and 2) and carries the two-electron term
/// `Q`. Approximating all three by the orbital-energy difference gets the
/// inactive-virtual block right and the other two badly wrong -- and in a
/// CAS(6,6) with twelve inactive orbitals, those two blocks are 144 of the
/// 180 rotations.
///
/// Expressions as in MRCC's `mk_hessdiag` (`hessgrad.f`), which is the
/// standard CASSCF diagonal (Helgaker ch. 12).
fn orbital_hessian_diagonal(
    input: &OrbitalGradientInput,
    one_particle: &Array2<f64>,
    inactive_fock: &Array2<f64>,
    active_fock: &Array2<f64>,
    q_matrix: &Array2<f64>,
) -> Array2<f64> {
    let n_mo = inactive_fock.nrows();
    let n_act = input.active.len();

    // Class lookup, and the active-space local index where there is one.
    let mut is_inactive = vec![false; n_mo];
    for &i in input.inactive {
        is_inactive[i] = true;
    }
    let mut active_local = vec![usize::MAX; n_mo];
    for (local, &u) in input.active.iter().enumerate() {
        active_local[u] = local;
    }

    // `sum_r gamma_{r p} F^I_{r p}` for each active p, and the combined
    // closed-shell Fock diagonal, both used more than once below.
    let combined = |p: usize| inactive_fock[(p, p)] + active_fock[(p, p)];
    let active_trace = |p_local: usize, p: usize| -> f64 {
        (0..n_act)
            .map(|r_local| one_particle[(r_local, p_local)] * inactive_fock[(input.active[r_local], p)])
            .sum()
    };

    let mut diagonal = Array2::<f64>::zeros((n_mo, n_mo));
    for p in 0..n_mo {
        for q in 0..p {
            let p_active = active_local[p] != usize::MAX;
            let q_active = active_local[q] != usize::MAX;
            let value = if p_active && is_inactive[q] {
                let p_local = active_local[p];
                4.0 * (combined(p) - combined(q))
                    + 2.0 * one_particle[(p_local, p_local)] * combined(q)
                    - 2.0 * (q_matrix[(p, p_local)] + active_trace(p_local, p))
            } else if is_inactive[q] && !p_active {
                // virtual p, inactive q
                4.0 * (combined(p) - combined(q))
            } else if q_active && !p_active {
                // virtual p, active q
                let q_local = active_local[q];
                2.0 * one_particle[(q_local, q_local)] * combined(p)
                    - 2.0 * (active_trace(q_local, q) + q_matrix[(q, q_local)])
            } else {
                // Same class: the energy is invariant, so the curvature is zero
                // and the driver excludes these rotations anyway.
                0.0
            };
            diagonal[(p, q)] = value;
            diagonal[(q, p)] = value;
        }
    }
    diagonal
}
