//! The right-hand side of the Z-vector equation, and the energy-weighted
//! difference density.
//!
//! Scalmani *et al.*, *J. Chem. Phys.* **124**, 094107 (2006), Eqs. (15)-(17),
//! which write Furche and Ahlrichs' Eq. (21) in a form that is easier to
//! implement without ambiguity.
//!
//! # The Lagrangian
//!
//! The Z-vector equation is
//!
//! ```text
//! (A+B) Z = L
//! ```
//!
//! with the right-hand side
//!
//! ```text
//! L_ai = C1_ai - C2_ai + G+_ai[T]
//!
//! C1_ai = sum_b (X+Y)_bi G+_ba[(X+Y)] + sum_b (X-Y)_bi G-_ba[(X-Y)]
//! C2_ai = sum_j (X+Y)_aj G+_ij[(X+Y)] + sum_j (X-Y)_aj G-_ij[(X-Y)]
//! ```
//!
//! `G+` and `G-` are the same Fock-like response kernels the coupled operator
//! applies; the only difference here is *where they are projected*. The
//! response equations need the occupied-virtual block; `C1` needs the
//! virtual-virtual block `G+_ba`, and `C2` the occupied-occupied block
//! `G+_ij`. That is why
//! [`CoupledOperator::ao_responses`](super::super::coupled_operator::CoupledOperator::ao_responses)
//! exists: one kernel, projected three ways, rather than three kernels.
//!
//! `G+_ai[T]` is the response to the unrelaxed difference density, whose
//! occupied-occupied and virtual-virtual blocks come straight from the
//! transition vectors.

use anyhow::{ensure, Context, Result};
use ndarray::Array2;

use super::super::coupled_operator::CoupledOperator;
use super::difference_density::DifferenceDensities;
use super::spin_blocks::SpinBlocks;
use crate::numeric::linalg::{Backend, LinAlg};

/// Orbital rotations of the SCF determinant differentiate its own Fock
/// operator. Transition-density rotations differentiate the response model.
/// These coincide for a common integral approximation. The two operators
/// always share orbital ordering, spin convention, XC grid and solvent.
/// See Furche and Ahlrichs, JCP 117, 7433 (2002), Eqs. 21, 24 and 25.
/// A single operator remains sufficient for matched models and TDHF tests.
#[derive(Clone, Copy)]
pub(crate) struct GradientKernels<'a> {
    pub reference: &'a dyn CoupledOperator,
    pub response: &'a dyn CoupledOperator,
}

impl<'a, T: CoupledOperator> From<&'a T> for GradientKernels<'a> {
    fn from(common: &'a T) -> Self {
        Self { reference: common, response: common }
    }
}

impl<'a> From<&'a dyn CoupledOperator> for GradientKernels<'a> {
    fn from(common: &'a dyn CoupledOperator) -> Self {
        Self { reference: common, response: common }
    }
}

/// Projects an AO-basis matrix onto a pair of MO blocks.
fn project(
    linalg: &LinAlg,
    left_orbitals: &Array2<f64>,
    matrix: &Array2<f64>,
    right_orbitals: &Array2<f64>,
) -> Array2<f64> {
    let half = linalg.matmul_views(left_orbitals.t(), matrix.view());
    linalg.matmul_views(half.view(), right_orbitals.view())
}

/// Builds `L`, the right-hand side of the Z-vector equation, for one root.
///
/// `x_plus_y` and `x_minus_y` are `(n_occupied, n_virtual)`; the returned
/// matrix has the same shape.
pub(crate) fn right_hand_side(
    operator: &dyn CoupledOperator,
    x_plus_y: &Array2<f64>,
    x_minus_y: &Array2<f64>,
    unrelaxed: &DifferenceDensities,
) -> Result<Array2<f64>> {
    right_hand_side_spin(
        operator,
        &SpinBlocks::single(x_plus_y.clone()),
        &SpinBlocks::single(x_minus_y.clone()),
        std::slice::from_ref(unrelaxed),
    )?
    .into_single()
}

/// `L` for every spin channel.
///
/// The Lagrangian is **diagonal in spin**: alpha and beta never appear in the
/// same projection. They are coupled, but only inside the operator, where the
/// Coulomb and exchange-correlation responses to an alpha density reach the
/// beta block. That is why this loops rather than branching, and why a
/// restricted reference takes the identical path with one channel.
pub(crate) fn right_hand_side_spin<'a>(
    kernels: impl Into<GradientKernels<'a>>,
    x_plus_y: &SpinBlocks,
    x_minus_y: &SpinBlocks,
    unrelaxed: &[DifferenceDensities],
) -> Result<SpinBlocks> {
    let kernels = kernels.into();
    let operator = kernels.response;
    x_plus_y.validate(operator, "(X+Y)")?;
    x_minus_y.validate(operator, "(X-Y)")?;
    ensure!(
        unrelaxed.len() == operator.spin_channels(),
        "the unrelaxed difference density has {} spin channels, the operator has {}",
        unrelaxed.len(),
        operator.spin_channels()
    );
    let linalg = LinAlg::new(Backend::Auto)?;
    let channels = operator.spin_channels();
    let dimension = operator.dimension();

    // One kernel evaluation for (X+Y) and one for (X-Y), each covering every
    // spin channel at once, because the operator couples them.
    // One blocked call, not two. `ao_responses` takes a block of trial vectors
    // and only `plus` is wanted from the first and `minus` from the second, so
    // stacking them shares the grid pass and the kernel setup between them.
    let mut stacked = Array2::<f64>::zeros((dimension, 2));
    stacked
        .column_mut(0)
        .assign(&x_plus_y.flatten(dimension)?.column(0));
    stacked
        .column_mut(1)
        .assign(&x_minus_y.flatten(dimension)?.column(0));
    let responses = operator.ao_responses(&stacked)?;

    // G+[T]: the response to the unrelaxed difference density, and the
    // third-derivative term. Both need every channel's AO density at once.
    let unrelaxed_ao: Vec<Array2<f64>> = (0..channels)
        .map(|spin| {
            unrelaxed[spin].to_ao_basis(
                operator.occupied_orbitals_for(spin),
                operator.virtual_orbitals_for(spin),
            )
        })
        .collect::<Result<Vec<_>>>()?;
    // T multiplies the orbital-energy difference in the excitation
    // Lagrangian. Its Fock response uses the SCF electron repulsion model.
    let g_plus_t = kernels.reference.ao_response_to_density(&unrelaxed_ao)?;

    let transition_ao: Vec<Array2<f64>> = (0..channels)
        .map(|spin| {
            let half = operator
                .occupied_orbitals_for(spin)
                .dot(&x_plus_y.0[spin])
                .dot(&operator.virtual_orbitals_for(spin).t());
            &half + &half.t()
        })
        .collect();
    let g_third = operator.xc_third_derivative(&transition_ao)?;

    let mut blocks = Vec::with_capacity(channels);
    for spin in 0..channels {
        let occupied = operator.occupied_orbitals_for(spin);
        let virtuals = operator.virtual_orbitals_for(spin);
        let xpy = &x_plus_y.0[spin];
        let xmy = &x_minus_y.0[spin];

        // G+[(X+Y)] and G-[(X-Y)] in the virtual-virtual and
        // occupied-occupied blocks of this spin channel.
        let g_plus_vv = project(&linalg, virtuals, &responses.plus[0][spin], virtuals);
        let g_minus_vv = project(&linalg, virtuals, &responses.minus[1][spin], virtuals);
        let g_plus_oo = project(&linalg, occupied, &responses.plus[0][spin], occupied);
        let g_minus_oo = project(&linalg, occupied, &responses.minus[1][spin], occupied);

    // C1 and C2, Furche Eq. (21).
    //
    // Two subtleties, both established by differentiating the excitation
    // functional numerically and comparing element by element; neither is
    // visible in the printed equations.
    //
    // **The `H-` projections are antisymmetric.** `G-` carries only the
    // antisymmetric exchange combination `K[V] - K[V]^T`, so `gm_vv` and
    // `gm_oo` are antisymmetric matrices. For those the index order is not a
    // convention -- transposing flips the sign. Writing `gm_vv[b,a]` where
    // the derivation wants `gm_vv[a,b]` negates every `H-` contribution, and
    // on water/def2-svp that inverted the sign of some elements of `R`
    // outright. `G+` is symmetric, so the same slip is invisible there.
    //
    // **The pair carries weight one half** relative to `H+[T]`. The
    // functional is quadratic in the transition density, and differentiating
    // `G2 = 1/4 <H+[dir], dir>` leaves that factor on the terms that come
    // from the projection while `H+[T]` keeps weight one.
    //
    // With both corrections the relaxed density reproduces the field
    // derivative of the excitation energy to 1e-8; with either one alone it
    // is wrong by tens of per cent.
        let c1 = xpy.dot(&g_plus_vv) + xmy.dot(&g_minus_vv.t());
        let c2 = g_plus_oo.dot(xpy) + g_minus_oo.t().dot(xmy);

        let g_plus_t_ov = project(&linalg, occupied, &g_plus_t[spin], virtuals);
        // Eq. (21)'s third-derivative term. Zero for Hartree-Fock, where there
        // is no functional to differentiate a third time, so this line is
        // taken unconditionally and the two references follow one path.
        let g_third_ov = project(&linalg, occupied, &g_third[spin], virtuals);

        blocks.push(
            (c1 - c2) * operator.projection_norm()
                + g_plus_t_ov
                + g_third_ov * operator.third_derivative_weight(),
        );
    }
    Ok(SpinBlocks(blocks))
}


/// The energy-weighted difference density `W`, Furche Eq. (24) **as
/// corrected by the 2004 erratum**.
///
/// The erratum's `1/(1 + delta_pq)` factor on the occupied-occupied and
/// virtual-virtual blocks is **not** applied here, and that is deliberate: it
/// belongs to Eq. (12), which sums over pairs `p <= q`, while Eq. (25)
/// contracts `W` with the overlap derivative over all `mu, nu`. Applying it
/// there halves the diagonal of `W`. Verified against a from-scratch reference
/// that reproduces an independent TDHF gradient to 3.5e-8; with the factor
/// applied, `W` is wrong by up to a third of its largest element.
///
/// `W` likewise takes no spin factor, even though Eq. (25) sums over spin:
/// `H+[P]` inside it already carries the sum over `sigma'`, and the
/// orbital-energy terms are fixed by the same normalisation.
///
/// ```text
/// W_ij = 1/(1+d_ij) [ sum_a Omega {(X+Y)_ia (X-Y)_ja + (X-Y)_ia (X+Y)_ja}
///                   - sum_a eps_a {(X+Y)_ia (X+Y)_ja + (X-Y)_ia (X-Y)_ja}
///                   + H+_ij[P] ]
/// W_ab = 1/(1+d_ab) [ sum_i Omega {(X+Y)_ia (X-Y)_ib + (X-Y)_ia (X+Y)_ib}
///                   + sum_i eps_i {(X+Y)_ia (X+Y)_ib + (X-Y)_ia (X-Y)_ib} ]
/// W_ia = sum_j {(X+Y)_ja H+_ji[X+Y] + (X-Y)_ja H-_ji[X-Y]} + eps_i Z_ia
/// ```
///
/// Note which orbital energies appear where: the **occupied-occupied** block
/// is weighted by the *virtual* energies and the **virtual-virtual** block by
/// the *occupied* ones, with opposite signs. That is easy to transcribe the
/// obvious way round and wrong.
///
/// `W` multiplies the overlap derivative in Eq. (25), which is why it is
/// called energy-weighted: it carries the orbital energies that the
/// orthonormality constraint brings in. Omitting it entirely leaves a
/// gradient roughly fourteen times too large, measured.
///
/// # Not yet implemented
///
/// The erratum's `W_ij` carries one further term,
///
/// ```text
/// + 2 sum_{kc,ld} g^xc_{ij,kc,ld} (X+Y)_kc (X+Y)_ld
/// ```
///
/// the third functional derivative of the exchange-correlation energy
/// contracted twice with the transition density. It vanishes identically for
/// Hartree-Fock and for any non-hybrid-free wave-function reference, so it
/// does not enter the pure-exchange validation above, but it is required for
/// a semilocal or hybrid functional. The derivative of the kernel uses
/// the transition amplitudes. The term linear in P uses the SCF model.
pub(crate) fn energy_weighted_density<'a>(
    operator: impl Into<GradientKernels<'a>>,
    orbital_energies: &[f64],
    excitation_energy: f64,
    x_plus_y: &Array2<f64>,
    x_minus_y: &Array2<f64>,
    relaxed_ao: &Array2<f64>,
    z_vector: &Array2<f64>,
) -> Result<Array2<f64>> {
    energy_weighted_density_spin(
        operator,
        &[orbital_energies],
        excitation_energy,
        &SpinBlocks::single(x_plus_y.clone()),
        &SpinBlocks::single(x_minus_y.clone()),
        std::slice::from_ref(relaxed_ao),
        &SpinBlocks::single(z_vector.clone()),
    )
    .map(|mut w| w.remove(0))
}

/// `W` for every spin channel.
///
/// Like the Lagrangian, diagonal in spin: the coupling lives inside the
/// operator's responses, not in these projections.
#[allow(clippy::too_many_arguments)]
pub(crate) fn energy_weighted_density_spin<'a>(
    kernels: impl Into<GradientKernels<'a>>,
    orbital_energies: &[&[f64]],
    excitation_energy: f64,
    x_plus_y: &SpinBlocks,
    x_minus_y: &SpinBlocks,
    relaxed_ao: &[Array2<f64>],
    z_vector: &SpinBlocks,
) -> Result<Vec<Array2<f64>>> {
    let kernels = kernels.into();
    let operator = kernels.response;
    let channels = operator.spin_channels();
    x_plus_y.validate(operator, "(X+Y)")?;
    x_minus_y.validate(operator, "(X-Y)")?;
    z_vector.validate(operator, "the Z vector")?;
    ensure!(
        orbital_energies.len() == channels && relaxed_ao.len() == channels,
        "the orbital energies or relaxed densities do not cover every spin channel"
    );
    let linalg = LinAlg::new(Backend::Auto)?;
    let dimension = operator.dimension();

    // W contains the response of the SCF potential to P = T + Z.
    // The Q and X-Y contractions below retain the excitation integrals.
    let h_plus_p = kernels.reference.ao_response_to_density(relaxed_ao)?;
    let transition_ao: Vec<Array2<f64>> = (0..channels)
        .map(|spin| {
            let half = operator
                .occupied_orbitals_for(spin)
                .dot(&x_plus_y.0[spin])
                .dot(&operator.virtual_orbitals_for(spin).t());
            &half + &half.t()
        })
        .collect();
    let g_third = operator.xc_third_derivative(&transition_ao)?;
    // One blocked call, not two. `ao_responses` takes a block of trial vectors
    // and only `plus` is wanted from the first and `minus` from the second, so
    // stacking them shares the grid pass and the kernel setup between them.
    let mut stacked = Array2::<f64>::zeros((dimension, 2));
    stacked
        .column_mut(0)
        .assign(&x_plus_y.flatten(dimension)?.column(0));
    stacked
        .column_mut(1)
        .assign(&x_minus_y.flatten(dimension)?.column(0));
    let responses = operator.ao_responses(&stacked)?;

    let mut result = Vec::with_capacity(channels);
    for spin in 0..channels {
        let occupied = operator.occupied_orbitals_for(spin);
        let virtuals = operator.virtual_orbitals_for(spin);
        let (nocc, nvirt) = (occupied.ncols(), virtuals.ncols());
        let x_plus_y = &x_plus_y.0[spin];
        let x_minus_y = &x_minus_y.0[spin];
        let z_vector = &z_vector.0[spin];
        let orbital_energies = orbital_energies[spin];
        ensure!(
            orbital_energies.len() >= nocc + nvirt,
            "orbital energies do not cover spin channel {spin}"
        );

    let h_plus_p_oo = project(&linalg, occupied, &h_plus_p[spin], occupied);

    // Eq. (24)'s third-derivative term, the same `g^xc` object Eq. (21) uses,
    // projected onto the occupied-occupied block instead of the
    // occupied-virtual one. Building it once and projecting twice is not an
    // optimisation: it is what makes the two equations provably consistent.
    let g_third_oo =
        project(&linalg, occupied, &g_third[spin], occupied) * operator.third_derivative_weight();

    // Only the terms quadratic in the transition vectors carry this: `H+[P]`
    // takes `P`, which is a density and already in the right convention, and
    // so does `eps_i Z_ia`. See `CoupledOperator::transition_norm`.
    let transition_norm = operator.transition_norm();

    let mut w_oo = Array2::<f64>::zeros((nocc, nocc));
    for i in 0..nocc {
        for j in 0..nocc {
            let mut value = h_plus_p_oo[(i, j)] + g_third_oo[(i, j)];
            let mut quadratic = 0.0;
            for a in 0..nvirt {
                let crossed = x_plus_y[(i, a)] * x_minus_y[(j, a)]
                    + x_minus_y[(i, a)] * x_plus_y[(j, a)];
                let like = x_plus_y[(i, a)] * x_plus_y[(j, a)]
                    + x_minus_y[(i, a)] * x_minus_y[(j, a)];
                quadratic += excitation_energy * crossed - orbital_energies[nocc + a] * like;
            }
            w_oo[(i, j)] = value + transition_norm * quadratic;
        }
    }

    let mut w_vv = Array2::<f64>::zeros((nvirt, nvirt));
    for a in 0..nvirt {
        for b in 0..nvirt {
            let mut value = 0.0;
            for i in 0..nocc {
                let crossed = x_plus_y[(i, a)] * x_minus_y[(i, b)]
                    + x_minus_y[(i, a)] * x_plus_y[(i, b)];
                let like = x_plus_y[(i, a)] * x_plus_y[(i, b)]
                    + x_minus_y[(i, a)] * x_minus_y[(i, b)];
                value += excitation_energy * crossed + orbital_energies[i] * like;
            }
            w_vv[(a, b)] = transition_norm * value;
        }
    }

    // The occupied-virtual block. Its H terms use the same projections the
    // Lagrangian does, with the same antisymmetry caveat: the `H-`
    // projection is antisymmetric, so its index order carries a sign.
    let g_plus_oo = project(&linalg, occupied, &responses.plus[0][spin], occupied);
    let g_minus_oo = project(&linalg, occupied, &responses.minus[1][spin], occupied);

    // This sum is **the same object** as `C2` in `right_hand_side`. Eq. (21)
    // and Eq. (24) print it identically:
    //
    // ```text
    // R_ia = sum_b {...}  -  sum_j {(X+Y)_ja H+_ji + (X-Y)_ja H-_ji} + H+_ia[T]
    // W_ia =              +  sum_j {(X+Y)_ja H+_ji + (X-Y)_ja H-_ji} + eps_i Z_ia
    // ```
    //
    // so it must be written the same way here, and it carries the same
    // factor one half. That factor is not cosmetic: `ao_responses` returns
    // twice Furche's `H`, while `ao_response_to_density` returns it at weight
    // one, which is why the Lagrangian halves its projection terms and not
    // `H+[T]`. `W_ia` is built entirely from `ao_responses`, so all of it is
    // halved.
    //
    // Both slips hid behind each other. Dropping the transpose on the `H-`
    // term negates it, and `H-` is antisymmetric so nothing else shows; that
    // error partly offset the missing one half, leaving a gradient two per
    // cent out instead of visibly broken.
    let mut w_ov =
        (g_plus_oo.dot(x_plus_y) + g_minus_oo.t().dot(x_minus_y)) * operator.projection_norm();
    for i in 0..nocc {
        for a in 0..nvirt {
            w_ov[(i, a)] += orbital_energies[i] * z_vector[(i, a)];
        }
    }

    // Assemble in the AO basis, symmetrising the occupied-virtual block into
    // both corners as the density itself is.
        let oo = occupied.dot(&w_oo).dot(&occupied.t());
        let vv = virtuals.dot(&w_vv).dot(&virtuals.t());
        let ov = occupied.dot(&w_ov).dot(&virtuals.t());
        result.push(oo + vv + (&ov + &ov.t()));
    }
    Ok(result)
}
