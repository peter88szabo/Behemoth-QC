//! The collinear spin-flip exchange-correlation kernel.
//!
//! Spin-flip TDA from a Hartree-Fock reference is bound entirely by exact
//! exchange (see [`crate::hamiltonian::tddft::spin_flip`]). A Kohn-Sham
//! reference replaces most or all of that exchange with a density functional,
//! and something has to take its place -- otherwise a pure functional leaves
//! the matrix diagonal and a hybrid keeps only its exact-exchange fraction.
//! That something is the spin-flip kernel.
//!
//! # Where it comes from
//!
//! Start with a two-by-two local spin density whose diagonal entries are
//! ρα and ρβ. For transverse off-diagonal entries q and q*, a spin-rotation
//! invariant LDA evaluates its energy density at the two eigenvalues.
//! For ρα ≠ ρβ, their shifts from ρα and ρβ are respectively +|q|²/(ρα−ρβ)
//! and −|q|²/(ρα−ρβ) to leading order. Thus the coefficient of |q|²,
//! equivalently ∂²e_xc/∂q∂q*, is
//!
//! ```text
//! f_xc^SF(r) = [ v_xc^alpha(r) - v_xc^beta(r) ] / [ rho_alpha(r) - rho_beta(r) ]
//! ```
//!
//! and the matrix element
//!
//! ```text
//! (i a | f_xc^SF | j b) = integral  phi_i^alpha phi_a^beta  f_xc^SF  phi_j^alpha phi_b^beta
//! ```
//!
//! added to the spin-flip `A` matrix. Dirac exchange has a more negative
//! potential for the denser spin, so its transverse kernel is attractive.
//! The sign of a general XC contribution depends on the functional.
//!
//! # The 0/0 problem, and why the answer is derivable
//!
//! The denominator vanishes wherever the density is unpolarised, which is most
//! of a molecule: every closed-shell region has `rho_alpha = rho_beta`
//! exactly. The quotient is finite there, and its limit is not a numerical
//! guess but a derivative. Writing `s = rho_alpha - rho_beta`,
//!
//! ```text
//! d v_alpha / d s = (1/2)(f_aa - f_ab)
//! d v_beta  / d s = (1/2)(f_ab - f_bb)
//! ```
//!
//! so
//!
//! ```text
//! lim_{s -> 0}  (v_alpha - v_beta) / s  =  (1/2) ( f_aa - 2 f_ab + f_bb )
//! ```
//!
//! with `f_st = d^2 E_xc / d rho_s d rho_t`, which is exactly what
//! [`LdaKernelOutput`] already carries. So the unpolarised limit is evaluated
//! from the second derivatives rather than approached numerically, and where
//! the switch belongs is itself an error balance -- see
//! `UNPOLARIZED_THRESHOLD`.
//!
//! # The gradient-corrected case, and why it is not here yet
//!
//! For a GGA the same construction applies, but `v_sigma` is the *full*
//! functional derivative and carries a divergence:
//!
//! ```text
//! v_sigma = de/drho_sigma - div( 2 f_sigma_ss grad rho_sigma + f_sigma_ab grad rho_sbar )
//! ```
//!
//! Writing `A = de/drho_a - de/drho_b`, `m = rho_a - rho_b`, and
//!
//! ```text
//! D = 2 f_saa grad rho_a - 2 f_sbb grad rho_b + f_sab (grad rho_b - grad rho_a)
//! ```
//!
//! the matrix element is, after integrating the divergence by parts (the
//! surface term vanishes),
//!
//! ```text
//! M_ia,jb = integral [ W0 Omega_ia Omega_jb + W1 . ( grad(Omega_ia) Omega_jb
//!                                                  + Omega_ia grad(Omega_jb) ) ]
//!
//! W0 = A/m - (D . grad m)/m^2          W1 = D/m
//! ```
//!
//! with `Omega_ia = phi_i^alpha phi_a^beta`. That is implementable with the
//! same machinery the GGA kernel gradients already use -- AO values and
//! gradients contracted against per-point weights.
//!
//! **The obstacle is the `1/m^2` term.** At a spin-density node,
//! `rho_a = rho_b` need not imply `grad rho_a = grad rho_b`. Thus D
//! need not vanish there, and neither a finite D/m nor an integrable
//! pointwise expression follows from the local symmetry argument.
//! A closed-shell region, where m and its gradient vanish together,
//! is a different limit. This module supports only local functionals.
//! The dimensionless LDA switch below does not regularize a GGA.
//!
//! # What the functional must be
//!
//! Supply the local contribution with the functional's actual weights.
//! For a global hybrid, the response operator separately accounts for
//! exact exchange with coefficient `c_x`. Local exchange and correlation
//! can have different coefficients. Applying `1 − c_x` to both terms
//! would generally change the functional.

use anyhow::{bail, ensure, Result};
use ndarray::{Array2, Axis};

use super::ao_grid::PreparedAoBasis;
use super::functionals::{LdaKernelFunctional, LdaKernelOutput, LdaOutput};
use super::molecular_grid::MolecularGrid;
use crate::hamiltonian::hartree_fock::RhfBasisRepresentation;
use crate::molecule::Molecule;
use crate::numeric::linalg::{Backend, LinAlg};

#[cfg(all(test, feature = "libxc"))]
#[path = "spin_flip_dilute_tests.rs"]
mod dilute_tests;

/// Use the spin-symmetric limit for |ζ| ≤ 1e-5, with ζ = (ρα−ρβ)/(ρα+ρβ).
/// For a smooth spin-symmetric LDA at fixed total density, the quotient
/// differs from its unpolarised limit by O(ζ²) while subtraction of the
/// potentials can lose O(ε/|ζ|) in relative precision. Their scales meet
/// near ε^(1/3) in binary64. The numerical factor is a switch, not an
/// error bound for arbitrary functionals or LibXC density cutoffs.
/// A fixed absolute magnetisation would also switch in a highly
/// polarised low-density tail, where this expansion does not apply.
pub(super) const UNPOLARIZED_THRESHOLD: f64 = 1.0e-5;

/// Compute the transverse LDA kernel in Eh bohr³ from nonnegative spin
/// densities in bohr⁻³. Evaluate second derivatives only on the unpolarised
/// branch, at equal spins and fixed total density. In particular a vacant
/// minority channel can have singular longitudinal second derivatives
/// while its transverse quotient is finite. At exactly zero total density
/// the occupied orbital product vanishes. Assign zero contribution there.
pub fn lda_spin_flip_kernel<F: LdaKernelFunctional>(
    functional: &F,
    rho_alpha: &[f64],
    rho_beta: &[f64],
    output: &mut [f64],
) -> Result<()> {
    ensure!(
        rho_alpha.len() == rho_beta.len() && rho_alpha.len() == output.len(),
        "the spin-flip kernel received mismatched densities and output"
    );
    let mut unpolarized = Vec::new();
    let mut half_density = Vec::new();
    let mut polarized = Vec::new();
    let mut alpha = Vec::new();
    let mut beta = Vec::new();
    for (i, (&a, &b)) in rho_alpha.iter().zip(rho_beta).enumerate() {
        let n = a + b;
        ensure!(
            a >= 0.0 && b >= 0.0 && n.is_finite(),
            "spin-flip densities must be finite and nonnegative at point {i}"
        );
        if n == 0.0 {
            output[i] = 0.0;
        } else if (a - b).abs() / n <= UNPOLARIZED_THRESHOLD {
            unpolarized.push(i);
            half_density.push(0.5 * n);
        } else {
            polarized.push(i);
            alpha.push(a);
            beta.push(b);
        }
    }
    if !polarized.is_empty() {
        let mut v = vec![LdaOutput::default(); polarized.len()];
        functional.evaluate_batch(&alpha, &beta, &mut v);
        for (&i, p) in polarized.iter().zip(v) {
            output[i] = (p.potential_alpha - p.potential_beta) / (rho_alpha[i] - rho_beta[i]);
        }
    }
    if !unpolarized.is_empty() {
        let mut kernels = vec![LdaKernelOutput::default(); unpolarized.len()];
        functional.evaluate_kernel_batch(&half_density, &half_density, &mut kernels)?;
        for (&i, k) in unpolarized.iter().zip(kernels) {
            output[i] = 0.5 * k.alpha_alpha + 0.5 * k.beta_beta - k.alpha_beta;
        }
    }
    for point in 0..output.len() {
        if !output[point].is_finite() {
            bail!(
                "the spin-flip kernel is not finite at a grid point with rho_alpha = {}, \
                 rho_beta = {}",
                rho_alpha[point],
                rho_beta[point]
            );
        }
    }
    Ok(())
}

/// The spin-flip exchange-correlation contribution to the `A` matrix.
///
/// Returns a matrix over spin-flip configurations ordered
/// `alpha occupied` outer, `beta virtual` inner -- the same ordering
/// [`crate::hamiltonian::tddft::spin_flip::build_spin_flip_tda`] uses -- which
/// is **added** to `A`.
///
/// `alpha_occupied` and `beta_virtual` are the orbital coefficient blocks,
/// `(n_ao, n_occupied)` and `(n_ao, n_virtual)`.
///
/// # How it is built
///
/// The matrix element is a four-orbital integral over one local function, so
/// it factorises. Writing `X[(i a), g] = phi_i^alpha(g) phi_a^beta(g)` for the
/// product of the two orbitals at grid point `g`,
///
/// ```text
/// A_xc = X diag(w f_xc^SF) X^T
/// ```
///
/// which is one matrix multiplication per grid batch rather than a loop over
/// four orbital indices. The weight can be negative -- it usually is, since
/// the kernel binds -- so it is carried in the diagonal rather than folded
/// into `X` as a square root.
#[allow(clippy::too_many_arguments)]
pub fn lda_spin_flip_xc_matrix<F: LdaKernelFunctional>(
    molecule: &Molecule,
    representation: RhfBasisRepresentation,
    grid: &MolecularGrid,
    functional: &F,
    alpha_density: &Array2<f64>,
    beta_density: &Array2<f64>,
    alpha_occupied: &Array2<f64>,
    beta_virtual: &Array2<f64>,
) -> Result<Array2<f64>> {
    let basis = PreparedAoBasis::new(molecule, representation)?;
    let number_of_aos = basis.number_of_aos();
    for (label, matrix) in [
        ("the alpha density", alpha_density),
        ("the beta density", beta_density),
    ] {
        ensure!(
            matrix.dim() == (number_of_aos, number_of_aos),
            "{label} does not match the AO basis"
        );
    }
    ensure!(
        alpha_occupied.nrows() == number_of_aos && beta_virtual.nrows() == number_of_aos,
        "the orbital blocks do not match the AO basis"
    );
    ensure!(
        alpha_density
            .iter()
            .chain(beta_density)
            .chain(alpha_occupied)
            .chain(beta_virtual)
            .all(|v| v.is_finite()),
        "spin-flip densities and orbital coefficients must be finite"
    );
    let occupied = alpha_occupied.ncols();
    let virtuals = beta_virtual.ncols();
    let dimension = occupied * virtuals;
    ensure!(dimension > 0, "there are no spin-flip configurations");

    let linalg = LinAlg::new(Backend::Auto)?;
    let mut matrix = Array2::<f64>::zeros((dimension, dimension));
    // For a physical spin density D, φᵀDφ ≥ 0. The absolute contraction
    // sum is bounded by max|D| ‖φ‖₁². Allow roundoff from both length-n
    // products with a safety factor of four. This scale decays with the
    // orbitals even in the tail. It is independent of the spin switch.
    let scale = |d: &Array2<f64>| {
        let largest = d.iter().map(|x| x.abs()).fold(0.0, f64::max);
        (8.0 * number_of_aos as f64 * f64::EPSILON) * largest
    };
    let alpha_scale = scale(alpha_density);
    let beta_scale = scale(beta_density);

    const BATCH: usize = 256;
    for start in (0..grid.len()).step_by(BATCH) {
        let end = (start + BATCH).min(grid.len());
        let points = end - start;
        let ao = basis.evaluate_batch(grid.batch(start..end));

        // The two spin densities at each point.
        let density_field = |density: &Array2<f64>, scale: f64| -> Result<Vec<f64>> {
            let contracted = density.dot(&ao);
            (0..points)
                .map(|point| {
                    let rho = (0..number_of_aos)
                        .map(|mu| ao[(mu, point)] * contracted[(mu, point)])
                        .sum::<f64>();
                    ensure!(
                        rho.is_finite(),
                        "non-finite spin density at grid point {}",
                        start + point
                    );
                    if rho < 0.0 {
                        let norm = ao.column(point).iter().map(|x| x.abs()).sum::<f64>();
                        let tolerance = scale * norm * norm;
                        ensure!(
                            tolerance.is_finite() && rho >= -tolerance,
                            "negative spin density {rho} at grid point {}",
                            start + point
                        );
                    }
                    Ok(rho.max(0.0))
                })
                .collect()
        };
        let rho_alpha = density_field(alpha_density, alpha_scale)?;
        let rho_beta = density_field(beta_density, beta_scale)?;

        let mut kernel = vec![0.0f64; points];
        lda_spin_flip_kernel(functional, &rho_alpha, &rho_beta, &mut kernel)?;

        // The orbitals on the grid, then their pairwise products.
        let occupied_on_grid = linalg.matmul_views(alpha_occupied.t(), ao.view());
        let virtual_on_grid = linalg.matmul_views(beta_virtual.t(), ao.view());

        let mut products = Array2::<f64>::zeros((dimension, points));
        for i in 0..occupied {
            for a in 0..virtuals {
                let row = i * virtuals + a;
                for point in 0..points {
                    products[(row, point)] =
                        occupied_on_grid[(i, point)] * virtual_on_grid[(a, point)];
                }
            }
        }

        // Fold the quadrature weight and the kernel into one factor, then
        // contract. `weighted` is `X diag(w f)`, so `weighted X^T` is the
        // batch's contribution.
        let mut weighted = products.clone();
        for point in 0..points {
            let factor = grid.weights()[start + point] * kernel[point];
            weighted
                .index_axis_mut(Axis(1), point)
                .mapv_inplace(|value| value * factor);
        }
        let contribution =
            linalg.matmul_transpose_right_views(weighted.view(), products.view());
        matrix += &contribution;
    }
    ensure!(
        matrix.iter().all(|v| v.is_finite()),
        "non-finite transverse LDA response matrix"
    );
    Ok(matrix)
}
