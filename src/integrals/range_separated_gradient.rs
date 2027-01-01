//! Analytical fixed-omega exchange derivatives for erf/erfc kernels.
//!
//! Differentiate the Gaussian basis, not the range parameter:
//! d/dA_x [(x-A_x)^l exp(-a|r-A|²)] = 2a g_(l+1) - l g_(l-1).
//! Shifted functions retain the ORIGINAL primitive normalization. The same
//! generalized Boys kernel used by the energy engine then evaluates every
//! derivative integral. This initial implementation is unscreened and caches
//! Cartesian primitive pairs; it favors a transparent reference contraction
//! before optimization of shell-block recurrences.

use super::eri_mcmurchie::primitive_norm;
use super::eri_mcmurchie_primitive::{
    eri_prim_hermite_with_kernel, EriScratch, HermitePair, MAX_L,
};
use super::range_separated::CoulombKernel;
use crate::molecule::{AODataFlat, Molecule};
use anyhow::{ensure, Context, Result};
use ndarray::Array2;
use rayon::prelude::*;

type Expansion = Vec<(f64, HermitePair)>;

/// One AO product, with center derivatives of either factor in each axis.
struct Pair {
    value: Expansion,
    derivative: [[Expansion; 3]; 2],
}

/// Build normalized original pairs and unnormalized angular shifts. Applying
/// normalization for the shifted angular momentum would differentiate a
/// different function and give incorrect p/d-shell derivatives.
fn prepare(a: &AODataFlat, b: &AODataFlat) -> Pair {
    let count = a.exps.len() * b.exps.len();
    let mut result = Pair {
        value: Vec::with_capacity(count),
        derivative: std::array::from_fn(|_| std::array::from_fn(|_| Vec::with_capacity(2 * count))),
    };
    for (ia, &alpha) in a.exps.iter().enumerate() {
        for (ib, &beta) in b.exps.iter().enumerate() {
            let coefficient = a.coeffs[ia]
                * primitive_norm(alpha, &a.lquant)
                * b.coeffs[ib]
                * primitive_norm(beta, &b.lquant);
            result.value.push((
                coefficient,
                HermitePair::new(&a.lquant, &b.lquant, alpha, beta, &a.center, &b.center),
            ));
            for center in 0..2 {
                for axis in 0..3 {
                    let mut angular = [a.lquant, b.lquant];
                    let l = angular[center][axis];
                    angular[center][axis] += 1;
                    result.derivative[center][axis].push((
                        coefficient * 2.0 * [alpha, beta][center],
                        HermitePair::new(
                            &angular[0],
                            &angular[1],
                            alpha,
                            beta,
                            &a.center,
                            &b.center,
                        ),
                    ));
                    if l > 0 {
                        angular[center][axis] -= 2;
                        result.derivative[center][axis].push((
                            -coefficient * l as f64,
                            HermitePair::new(
                                &angular[0],
                                &angular[1],
                                alpha,
                                beta,
                                &a.center,
                                &b.center,
                            ),
                        ));
                    }
                }
            }
        }
    }
    result
}

/// Contract one derivative/value pair using the identical radial kernel as SCF.
fn contract(a: &Expansion, b: &Expansion, kernel: CoulombKernel, scratch: &mut EriScratch) -> f64 {
    let mut value = 0.0;
    for (ca, pa) in a {
        for (cb, pb) in b {
            value += ca * cb * eri_prim_hermite_with_kernel(scratch, pa, pb, kernel);
        }
    }
    value
}

/// Contract dE_x/dR for spin densities in NORMALIZED CARTESIAN AOs, returning
/// Hartree/Bohr per atom. Spherical callers must back-transform each spin
/// density, P_cart=Tᵀ P_sph T. Restricted callers supply P_alpha=P_beta=P/2.
///
/// E_x=-1/2 sum_sigma D_sigma(mu,lambda) D_sigma(nu,kappa) (mu nu|lambda kappa)_w.
/// For each eightfold-symmetry representative, the symmetrized density weight
/// is -1/4 sum_sigma [D(mu,lambda)D(nu,kappa)+D(mu,kappa)D(nu,lambda)], multiplied
/// by its actual symmetry multiplicity. The fourth center derivative follows
/// from translational invariance, making the net force zero quartet by quartet.
/// `max_bytes` is the available scratch budget AFTER other live SCF objects.
pub fn exchange_gradient(
    molecule: &Molecule,
    alpha: &Array2<f64>,
    beta: &Array2<f64>,
    kernel: CoulombKernel,
    max_bytes: usize,
) -> Result<Vec<[f64; 3]>> {
    kernel.validate()?;
    let aos = &molecule.ao_data_flat;
    let n = aos.len();
    ensure!(
        n > 0 && alpha.dim() == (n, n) && beta.dim() == (n, n),
        "separated exchange gradient requires Cartesian spin densities matching flattened AOs"
    );
    ensure!(
        alpha.iter().chain(beta.iter()).all(|v| v.is_finite()),
        "nonfinite exchange-gradient density"
    );
    weighted(molecule, kernel, max_bytes, |mu,nu,lambda,kappa| {
        let multiplicity = (if mu == nu { 1.0 } else { 2.0 })
            * (if lambda == kappa { 1.0 } else { 2.0 })
            * (if (mu,nu) == (lambda,kappa) { 1.0 } else { 2.0 });
        -0.25 * multiplicity * [alpha,beta].iter().map(|d|
            d[(mu,lambda)] * d[(nu,kappa)] + d[(mu,kappa)] * d[(nu,lambda)]
        ).sum::<f64>()
    })
}

/// Differentiate screened ERIs with an arbitrary signed Cartesian weight.
/// The caller includes the complete canonical quartet multiplicity. This
/// also covers the antisymmetric X-Y channel of a TDDFT state (Eh/bohr).
pub(crate) fn weighted(
    molecule: &Molecule,
    kernel: CoulombKernel,
    max_bytes: usize,
    coefficient: impl Fn(usize,usize,usize,usize)->f64 + Sync,
) -> Result<Vec<[f64;3]>> {
    kernel.validate()?;
    let aos = &molecule.ao_data_flat;
    let n = aos.len();
    ensure!(n>0, "missing Cartesian basis for screened exchange");
    ensure!(aos.iter().all(|a| a.lquant.iter().all(|&l|l>=0)
        && a.lquant.iter().sum::<isize>() < MAX_L as isize),
        "separated exchange derivatives support shells through h (one angular raising step is required)");
    let mut indices = Vec::new();
    let mut primitive_pairs = 0usize;
    for mu in 0..n {
        for nu in 0..=mu {
            indices.push((mu, nu));
            primitive_pairs = primitive_pairs
                .checked_add(
                    aos[mu]
                        .exps
                        .len()
                        .checked_mul(aos[nu].exps.len())
                        .context("derivative primitive count overflow")?,
                )
                .context("derivative pair count overflow")?;
        }
    }
    // At most two terms for each of six derivative expansions plus the value.
    // Reserve capacity growth and vector bookkeeping conservatively, together
    // with Hermite scratch and one atomic-gradient reduction per worker.
    let bytes = primitive_pairs
        .checked_mul(26 * std::mem::size_of::<(f64, HermitePair)>())
        .and_then(|b| b.checked_add(indices.len() * std::mem::size_of::<Pair>()))
        .and_then(|b| b.checked_add(rayon::current_num_threads() * 8 * 1024 * 1024))
        .context("separated gradient cache size overflow")?;
    ensure!(
        bytes <= max_bytes,
        "separated exchange derivative cache needs {} MiB, but only {} MiB are available",
        bytes.div_ceil(1024 * 1024),
        max_bytes / (1024 * 1024)
    );
    let pairs: Vec<_> = indices
        .iter()
        .map(|&(mu, nu)| prepare(&aos[mu], &aos[nu]))
        .collect();
    let natoms = molecule.atom.len();
    ensure!(
        aos.iter().all(|a| a.atomindex < natoms),
        "invalid AO owner in exchange gradient"
    );
    let gradient = (0..indices.len())
        .into_par_iter()
        .fold(
            || (EriScratch::new(), vec![[0.0; 3]; natoms]),
            |(mut scratch, mut gradient), bra| {
                let (mu, nu) = indices[bra];
                for ket in 0..=bra {
                    let (lambda, kappa) = indices[ket];
                    let atoms = [
                        aos[mu].atomindex,
                        aos[nu].atomindex,
                        aos[lambda].atomindex,
                        aos[kappa].atomindex,
                    ];
                    if atoms.iter().all(|&a| a == atoms[0]) {
                        continue;
                    }
                    let weight = coefficient(mu, nu, lambda, kappa);
                    if weight == 0.0 {
                        continue;
                    }
                    for axis in 0..3 {
                        let a = contract(
                            &pairs[bra].derivative[0][axis],
                            &pairs[ket].value,
                            kernel,
                            &mut scratch,
                        );
                        let b = contract(
                            &pairs[bra].derivative[1][axis],
                            &pairs[ket].value,
                            kernel,
                            &mut scratch,
                        );
                        let c = contract(
                            &pairs[bra].value,
                            &pairs[ket].derivative[0][axis],
                            kernel,
                            &mut scratch,
                        );
                        for (center, value) in [a, b, c, -a - b - c].into_iter().enumerate() {
                            gradient[atoms[center]][axis] += weight * value;
                        }
                    }
                }
                (scratch, gradient)
            },
        )
        .map(|(_, gradient)| gradient)
        .reduce(
            || vec![[0.0; 3]; natoms],
            |mut a, b| {
                for (ga, gb) in a.iter_mut().zip(b) {
                    for axis in 0..3 {
                        ga[axis] += gb[axis];
                    }
                }
                a
            },
        );
    ensure!(
        gradient.iter().flatten().all(|v| v.is_finite()),
        "nonfinite separated exchange gradient"
    );
    Ok(gradient)
}
