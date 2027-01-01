//! Kernel-consistent RI and direct Cholesky factors of Gaussian AO products.
//! Each positive radial kernel has its own metric/product integrals. Reusing
//! a full-Coulomb metric with a screened three-centre tensor would describe
//! a different approximation. Full Hartree and screened exchange stay separate.
use super::cartesian_to_spherical::cartesian_to_spherical_transform;
use super::cholesky_eri::CholeskyFactors;
use super::eri_mcmurchie_primitive::{
    eri_prim_hermite_with_kernel, EriScratch, HermitePair, MAX_L,
};
use super::eri_obara_saika::{n_cart, CartTable};
use super::range_separated::CoulombKernel;
use super::range_separated_molecular::{prepare_pairs, PreparedRangePairs};
use super::ri_auxiliary_basis::RiAuxiliaryBasis;
use super::ri_metric::CoulombMetricFactor;
use super::ri_three_center::{PackedThreeCenterIntegrals, RiCoulombIntegrals};
use crate::hamiltonian::hartree_fock::RhfBasisRepresentation;
use crate::molecule::Molecule;
use anyhow::{ensure, Context, Result};
use ndarray::Array2;
use rayon::prelude::*;

/// Decompose exchange into the positive radial fits used by the SCF
/// and all of its nuclear derivatives. J always has its own unit weight
/// on the full Coulomb fit. A pure short-range hybrid uses a direct
/// erfc fit. Otherwise K = a_SR K_full + (a_LR - a_SR) K_erf.
/// The latter coefficient may be negative. Each kernel's own positive
/// metric must be inverted before applying these dimensionless weights.
pub(crate) fn exchange_components(
    kernel: CoulombKernel,
) -> Result<(f64, Option<(f64, CoulombKernel)>)> {
    kernel.validate()?;
    let CoulombKernel::Separated {
        omega,
        short_range: sr,
        long_range: lr,
    } = kernel
    else {
        return Ok((1., None));
    };
    if omega == 0. || sr == lr {
        Ok((sr, None))
    } else if lr == 0. {
        Ok((
            0.,
            Some((
                sr,
                CoulombKernel::Separated {
                    omega,
                    short_range: 1.,
                    long_range: 0.,
                },
            )),
        ))
    } else {
        Ok((
            sr,
            Some((
                lr - sr,
                CoulombKernel::Separated {
                    omega,
                    short_range: 0.,
                    long_range: 1.,
                },
            )),
        ))
    }
}

/// Reserve the packed raw rows and copies needed to whiten them, together
/// with spectral metric workspaces. Dimensions count spatial functions,
/// and all tensor and metric entries use eight-byte real values.
fn ri_matrix_bytes(n: usize, q: usize) -> Option<usize> {
    let pairs = n.checked_mul(n.checked_add(1)?)? / 2;
    let matrices = pairs.checked_mul(q)?.checked_mul(4)?;
    let metric = q.checked_mul(q)?.checked_mul(10)?;
    matrices.checked_add(metric)?.checked_mul(8)
}

/// Evaluate (mu nu|P)_w and (P|Q)_w without a four-index AO tensor.
/// The auxiliary shell P is paired with an unnormalized constant function
/// (exponent zero). For radial operator w the OS recurrence needs the same
/// replacement of the initial Boys sequence as the four-centre build.
/// Both sets of integrals use w, even when the cheaper bra/ket ordering
/// varies across shell triples. No Schwarz cut or AO-pair mask is applied.
/// Fall back to the original direct contractions for unusual layouts or
/// if shell scratch does not fit the byte budget of this one factor set.
pub fn ri_integrals(
    molecule: &mut Molecule,
    auxiliary: &RiAuxiliaryBasis,
    kernel: CoulombKernel,
    max_bytes: usize,
) -> Result<RiCoulombIntegrals> {
    kernel.validate()?;
    let spherical = auxiliary.representation() == RhfBasisRepresentation::Spherical;
    if let Some((n, work)) =
        super::range_separated_molecular::shell_workspace(molecule, spherical, Some(auxiliary))
    {
        let bytes =
            ri_matrix_bytes(n, auxiliary.number_of_functions()).and_then(|b| b.checked_add(work));
        if bytes.is_some_and(|b| b <= max_bytes) {
            return super::ri_three_center::build_ri_radial_integrals(
                molecule,
                auxiliary,
                auxiliary.representation(),
                None,
                kernel,
            );
        }
    }
    ri_integrals_hermite(molecule, auxiliary, kernel, max_bytes)
}

/// AO-pair fallback for the same unmasked radial fit. The public entry
/// point validates the kernel. This independent Hermite summation is also
/// the elementwise test oracle for both the metric and the packed rows.
pub(super) fn ri_integrals_hermite(
    molecule: &mut Molecule,
    auxiliary: &RiAuxiliaryBasis,
    kernel: CoulombKernel,
    max_bytes: usize,
) -> Result<RiCoulombIntegrals> {
    let representation = auxiliary.representation();
    let n: usize = if representation == RhfBasisRepresentation::Spherical {
        molecule
            .atom
            .iter()
            .flat_map(|a| &a.basis.shells)
            .map(|s| 2 * s.lshells[0].iter().sum::<isize>() as usize + 1)
            .sum()
    } else {
        molecule
            .atom
            .iter()
            .flat_map(|a| &a.basis.shells)
            .map(|s| s.lshells.len())
            .sum()
    };
    let q = auxiliary.number_of_functions();
    let matrix_bytes = ri_matrix_bytes(n, q).context("separated RI storage overflow")?;
    let pairs = n * (n + 1) / 2;
    let mut auxiliary_terms = 0usize;
    for shell in auxiliary.shells() {
        ensure!(
            shell.shell.l <= MAX_L,
            "separated RI auxiliary angular momentum exceeds i"
        );
        let count = if representation == RhfBasisRepresentation::Spherical {
            2 * shell.shell.l + 1
        } else {
            n_cart(shell.shell.l)
        };
        auxiliary_terms = auxiliary_terms
            .checked_add(
                count
                    .checked_mul(n_cart(shell.shell.l))
                    .and_then(|v| v.checked_mul(shell.shell.expos.len()))
                    .context("RI auxiliary cache overflow")?,
            )
            .context("RI auxiliary cache overflow")?;
    }
    let reserved = matrix_bytes
        .checked_add(
            auxiliary_terms
                .checked_mul(std::mem::size_of::<(f64, HermitePair)>())
                .context("RI auxiliary cache overflow")?,
        )
        .context("RI storage overflow")?;
    ensure!(
        reserved < max_bytes,
        "separated RI tensors/metric exceed the memory budget"
    );
    let products = prepare_pairs(
        molecule,
        representation == RhfBasisRepresentation::Spherical,
        max_bytes - reserved,
    )?;
    ensure!(
        products.number_of_aos == n,
        "separated RI AO dimension mismatch"
    );
    let functions = auxiliary_products(auxiliary)?;
    let mut values = vec![0.0; pairs * q];
    values
        .par_chunks_mut(q)
        .enumerate()
        .for_each_init(EriScratch::new, |scratch, (p, row)| {
            for (aux, value) in row.iter_mut().enumerate() {
                *value = contract(&products.pairs[p], &functions[aux], kernel, scratch);
            }
        });
    let mut metric = Array2::zeros((q, q));
    metric
        .axis_iter_mut(ndarray::Axis(0))
        .into_par_iter()
        .enumerate()
        .for_each_init(EriScratch::new, |scratch, (p, mut row)| {
            for r in 0..=p {
                row[r] = contract(&functions[p], &functions[r], kernel, scratch);
            }
        });
    for p in 0..q {
        for r in 0..p {
            metric[(r, p)] = metric[(p, r)];
        }
    }
    ensure!(
        values.iter().chain(metric.iter()).all(|v| v.is_finite()),
        "nonfinite separated RI integral"
    );
    Ok(RiCoulombIntegrals {
        three_center: PackedThreeCenterIntegrals::from_pair_values(n, q, values)?,
        metric,
    })
}

/// Whiten in the same interaction metric: B=A V^(-1/2), using the existing
/// scaled rank-revealing metric implementation. The rank threshold controls
/// metric conditioning, not the auxiliary-basis fitting error. The SCF
/// contracts K one auxiliary index Q at a time. Store each `B[:,Q]` in
/// consecutive AO-pair order so the SCF only has to gather it once per
/// build. Release the raw tensors before any layout conversion.
pub fn ri(
    molecule: &mut Molecule,
    auxiliary: &RiAuxiliaryBasis,
    kernel: CoulombKernel,
    max_bytes: usize,
) -> Result<CholeskyFactors> {
    let integrals = ri_integrals(molecule, auxiliary, kernel, max_bytes)?;
    let number_of_aos = integrals.three_center.number_of_aos();
    let factor = CoulombMetricFactor::factor(&integrals.metric)?;
    let vectors = factor.whiten_rows(&integrals.three_center.pair_matrix().to_owned())?;
    drop(integrals);
    let vectors = if vectors.strides()[0] == 1 {
        vectors
    } else {
        vectors
            .t()
            .as_standard_layout()
            .into_owned()
            .reversed_axes()
    };
    Ok(CholeskyFactors {
        number_of_aos,
        vectors,
        threshold: 0.0,
        pivots: Vec::new(),
        auxiliary_basis: Some(auxiliary.name().to_string()),
    })
}

/// Prepare normalized auxiliary functions as (P*1) Hermite products. The
/// OS shell's radial coefficients already contain reference normalization;
/// multiplying component scales and the pure-AO transform exactly once
/// preserves the existing RI auxiliary-basis convention.
fn auxiliary_products(auxiliary: &RiAuxiliaryBasis) -> Result<Vec<Vec<(f64, HermitePair)>>> {
    let mut functions = Vec::with_capacity(auxiliary.number_of_functions());
    for item in auxiliary.shells() {
        let shell = &item.shell;
        let table = CartTable::new(shell.l);
        let begin = table.shell_start[shell.l] as usize;
        let spherical = auxiliary.representation() == RhfBasisRepresentation::Spherical;
        let transform = cartesian_to_spherical_transform(shell.l);
        let count = if spherical {
            2 * shell.l + 1
        } else {
            n_cart(shell.l)
        };
        for output in 0..count {
            let mut terms = Vec::new();
            for cart in 0..n_cart(shell.l) {
                let coefficient = if spherical {
                    transform.coefficient(output, cart)
                } else if output == cart {
                    1.0
                } else {
                    0.0
                };
                if coefficient == 0.0 {
                    continue;
                }
                let angular = table.comp[begin + cart].map(|v| v as isize);
                for (&exponent, &radial) in shell.expos.iter().zip(&shell.coefs) {
                    terms.push((
                        coefficient * shell.scale[cart] * radial,
                        HermitePair::new(
                            &angular,
                            &[0; 3],
                            exponent,
                            0.0,
                            &shell.cent,
                            &shell.cent,
                        ),
                    ));
                }
            }
            functions.push(terms);
        }
    }
    Ok(functions)
}

/// A contraction is bilinear in the prepared Gaussian-product coefficients.
fn contract(
    a: &[(f64, HermitePair)],
    b: &[(f64, HermitePair)],
    kernel: CoulombKernel,
    scratch: &mut EriScratch,
) -> f64 {
    let mut sum = 0.0;
    for (ca, ab) in a {
        for (cb, cd) in b {
            sum += ca * cb * eri_prim_hermite_with_kernel(scratch, ab, cd, kernel);
        }
    }
    sum
}

/// Direct columns for the existing two-step pivoted decomposition. Each
/// column owns only one recurrence scratch; parallelism is supplied by the
/// decomposition's column batches, avoiding nested allocations per quartet.
#[cfg(any(feature = "openblas", feature = "intel-mkl"))]
struct Columns {
    products: PreparedRangePairs,
    kernel: CoulombKernel,
}

#[cfg(any(feature = "openblas", feature = "intel-mkl"))]
impl super::cholesky_eri::two_step::IntegralColumns for Columns {
    fn number_of_aos(&self) -> usize {
        self.products.number_of_aos
    }
    fn diagonal(&self) -> Vec<f64> {
        (0..self.products.pairs.len())
            .into_par_iter()
            .map_init(EriScratch::new, |s, p| {
                self.products.integral(p, p, self.kernel, s)
            })
            .collect()
    }
    fn element(&self, p: usize, q: usize) -> f64 {
        self.products
            .integral(p, q, self.kernel, &mut EriScratch::new())
    }
    fn column(&self, q: usize) -> Vec<f64> {
        let mut scratch = EriScratch::new();
        (0..self.products.pairs.len())
            .map(|p| self.products.integral(p, q, self.kernel, &mut scratch))
            .collect()
    }
}

/// Decompose a positive full/SR/LR or weighted kernel with a residual-diagonal
/// threshold in Hartree. The AO supermatrix is never formed. The first adapter
/// conservatively reserves worst-case rank storage for the existing two-step
/// algorithm; it may reject a large job whose eventual low rank could fit.
/// Threshold bounds integral residuals, not the total SCF energy error.
#[cfg(any(feature = "openblas", feature = "intel-mkl"))]
pub fn cholesky(
    molecule: &mut Molecule,
    spherical: bool,
    kernel: CoulombKernel,
    threshold: f64,
    max_bytes: usize,
) -> Result<CholeskyFactors> {
    kernel.validate()?;
    ensure!(
        threshold.is_finite() && threshold > 0.0,
        "Cholesky threshold must be finite and positive"
    );
    let products = prepare_pairs(molecule, spherical, max_bytes)?;
    let pairs = products.pairs.len();
    let worst = pairs
        .checked_mul(pairs)
        .and_then(|v| v.checked_mul(8 * 8))
        .and_then(|v| v.checked_add(products.storage_bytes))
        .context("Cholesky workspace overflow")?;
    ensure!(
        worst <= max_bytes,
        "separated Cholesky conservative workspace exceeds the memory budget"
    );
    super::cholesky_eri::two_step::cholesky_two_step(&Columns { products, kernel }, threshold)
}
