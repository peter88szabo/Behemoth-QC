//! Symmetry-packed molecular range-separated ERIs and exchange contraction.
//! Complete Gaussian shells use unscreened OS shell blocks with the
//! appropriate radial moments. The Hermite route still handles individual
//! pairs, factorized fits and the general packed fallback.

use super::eri_mcmurchie::{ContractedGaussian, PreparedEriPair};
use super::eri_mcmurchie_primitive::{
    eri_prim_hermite_with_kernel, EriScratch, HermitePair, MAX_L,
};
use super::molecular_spherical_basis::MolecularSphericalBasis;
use super::range_separated::CoulombKernel;
use crate::molecule::Molecule;
use crate::molecule_integrals::PackedAoEri;
use crate::numeric::memory::packed_eri_bytes;
use anyhow::{ensure, Context, Result};
use ndarray::Array2;
use rayon::prelude::*;

#[cfg(test)]
mod shell_tests;

/// Build ERIs in Behemoth's Cartesian or real-spherical AO order. `max_bytes`
/// is the memory available to this builder AFTER the caller has reserved
/// all other live objects, including the ordinary Coulomb tensor. All
/// pair-expansion storage is estimated before allocation. Parallelism uses
/// the existing Rayon pool; each worker owns its recurrence scratch.
pub fn build(
    molecule: &mut Molecule,
    spherical: bool,
    kernel: CoulombKernel,
    max_bytes: usize,
) -> Result<PackedAoEri> {
    kernel.validate()?;
    if shell_storage(molecule, spherical).is_some_and(|bytes| bytes <= max_bytes) {
        return Ok(crate::molecule_integrals::PreparedMolecularOsIntegrals::packed_radial(
            molecule, spherical, kernel,
        ));
    }
    build_hermite(molecule, spherical, kernel, max_bytes)
}

/// Independent AO-pair contraction for unusual shell layouts or when the
/// shell builder cannot reserve its workspaces. This is also the numerical
/// reference for the shell-level tests. The kernel was validated by `build`.
fn build_hermite(
    molecule: &mut Molecule,
    spherical: bool,
    kernel: CoulombKernel,
    max_bytes: usize,
) -> Result<PackedAoEri> {
    let prepared = prepare_pairs(molecule, spherical, max_bytes)?;
    let n=prepared.number_of_aos;
    let bytes=packed_eri_bytes(n).and_then(|b|b.checked_add(prepared.storage_bytes))
        .context("range-separated ERI storage overflow")?;
    ensure!(bytes<=max_bytes,"range-separated ERIs and pair cache exceed their memory budget");
    let mut result = PackedAoEri::zeros(n);
    result.values_mut().par_iter_mut().enumerate()
        .for_each_init(EriScratch::new,|scratch,(index,value)| {
            let (bra,ket)=triangular_indices(index);
            *value=prepared.integral(bra,ket,kernel,scratch);
        });
    Ok(result)
}

/// Conservative storage estimate in bytes before allocating the shell cache.
/// A directed pair stores one primitive record per exponent product. Each
/// Cartesian HRR row has at most (x+1)(y+1)(z+1) terms for the second
/// component, maximized by distributing its degree equally over the axes.
/// Allow spare vector capacity, packed-write work lists, recurrence tables
/// and all worker-private buffers. No dense AO quartet array is required.
/// Fall back to the checked AO-pair algorithm for unsupported layouts.
fn shell_storage(molecule: &Molecule, spherical: bool) -> Option<usize> {
    let (n, work) = shell_workspace(molecule, spherical, None)?;
    packed_eri_bytes(n)?.checked_add(work)
}

/// AO dimension and scratch bytes for unscreened shell recurrences.
/// A four-centre build keeps every directed orbital shell pair. In a
/// three-centre fit a worker keeps only one orbital pair, while the
/// shared (P,1) products each have one zero-exponent s partner. Include
/// the larger of the orbital and auxiliary angular momenta in the bound.
/// Callers budget the packed integral tensor or RI matrices separately.
/// A noncanonical AO layout returns None to select the Hermite fallback.
pub(super) fn shell_workspace(
    molecule: &Molecule,
    spherical: bool,
    auxiliary: Option<&super::ri_auxiliary_basis::RiAuxiliaryBasis>,
) -> Option<(usize, usize)> {
    use super::eri_obara_saika_primitive::{n_cart, n_cart_cum, OsPrimitivePair, PreparedOsShellPair};
    use std::mem::size_of;

    let mut shells = Vec::new();
    let mut n = 0usize;
    let mut lmax = 0usize;
    for shell in molecule.atom.iter().flat_map(|atom| &atom.basis.shells) {
        let l = usize::try_from(shell.lshells.first()?.iter().sum::<isize>()).ok()?;
        // A labelled shell can be complete but in a different AO order.
        // Such an input still has a well-defined Cartesian Hermite path.
        if l > MAX_L || shell.lshells.len() != n_cart(l)
            || shell.lshells != crate::utils::generate_lshells::generate_lshells(&shell.orbital)
        {
            return None;
        }
        lmax = lmax.max(l);
        n = n.checked_add(if spherical { 2 * l + 1 } else { n_cart(l) })?;
        shells.push((l, shell.exponents.len()));
    }
    if n == 0 {
        return None;
    }
    let pair_bytes = |la, na: usize, lb: usize, nb: usize| {
        let rows = n_cart(la) * n_cart(lb);
        let terms = (1 + lb / 3).pow((3 - lb % 3) as u32) * (2 + lb / 3).pow((lb % 3) as u32);
        (size_of::<PreparedOsShellPair>() + 512 + 8 * (rows + 1)
            + 24 * (rows * terms).max(4)) as u128
            + na as u128 * nb as u128 * size_of::<OsPrimitivePair>() as u128
    };
    let workers = rayon::current_num_threads() as u128;
    let mut bytes = 0u128;
    if let Some(auxiliary) = auxiliary {
        // Duplicated orbital shell data and the cost-balanced schedule.
        let nprim = shells.iter().map(|&(_, p)| p).max()?;
        bytes += (512 + 16 * nprim as u128 + 8 * n_cart(lmax) as u128) * shells.len() as u128;
        bytes += workers * pair_bytes(lmax, nprim, lmax, nprim);
        for item in auxiliary.shells() {
            let l = item.shell.l;
            if l > MAX_L {
                return None;
            }
            lmax = lmax.max(l);
            bytes += pair_bytes(l, item.shell.expos.len(), 0, 1);
        }
    } else {
        for &(la, na) in &shells {
            for &(lb, nb) in &shells {
                bytes += pair_bytes(la, na, lb, nb);
            }
        }
    }
    // At most L=6. Include the raised bra (electron transfer), the ket
    // vertical recurrence, HRR and intermediate spherical blocks at once.
    let c = n_cart(lmax);
    let pair = n_cart_cum(2 * lmax);
    let raised = n_cart_cum(4 * lmax);
    let recurrence = raised * (4 * lmax + 1)
        + (raised * pair).max(pair * pair * (2 * lmax + 1))
        + pair * pair + c * c * pair;
    let worker = (8 << 20) + 16 * (recurrence + 6 * c.pow(4));
    bytes += worker as u128 * workers;
    Some((n, usize::try_from(bytes).ok()?))
}

/// Normalized AO-product expansions shared by exact ERIs, RI three-centre
/// integrals and direct Cholesky columns. No pair-pair supermatrix is stored.
pub(crate) struct PreparedRangePairs {
    pub number_of_aos: usize,
    pub pairs: Vec<Vec<(f64,HermitePair)>>,
    /// Conservative pair-cache plus worker-scratch estimate, in bytes.
    pub storage_bytes: usize,
}

impl PreparedRangePairs {
    /// Contract one canonical pair-pair integral using caller-owned recurrence
    /// scratch. Both pair normalizations are already included in the cache.
    pub fn integral(&self,bra:usize,ket:usize,kernel:CoulombKernel,scratch:&mut EriScratch)->f64 {
        let mut sum=0.0;
        for (ca,ab) in &self.pairs[bra] {for (cb,cd) in &self.pairs[ket] {
            sum+=ca*cb*eri_prim_hermite_with_kernel(scratch,ab,cd,kernel);
        }}
        sum
    }
}

/// Prepare kernel-independent Gaussian products, checking all pair storage
/// before allocation. The caller must additionally reserve its output tensor
/// or factors; this helper does not assume a four-index destination.
pub(crate) fn prepare_pairs(
    molecule:&mut Molecule,spherical:bool,max_bytes:usize,
)->Result<PreparedRangePairs> {
    molecule.flatten_atom_orbital_info_for_hamiltonian();
    let aos = &molecule.ao_data_flat;
    ensure!(
        aos.iter()
            .all(|a| a.lquant.iter().sum::<isize>() <= MAX_L as isize),
        "range-separated Hermite ERIs support angular momenta through i shells"
    );
    let expansions: Vec<Vec<(usize, f64)>> = if spherical {
        MolecularSphericalBasis::new(molecule)
            .transform_matrix()
            .rows()
            .into_iter()
            .map(|row| {
                row.iter()
                    .enumerate()
                    .filter_map(|(i, &c)| (c != 0.0).then_some((i, c)))
                    .collect()
            })
            .collect()
    } else {
        (0..aos.len()).map(|i| vec![(i, 1.0)]).collect()
    };
    let n = expansions.len();
    let primitive_counts: Vec<usize> = expansions
        .iter()
        .map(|row| row.iter().map(|&(i, _)| aos[i].exps.len()).sum())
        .collect();
    let mut primitive_pairs = 0usize;
    let mut largest_pair = 0usize;
    for i in 0..n {
        for j in 0..=i {
            let count = primitive_counts[i]
                .checked_mul(primitive_counts[j])
                .context("range-separated pair storage overflow")?;
            largest_pair = largest_pair.max(count);
            primitive_pairs = primitive_pairs
                .checked_add(count)
                .context("range-separated pair storage overflow")?;
        }
    }
    let bytes = 0usize.checked_add(
            // While constructing a cached spherical pair, its Cartesian
            // PreparedEriPair still owns a separate primitive-pair vector.
            // Reserve the largest possible temporary explicitly, including
            // unusually long contractions that exceed the scratch allowance.
            primitive_pairs
                .checked_add(largest_pair)
                .context("range-separated pair storage overflow")?
                .checked_mul(std::mem::size_of::<(f64, HermitePair)>())
                .context("range-separated pair storage overflow")?,
        )
        .and_then(|b| {
            b.checked_add(n * (n + 1) / 2 * std::mem::size_of::<Vec<(f64, HermitePair)>>())
        })
        // Recurrence scratch and small AO-expansion bookkeeping per worker.
        .and_then(|b| b.checked_add(8 * 1024 * 1024 * rayon::current_num_threads()))
        .context("range-separated memory estimate overflow")?;
    ensure!(
        bytes <= max_bytes,
        "range-separated ERIs and pair cache need {} MiB, but only {} MiB remain",
        bytes.div_ceil(1024 * 1024),
        max_bytes / (1024 * 1024)
    );
    let ao = |i: usize| {
        let a = &aos[i];
        ContractedGaussian::new(&a.center, &a.lquant, &a.exps, &a.coeffs)
    };
    let mut pairs = Vec::with_capacity(n * (n + 1) / 2);
    for mu in 0..n {
        for nu in 0..=mu {
            let mut pair = Vec::with_capacity(primitive_counts[mu] * primitive_counts[nu]);
            for &(i, ci) in &expansions[mu] {
                for &(j, cj) in &expansions[nu] {
                    let prepared = PreparedEriPair::from_normalized_aos(ao(i), ao(j));
                    pair.extend(
                        prepared
                            .primitive_pairs
                            .into_iter()
                            .map(|(c, p)| (c * ci * cj, p)),
                    );
                }
            }
            pairs.push(pair);
        }
    }
    Ok(PreparedRangePairs { number_of_aos:n,pairs,storage_bytes:bytes })
}

/// Invert k=i(i+1)/2+j. Integer correction around the square-root estimate
/// guarantees canonical indices even at a floating-point rounding boundary.
fn triangular_indices(k: usize) -> (usize, usize) {
    let mut i = ((8.0 * k as f64 + 1.0).sqrt() - 1.0) as usize / 2;
    while (i + 1) * (i + 2) / 2 <= k {
        i += 1;
    }
    while i * (i + 1) / 2 > k {
        i -= 1;
    }
    (i, k - i * (i + 1) / 2)
}

/// Contract K_mu,nu = sum_lambda,sigma P_lambda,sigma (mu lambda|nu sigma).
/// ERIs may already contain the SR/LR mixing weights. With spin-summed
/// restricted P the Fock contribution is -K/2 and exchange energy -Tr(PK)/4;
/// with one-spin P these factors are -1 and -1/2. Keeping these factors out
/// of the integral engine prevents the common restricted/unrestricted error.
pub fn exchange_matrix(density: &Array2<f64>, eris: &PackedAoEri) -> Result<Array2<f64>> {
    let n = eris.number_of_aos();
    ensure!(
        density.dim() == (n, n),
        "exchange density and integral dimensions differ"
    );
    if n == 0 {
        return Ok(Array2::zeros((0, 0)));
    }

    // Let M(P) include only (mu,lambda) >= (nu,sigma) in canonical
    // pair order, with half weight on equal pairs. Pair interchange gives
    // K(P) = M(P) + M(P^T)^T. Only symmetric densities can reuse M(P).
    // The exact symmetry check also preserves nonsymmetric response terms
    // even when the antisymmetric part is very small.
    let mut matrix = lower_exchange(density.view(), eris);
    if density == &density.t() {
        for i in 0..n {
            for j in 0..=i {
                let value = matrix[(i, j)] + matrix[(j, i)];
                matrix[(i, j)] = value;
                matrix[(j, i)] = value;
            }
        }
    } else {
        matrix += &lower_exchange(density.t(), eris).t();
    }
    Ok(matrix)
}

/// Compute the lower pair-pair contribution to K in hartree. One task owns
/// a complete target row, including every orientation of the first pair.
/// Only O(n²) matrix space is needed, independent of the worker count.
/// Each task combines contributions in a fixed order for any Rayon pool.
fn lower_exchange(density: ndarray::ArrayView2<'_, f64>, eris: &PackedAoEri) -> Array2<f64> {
    let n = eris.number_of_aos();
    let source = density.as_standard_layout();
    let values = source.as_slice().expect("standard-layout density");
    let mut matrix = Array2::zeros((n, n));
    matrix
        .as_slice_mut()
        .expect("contiguous exchange matrix")
        .par_chunks_mut(n)
        .enumerate()
        .for_each(|(mu, target)| {
            for (lambda, row) in values.chunks_exact(n).enumerate() {
                let a = mu.max(lambda);
                let b = mu.min(lambda);
                let eri = eris.pair_row(a * (a + 1) / 2 + b);
                add_pair_exchange(target, row, eri, a, b);
            }
        });
    matrix
}

/// Multiply the packed (ab|cd) row by P[lambda,:] and accumulate in K[mu,:].
/// For c>d, d advances along contiguous slices while the c contribution
/// accumulates locally. Diagonal elements c=d occur once. Only the very
/// last element (ab|ab) shares its weight with the transposed sweep.
#[inline]
fn add_pair_exchange(target: &mut [f64], row: &[f64], eri: &[f64], a: usize, b: usize) {
    let mut start = 0;
    for c in 0..=a {
        let last = if c == a { b } else { c };
        let pc = row[c];
        let (prefix, rest) = target.split_at_mut(c);
        let mut sum = 0.0;
        for ((kd, &pd), &v) in prefix.iter_mut().zip(row).zip(&eri[start..start + last]) {
            *kd += pc * v;
            sum += pd * v;
        }
        let edge = eri[start + last];
        if c < a {
            rest[0] += sum + pc * edge;
        } else {
            rest[0] += sum + row[b] * (0.5 * edge);
            if b < a {
                prefix[b] += pc * (0.5 * edge);
            }
        }
        start += last + 1;
    }
    debug_assert_eq!(start, eri.len());
}
