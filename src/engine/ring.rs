//! Closed-shell direct RPA in the occupied-virtual basis.
//!
//! With D_ia = epsilon_a - epsilon_i and K_ia,jb = (ia|jb), the singlet
//! matrices are A = D + 2K and B = 2K. The antisymmetric block is diagonal.
//! The positive frequencies are the square roots of the eigenvalues of
//! sqrt(D) (D + 4K) sqrt(D). The plasmon formula is (sum omega - tr A)/2.
//! Spin-triplet oscillators have zero shift. This dense route targets small
//! reference calculations and requires no frequency or coupling quadrature.

use crate::hamiltonian::hartree_fock::RhfResult;
use crate::integrals::ao_to_mo::transform_ao_eri_block_with_memory;
use crate::numeric::memory::MemoryBudget;
use anyhow::{ensure, Context, Result};
use ndarray::Array2;
use ndarray_linalg::{EigValshInto, UPLO};

pub(super) fn direct_rpa(hf: &RhfResult, frozen: usize, memory: usize) -> Result<f64> {
    let n = hf.occupied_orbitals;
    let nmo = hf.orbital_energies.len();
    ensure!(n > frozen && nmo > n, "empty RPA excitation space");
    let dim = (n - frozen)
        .checked_mul(nmo - n)
        .context("RPA dimension overflow")?;
    let budget = MemoryBudget::from_megabytes(memory)?;
    let needed = dim
        .checked_mul(dim)
        .and_then(|v| v.checked_mul(48))
        .context("RPA allocation overflow")?;
    ensure!(
        needed <= budget.max_bytes(),
        "dense RPA response exceeds the memory budget"
    );
    let eps = &hf.orbital_energies;
    let d: Vec<_> = (frozen..n)
        .flat_map(|i| (n..nmo).map(move |a| eps[a] - eps[i]))
        .collect();
    ensure!(
        d.iter().all(|e| *e > 0.),
        "direct RPA requires positive orbital gaps"
    );
    let ao = hf
        .packed_ao_electron_repulsion_integrals
        .as_ref()
        .context("missing RPA integrals")?;
    let eri = transform_ao_eri_block_with_memory(
        ao,
        &hf.molecular_orbitals,
        frozen..n,
        n..nmo,
        frozen..n,
        n..nmo,
        memory,
    )?;
    let nv = nmo - n;
    let k = |p: usize, q: usize| eri[[p / nv, p % nv, q / nv, q % nv]];
    let tr = (0..dim).map(|p| d[p] + 2. * k(p, p)).sum::<f64>();
    let casida = Array2::from_shape_fn((dim, dim), |(p, q)| {
        let diag = if p == q { d[p] } else { 0. };
        d[p].sqrt() * (diag + 4. * k(p, q)) * d[q].sqrt()
    });
    drop(eri);
    let omega2 = casida.eigvalsh_into(UPLO::Lower)?;
    ensure!(
        omega2.iter().all(|&x| x > 0.),
        "non-positive RPA eigenvalue"
    );
    Ok(0.5 * (omega2.iter().map(|x| x.sqrt()).sum::<f64>() - tr))
}
