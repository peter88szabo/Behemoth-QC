//! Natural orbitals of the unrelaxed closed-shell MP2 density -- the CASSCF
//! starting guess ORCA gets from `%mp2 natorbs true end`.
//!
//! With `t_ij^ab = (ia|jb) / (e_i + e_j - e_a - e_b)`, the spin-summed
//! unrelaxed density correction is
//!
//! ```text
//! P_ij = -2 sum_kab t_ik^ab (2 t_jk^ab - t_jk^ba)
//! P_ab = +2 sum_ijc t_ij^ac (2 t_ij^bc - t_ij^cb)
//! P_ia = 0
//! ```
//!
//! added to `2 delta_ij` on the occupied block. The occupied-virtual block is
//! zero, so the occupied and virtual blocks are diagonalised separately:
//! occupied natural orbitals stay in the occupied space and come first, which
//! is what the frontier active-space choice needs. Frozen core is not
//! applied; every occupied orbital is correlated, as in ORCA's
//! `NoFrozenCore` run.
//!
//! Both blocks are built one occupied index at a time from the `(i a | j b)`
//! slice `S[a, j, b]` of that index, as OpenBLAS products, so the scratch is
//! one `v x o x v` slice.

use std::time::Instant;

use anyhow::{ensure, Result};
use ndarray::{s, Array1, Array2};

use crate::hamiltonian::hartree_fock::RhfResult;
use crate::integrals::cholesky_eri::{ao_pair_index, CholeskyFactors};
use crate::integrals::ao_to_mo::transform_ao_eri_block_with_memory;
use crate::molecule_integrals::PackedAoEri;
use crate::numeric::linalg::{Backend, LinAlg};
use crate::numeric::tensor_contractions::row_major_matrix_product_right_transposed;

#[derive(Debug, Clone)]
pub struct Mp2NaturalOrbitals {
    /// Occupation numbers, descending (occupied block, then virtual block).
    pub occupations: Array1<f64>,
    /// AO x MO coefficients of the natural orbitals, same order.
    pub coefficients: Array2<f64>,
    /// `<phi_p|F|phi_p>` with the RHF Fock matrix, for printing and files.
    pub orbital_energies: Vec<f64>,
    /// The MP2 correlation energy from the same amplitudes (a check).
    pub correlation_energy: f64,
    pub transform_seconds: f64,
    pub density_seconds: f64,
    pub wall_seconds: f64,
}

pub fn closed_shell_mp2_natural_orbitals(
    reference: &RhfResult,
    ao_eris: &PackedAoEri,
    max_memory_mb: usize,
) -> Result<Mp2NaturalOrbitals> {
    let start = Instant::now();
    let orbitals = &reference.molecular_orbitals;
    let n_mo = orbitals.ncols();
    let o = reference.occupied_orbitals;
    ensure!(o > 0 && n_mo > o, "MP2 natural orbitals need occupied and virtual orbitals");
    let ovov = transform_ao_eri_block_with_memory(ao_eris, orbitals, 0..o, o..n_mo, 0..o, o..n_mo, max_memory_mb)?;
    natural_orbitals_from_ovov(reference, ovov, start)
}

/// The same from three-index factors (Cholesky or RI): `(ia|jb) = sum_Q
/// L[ia,Q] L[jb,Q]` with `L = C_occ^T B_Q C_vir`, no four-index AO array.
pub fn closed_shell_mp2_natural_orbitals_from_factors(
    reference: &RhfResult,
    factors: &CholeskyFactors,
) -> Result<Mp2NaturalOrbitals> {
    let start = Instant::now();
    let orbitals = &reference.molecular_orbitals;
    let (n_ao, n_mo) = orbitals.dim();
    let o = reference.occupied_orbitals;
    ensure!(o > 0 && n_mo > o, "MP2 natural orbitals need occupied and virtual orbitals");
    ensure!(factors.number_of_aos == n_ao, "factors and orbitals have different AO counts");
    let v = n_mo - o;
    let rank = factors.rank();
    let occupied = orbitals.slice(s![.., 0..o]).to_owned();
    let virtuals = orbitals.slice(s![.., o..n_mo]).to_owned();
    // L[(i a), Q]
    let mut l = Array2::<f64>::zeros((o * v, rank));
    let mut b_q = Array2::<f64>::zeros((n_ao, n_ao));
    for q in 0..rank {
        for mu in 0..n_ao {
            for nu in 0..=mu {
                let value = factors.vectors[(ao_pair_index(mu, nu), q)];
                b_q[(mu, nu)] = value;
                b_q[(nu, mu)] = value;
            }
        }
        let block = occupied.t().dot(&b_q).dot(&virtuals);
        for i in 0..o {
            for a in 0..v {
                l[(i * v + a, q)] = block[(i, a)];
            }
        }
    }
    let l_flat = l.as_standard_layout();
    let l_flat = l_flat.as_slice().expect("standard layout");
    let mut flat = vec![0.0; o * v * o * v];
    row_major_matrix_product_right_transposed(o * v, rank, o * v, l_flat, l_flat, &mut flat);
    let ovov = ndarray::Array4::from_shape_vec((o, v, o, v), flat)?;
    natural_orbitals_from_ovov(reference, ovov, start)
}

fn natural_orbitals_from_ovov(reference: &RhfResult, ovov: ndarray::Array4<f64>, start: Instant) -> Result<Mp2NaturalOrbitals> {
    let orbitals = &reference.molecular_orbitals;
    let n_mo = orbitals.ncols();
    let o = reference.occupied_orbitals;
    let v = n_mo - o;
    ensure!(reference.orbital_energies.len() == n_mo, "RHF orbital energies do not match the orbitals");
    let eps = &reference.orbital_energies;
    let transform_seconds = start.elapsed().as_secs_f64();

    let density_start = Instant::now();
    let mut p_oo = Array2::<f64>::zeros((o, o));
    let mut p_vv = Array2::<f64>::zeros((v, v));
    let mut correlation_energy = 0.0;
    let ovv = o * v * v;
    // slice[a, j, b] = t_ij^ab for the current i (row-major v x o x v)
    let mut slice = vec![0.0; ovv];
    let mut partner = vec![0.0; ovv];
    let mut product_vv = vec![0.0; v * v];
    let mut product_oo = vec![0.0; o * o];
    let mut right = vec![0.0; ovv];
    for i in 0..o {
        for a in 0..v {
            for j in 0..o {
                for b in 0..v {
                    let integral = ovov[(i, a, j, b)];
                    let t = integral / (eps[i] + eps[j] - eps[o + a] - eps[o + b]);
                    slice[(a * o + j) * v + b] = t;
                    correlation_energy += t * (2.0 * integral - ovov[(i, b, j, a)]);
                }
            }
        }
        // P_ab += 2 sum_jc t_ij^ac (2 t_ij^bc - t_ij^cb)
        for b in 0..v {
            for j in 0..o {
                for c in 0..v {
                    partner[(b * o + j) * v + c] = 2.0 * slice[(b * o + j) * v + c] - slice[(c * o + j) * v + b];
                }
            }
        }
        row_major_matrix_product_right_transposed(v, o * v, v, &slice, &partner, &mut product_vv);
        for (target, value) in p_vv.iter_mut().zip(&product_vv) {
            *target += 2.0 * value;
        }
        // P_mn += -2 sum_ab t_mi^ab (2 t_ni^ab - t_ni^ba), with k = i:
        //   t_mi^ab = t_im^ba = slice[b, m, a],  t_ni^ba = slice[a, n, b]
        // left[m, (a, b)] = slice[b, m, a]; right[n, (a, b)] = 2 slice[b, n, a] - slice[a, n, b]
        for m in 0..o {
            for a in 0..v {
                for b in 0..v {
                    let at = (m * v + a) * v + b;
                    partner[at] = slice[(b * o + m) * v + a];
                }
            }
        }
        for n in 0..o {
            for a in 0..v {
                for b in 0..v {
                    right[(n * v + a) * v + b] = 2.0 * slice[(b * o + n) * v + a] - slice[(a * o + n) * v + b];
                }
            }
        }
        row_major_matrix_product_right_transposed(o, v * v, o, &partner, &right, &mut product_oo);
        for (target, value) in p_oo.iter_mut().zip(&product_oo) {
            *target -= 2.0 * value;
        }
    }
    drop(ovov);
    for i in 0..o {
        p_oo[(i, i)] += 2.0;
    }
    let symmetric = |m: &Array2<f64>| (m + &m.t()) * 0.5;
    let linalg = LinAlg::new(Backend::Auto)?;
    let (occ_values, occ_vectors) = linalg.eigh(&symmetric(&p_oo))?;
    let (vir_values, vir_vectors) = linalg.eigh(&symmetric(&p_vv))?;

    // Descending within each block.
    let mut rotation = Array2::<f64>::zeros((n_mo, n_mo));
    let mut occupations = Array1::<f64>::zeros(n_mo);
    for (column, source) in (0..o).rev().enumerate() {
        occupations[column] = occ_values[source];
        rotation.slice_mut(s![0..o, column]).assign(&occ_vectors.column(source));
    }
    for (offset, source) in (0..v).rev().enumerate() {
        occupations[o + offset] = vir_values[source];
        rotation.slice_mut(s![o..n_mo, o + offset]).assign(&vir_vectors.column(source));
    }
    let coefficients = orbitals.dot(&rotation);
    let fock_mo = coefficients.t().dot(&reference.fock).dot(&coefficients);
    let orbital_energies = (0..n_mo).map(|p| fock_mo[(p, p)]).collect();
    let density_seconds = density_start.elapsed().as_secs_f64();
    Ok(Mp2NaturalOrbitals {
        occupations,
        coefficients,
        orbital_energies,
        correlation_energy,
        transform_seconds,
        density_seconds,
        wall_seconds: start.elapsed().as_secs_f64(),
    })
}
