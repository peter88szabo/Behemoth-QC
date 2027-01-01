//! Shared building blocks for xTB models (basis, overlap, SCF linear algebra).
//!
//! This module holds the pieces that are expected to be reused across multiple xTB
//! variants (GFN1, GFN2, ...), such as:
//! - shell/AO bookkeeping (`XtbMol`)
//! - distance tables (`Distances`)
//! - overlap matrix construction (using this crate’s Gaussian overlap engine)
//! - Löwdin orthogonalization + diagonalization helpers
//! - density/charge update, damping, and Fock-matrix assembly for the xTB SCF loop

use anyhow::{bail, Result};
use ndarray::Array2;
use rayon::prelude::*;

use crate::integrals::multipole::multipole_ao_pair_mcmurchie_no_norm;
use crate::integrals::overlap::{overlap_ao_pair_no_norm, overlap_ao_pair_value_and_grad_no_norm};
use crate::molecule::Molecule;
#[cfg(any(feature = "openblas", feature = "intel-mkl"))]
use crate::numeric::tensor_contractions::symmetric_rank_k_update;

use super::params::XtbParams;

const XTB_PARALLEL_MIN_SHELL_PAIRS: usize = 24;
const XTB_PARALLEL_MIN_MATRIX_WORK: usize = 16_384;
const XTB_DENSITY_BLAS_MIN_WORK: usize = 1_000_000;

#[inline]
fn xtb_parallel_worthwhile(work_items: usize, minimum: usize) -> bool {
    rayon::current_num_threads() > 1 && work_items >= minimum
}

struct SymmetricShellBlock {
    a1: usize,
    a2: usize,
    n1: usize,
    n2: usize,
    values: Vec<f64>,
}

#[derive(Debug, Clone)]
pub(super) struct Shell {
    pub(super) atom: usize,
    pub(super) attyp: usize,
    pub(super) shtyp: usize,
    pub(super) aosh: usize, // 0-based AO start index in AO basis
    pub(super) n0: i32,
    pub(super) zeta: Vec<f64>,
    pub(super) djk: Vec<f64>,
    pub(super) ha: f64,
    pub(super) k_cn: f64,
    pub(super) k_poly: f64,
    pub(super) en: f64,
    pub(super) rcov: f64,
    pub(super) eta_sc: f64,
    pub(super) gamma: f64,
    pub(super) valence: bool,
}

#[derive(Debug, Clone)]
pub(super) struct XtbMol {
    pub(super) nat: usize,
    pub(super) nelec: i32,
    pub(super) nocc: usize,
    pub(super) nshell: usize,
    pub(super) nbf: usize,
    pub(super) attyp: Vec<usize>,
    pub(super) shells: Vec<Shell>,
    pub(super) x_bohr: Vec<[f64; 3]>,
}

#[derive(Debug, Clone)]
pub(super) struct Distances {
    pub(super) rab: Vec<f64>, // [nat][nat]
    pub(super) r2: Vec<f64>,  // [nat][nat]
}

/// Flat index helper for `Distances` storage.
pub(super) fn dist_idx(nat: usize, i: usize, j: usize) -> usize {
    i * nat + j
}

pub(super) fn shell_ao_count(shtyp: usize) -> usize {
    match shtyp {
        3 => 3,
        4 => 5,
        5 => 7,
        6 => 9,
        _ => 1,
    }
}

fn shell_cart_count(shtyp: usize) -> usize {
    match shtyp {
        3 => 3,
        4 => 6,
        5 => 10,
        6 => 15,
        _ => 1,
    }
}

pub(super) fn shell_cart_lquant(shtyp: usize, idx: usize) -> [isize; 3] {
    match shtyp {
        3 => match idx {
            0 => [1, 0, 0],
            1 => [0, 1, 0],
            _ => [0, 0, 1],
        },
        4 => match idx {
            0 => [2, 0, 0],
            1 => [0, 2, 0],
            2 => [0, 0, 2],
            3 => [1, 1, 0],
            4 => [1, 0, 1],
            _ => [0, 1, 1],
        },
        5 => match idx {
            0 => [3, 0, 0],
            1 => [0, 3, 0],
            2 => [0, 0, 3],
            3 => [2, 1, 0],
            4 => [2, 0, 1],
            5 => [1, 2, 0],
            6 => [0, 2, 1],
            7 => [1, 0, 2],
            8 => [0, 1, 2],
            _ => [1, 1, 1],
        },
        6 => match idx {
            0 => [4, 0, 0],
            1 => [0, 4, 0],
            2 => [0, 0, 4],
            3 => [3, 1, 0],
            4 => [3, 0, 1],
            5 => [1, 3, 0],
            6 => [0, 3, 1],
            7 => [1, 0, 3],
            8 => [0, 1, 3],
            9 => [2, 2, 0],
            10 => [2, 0, 2],
            11 => [0, 2, 2],
            12 => [2, 1, 1],
            13 => [1, 2, 1],
            _ => [1, 1, 2],
        },
        _ => [0, 0, 0],
    }
}

pub(super) fn shell_sao_cart_coeffs(shtyp: usize, idx: usize) -> &'static [(usize, f64)] {
    const S: [&[(usize, f64)]; 1] = [&[(0, 1.0)]];
    const P: [&[(usize, f64)]; 3] = [&[(0, 1.0)], &[(1, 1.0)], &[(2, 1.0)]];
    const D: [&[(usize, f64)]; 5] = [
        &[(0, 0.866_025_403_784_438_6), (1, -0.866_025_403_784_438_6)],
        &[(0, 0.5), (1, 0.5), (2, -1.0)],
        &[(3, 1.0)],
        &[(4, 1.0)],
        &[(5, 1.0)],
    ];

    match shtyp {
        3 => P.get(idx).copied().unwrap_or(&[]),
        4 => D.get(idx).copied().unwrap_or(&[]),
        _ => S.get(idx).copied().unwrap_or(&[]),
    }
}

fn shell_cart_contraction_scale(shtyp: usize, cart_idx: usize) -> f64 {
    match shtyp {
        // Original xTB scales the Cartesian d cross terms in set_d_function before
        // transforming the 6D Cartesian block to 5D spherical AOs.
        4 if cart_idx >= 3 => 3.0_f64.sqrt(),
        _ => 1.0,
    }
}

pub(super) fn scaled_shell_coefficients(sh: &Shell, cart_idx: usize) -> Vec<f64> {
    let scale = shell_cart_contraction_scale(sh.shtyp, cart_idx);
    if scale == 1.0 {
        sh.djk.clone()
    } else {
        sh.djk.iter().map(|c| c * scale).collect()
    }
}

pub(super) fn overlap_shell_sao(
    sh1: &Shell,
    mu: usize,
    c1: &[f64; 3],
    sh2: &Shell,
    nu: usize,
    c2: &[f64; 3],
) -> f64 {
    let mut val = 0.0;
    for &(cart_mu, coeff_mu) in shell_sao_cart_coeffs(sh1.shtyp, mu) {
        let l1 = shell_cart_lquant(sh1.shtyp, cart_mu);
        let djk1 = scaled_shell_coefficients(sh1, cart_mu);
        for &(cart_nu, coeff_nu) in shell_sao_cart_coeffs(sh2.shtyp, nu) {
            let l2 = shell_cart_lquant(sh2.shtyp, cart_nu);
            let djk2 = scaled_shell_coefficients(sh2, cart_nu);
            val += coeff_mu
                * coeff_nu
                * overlap_ao_pair_no_norm(&l1, &l2, &sh1.zeta, &sh2.zeta, &djk1, &djk2, c1, c2);
        }
    }
    val
}

pub(super) fn overlap_shell_sao_value_and_grad(
    sh1: &Shell,
    mu: usize,
    c1: &[f64; 3],
    sh2: &Shell,
    nu: usize,
    c2: &[f64; 3],
) -> (f64, [f64; 3], [f64; 3]) {
    let mut val = 0.0;
    let mut grad_a = [0.0_f64; 3];
    let mut grad_b = [0.0_f64; 3];
    for &(cart_mu, coeff_mu) in shell_sao_cart_coeffs(sh1.shtyp, mu) {
        let l1 = shell_cart_lquant(sh1.shtyp, cart_mu);
        let djk1 = scaled_shell_coefficients(sh1, cart_mu);
        for &(cart_nu, coeff_nu) in shell_sao_cart_coeffs(sh2.shtyp, nu) {
            let l2 = shell_cart_lquant(sh2.shtyp, cart_nu);
            let djk2 = scaled_shell_coefficients(sh2, cart_nu);
            let coeff = coeff_mu * coeff_nu;
            let (sval, d_a, d_b) = overlap_ao_pair_value_and_grad_no_norm(
                &l1, &l2, &sh1.zeta, &sh2.zeta, &djk1, &djk2, c1, c2,
            );
            val += coeff * sval;
            for k in 0..3 {
                grad_a[k] += coeff * d_a[k];
                grad_b[k] += coeff * d_b[k];
            }
        }
    }
    (val, grad_a, grad_b)
}

fn multipole_shell_sao(
    sh1: &Shell,
    mu: usize,
    c1: &[f64; 3],
    sh2: &Shell,
    nu: usize,
    c2: &[f64; 3],
    order: &[isize; 3],
    origin: &[f64; 3],
) -> f64 {
    let mut val = 0.0;
    for &(cart_mu, coeff_mu) in shell_sao_cart_coeffs(sh1.shtyp, mu) {
        let l1 = shell_cart_lquant(sh1.shtyp, cart_mu);
        let djk1 = scaled_shell_coefficients(sh1, cart_mu);
        for &(cart_nu, coeff_nu) in shell_sao_cart_coeffs(sh2.shtyp, nu) {
            let l2 = shell_cart_lquant(sh2.shtyp, cart_nu);
            let djk2 = scaled_shell_coefficients(sh2, cart_nu);
            val += coeff_mu
                * coeff_nu
                * multipole_ao_pair_mcmurchie_no_norm(
                    &l1, &l2, order, &sh1.zeta, &sh2.zeta, &djk1, &djk2, c1, c2, origin,
                );
        }
    }
    val
}

pub(super) fn update_qat_from_qsh_by_atom(mol: &XtbMol, qsh: &[f64], qat: &mut [f64]) {
    qat.fill(0.0);
    for (sh_idx, sh) in mol.shells.iter().enumerate() {
        qat[sh.atom] += qsh[sh_idx];
    }
}

/// Compute interatomic distances (`r`) and squared distances (`r^2`) for the current geometry.
///
/// Equations:
/// - `r2_{ij} = |R_i - R_j|^2`
/// - `r_{ij}  = sqrt(r2_{ij})`
pub(super) fn update_dists(x: &[[f64; 3]], d: &mut Distances) {
    let nat = x.len();
    for i in 0..nat {
        for j in (i + 1)..nat {
            let dx = x[i][0] - x[j][0];
            let dy = x[i][1] - x[j][1];
            let dz = x[i][2] - x[j][2];
            let r2 = dx * dx + dy * dy + dz * dz;
            let r = r2.sqrt();
            d.r2[dist_idx(nat, i, j)] = r2;
            d.r2[dist_idx(nat, j, i)] = r2;
            d.rab[dist_idx(nat, i, j)] = r;
            d.rab[dist_idx(nat, j, i)] = r;
        }
    }
}

/// Build the AO overlap matrix `S`.
/// Notes:
/// - xTB’s `djk` coefficients already include primitive normalization, so we call
///   `overlap_ao_pair_no_norm` (no extra normalization inside the integral).
/// - Only s/s' and p shells exist in the exercise parameter file.
pub(super) fn overlap_matrix(mol: &XtbMol) -> Vec<Vec<f64>> {
    let mut s = vec![vec![0.0f64; mol.nbf]; mol.nbf];
    for i in 0..mol.nshell {
        let sh1 = &mol.shells[i];
        let a1 = sh1.aosh;
        let n1 = shell_ao_count(sh1.shtyp);
        let c1 = mol.x_bohr[sh1.atom];
        for j in i..mol.nshell {
            let sh2 = &mol.shells[j];
            let a2 = sh2.aosh;
            let n2 = shell_ao_count(sh2.shtyp);
            let c2 = mol.x_bohr[sh2.atom];

            for mu in 0..n1 {
                for nu in 0..n2 {
                    let val = overlap_shell_sao(sh1, mu, &c1, sh2, nu, &c2);
                    s[a1 + mu][a2 + nu] = val;
                    s[a2 + nu][a1 + mu] = val;
                }
            }
        }
    }
    s
}

pub(super) fn overlap_matrix_array2(mol: &XtbMol) -> Array2<f64> {
    let mut s = Array2::<f64>::zeros((mol.nbf, mol.nbf));
    let shell_pair_count = mol.nshell * (mol.nshell + 1) / 2;
    if xtb_parallel_worthwhile(shell_pair_count, XTB_PARALLEL_MIN_SHELL_PAIRS) {
        let pairs = (0..mol.nshell)
            .flat_map(|i| (i..mol.nshell).map(move |j| (i, j)))
            .collect::<Vec<_>>();
        let blocks = pairs
            .par_iter()
            .map(|&(i, j)| {
                let sh1 = &mol.shells[i];
                let sh2 = &mol.shells[j];
                let n1 = shell_ao_count(sh1.shtyp);
                let n2 = shell_ao_count(sh2.shtyp);
                let c1 = mol.x_bohr[sh1.atom];
                let c2 = mol.x_bohr[sh2.atom];
                let mut values = Vec::with_capacity(n1 * n2);
                for mu in 0..n1 {
                    for nu in 0..n2 {
                        values.push(overlap_shell_sao(sh1, mu, &c1, sh2, nu, &c2));
                    }
                }
                SymmetricShellBlock {
                    a1: sh1.aosh,
                    a2: sh2.aosh,
                    n1,
                    n2,
                    values,
                }
            })
            .collect::<Vec<_>>();
        for block in blocks {
            for mu in 0..block.n1 {
                for nu in 0..block.n2 {
                    let value = block.values[mu * block.n2 + nu];
                    s[(block.a1 + mu, block.a2 + nu)] = value;
                    s[(block.a2 + nu, block.a1 + mu)] = value;
                }
            }
        }
        return s;
    }

    for i in 0..mol.nshell {
        let sh1 = &mol.shells[i];
        let a1 = sh1.aosh;
        let n1 = shell_ao_count(sh1.shtyp);
        let c1 = mol.x_bohr[sh1.atom];
        for j in i..mol.nshell {
            let sh2 = &mol.shells[j];
            let a2 = sh2.aosh;
            let n2 = shell_ao_count(sh2.shtyp);
            let c2 = mol.x_bohr[sh2.atom];

            for mu in 0..n1 {
                for nu in 0..n2 {
                    let val = overlap_shell_sao(sh1, mu, &c1, sh2, nu, &c2);
                    s[(a1 + mu, a2 + nu)] = val;
                    s[(a2 + nu, a1 + mu)] = val;
                }
            }
        }
    }
    s
}

pub(super) fn dipole_matrices_array2(mol: &XtbMol, origin: &[f64; 3]) -> [Array2<f64>; 3] {
    let mut dx = Array2::<f64>::zeros((mol.nbf, mol.nbf));
    let mut dy = Array2::<f64>::zeros((mol.nbf, mol.nbf));
    let mut dz = Array2::<f64>::zeros((mol.nbf, mol.nbf));
    let orders = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];

    let shell_pair_count = mol.nshell * (mol.nshell + 1) / 2;
    if xtb_parallel_worthwhile(shell_pair_count, XTB_PARALLEL_MIN_SHELL_PAIRS) {
        let pairs = (0..mol.nshell)
            .flat_map(|i| (i..mol.nshell).map(move |j| (i, j)))
            .collect::<Vec<_>>();
        let blocks = pairs
            .par_iter()
            .map(|&(i, j)| {
                let sh1 = &mol.shells[i];
                let sh2 = &mol.shells[j];
                let n1 = shell_ao_count(sh1.shtyp);
                let n2 = shell_ao_count(sh2.shtyp);
                let c1 = mol.x_bohr[sh1.atom];
                let c2 = mol.x_bohr[sh2.atom];
                let mut values = Vec::with_capacity(3 * n1 * n2);
                for mu in 0..n1 {
                    for nu in 0..n2 {
                        for order in &orders {
                            values.push(multipole_shell_sao(
                                sh1, mu, &c1, sh2, nu, &c2, order, origin,
                            ));
                        }
                    }
                }
                SymmetricShellBlock {
                    a1: sh1.aosh,
                    a2: sh2.aosh,
                    n1,
                    n2,
                    values,
                }
            })
            .collect::<Vec<_>>();
        for block in blocks {
            for mu in 0..block.n1 {
                for nu in 0..block.n2 {
                    let offset = 3 * (mu * block.n2 + nu);
                    let ii = block.a1 + mu;
                    let jj = block.a2 + nu;
                    dx[(ii, jj)] = block.values[offset];
                    dx[(jj, ii)] = block.values[offset];
                    dy[(ii, jj)] = block.values[offset + 1];
                    dy[(jj, ii)] = block.values[offset + 1];
                    dz[(ii, jj)] = block.values[offset + 2];
                    dz[(jj, ii)] = block.values[offset + 2];
                }
            }
        }
        return [dx, dy, dz];
    }

    for i in 0..mol.nshell {
        let sh1 = &mol.shells[i];
        let a1 = sh1.aosh;
        let n1 = shell_ao_count(sh1.shtyp);
        let c1 = mol.x_bohr[sh1.atom];
        for j in i..mol.nshell {
            let sh2 = &mol.shells[j];
            let a2 = sh2.aosh;
            let n2 = shell_ao_count(sh2.shtyp);
            let c2 = mol.x_bohr[sh2.atom];

            for mu in 0..n1 {
                for nu in 0..n2 {
                    let vx = multipole_shell_sao(sh1, mu, &c1, sh2, nu, &c2, &orders[0], origin);
                    let vy = multipole_shell_sao(sh1, mu, &c1, sh2, nu, &c2, &orders[1], origin);
                    let vz = multipole_shell_sao(sh1, mu, &c1, sh2, nu, &c2, &orders[2], origin);
                    dx[(a1 + mu, a2 + nu)] = vx;
                    dx[(a2 + nu, a1 + mu)] = vx;
                    dy[(a1 + mu, a2 + nu)] = vy;
                    dy[(a2 + nu, a1 + mu)] = vy;
                    dz[(a1 + mu, a2 + nu)] = vz;
                    dz[(a2 + nu, a1 + mu)] = vz;
                }
            }
        }
    }

    [dx, dy, dz]
}

pub(super) fn atom_multipole_matrices_array2(mol: &XtbMol, lmax: usize) -> Vec<Vec<Array2<f64>>> {
    let orders = multipole_component_orders(lmax.min(2));
    let mut by_atom = (0..mol.nat)
        .map(|_| {
            orders
                .iter()
                .map(|_| Array2::<f64>::zeros((mol.nbf, mol.nbf)))
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();

    for atom in 0..mol.nat {
        let origin = mol.x_bohr[atom];
        for (component, order) in orders.iter().enumerate() {
            for i in 0..mol.nshell {
                let sh1 = &mol.shells[i];
                let a1 = sh1.aosh;
                let n1 = shell_ao_count(sh1.shtyp);
                let c1 = mol.x_bohr[sh1.atom];
                for j in i..mol.nshell {
                    let sh2 = &mol.shells[j];
                    let a2 = sh2.aosh;
                    let n2 = shell_ao_count(sh2.shtyp);
                    let c2 = mol.x_bohr[sh2.atom];
                    for mu in 0..n1 {
                        for nu in 0..n2 {
                            let value =
                                multipole_shell_sao(sh1, mu, &c1, sh2, nu, &c2, order, &origin);
                            by_atom[atom][component][(a1 + mu, a2 + nu)] = value;
                            by_atom[atom][component][(a2 + nu, a1 + mu)] = value;
                        }
                    }
                }
            }
        }
    }

    by_atom
}

fn multipole_component_orders(lmax: usize) -> Vec<[isize; 3]> {
    let mut orders = vec![[0, 0, 0]];
    if lmax >= 1 {
        orders.extend([[1, 0, 0], [0, 1, 0], [0, 0, 1]]);
    }
    if lmax >= 2 {
        orders.extend([
            [2, 0, 0],
            [1, 1, 0],
            [1, 0, 1],
            [0, 2, 0],
            [0, 1, 1],
            [0, 0, 2],
        ]);
    }
    orders
}

pub(super) fn atom_core_charges_from_xtb_mol(mol: &XtbMol) -> Vec<f64> {
    let mut z = vec![0.0_f64; mol.nat];
    for sh in &mol.shells {
        z[sh.atom] += sh.n0 as f64;
    }
    z
}

/// Build the shell–shell Coulomb kernel matrix `G`.
///
/// Equation:
/// - `eta = 2 / (1/eta_i + 1/eta_j)` (harmonic mean)
/// - `G_ij = sqrt( 1 / (R_ij^2 + 1/eta^2) )`
pub(super) fn gamma_matrix(mol: &XtbMol, d: &Distances) -> Vec<Vec<f64>> {
    let mut g = vec![vec![0.0f64; mol.nshell]; mol.nshell];
    for i in 0..mol.nshell {
        for j in i..mol.nshell {
            let at_i = mol.shells[i].atom;
            let at_j = mol.shells[j].atom;
            let r2 = d.r2[dist_idx(mol.nat, at_i, at_j)];
            let eta = 2.0 / (1.0 / mol.shells[i].eta_sc + 1.0 / mol.shells[j].eta_sc);
            let val = (1.0 / (r2 + 1.0 / (eta * eta))).sqrt();
            g[i][j] = val;
            g[j][i] = val;
        }
    }
    g
}

pub(super) fn gamma_matrix_array2(mol: &XtbMol, d: &Distances) -> Array2<f64> {
    let mut g = Array2::<f64>::zeros((mol.nshell, mol.nshell));
    for i in 0..mol.nshell {
        for j in i..mol.nshell {
            let at_i = mol.shells[i].atom;
            let at_j = mol.shells[j].atom;
            let r2 = d.r2[dist_idx(mol.nat, at_i, at_j)];
            let eta = 2.0 / (1.0 / mol.shells[i].eta_sc + 1.0 / mol.shells[j].eta_sc);
            let val = (1.0 / (r2 + 1.0 / (eta * eta))).sqrt();
            g[(i, j)] = val;
            g[(j, i)] = val;
        }
    }
    g
}

/// Frobenius inner product `Σ_ij A_ij * B_ij` (used for `Tr[P H0]`).
///
/// Equation:
/// - `dot_mat(P,H0) = Σ_{μν} P_{μν} H0_{μν}`
pub(super) fn dot_mat(a: &[Vec<f64>], b: &[Vec<f64>]) -> f64 {
    let mut acc = 0.0;
    for (ra, rb) in a.iter().zip(b.iter()) {
        for (&x, &y) in ra.iter().zip(rb.iter()) {
            acc += x * y;
        }
    }
    acc
}

pub(super) fn dot_mat_array2(a: &Array2<f64>, b: &Array2<f64>) -> f64 {
    let (n, m) = a.dim();
    if b.dim() != (n, m) {
        return f64::NAN;
    }
    let mut acc = 0.0;
    for i in 0..n {
        for j in 0..m {
            acc += a[(i, j)] * b[(i, j)];
        }
    }
    acc
}

/// Closed-shell density matrix `P` from MO coefficients `C`.
///
/// Equation:
/// - `P = 2 * C_occ * C_occ^T`
pub(super) fn density_matrix_from_c(c: &[Vec<f64>], nocc: usize) -> Vec<Vec<f64>> {
    let nbf = c.len();
    let mut p = vec![vec![0.0f64; nbf]; nbf];
    for mu in 0..nbf {
        for nu in 0..nbf {
            let mut acc = 0.0;
            for m in 0..nocc {
                acc += c[mu][m] * c[nu][m];
            }
            p[mu][nu] = 2.0 * acc;
        }
    }
    p
}

pub(super) fn density_matrix_from_c_array2(c: &Array2<f64>, nocc: usize) -> Array2<f64> {
    let (nbf, nmo) = c.dim();
    let occ = nocc.min(nmo);
    let work = nbf.saturating_mul(nbf).saturating_mul(occ);
    if work >= XTB_DENSITY_BLAS_MIN_WORK {
        let weights = vec![2.0; occ];
        if let Some(p) = density_matrix_from_c_weights_blas(c, &weights, work) {
            return p;
        }
    }
    let mut p = Array2::<f64>::zeros((nbf, nbf));
    if xtb_parallel_worthwhile(work, XTB_PARALLEL_MIN_MATRIX_WORK) {
        p.as_slice_mut()
            .expect("xTB density matrix must be contiguous")
            .par_chunks_mut(nbf)
            .enumerate()
            .for_each(|(mu, row)| {
                for nu in 0..nbf {
                    let mut acc = 0.0;
                    for m in 0..occ {
                        acc += c[(mu, m)] * c[(nu, m)];
                    }
                    row[nu] = 2.0 * acc;
                }
            });
        return p;
    }
    for mu in 0..nbf {
        for nu in 0..nbf {
            let mut acc = 0.0;
            for m in 0..occ {
                acc += c[(mu, m)] * c[(nu, m)];
            }
            p[(mu, nu)] = 2.0 * acc;
        }
    }
    p
}

pub(super) fn density_matrix_from_c_with_occ_array2(c: &Array2<f64>, occ: &[f64]) -> Array2<f64> {
    let (nbf, nmo) = c.dim();
    let n = occ.len().min(nmo);
    let work = nbf.saturating_mul(nbf).saturating_mul(n);
    if let Some(p) = density_matrix_from_c_weights_blas(c, &occ[..n], work) {
        return p;
    }
    let mut p = Array2::<f64>::zeros((nbf, nbf));
    if xtb_parallel_worthwhile(work, XTB_PARALLEL_MIN_MATRIX_WORK) {
        p.as_slice_mut()
            .expect("xTB density matrix must be contiguous")
            .par_chunks_mut(nbf)
            .enumerate()
            .for_each(|(mu, row)| {
                for nu in 0..nbf {
                    let mut acc = 0.0;
                    for m in 0..n {
                        acc += c[(mu, m)] * c[(nu, m)] * occ[m];
                    }
                    row[nu] = acc;
                }
            });
        return p;
    }
    for mu in 0..nbf {
        for nu in 0..nbf {
            let mut acc = 0.0;
            for m in 0..n {
                acc += c[(mu, m)] * c[(nu, m)] * occ[m];
            }
            p[(mu, nu)] = acc;
        }
    }
    p
}

/// Forms `C diag(weights) C^T` through a symmetric rank-k BLAS update.
///
/// Scaling the coefficient columns by `sqrt(weights)` converts the density
/// construction into one DSYRK call. Small matrices keep the explicit path so
/// they do not pay for a temporary matrix and BLAS dispatch.
#[cfg(any(feature = "openblas", feature = "intel-mkl"))]
fn density_matrix_from_c_weights_blas(
    c: &Array2<f64>,
    weights: &[f64],
    work: usize,
) -> Option<Array2<f64>> {
    if work < XTB_DENSITY_BLAS_MIN_WORK
        || weights
            .iter()
            .any(|&weight| !weight.is_finite() || weight < 0.0)
    {
        return None;
    }

    let (nbf, nmo) = c.dim();
    let n = weights.len().min(nmo);
    let mut weighted = Array2::<f64>::zeros((nbf, n));
    for row in 0..nbf {
        for column in 0..n {
            weighted[(row, column)] = c[(row, column)] * weights[column].sqrt();
        }
    }

    let mut density = Array2::<f64>::zeros((nbf, nbf));
    symmetric_rank_k_update(&weighted, 1.0, &mut density)
        .expect("new contiguous xTB density buffers must satisfy DSYRK dimensions");
    Some(density)
}

#[cfg(not(any(feature = "openblas", feature = "intel-mkl")))]
fn density_matrix_from_c_weights_blas(
    _c: &Array2<f64>,
    _weights: &[f64],
    _work: usize,
) -> Option<Array2<f64>> {
    None
}

/// Update shell charges `q_sh` and atomic charges `q_A`
///
/// Steps:
/// 1) Compute `SXP[i] = Σ_j P_{j i} S_{j i}` for each AO column `i`.
/// 2) Shell charge is the deviation from the reference shell population:
///    - for s/s': `q_sh = n0 - SXP[μ]`
///    - for p:    `q_sh = n0 - (SXP[px] + SXP[py] + SXP[pz])`
/// 3) Atomic charge is the sum of the two shell charges on that atom:
///    - `q_A = q_sh(shell1(A)) + q_sh(shell2(A))`
pub(super) fn update_shell_atom_charges(
    mol: &XtbMol,
    pmat: &[Vec<f64>],
    smat: &[Vec<f64>],
    qsh: &mut [f64],
    qat: &mut [f64],
    oqsh: &mut [f64],
    oqat: &mut [f64],
) {
    let nbf = mol.nbf;
    let mut sxp = vec![0.0f64; nbf];
    for i in 0..nbf {
        let mut acc = 0.0;
        for j in 0..nbf {
            acc += pmat[j][i] * smat[j][i];
        }
        sxp[i] = acc;
    }

    oqsh.copy_from_slice(qsh);
    for (sh_idx, sh) in mol.shells.iter().enumerate() {
        let mut pop = 0.0;
        for mu in 0..shell_ao_count(sh.shtyp) {
            pop += sxp[sh.aosh + mu];
        }
        qsh[sh_idx] = (sh.n0 as f64) - pop;
    }

    oqat.copy_from_slice(qat);
    update_qat_from_qsh_by_atom(mol, qsh, qat);
}

pub(super) fn update_shell_atom_charges_array2(
    mol: &XtbMol,
    pmat: &Array2<f64>,
    smat: &Array2<f64>,
    qsh: &mut [f64],
    qat: &mut [f64],
    oqsh: &mut [f64],
    oqat: &mut [f64],
) {
    let nbf = mol.nbf;
    let mut sxp = vec![0.0f64; nbf];
    if xtb_parallel_worthwhile(nbf.saturating_mul(nbf), XTB_PARALLEL_MIN_MATRIX_WORK) {
        sxp.par_iter_mut().enumerate().for_each(|(i, value)| {
            let mut acc = 0.0;
            for j in 0..nbf {
                acc += pmat[(j, i)] * smat[(j, i)];
            }
            *value = acc;
        });
    } else {
        for i in 0..nbf {
            let mut acc = 0.0;
            for j in 0..nbf {
                acc += pmat[(j, i)] * smat[(j, i)];
            }
            sxp[i] = acc;
        }
    }

    oqsh.copy_from_slice(qsh);
    for (sh_idx, sh) in mol.shells.iter().enumerate() {
        let mut pop = 0.0;
        for mu in 0..shell_ao_count(sh.shtyp) {
            pop += sxp[sh.aosh + mu];
        }
        qsh[sh_idx] = (sh.n0 as f64) - pop;
    }

    oqat.copy_from_slice(qat);
    update_qat_from_qsh_by_atom(mol, qsh, qat);
}

pub(super) fn grimme_shell_charge_guess(mol: &XtbMol, total_charge: f64) -> (Vec<f64>, Vec<f64>) {
    let nat = mol.nat;
    let mut z_atom = vec![0.0f64; nat];
    for sh in &mol.shells {
        z_atom[sh.atom] += sh.n0 as f64;
    }
    let q_atom = if nat > 0 {
        total_charge / nat as f64
    } else {
        0.0
    };

    let mut qsh = vec![0.0f64; mol.nshell];
    for (sh_idx, sh) in mol.shells.iter().enumerate() {
        let z = z_atom[sh.atom];
        if z > 0.0 {
            qsh[sh_idx] = q_atom * (sh.n0 as f64 / z);
        }
    }
    let mut qat = vec![0.0f64; nat];
    update_qat_from_qsh_by_atom(mol, &qsh, &mut qat);
    (qsh, qat)
}

/// Simple charge damping/mixing.
///
/// `damping` is the fraction of the newly computed charge retained when the
/// early-cycle/large-step damping rule is active.
pub(super) fn damp_charges(
    iter: usize,
    qsh: &mut [f64],
    qat: &mut [f64],
    oqsh: &[f64],
    oqat: &[f64],
    damping: f64,
) {
    let mut maxdq: f64 = 0.0;
    for (a, b) in qsh.iter().zip(oqsh.iter()) {
        maxdq = maxdq.max((a - b).abs());
    }
    if iter <= 3 || maxdq > 0.001 {
        let new_weight = damping.clamp(0.0, 1.0);
        let old_weight = 1.0 - new_weight;
        for i in 0..qsh.len() {
            qsh[i] = old_weight * oqsh[i] + new_weight * qsh[i];
        }
        for i in 0..qat.len() {
            qat[i] = old_weight * oqat[i] + new_weight * qat[i];
        }
    }
}

pub(super) fn rmsdq(qsh: &[f64], oqsh: &[f64]) -> f64 {
    if qsh.is_empty() {
        return 0.0;
    }
    let mut acc = 0.0;
    for (a, b) in qsh.iter().zip(oqsh.iter()) {
        let dq = a - b;
        acc += dq * dq;
    }
    (acc / qsh.len() as f64).sqrt()
}

/// Build the SCF Fock matrix `F` from `H0`, overlap `S`, and the current charges.
///
/// Intermediate shell shift term:
/// - `shshf[i] = Σ_k q_sh[k] * G_{k i} + q_A(atom(i))^2 * Γ_i`
///
/// Then the Fock matrix is updated as:
/// - `F_{μν} = H0_{μν} - S_{μν} * (shshf(shell(μ)) + shshf(shell(ν))) / 2`
pub(super) fn fock_matrix(
    mol: &XtbMol,
    smat: &[Vec<f64>],
    h0: &[Vec<f64>],
    gmat: &[Vec<f64>],
    qsh: &[f64],
    qat: &[f64],
) -> Vec<Vec<f64>> {
    let mut f = h0.to_vec();
    let mut shshf = vec![0.0f64; mol.nshell];
    for i in 0..mol.nshell {
        let mut acc = 0.0;
        for k in 0..mol.nshell {
            acc += qsh[k] * gmat[k][i];
        }
        let at = mol.shells[i].atom;
        acc += qat[at] * qat[at] * mol.shells[i].gamma;
        shshf[i] = acc;
    }

    for i in 0..mol.nshell {
        let sh1 = &mol.shells[i];
        let a1 = sh1.aosh;
        let n1 = shell_ao_count(sh1.shtyp);
        for j in i..mol.nshell {
            let sh2 = &mol.shells[j];
            let a2 = sh2.aosh;
            let n2 = shell_ao_count(sh2.shtyp);
            let shift = 0.5 * (shshf[i] + shshf[j]);
            for mu in 0..n1 {
                for nu in 0..n2 {
                    let val = f[a1 + mu][a2 + nu] - smat[a1 + mu][a2 + nu] * shift;
                    f[a1 + mu][a2 + nu] = val;
                    f[a2 + nu][a1 + mu] = val;
                }
            }
        }
    }
    f
}

pub(super) fn fock_matrix_array2(
    mol: &XtbMol,
    smat: &Array2<f64>,
    h0: &Array2<f64>,
    gmat: &Array2<f64>,
    qsh: &[f64],
    qat: &[f64],
) -> Array2<f64> {
    let mut f = h0.clone();
    let mut shshf = vec![0.0f64; mol.nshell];
    for i in 0..mol.nshell {
        let mut acc = 0.0;
        for k in 0..mol.nshell {
            acc += qsh[k] * gmat[(k, i)];
        }
        let at = mol.shells[i].atom;
        acc += qat[at] * qat[at] * mol.shells[i].gamma;
        shshf[i] = acc;
    }

    for i in 0..mol.nshell {
        let sh1 = &mol.shells[i];
        let a1 = sh1.aosh;
        let n1 = shell_ao_count(sh1.shtyp);
        for j in i..mol.nshell {
            let sh2 = &mol.shells[j];
            let a2 = sh2.aosh;
            let n2 = shell_ao_count(sh2.shtyp);
            let shift = 0.5 * (shshf[i] + shshf[j]);
            for mu in 0..n1 {
                for nu in 0..n2 {
                    let ii = a1 + mu;
                    let jj = a2 + nu;
                    let val = f[(ii, jj)] - smat[(ii, jj)] * shift;
                    f[(ii, jj)] = val;
                    f[(jj, ii)] = val;
                }
            }
        }
    }
    f
}

/// Build the xTB-specific shell basis for the current `Molecule`.
///
/// - Exactly two shells per atom type (as provided by `xtb_parameters.dat`).
/// - Shell types are s, s' (1,2) or p (3) and determine AO block sizes (1 or 3).
///
/// This implementation currently enforces:
/// - closed shell (`multi == 1`)
pub(super) fn build_xtb_mol_from_molecule(m: &Molecule, p: &XtbParams) -> Result<XtbMol> {
    let nat = m.natoms;
    if nat == 0 {
        bail!("empty molecule");
    }
    if m.multi != 1 {
        bail!("xtb_hamiltonian currently supports closed-shell only (multiplicity=1)");
    }

    let mut attyp = Vec::with_capacity(nat);
    for atom in &m.atom {
        attyp.push(p.attyp_from_label(&atom.element)?);
    }

    let mut x_bohr = Vec::with_capacity(nat);
    for xyz in &m.xyz {
        // `Molecule::new(parse_xyz)` already stores coordinates in bohr.
        x_bohr.push(*xyz);
    }

    let mut shells = Vec::new();
    let mut aosh = 0usize;
    let mut nelec = 0i32;
    let mut nbf = 0usize;
    for (atom_idx, &t) in attyp.iter().enumerate() {
        for base in &p.basis[t] {
            nelec += base.n0;
            shells.push(Shell {
                atom: atom_idx,
                attyp: t,
                shtyp: base.shtyp,
                aosh,
                n0: base.n0,
                zeta: base.zeta.clone(),
                djk: base.djk.clone(),
                ha: base.ha,
                k_cn: base.k_cn,
                k_poly: base.k_poly,
                en: base.en,
                rcov: base.rcov,
                eta_sc: base.eta_sc,
                gamma: base.gamma,
                valence: base.valence,
            });
            let nao = shell_ao_count(base.shtyp);
            aosh += nao;
            nbf += nao;
        }
    }

    let nelec = nelec - (m.charge as i32);
    if nelec < 0 {
        bail!("charge too positive: nelec becomes negative");
    }
    if nelec % 2 != 0 && m.method.elec_temp <= 0.0 {
        bail!("zero-temperature closed-shell requires even electron count; got nelec={nelec}");
    }
    let nocc = (nelec / 2) as usize;

    Ok(XtbMol {
        nat,
        nelec,
        nocc,
        nshell: shells.len(),
        nbf,
        attyp,
        shells,
        x_bohr,
    })
}

/// Build the xTB-specific shell basis for unrestricted calculations.
///
/// does not enforce closed-shell
/// constraints (multiplicity or even electron count).
pub(super) fn build_xtb_mol_from_molecule_unrestricted(
    m: &Molecule,
    p: &XtbParams,
) -> Result<XtbMol> {
    let nat = m.natoms;
    if nat == 0 {
        bail!("empty molecule");
    }

    let mut attyp = Vec::with_capacity(nat);
    for atom in &m.atom {
        attyp.push(p.attyp_from_label(&atom.element)?);
    }

    let mut x_bohr = Vec::with_capacity(nat);
    for xyz in &m.xyz {
        // `Molecule::new(parse_xyz)` already stores coordinates in bohr.
        x_bohr.push(*xyz);
    }

    let mut shells = Vec::new();
    let mut aosh = 0usize;
    let mut nelec = 0i32;
    let mut nbf = 0usize;
    for (atom_idx, &t) in attyp.iter().enumerate() {
        for base in &p.basis[t] {
            nelec += base.n0;
            shells.push(Shell {
                atom: atom_idx,
                attyp: t,
                shtyp: base.shtyp,
                aosh,
                n0: base.n0,
                zeta: base.zeta.clone(),
                djk: base.djk.clone(),
                ha: base.ha,
                k_cn: base.k_cn,
                k_poly: base.k_poly,
                en: base.en,
                rcov: base.rcov,
                eta_sc: base.eta_sc,
                gamma: base.gamma,
                valence: base.valence,
            });
            let nao = shell_ao_count(base.shtyp);
            aosh += nao;
            nbf += nao;
        }
    }

    let nelec = nelec - (m.charge as i32);
    if nelec < 0 {
        bail!("charge too positive: nelec becomes negative");
    }
    let nocc = (nelec / 2) as usize;

    Ok(XtbMol {
        nat,
        nelec,
        nocc,
        nshell: shells.len(),
        nbf,
        attyp,
        shells,
        x_bohr,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(any(feature = "openblas", feature = "intel-mkl"))]
    #[test]
    fn blas_density_matches_explicit_weighted_definition() {
        let coefficients = Array2::from_shape_fn((7, 5), |(row, column)| {
            ((row * 11 + column * 7 + 3) as f64 * 0.173).sin()
        });
        let weights = [2.0, 1.7, 0.4, 0.0, 0.025];
        let density =
            density_matrix_from_c_weights_blas(&coefficients, &weights, XTB_DENSITY_BLAS_MIN_WORK)
                .expect("BLAS density path must be available");

        for row in 0..coefficients.nrows() {
            for column in 0..coefficients.nrows() {
                let reference = weights
                    .iter()
                    .enumerate()
                    .map(|(orbital, &occupation)| {
                        coefficients[(row, orbital)] * coefficients[(column, orbital)] * occupation
                    })
                    .sum::<f64>();
                assert!((density[(row, column)] - reference).abs() < 1.0e-12);
            }
        }
    }

    fn test_shell(atom: usize) -> Shell {
        Shell {
            atom,
            attyp: 0,
            shtyp: 4,
            aosh: 0,
            n0: 0,
            zeta: vec![0.7, 1.2],
            djk: vec![0.8, 0.3],
            ha: 0.0,
            k_cn: 0.0,
            k_poly: 0.0,
            en: 0.0,
            rcov: 1.0,
            eta_sc: 1.0,
            gamma: 0.0,
            valence: true,
        }
    }

    #[test]
    fn d_shell_overlap_value_gradient_matches_finite_difference() {
        let sh1 = test_shell(0);
        let sh2 = test_shell(1);
        let c1 = [0.1, -0.2, 0.3];
        let c2 = [1.0, 0.4, -0.1];
        let h = 1.0e-5;

        for mu in 0..shell_ao_count(sh1.shtyp) {
            for nu in 0..shell_ao_count(sh2.shtyp) {
                let (sval, d_a, d_b) =
                    overlap_shell_sao_value_and_grad(&sh1, mu, &c1, &sh2, nu, &c2);
                let direct = overlap_shell_sao(&sh1, mu, &c1, &sh2, nu, &c2);
                assert!((sval - direct).abs() < 1.0e-12);

                for axis in 0..3 {
                    let mut c1_plus = c1;
                    let mut c1_minus = c1;
                    c1_plus[axis] += h;
                    c1_minus[axis] -= h;
                    let fd_a = (overlap_shell_sao(&sh1, mu, &c1_plus, &sh2, nu, &c2)
                        - overlap_shell_sao(&sh1, mu, &c1_minus, &sh2, nu, &c2))
                        / (2.0 * h);
                    assert!((d_a[axis] - fd_a).abs() < 1.0e-7);

                    let mut c2_plus = c2;
                    let mut c2_minus = c2;
                    c2_plus[axis] += h;
                    c2_minus[axis] -= h;
                    let fd_b = (overlap_shell_sao(&sh1, mu, &c1, &sh2, nu, &c2_plus)
                        - overlap_shell_sao(&sh1, mu, &c1, &sh2, nu, &c2_minus))
                        / (2.0 * h);
                    assert!((d_b[axis] - fd_b).abs() < 1.0e-7);
                }
            }
        }
    }
}
