//! Natural orbitals of UHF and of the unrelaxed UMP2 density: the open-shell
//! CASSCF starting guesses (`initguess = UHF-natorb`, `UMP2-natorb`).
//!
//! CASSCF needs one set of spatial orbitals for both spins; a UHF or UMP2
//! calculation has two. Their spin-summed density `P = P_alpha + P_beta`
//! defines one set, the natural orbitals (`S P S C = S C n`), whose
//! occupations also show which orbitals are active: about 2, about 1 for the
//! unpaired electrons, about 0 (Pulay and Hamilton's UNO-CAS idea).
//!
//! The unrelaxed UMP2 density, in each spin's UHF orbitals (PySCF
//! `ump2._gamma1_intermediates`), from
//! `t_ij^ab(aa) = <ij||ab> / D`, `t_ij^ab(bb)` likewise and
//! `t_iJ^aB(ab) = (ia|JB) / D`:
//!
//! ```text
//! D_ij(a) = d_ij - 1/2 sum_kab t_ik^ab t_jk^ab (aa) - sum_KaB t_iK^aB t_jK^aB (ab)
//! D_ab(a) =        1/2 sum_ijc t_ij^ac t_ij^bc (aa) + sum_iJC t_iJ^aC t_iJ^bC (ab)
//! D_IJ(b) = d_IJ - 1/2 sum (bb)                     - sum_kaB t_kI^aB t_kJ^aB (ab)
//! D_AB(b) =        1/2 sum (bb)                     + sum_iJc t_iJ^cA t_iJ^cB (ab)
//! ```
//!
//! with zero occupied-virtual blocks; all electrons are correlated, as the
//! closed-shell guess ([`super::natural_orbitals`]) does. Each block is one
//! `A A^T` product over a reshaped amplitude array. The integrals come from
//! three-index factors (Cholesky or RI).

use std::time::Instant;

use anyhow::{ensure, Result};
use ndarray::{s, Array1, Array2, Array4};

use super::natural_orbitals::Mp2NaturalOrbitals;
use crate::hamiltonian::hartree_fock::UhfResult;
use crate::integrals::cholesky_eri::{ao_pair_index, CholeskyFactors};
use crate::numeric::linalg::{Backend, LinAlg};
use crate::numeric::tensor_contractions::row_major_matrix_product_right_transposed;

/// Natural orbitals of the UHF spin-summed density.
pub fn uhf_natural_orbitals(uhf: &UhfResult) -> Result<Mp2NaturalOrbitals> {
    let start = Instant::now();
    let density = &uhf.alpha_density + &uhf.beta_density;
    let (occupations, coefficients) = natural_orbitals_of(&density, &uhf.overlap)?;
    let orbital_energies = average_fock_energies(uhf, &coefficients);
    let seconds = start.elapsed().as_secs_f64();
    Ok(Mp2NaturalOrbitals {
        occupations,
        coefficients,
        orbital_energies,
        correlation_energy: 0.0,
        transform_seconds: 0.0,
        density_seconds: seconds,
        wall_seconds: seconds,
    })
}

/// Natural orbitals of the unrelaxed UMP2 spin-summed density.
pub fn ump2_natural_orbitals_from_factors(uhf: &UhfResult, factors: &CholeskyFactors) -> Result<Mp2NaturalOrbitals> {
    let start = Instant::now();
    let (n_ao, n_mo) = uhf.alpha_molecular_orbitals.dim();
    ensure!(factors.number_of_aos == n_ao, "factors and orbitals have different AO counts");
    let (oa, ob) = (uhf.alpha_electrons, uhf.beta_electrons);
    ensure!(oa > 0 && oa < n_mo && ob < n_mo, "UMP2 natural orbitals need occupied and virtual orbitals");
    let (va, vb) = (n_mo - oa, n_mo - ob);
    let la = occupied_virtual_factors(&uhf.alpha_molecular_orbitals, oa, factors);
    let lb = occupied_virtual_factors(&uhf.beta_molecular_orbitals, ob, factors);
    let rank = factors.rank();
    // (ia|jb) for the three spin blocks, rows (i a), columns (j b).
    let product = |left: &Array2<f64>, right: &Array2<f64>| -> Vec<f64> {
        let (m, n) = (left.nrows(), right.nrows());
        let mut out = vec![0.0; m * n];
        row_major_matrix_product_right_transposed(
            m,
            rank,
            n,
            left.as_slice().expect("standard layout"),
            right.as_slice().expect("standard layout"),
            &mut out,
        );
        out
    };
    let (iaa, ibb, iab) = (product(&la, &la), product(&lb, &lb), product(&la, &lb));
    let transform_seconds = start.elapsed().as_secs_f64();

    let density_start = Instant::now();
    let (ea, eb) = (&uhf.alpha_orbital_energies, &uhf.beta_orbital_energies);
    let same_spin = |integrals: &[f64], o: usize, v: usize, e: &[f64]| -> (Array4<f64>, f64) {
        let mut t = Array4::<f64>::zeros((o, o, v, v));
        let mut energy = 0.0;
        let at = |i: usize, a: usize, j: usize, b: usize| integrals[(i * v + a) * (o * v) + j * v + b];
        for i in 0..o {
            for j in 0..o {
                for a in 0..v {
                    for b in 0..v {
                        let antisymmetric = at(i, a, j, b) - at(i, b, j, a);
                        let amplitude = antisymmetric / (e[i] + e[j] - e[o + a] - e[o + b]);
                        t[(i, j, a, b)] = amplitude;
                        energy += 0.25 * amplitude * antisymmetric;
                    }
                }
            }
        }
        (t, energy)
    };
    let (taa, eaa) = same_spin(&iaa, oa, va, ea);
    let (tbb, ebb) = same_spin(&ibb, ob, vb, eb);
    let mut tab = Array4::<f64>::zeros((oa, ob, va, vb));
    let mut eab = 0.0;
    for i in 0..oa {
        for j in 0..ob {
            for a in 0..va {
                for b in 0..vb {
                    let integral = iab[(i * va + a) * (ob * vb) + j * vb + b];
                    let amplitude = integral / (ea[i] + eb[j] - ea[oa + a] - eb[ob + b]);
                    tab[(i, j, a, b)] = amplitude;
                    eab += amplitude * integral;
                }
            }
        }
    }
    // sum over all but the first axis of t t^T, after permuting the free index first.
    let gram = |t: &Array4<f64>, axes: [usize; 4]| -> Array2<f64> {
        let permuted = t.view().permuted_axes(axes).as_standard_layout().to_owned();
        let rows = permuted.shape()[0];
        let columns = permuted.len() / rows.max(1);
        let flat = permuted.as_slice().expect("standard layout");
        let mut out = vec![0.0; rows * rows];
        row_major_matrix_product_right_transposed(rows, columns, rows, flat, flat, &mut out);
        Array2::from_shape_vec((rows, rows), out).expect("square")
    };
    let d_oo_a = gram(&taa, [0, 1, 2, 3]) * -0.5 - gram(&tab, [0, 1, 2, 3]);
    let d_vv_a = gram(&taa, [2, 0, 1, 3]) * 0.5 + gram(&tab, [2, 0, 1, 3]);
    let d_oo_b = gram(&tbb, [0, 1, 2, 3]) * -0.5 - gram(&tab, [1, 0, 2, 3]);
    let d_vv_b = gram(&tbb, [2, 0, 1, 3]) * 0.5 + gram(&tab, [3, 0, 1, 2]);
    let spin_density = |orbitals: &Array2<f64>, o: usize, d_oo: &Array2<f64>, d_vv: &Array2<f64>| -> Array2<f64> {
        let mut d = Array2::<f64>::zeros((n_mo, n_mo));
        for i in 0..o {
            d[(i, i)] = 1.0;
        }
        d.slice_mut(s![0..o, 0..o]).scaled_add(1.0, d_oo);
        d.slice_mut(s![o..n_mo, o..n_mo]).scaled_add(1.0, d_vv);
        orbitals.dot(&d).dot(&orbitals.t())
    };
    let density = spin_density(&uhf.alpha_molecular_orbitals, oa, &d_oo_a, &d_vv_a)
        + spin_density(&uhf.beta_molecular_orbitals, ob, &d_oo_b, &d_vv_b);
    let (occupations, coefficients) = natural_orbitals_of(&density, &uhf.overlap)?;
    let orbital_energies = average_fock_energies(uhf, &coefficients);
    Ok(Mp2NaturalOrbitals {
        occupations,
        coefficients,
        orbital_energies,
        correlation_energy: eaa + ebb + eab,
        transform_seconds,
        density_seconds: density_start.elapsed().as_secs_f64(),
        wall_seconds: start.elapsed().as_secs_f64(),
    })
}

/// `L[(i a), Q] = (C_occ^T B_Q C_vir)_ia`.
fn occupied_virtual_factors(orbitals: &Array2<f64>, occupied: usize, factors: &CholeskyFactors) -> Array2<f64> {
    let (n_ao, n_mo) = orbitals.dim();
    let v = n_mo - occupied;
    let occ = orbitals.slice(s![.., 0..occupied]).to_owned();
    let vir = orbitals.slice(s![.., occupied..n_mo]).to_owned();
    let mut l = Array2::<f64>::zeros((occupied * v, factors.rank()));
    let mut b_q = Array2::<f64>::zeros((n_ao, n_ao));
    for q in 0..factors.rank() {
        for mu in 0..n_ao {
            for nu in 0..=mu {
                let value = factors.vectors[(ao_pair_index(mu, nu), q)];
                b_q[(mu, nu)] = value;
                b_q[(nu, mu)] = value;
            }
        }
        let block = occ.t().dot(&b_q).dot(&vir);
        for i in 0..occupied {
            for a in 0..v {
                l[(i * v + a, q)] = block[(i, a)];
            }
        }
    }
    l
}

/// `S P S C = S C n`, occupations descending.
fn natural_orbitals_of(density: &Array2<f64>, overlap: &Array2<f64>) -> Result<(Array1<f64>, Array2<f64>)> {
    let linalg = LinAlg::new(Backend::Auto)?;
    let (s_values, s_vectors) = linalg.eigh(overlap)?;
    ensure!(s_values.iter().all(|&s| s > 1.0e-10), "the overlap matrix is (near-)singular");
    let half = s_vectors.dot(&Array2::from_diag(&s_values.mapv(f64::sqrt))).dot(&s_vectors.t());
    let inverse_half = s_vectors.dot(&Array2::from_diag(&s_values.mapv(|s| 1.0 / s.sqrt()))).dot(&s_vectors.t());
    let metric = half.dot(density).dot(&half);
    let symmetric = (&metric + &metric.t()) * 0.5;
    let (values, vectors) = linalg.eigh(&symmetric)?;
    let n = values.len();
    let occupations = Array1::from_iter((0..n).rev().map(|k| values[k]));
    let mut ordered = Array2::<f64>::zeros(vectors.dim());
    for (target, source) in (0..n).rev().enumerate() {
        ordered.column_mut(target).assign(&vectors.column(source));
    }
    Ok((occupations, inverse_half.dot(&ordered)))
}

/// `<phi_p|(F_alpha + F_beta)/2|phi_p>`, for printing and the orbital file.
fn average_fock_energies(uhf: &UhfResult, coefficients: &Array2<f64>) -> Vec<f64> {
    let average = (&uhf.alpha_fock + &uhf.beta_fock) * 0.5;
    let fock = coefficients.t().dot(&average).dot(coefficients);
    (0..fock.nrows()).map(|p| fock[(p, p)]).collect()
}
