//! Density, energy-weighted density and the electronic energy.
//!
//! Pure linear algebra over eigenvectors and occupations; nothing here knows
//! which integral engine or repulsion model produced the matrices.

use anyhow::{bail, Result};
use ndarray::{s, Array2};

use crate::numeric::linalg::{trace_matmul_array2, LinAlg};

/// Convert total electron count to the number of occupied MOs for a closed-shell system.
///
/// Working equation:
/// `nocc = nelec / 2` (requires `nelec` even).
pub(crate) fn closed_shell_occupation(nelec: usize) -> Result<usize> {
    if nelec % 2 != 0 {
        bail!("closed-shell requested but nelec={nelec} is odd");
    }
    Ok(nelec / 2)
}

/// Build the closed-shell density matrix `P` from eigenvectors `C`.
///
/// Working equations:
/// - Closed-shell density (Eq. 4 style): `Pµν = 2 · Σ_{i=1..occ} cµi cνi`.
pub(crate) fn density_from_coeffs(
    linalg: &LinAlg,
    mo_coeffs: &Array2<f64>,
    nocc: usize,
) -> Result<Array2<f64>> {
    let (nao, nmo) = mo_coeffs.dim();
    if nao == 0 || nmo == 0 {
        bail!("empty MO coefficient matrix");
    }
    if nocc > nmo {
        bail!("not enough MOs for occupations: nmo={nmo} nocc={nocc}");
    }

    let c_occ = mo_coeffs.slice(s![.., 0..nocc]).to_owned();
    let c_occ_t = c_occ.t().to_owned();
    let mut p = linalg.matmul(&c_occ, &c_occ_t);
    p.mapv_inplace(|v| 2.0 * v);
    Ok(p)
}

/// Build a density matrix from total MO occupations.
///
///
/// Working equation: `Pµν = Σ_i occ_i Cµi Cνi`.
pub(crate) fn density_from_occ_coeffs(
    linalg: &LinAlg,
    mo_coeffs: &Array2<f64>,
    mo_occ: &[u8],
) -> Result<Array2<f64>> {
    let (nao, nmo) = mo_coeffs.dim();
    if mo_occ.len() != nmo {
        bail!(
            "MO occupation length mismatch: nmo={nmo}, occupations={}",
            mo_occ.len()
        );
    }

    let mut c_w = mo_coeffs.clone();
    for i in 0..nmo {
        let occ = mo_occ[i] as f64;
        for mu in 0..nao {
            c_w[(mu, i)] *= occ;
        }
    }
    let c_t = mo_coeffs.t().to_owned();
    Ok(linalg.matmul(&c_w, &c_t))
}

/// Build the closed-shell energy-weighted density matrix `W`.
///
/// Working equations:
/// - Eq. (6): `Wµν = 2 · Σ_{i=1..occ} εi cµi cνi` (closed-shell).
pub(crate) fn energy_weighted_density(
    linalg: &LinAlg,
    mo_coeffs: &Array2<f64>,
    mo_energies: &[f64],
    nocc: usize,
) -> Result<Array2<f64>> {
    let (nao, nmo) = mo_coeffs.dim();
    if nao == 0 || nmo == 0 {
        bail!("empty MO coefficient matrix");
    }
    if mo_energies.len() != nmo {
        bail!(
            "MO energy length mismatch: nmo={nmo}, energies={}",
            mo_energies.len()
        );
    }
    if nocc > nmo {
        bail!("not enough MOs for occupations: nmo={nmo} nocc={nocc}");
    }

    let c_occ = mo_coeffs.slice(s![.., 0..nocc]).to_owned();
    let c_occ_t = c_occ.t().to_owned();

    // Weighted coefficients: C_w(:,i) = eps_i * C(:,i)
    let mut c_w = c_occ;
    for i in 0..nocc {
        let eps = mo_energies[i];
        for mu in 0..nao {
            c_w[(mu, i)] *= eps;
        }
    }

    let mut w = linalg.matmul(&c_w, &c_occ_t);
    w.mapv_inplace(|v| 2.0 * v);
    Ok(w)
}

/// Build an occupation-weighted energy-weighted density matrix `W`.
///
/// Working equation: `W_mu_nu = sum_i occ_i eps_i C_mu_i C_nu_i`.
pub(crate) fn energy_weighted_density_from_occ_coeffs(
    linalg: &LinAlg,
    mo_coeffs: &Array2<f64>,
    mo_energies: &[f64],
    mo_occ: &[u8],
) -> Result<Array2<f64>> {
    let (nao, nmo) = mo_coeffs.dim();
    if mo_occ.len() != nmo {
        bail!(
            "MO occupation length mismatch: nmo={nmo}, occupations={}",
            mo_occ.len()
        );
    }
    if mo_energies.len() != nmo {
        bail!(
            "MO energy length mismatch: nmo={nmo}, energies={}",
            mo_energies.len()
        );
    }

    let mut c_w = mo_coeffs.clone();
    for i in 0..nmo {
        let weight = (mo_occ[i] as f64) * mo_energies[i];
        for mu in 0..nao {
            c_w[(mu, i)] *= weight;
        }
    }
    let c_t = mo_coeffs.t().to_owned();
    Ok(linalg.matmul(&c_w, &c_t))
}

/// Compute `Eelec` from the density (Eq. 2).
///
/// Working equations:
/// - Eq. (2): `Eelec = Σµ Σν Pµν Hµν`.
pub(crate) fn electronic_energy_density(p: &Array2<f64>, h: &Array2<f64>) -> Result<f64> {
    trace_matmul_array2(p, h)
}
