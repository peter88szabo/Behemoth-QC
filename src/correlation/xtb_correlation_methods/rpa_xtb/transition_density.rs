use anyhow::{bail, Result};
use ndarray::Array2;

use crate::numeric::linalg::{Backend, LinAlg};

/// Atom-resolved Lowdin transition charges for the full MO coefficient matrix.
///
/// The sTDA-xTB and sTD-DFT construction uses coefficients transformed with the
/// square root of the AO overlap matrix. This converts the nonorthogonal AO
/// representation into an orthogonal population analysis before atom-wise
/// transition monopoles are formed. The returned object is indexed as atom,
/// orbital p, orbital q.
pub(crate) fn lowdin_transition_charges(
    overlap: &Array2<f64>,
    coefficients: &Array2<f64>,
    ao_to_atom: &[usize],
    natoms: usize,
) -> Result<Vec<Array2<f64>>> {
    let (nbf, norb) = coefficients.dim();
    if overlap.dim() != (nbf, nbf) {
        bail!("overlap dimension mismatch in Lowdin transition-charge construction");
    }
    if ao_to_atom.len() < nbf {
        bail!("ao_to_atom mapping too short in Lowdin transition-charge construction");
    }
    if natoms == 0 {
        bail!("natoms must be positive in Lowdin transition-charge construction");
    }

    let s_half = symmetric_matrix_power(overlap, 0.5, 1.0e-12)?;
    let c_lowdin = s_half.dot(coefficients);
    let mut charges = (0..natoms)
        .map(|_| Array2::<f64>::zeros((norb, norb)))
        .collect::<Vec<_>>();

    for mu in 0..nbf {
        let atom = ao_to_atom[mu];
        if atom >= natoms {
            bail!("ao_to_atom index exceeds atom count in Lowdin transition charges");
        }
        for p in 0..norb {
            for q in p..norb {
                let val = c_lowdin[(mu, p)] * c_lowdin[(mu, q)];
                charges[atom][(p, q)] += val;
                if p != q {
                    charges[atom][(q, p)] += val;
                }
            }
        }
    }

    Ok(charges)
}

/// Atom-resolved Mulliken transition charges for the full MO coefficient matrix.
///
/// For real orbitals this implements
/// q_A(p,q) = 1/2 sum_{mu in A,nu} C_mu,p S_mu,nu C_nu,q
///          + 1/2 sum_{mu in A,nu} C_mu,q S_mu,nu C_nu,p,
/// equivalently C_p^T S^A C_q with atom-projected Mulliken overlap S^A.
pub(crate) fn mulliken_transition_charges(
    overlap: &Array2<f64>,
    coefficients: &Array2<f64>,
    ao_to_atom: &[usize],
    natoms: usize,
) -> Result<Vec<Array2<f64>>> {
    let (nbf, norb) = coefficients.dim();
    if overlap.dim() != (nbf, nbf) {
        bail!("overlap dimension mismatch in Mulliken transition-charge construction");
    }
    if ao_to_atom.len() < nbf {
        bail!("ao_to_atom mapping too short in Mulliken transition-charge construction");
    }
    if natoms == 0 {
        bail!("natoms must be positive in Mulliken transition-charge construction");
    }

    let mut charges = (0..natoms)
        .map(|_| Array2::<f64>::zeros((norb, norb)))
        .collect::<Vec<_>>();

    for mu in 0..nbf {
        let atom_mu = ao_to_atom[mu];
        if atom_mu >= natoms {
            bail!("ao_to_atom index exceeds atom count in Mulliken transition charges");
        }
        for nu in 0..nbf {
            let atom_nu = ao_to_atom[nu];
            if atom_nu >= natoms {
                bail!("ao_to_atom index exceeds atom count in Mulliken transition charges");
            }
            let s_mn = overlap[(mu, nu)];
            if s_mn.abs() < 1.0e-16 {
                continue;
            }
            for p in 0..norb {
                let c_mu_p = coefficients[(mu, p)];
                for q in 0..norb {
                    let val = c_mu_p * s_mn * coefficients[(nu, q)];
                    charges[atom_mu][(p, q)] += 0.5 * val;
                    charges[atom_nu][(p, q)] += 0.5 * val;
                }
            }
        }
    }

    Ok(charges)
}

/// Contract two atom-resolved transition-charge vectors with one gamma kernel.
///
/// This is the generic xTB monopole replacement for a molecular-orbital
/// two-electron integral. Different callers supply density-like charges or
/// transition-density charges and choose the J or K kernel accordingly.
pub(crate) fn transition_integral(
    charges: &[Array2<f64>],
    p: usize,
    q: usize,
    r: usize,
    s: usize,
    gamma: &Array2<f64>,
) -> f64 {
    let natoms = charges.len();
    let mut value = 0.0;
    for a in 0..natoms {
        let q_a = charges[a][(p, q)];
        for b in 0..natoms {
            value += q_a * gamma[(a, b)] * charges[b][(r, s)];
        }
    }
    value
}

fn symmetric_matrix_power(a: &Array2<f64>, power: f64, floor: f64) -> Result<Array2<f64>> {
    let (n, m) = a.dim();
    if n != m {
        bail!("symmetric matrix power needs a square matrix");
    }
    let la = LinAlg::new(Backend::Auto)?;
    let (evals, evecs) = la.eigh(a)?;
    let mut d = Array2::<f64>::zeros((n, n));
    for i in 0..n {
        let lambda = evals[i].max(floor);
        d[(i, i)] = lambda.powf(power);
    }
    Ok(evecs.dot(&d).dot(&evecs.t()))
}
