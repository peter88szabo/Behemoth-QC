use anyhow::{bail, Result};
use ndarray::Array2;

/// Atom-resolved symmetrized Mulliken transition charges for an orbital block.
///
/// The returned object is indexed as atom, orbital p, orbital q. For equal
/// orbital indices this reduces to the usual Mulliken population of one
/// normalized molecular orbital on an atom. For different orbital indices it
/// represents the monopole of the orbital-product transition density.
pub(crate) fn mulliken_transition_charges(
    overlap: &Array2<f64>,
    coefficients: &Array2<f64>,
    ao_to_atom: &[usize],
    natoms: usize,
) -> Result<Vec<Array2<f64>>> {
    let (nbf, norb) = coefficients.dim();
    if overlap.dim() != (nbf, nbf) {
        bail!("overlap dimension mismatch in transition-charge construction");
    }
    if ao_to_atom.len() < nbf {
        bail!("ao_to_atom mapping too short");
    }
    if natoms == 0 {
        bail!("natoms must be positive");
    }

    let sc = overlap.dot(coefficients);
    let mut charges = (0..natoms)
        .map(|_| Array2::<f64>::zeros((norb, norb)))
        .collect::<Vec<_>>();

    for mu in 0..nbf {
        let atom = ao_to_atom[mu];
        if atom >= natoms {
            bail!("ao_to_atom index exceeds atom count");
        }
        for p in 0..norb {
            for q in p..norb {
                let val = 0.5
                    * (coefficients[(mu, p)] * sc[(mu, q)] + coefficients[(mu, q)] * sc[(mu, p)]);
                charges[atom][(p, q)] += val;
                if p != q {
                    charges[atom][(q, p)] += val;
                }
            }
        }
    }

    Ok(charges)
}

/// Density-density Coulomb contraction for two diagonal orbital populations.
///
/// This computes the xTB monopole replacement for a pp,qq Coulomb term.
pub(crate) fn density_density_integral(
    populations_p: &[f64],
    populations_q: &[f64],
    gamma_atom: &Array2<f64>,
) -> f64 {
    let mut val = 0.0;
    for a in 0..populations_p.len() {
        for b in 0..populations_q.len() {
            val += populations_p[a] * gamma_atom[(a, b)] * populations_q[b];
        }
    }
    val
}

/// Transition-density pair-transfer contraction for one orbital pair.
///
/// This computes the xTB monopole replacement for a pq,pq exchange-like
/// pair-transfer term. It is the off-diagonal APSG or SSG local Hamiltonian
/// element, not the density-density pp,qq Coulomb interaction.
pub(crate) fn pair_transfer_integral(
    transition_charges: &[Array2<f64>],
    p: usize,
    q: usize,
    gamma_atom: &Array2<f64>,
) -> f64 {
    let natoms = transition_charges.len();
    let mut val = 0.0;
    for a in 0..natoms {
        let qa = transition_charges[a][(p, q)];
        for b in 0..natoms {
            val += qa * gamma_atom[(a, b)] * transition_charges[b][(p, q)];
        }
    }
    val
}

/// Squared norm of the transition-charge vector.
///
/// Small values are useful diagnostics for monopole cancellation in local
/// exchange-like pair-transfer channels.
pub(crate) fn transition_charge_norm(
    transition_charges: &[Array2<f64>],
    p: usize,
    q: usize,
) -> f64 {
    transition_charges
        .iter()
        .map(|atom_charges| {
            let x = atom_charges[(p, q)];
            x * x
        })
        .sum()
}

#[cfg(test)]
mod tests {
    use super::{density_density_integral, mulliken_transition_charges, pair_transfer_integral};
    use ndarray::Array2;

    #[test]
    fn pair_transfer_uses_transition_charge_not_density_density() {
        let inv_sqrt2 = 1.0 / 2.0_f64.sqrt();
        let mut overlap = Array2::<f64>::zeros((2, 2));
        overlap[(0, 0)] = 1.0;
        overlap[(1, 1)] = 1.0;
        let mut coefficients = Array2::<f64>::zeros((2, 2));
        coefficients[(0, 0)] = inv_sqrt2;
        coefficients[(1, 0)] = inv_sqrt2;
        coefficients[(0, 1)] = inv_sqrt2;
        coefficients[(1, 1)] = -inv_sqrt2;
        let ao_to_atom = vec![0, 1];
        let mut gamma = Array2::<f64>::zeros((2, 2));
        gamma[(0, 0)] = 1.0;
        gamma[(1, 1)] = 1.0;
        gamma[(0, 1)] = 0.2;
        gamma[(1, 0)] = 0.2;

        let charges = mulliken_transition_charges(&overlap, &coefficients, &ao_to_atom, 2).unwrap();
        let pop_0 = vec![charges[0][(0, 0)], charges[1][(0, 0)]];
        let pop_1 = vec![charges[0][(1, 1)], charges[1][(1, 1)]];
        let density_density = density_density_integral(&pop_0, &pop_1, &gamma);
        let pair_transfer = pair_transfer_integral(&charges, 0, 1, &gamma);

        assert!((density_density - pair_transfer).abs() > 1.0e-8);
        assert!(pair_transfer > 0.0);
    }
}
