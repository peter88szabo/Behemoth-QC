use anyhow::{bail, ensure, Result};
use ndarray::Array2;

use crate::numeric::linalg::{Backend, LinAlg};

#[derive(Debug)]
pub(crate) struct LowdinChargeWorkspace {
    pub(crate) occupied: Vec<usize>,
    pub(crate) virtuals: Vec<usize>,
    /// q_A(i,a), stored as (i * nvirt + a, atom).
    pub(crate) q_ia: Array2<f64>,
    /// Packed symmetric q_A(i,j), stored as (pair(i,j), atom).
    pub(crate) q_ij: Array2<f64>,
    /// Packed symmetric q_A(a,b), stored as (pair(a,b), atom).
    pub(crate) q_ab: Array2<f64>,
    pub(crate) max_transition_charge_sum_abs: f64,
    pub(crate) max_orbital_norm_deviation: f64,
}

#[derive(Debug)]
pub(crate) struct ContractedCharges {
    /// q_ia Gamma^K
    p_ia: Array2<f64>,
    /// q_ij Gamma^J
    p_ij: Array2<f64>,
}

impl LowdinChargeWorkspace {
    pub(crate) fn nocc(&self) -> usize {
        self.occupied.len()
    }

    pub(crate) fn nvirt(&self) -> usize {
        self.virtuals.len()
    }

    pub(crate) fn q_ia_index(&self, occupied: usize, virtual_orbital: usize) -> usize {
        occupied * self.nvirt() + virtual_orbital
    }

    pub(crate) fn contract(
        &self,
        gamma_j: &Array2<f64>,
        gamma_k: &Array2<f64>,
    ) -> Result<ContractedCharges> {
        let natoms = self.q_ia.ncols();
        ensure!(
            gamma_j.dim() == (natoms, natoms) && gamma_k.dim() == (natoms, natoms),
            "sTDA gamma kernels do not match the Lowdin charge atom count"
        );
        Ok(ContractedCharges {
            p_ia: self.q_ia.dot(gamma_k),
            p_ij: self.q_ij.dot(gamma_j),
        })
    }
}

impl ContractedCharges {
    pub(crate) fn transition_rows(&self) -> &Array2<f64> {
        &self.p_ia
    }

    pub(crate) fn occupied_pair_rows(&self) -> &Array2<f64> {
        &self.p_ij
    }

    /// (ia|jb)^K
    pub(crate) fn transition_term(
        &self,
        charges: &LowdinChargeWorkspace,
        i: usize,
        a: usize,
        j: usize,
        b: usize,
    ) -> f64 {
        let ia = charges.q_ia_index(i, a);
        let jb = charges.q_ia_index(j, b);
        self.p_ia.row(ia).dot(&charges.q_ia.row(jb))
    }

    /// (ij|ab)^J
    pub(crate) fn exchange_term(
        &self,
        charges: &LowdinChargeWorkspace,
        i: usize,
        a: usize,
        j: usize,
        b: usize,
    ) -> f64 {
        let ij = packed_pair(i, j);
        let ab = packed_pair(a, b);
        self.p_ij.row(ij).dot(&charges.q_ab.row(ab))
    }
}

/// Build only the active occupied/virtual Lowdin charges needed by sTDA.
///
/// This is deliberately more compact than the reusable RPA-xTB full-MO charge
/// tensor. Large sTDA calculations retain only 10--20% of the orbitals, so a
/// full `natoms * norb * norb` allocation would throw away the main memory
/// advantage of Grimme's active-space construction.
pub(crate) fn build_active_lowdin_charges(
    overlap: &Array2<f64>,
    coefficients: &Array2<f64>,
    ao_to_atom: &[usize],
    natoms: usize,
    occupied: Vec<usize>,
    virtuals: Vec<usize>,
) -> Result<LowdinChargeWorkspace> {
    let (nbf, norb) = coefficients.dim();
    ensure!(
        overlap.dim() == (nbf, nbf),
        "sTDA overlap dimension mismatch"
    );
    ensure!(
        ao_to_atom.len() >= nbf,
        "sTDA ao_to_atom mapping is too short"
    );
    ensure!(natoms > 0, "sTDA requires at least one atom");
    ensure!(!occupied.is_empty(), "sTDA active occupied space is empty");
    ensure!(!virtuals.is_empty(), "sTDA active virtual space is empty");
    for &orbital in occupied.iter().chain(virtuals.iter()) {
        ensure!(
            orbital < norb,
            "sTDA active orbital index exceeds coefficient columns"
        );
    }

    let s_half = symmetric_square_root(overlap)?;
    let nocc = occupied.len();
    let nvirt = virtuals.len();
    let mut active_coefficients = Array2::<f64>::zeros((nbf, nocc + nvirt));
    for (column, &orbital) in occupied.iter().chain(virtuals.iter()).enumerate() {
        active_coefficients
            .column_mut(column)
            .assign(&coefficients.column(orbital));
    }
    let lowdin_coefficients = s_half.dot(&active_coefficients);

    let mut q_ia = Array2::<f64>::zeros((nocc * nvirt, natoms));
    let mut q_ij = Array2::<f64>::zeros((nocc * (nocc + 1) / 2, natoms));
    let mut q_ab = Array2::<f64>::zeros((nvirt * (nvirt + 1) / 2, natoms));

    for mu in 0..nbf {
        let atom = ao_to_atom[mu];
        if atom >= natoms {
            bail!(
                "sTDA ao_to_atom index {} exceeds atom count {}",
                atom,
                natoms
            );
        }
        for i in 0..nocc {
            let ci = lowdin_coefficients[(mu, i)];
            for a in 0..nvirt {
                q_ia[(i * nvirt + a, atom)] += ci * lowdin_coefficients[(mu, nocc + a)];
            }
            for j in 0..=i {
                q_ij[(packed_pair(i, j), atom)] += ci * lowdin_coefficients[(mu, j)];
            }
        }
        for a in 0..nvirt {
            let ca = lowdin_coefficients[(mu, nocc + a)];
            for b in 0..=a {
                q_ab[(packed_pair(a, b), atom)] += ca * lowdin_coefficients[(mu, nocc + b)];
            }
        }
    }

    let max_transition_charge_sum_abs = q_ia
        .rows()
        .into_iter()
        .map(|row| row.sum().abs())
        .fold(0.0_f64, f64::max);
    let mut max_orbital_norm_deviation = 0.0_f64;
    for i in 0..nocc {
        max_orbital_norm_deviation =
            max_orbital_norm_deviation.max((q_ij.row(packed_pair(i, i)).sum() - 1.0).abs());
    }
    for a in 0..nvirt {
        max_orbital_norm_deviation =
            max_orbital_norm_deviation.max((q_ab.row(packed_pair(a, a)).sum() - 1.0).abs());
    }

    Ok(LowdinChargeWorkspace {
        occupied,
        virtuals,
        q_ia,
        q_ij,
        q_ab,
        max_transition_charge_sum_abs,
        max_orbital_norm_deviation,
    })
}

pub(crate) fn packed_pair(p: usize, q: usize) -> usize {
    let (hi, lo) = if p >= q { (p, q) } else { (q, p) };
    hi * (hi + 1) / 2 + lo
}

fn symmetric_square_root(matrix: &Array2<f64>) -> Result<Array2<f64>> {
    ensure!(
        matrix.nrows() == matrix.ncols(),
        "sTDA overlap must be square"
    );
    let linalg = LinAlg::new(Backend::Auto)?;
    let (eigenvalues, eigenvectors) = linalg.eigh(matrix)?;
    let minimum = eigenvalues.iter().copied().fold(f64::INFINITY, f64::min);
    ensure!(
        minimum >= -1.0e-10,
        "sTDA overlap is not positive semidefinite; minimum eigenvalue = {minimum}"
    );
    let n = matrix.nrows();
    let mut root = Array2::<f64>::zeros((n, n));
    for i in 0..n {
        root[(i, i)] = eigenvalues[i].max(1.0e-12).sqrt();
    }
    Ok(eigenvectors.dot(&root).dot(&eigenvectors.t()))
}
