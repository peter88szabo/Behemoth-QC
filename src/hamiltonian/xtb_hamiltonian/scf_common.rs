//! Shared xTB SCF loop helpers.
//!
//! Keep method-specific physics in the GFN modules, but centralize the
//! repeatedly copied iteration bookkeeping: energy component contractions,
//! convergence output, charge residuals, and DIIS/Broyden charge/Fock mixing.

use anyhow::Result;
use ndarray::{Array1, Array2};

#[cfg(not(any(feature = "openblas", feature = "intel-mkl")))]
use crate::lowdin_gendiag::{
    diag_in_orthonormal_basis_divide_conquer_with_linalg, lowdin_orthogonalizer_divide_conquer,
};
use crate::molecule::{DiisError, MethodStruct, ScfMixer};
use crate::numeric::blas_threads::CappedBlasThreads;
#[cfg(any(feature = "openblas", feature = "intel-mkl"))]
use crate::numeric::linalg::FactorizedGeneralizedEigh;
use crate::numeric::linalg::{
    commutator_error_array2, flatten_array2_row_major, symmetrize_in_place_array2,
    unflatten_square_array2, LinAlg,
};
use crate::solver::broyden::Broyden;
use crate::solver::diis::Diis;

use super::core::{damp_charges, dot_mat_array2, fock_matrix_array2, rmsdq, XtbMol};
use super::gfn1::update_qat_from_qsh;

/// OpenBLAS/LAPACK overhead grows faster than its useful parallelism for
/// eigensolves at this size. Cap those xTB-only dense linear-algebra regions
/// at a small BLAS team while leaving Rayon density, overlap, and gradient
/// kernels at the requested worker count.
///
/// The conservative cutoff is anchored by the C48H18 benchmark (228 AOs);
/// larger matrices retain the caller's configured BLAS thread count.
pub(super) const XTB_ADAPTIVE_LINALG_MAX_NBF: usize = 256;
pub(super) const XTB_LINALG_BLAS_THREAD_CAP: i32 = 8;

#[inline]
fn xtb_linalg_blas_guard(nbf: usize) -> Option<CappedBlasThreads> {
    (nbf <= XTB_ADAPTIVE_LINALG_MAX_NBF
        && rayon::current_num_threads() > XTB_LINALG_BLAS_THREAD_CAP as usize)
        .then(|| CappedBlasThreads::acquire(XTB_LINALG_BLAS_THREAD_CAP))
}

/// Reusable xTB generalized eigensolver for a fixed overlap matrix.
///
/// BLAS builds use the upstream-xTB strategy: factorize S once, then solve
/// each SCF eigenproblem with DSYGST + DSYEVD + DTRSM. Pure-Rust builds retain
/// the previous Löwdin path as an exact fallback.
pub(super) struct XtbGeneralizedEigenSolver {
    nbf: usize,
    #[cfg(any(feature = "openblas", feature = "intel-mkl"))]
    factorized: FactorizedGeneralizedEigh,
    #[cfg(not(any(feature = "openblas", feature = "intel-mkl")))]
    linalg: LinAlg,
    #[cfg(not(any(feature = "openblas", feature = "intel-mkl")))]
    orthogonalizer: Array2<f64>,
}

impl XtbGeneralizedEigenSolver {
    pub(super) fn new(overlap: &Array2<f64>, eps: f64) -> Result<Self> {
        let _blas_guard = xtb_linalg_blas_guard(overlap.nrows());
        #[cfg(any(feature = "openblas", feature = "intel-mkl"))]
        {
            let _ = eps;
            Ok(Self {
                nbf: overlap.nrows(),
                factorized: FactorizedGeneralizedEigh::new(overlap)?,
            })
        }
        #[cfg(not(any(feature = "openblas", feature = "intel-mkl")))]
        {
            Ok(Self {
                nbf: overlap.nrows(),
                linalg: LinAlg::new(crate::numeric::linalg::Backend::Auto)?,
                orthogonalizer: lowdin_orthogonalizer_divide_conquer(overlap, eps)?,
            })
        }
    }

    #[inline]
    pub(super) fn solve(
        &mut self,
        hamiltonian: &Array2<f64>,
        order: usize,
    ) -> Result<(Array1<f64>, Array2<f64>)> {
        let _blas_guard = xtb_linalg_blas_guard(self.nbf);
        #[cfg(any(feature = "openblas", feature = "intel-mkl"))]
        {
            anyhow::ensure!(order == 1, "factorized xTB eigensolver supports ITYPE=1");
            self.factorized.solve(hamiltonian)
        }
        #[cfg(not(any(feature = "openblas", feature = "intel-mkl")))]
        {
            diag_in_orthonormal_basis_divide_conquer_with_linalg(
                &self.linalg,
                hamiltonian,
                &self.orthogonalizer,
                order,
            )
        }
    }
}

pub(super) fn apply_level_shift_array2(
    fmat: &Array2<f64>,
    smat: &Array2<f64>,
    cmat: &Array2<f64>,
    nocc: usize,
    level_shift: f64,
) -> Array2<f64> {
    let (nbf, _) = fmat.dim();
    if level_shift <= 0.0 || nocc >= nbf {
        return fmat.clone();
    }

    let sc = smat.dot(cmat);
    let mut shifted = fmat.clone();
    for orb in nocc..nbf {
        for i in 0..nbf {
            let si = sc[(i, orb)];
            for j in 0..nbf {
                shifted[(i, j)] += level_shift * si * sc[(j, orb)];
            }
        }
    }
    symmetrize_in_place_array2(&mut shifted);
    shifted
}

#[derive(Debug, Clone, Copy)]
pub(super) struct ScfEnergyComponents {
    pub(super) e1: f64,
    pub(super) e2: f64,
    pub(super) e3: f64,
    pub(super) e_elec: f64,
}

pub(super) fn restricted_energy_components(
    mol: &XtbMol,
    pmat: &Array2<f64>,
    h0: &Array2<f64>,
    gmat: &Array2<f64>,
    qsh: &[f64],
    qat: &[f64],
) -> ScfEnergyComponents {
    let e1 = dot_mat_array2(pmat, h0);
    let e2 = 0.5 * shell_quadratic(gmat, qsh);
    let e3 = atom_cubic(mol, qat) / 3.0;
    ScfEnergyComponents {
        e1,
        e2,
        e3,
        e_elec: e1 + e2 + e3,
    }
}

pub(super) fn spin_separated_energy_components(
    mol: &XtbMol,
    p_alpha: &Array2<f64>,
    p_beta: &Array2<f64>,
    h0: &Array2<f64>,
    gmat: &Array2<f64>,
    qsh_alpha: &[f64],
    qsh_beta: &[f64],
    qat_alpha: &[f64],
    qat_beta: &[f64],
) -> ScfEnergyComponents {
    let e1 = dot_mat_array2(p_alpha, h0) + dot_mat_array2(p_beta, h0);
    let e2 = 0.5 * (shell_quadratic(gmat, qsh_alpha) + shell_quadratic(gmat, qsh_beta));
    let e3 = (atom_cubic(mol, qat_alpha) + atom_cubic(mol, qat_beta)) / 3.0;
    ScfEnergyComponents {
        e1,
        e2,
        e3,
        e_elec: e1 + e2 + e3,
    }
}

fn shell_quadratic(gmat: &Array2<f64>, qsh: &[f64]) -> f64 {
    let mut value = 0.0;
    for i in 0..qsh.len() {
        for j in 0..qsh.len() {
            value += qsh[i] * gmat[(i, j)] * qsh[j];
        }
    }
    value
}

fn atom_cubic(mol: &XtbMol, qat: &[f64]) -> f64 {
    let mut value = 0.0;
    for at in 0..mol.nat {
        let gamma = mol
            .shells
            .iter()
            .find(|sh| sh.atom == at)
            .map(|sh| sh.gamma)
            .unwrap_or(0.0);
        value += qat[at].powi(3) * gamma;
    }
    value
}

pub(super) fn charge_residual(qsh: &[f64], oqsh: &[f64]) -> Vec<f64> {
    qsh.iter().zip(oqsh.iter()).map(|(a, b)| a - b).collect()
}

pub(super) fn sum_vectors(left: &[f64], right: &[f64]) -> Vec<f64> {
    left.iter().zip(right.iter()).map(|(a, b)| a + b).collect()
}

#[derive(Debug, Clone, Copy)]
pub(super) struct ScfConvergence {
    pub(super) delta_energy: f64,
    pub(super) charge_rms: f64,
    pub(super) converged: bool,
}

pub(super) fn scf_convergence(
    e_elec: f64,
    old_e_elec: f64,
    qsh: &[f64],
    oqsh: &[f64],
    ethresh: f64,
    qconv: f64,
) -> ScfConvergence {
    let delta_energy = (e_elec - old_e_elec).abs();
    let charge_rms = rmsdq(qsh, oqsh);
    ScfConvergence {
        delta_energy,
        charge_rms,
        converged: delta_energy < ethresh && charge_rms < qconv,
    }
}

pub(super) fn charges_converged(
    e_elec: f64,
    old_e_elec: f64,
    qsh: &[f64],
    oqsh: &[f64],
    ethresh: f64,
    qconv: f64,
) -> bool {
    scf_convergence(e_elec, old_e_elec, qsh, oqsh, ethresh, qconv).converged
}

pub(super) fn print_scf_header(verbosity: u8) {
    if verbosity == 0 {
        return;
    }
    if verbosity > 1 {
        println!(
            "{:>5} {:>14} {:>14} {:>14} {:>14} {:>14}",
            "Cycle", "E0th", "E2nd", "E3rd", "Eelec", "dEelec"
        );
    } else {
        println!("{:>5} {:>14} {:>14}", "Cycle", "Eelec", "dEelec");
    }
}

pub(super) fn print_scf_cycle(
    verbosity: u8,
    iter: usize,
    energy: ScfEnergyComponents,
    old_e_elec: f64,
) {
    if verbosity == 0 {
        return;
    }
    let deltae = if iter == 1 {
        0.0
    } else {
        energy.e_elec - old_e_elec
    };
    if verbosity > 1 {
        println!(
            "{:>5} {:>14.8} {:>14.8} {:>14.8} {:>14.8} {:>14.8}",
            iter, energy.e1, energy.e2, energy.e3, energy.e_elec, deltae
        );
    } else {
        println!("{:>5} {:>14.8} {:>14.8}", iter, energy.e_elec, deltae);
    }
}

pub(super) struct ScfAccelerator {
    diis: Option<Diis>,
    broyden: Option<Broyden>,
    diis_error: DiisError,
    diis_damping: f64,
    charge_damping: f64,
}

impl ScfAccelerator {
    pub(super) fn new(method: &MethodStruct, ncharge: usize) -> Result<Self> {
        let diis = if method.use_diis && method.scf_mixer == ScfMixer::Diis {
            Some(Diis::new(method.diis_max))
        } else {
            None
        };
        let broyden = if method.use_diis && method.scf_mixer == ScfMixer::Broyden {
            Some(Broyden::new(ncharge, method.broyden_beta)?)
        } else {
            None
        };
        Ok(Self {
            diis,
            broyden,
            diis_error: method.diis_error,
            diis_damping: method.diis_damping,
            charge_damping: method.scf_damping,
        })
    }

    pub(super) fn mix_charges_and_fock(
        &mut self,
        iter: usize,
        linalg: &LinAlg,
        mol: &XtbMol,
        smat: &Array2<f64>,
        h0: &Array2<f64>,
        gmat: &Array2<f64>,
        pmat: &Array2<f64>,
        qsh: &mut Vec<f64>,
        qat: &mut Vec<f64>,
        oqsh: &[f64],
        oqat: &[f64],
    ) -> Result<Array2<f64>> {
        let qsh_resid = charge_residual(qsh, oqsh);
        if self.broyden.is_none() {
            damp_charges(iter, qsh, qat, oqsh, oqat, self.charge_damping);
        }

        let mut fmat = fock_matrix_array2(mol, smat, h0, gmat, qsh, qat);
        if let Some(diis) = self.diis.as_mut() {
            match self.diis_error {
                DiisError::FockCommutator => {
                    let err = commutator_error_array2(linalg, &fmat, pmat, smat)?;
                    diis.push(flatten_array2_row_major(&fmat), err);
                    if let Some(f_ex) = diis.extrapolate_with_damping(self.diis_damping) {
                        fmat = unflatten_square_array2(&f_ex, mol.nbf)?;
                        symmetrize_in_place_array2(&mut fmat);
                    }
                }
                DiisError::ChargeResidual => {
                    diis.push(qsh.clone(), qsh_resid);
                    if let Some(q_ex) = diis.extrapolate_with_damping(self.diis_damping) {
                        *qsh = q_ex;
                        update_qat_from_qsh(mol, qsh, qat);
                        fmat = fock_matrix_array2(mol, smat, h0, gmat, qsh, qat);
                    }
                }
            }
        }

        if let Some(broyden) = self.broyden.as_mut() {
            let dq_in = oqsh
                .iter()
                .zip(qsh.iter())
                .map(|(qin, qout)| qout - qin)
                .collect::<Vec<_>>();
            *qsh = broyden.mix(oqsh, &dq_in);
            update_qat_from_qsh(mol, qsh, qat);
            fmat = fock_matrix_array2(mol, smat, h0, gmat, qsh, qat);
        }

        Ok(fmat)
    }
}
#[cfg(test)]
mod tests {
    use super::apply_level_shift_array2;
    use ndarray::{array, Array2};

    #[test]
    fn level_shift_adds_to_virtual_subspace_for_orthonormal_basis() {
        let fmat = Array2::<f64>::zeros((3, 3));
        let smat = Array2::eye(3);
        let cmat = Array2::eye(3);

        let shifted = apply_level_shift_array2(&fmat, &smat, &cmat, 1, 0.25);

        assert_eq!(shifted[(0, 0)], 0.0);
        assert_eq!(shifted[(1, 1)], 0.25);
        assert_eq!(shifted[(2, 2)], 0.25);
        assert_eq!(shifted[(0, 1)], 0.0);
    }

    #[test]
    fn zero_level_shift_is_noop() {
        let fmat = array![[1.0, 0.2], [0.2, 2.0]];
        let smat = Array2::eye(2);
        let cmat = Array2::eye(2);

        let shifted = apply_level_shift_array2(&fmat, &smat, &cmat, 1, 0.0);

        assert_eq!(shifted, fmat);
    }
}
