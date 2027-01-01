//! RI contractions for the static cBSE kernel in a rotated orbital basis.
//! Energies and Coulomb integrals use hartree. Holzer & Klopper, JCP 149,
//! 101101 (2018), Eq. 4. Both multiplicities use the same interaction.

use super::{KsAttraction, Matrix};
use crate::correlation::{dft::RksResult, gw::OrbitalWindow};
use crate::integrals::{ri_jk::InCoreRiJk, ri_to_mo::whitened_pair_factors};
use crate::numeric::{
    linalg::{Backend, LinAlg},
    memory::default_max_memory_mb,
};
use anyhow::{ensure, Result};
use ndarray::s;

impl KsAttraction {
    /// Build the screened direct attraction with the *initial* KS dielectric,
    /// but represent the electron and hole by the converged qsGW orbitals.
    /// In a Coulomb-orthonormal auxiliary basis, D = I + 4 sum_ia
    /// q_ia q_ia^T d_ia/(d_ia^2 + eta^2). Factor D = L L^T once. Acting
    /// with L^-1 on both factors evaluates W without forming an inverse.
    /// Only the outer de-excitation block may be omitted in TDA.
    pub(in crate::correlation::bse) fn in_qsgw_basis(
        ri: &InCoreRiJk,
        ks: &RksResult,
        c: &Matrix,
        active: &OrbitalWindow,
        eta: f64,
        tda: bool,
    ) -> Result<Self> {
        let occ = active.active_occupied();
        let vir = active.active_virtual();
        let (no, nv) = (occ.len(), vir.len());
        let n = no * nv;
        ensure!(
            n > 0
                && ks.converged
                && c.dim() == ks.molecular_orbitals.dim()
                && ri.number_of_aos() == c.nrows()
                && c.ncols() == active.total_orbitals()
                && ks.orbital_energies.len() == c.ncols()
                && occ.end == ks.occupied_orbitals
                && vir.start == occ.end
                && eta.is_finite()
                && eta >= 0.0,
            "incompatible initial KS and relaxed cBSE orbital spaces"
        );
        let budget = default_max_memory_mb();
        let la = LinAlg::new(Backend::Auto)?;
        let lower = {
            let mut q = whitened_pair_factors(ri, &ks.molecular_orbitals, &occ, &vir, budget)?;
            for (p, mut row) in q.rows_mut().into_iter().enumerate() {
                let d = ks.orbital_energies[vir.start + p % nv]
                    - ks.orbital_energies[occ.start + p / nv];
                ensure!(
                    d.is_finite() && d > 0.0,
                    "nonpositive KS transition energy in cBSE pair {p}"
                );
                row *= 2.0 * (d / (d * d + eta * eta)).sqrt();
            }
            let mut dielectric = q.t().dot(&q);
            dielectric.diag_mut().mapv_inplace(|x| x + 1.);
            la.cholesky_lower(&dielectric)?
        };
        let mut ov = whitened_pair_factors(ri, c, &occ, &vir, budget)?;
        let bare = ov.dot(&ov.t());
        let b = if tda {
            None
        } else {
            la.solve_lower_right_transpose_in_place(lower.view(), ov.view_mut())?;
            let w = ov.dot(&ov.t());
            Some(Matrix::from_shape_fn((n, n), |(ia, jb)| {
                -w[(ia / nv * nv + jb % nv, jb / nv * nv + ia % nv)]
            }))
        };
        drop(ov);
        // Place both triangular solves on the smaller occupied-pair block.
        // Stream virtual pairs in chunks to avoid a second full vv tensor.
        let mut ij = whitened_pair_factors(ri, c, &occ, &occ, budget)?;
        la.solve_lower_right_transpose_in_place(lower.view(), ij.view_mut())?;
        let wij = la.solve_upper_matrix(&lower.t().to_owned(), &ij.t().to_owned())?;
        let mut a = Matrix::zeros((n, n));
        let per = nv * (ri.number_of_auxiliaries() + ri.metric_rank() + no * no);
        let step = (1_048_576 / per.max(1)).max(1);
        for lo in (0..nv).step_by(step) {
            let hi = (lo + step).min(nv);
            let block = vir.start + lo..vir.start + hi;
            let vv = whitened_pair_factors(ri, c, &block, &vir, budget)?;
            let w = vv.dot(&wij);
            for i in 0..no {
                for j in 0..no {
                    let column = w.column(i * no + j);
                    let block = column.to_shape((hi - lo, nv))?;
                    a.slice_mut(s![i * nv + lo..i * nv + hi, j * nv..(j + 1) * nv])
                        .scaled_add(-1., &block);
                }
            }
        }
        Ok(Self { bare, a, b })
    }
}
