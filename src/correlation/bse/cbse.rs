//! Correlation-augmented BSE (Holzer and Klopper, JCP 149, 101101
//! (2018), doi:10.1063/1.5051028, Eq. 4). Static, real, restricted
//! orbitals in atomic units. The final attractive interaction uses KS gaps
//! in its dielectric function even when the quasiparticles are from evGW.
//! The additional correlation kernel does not enter G, W or Sigma.

mod relaxed;

use super::{static_screened_kernel, BseSpin};
use crate::correlation::gw::{GwIntegrals, OrbitalWindow};
use anyhow::{ensure, Context, Result};
use ndarray::{Array2, ArrayView3};

type Matrix = Array2<f64>;

/// Spin-independent parts of the two electron-hole blocks, in hartree.
/// Only O(n_pair^2) data survive the initial GW iteration. No orbitals,
/// pole tensors or quadrature data are cloned into the GW history.
pub(super) struct KsAttraction {
    bare: Matrix,
    a: Matrix,
    b: Option<Matrix>,
}

impl KsAttraction {
    /// Contract the direct-RPA KS poles into -W_KS(ij,ab) and -W_KS(ib,ja).
    /// The caller has already restricted both orbital indices of rho to W.
    /// TDA omits B at the outer solve only. The KS dielectric always
    /// includes both frequency branches and both spin components.
    pub fn from_poles(
        integrals: &dyn GwIntegrals,
        window: &OrbitalWindow,
        density: ArrayView3<'_, f64>,
        omega: &[f64],
        eta: f64,
        tda: bool,
    ) -> Result<Self> {
        let o = window.active_occupied_count();
        let v = window.active_virtual_count();
        let n = o * v;
        ensure!(
            density.dim() == (o + v, o + v, n)
                && omega.len() == n
                && omega.iter().all(|w| w.is_finite() && *w > 0.0)
                && eta.is_finite()
                && eta >= 0.0,
            "cBSE requires stable KS direct-RPA screening over the entire W window"
        );
        let mut a = static_screened_kernel(&density, omega, window, eta)?;
        let oo = integrals.occupied_occupied_virtual_virtual(0, 0)?;
        ensure!(oo.dim() == (o, o, v, v), "cBSE (ij|ab) window mismatch");
        for ((ia, jb), x) in a.indexed_iter_mut() {
            *x -= oo[(ia / v, jb / v, ia % v, jb % v)];
        }
        drop(oo);
        let ov = integrals.occupied_virtual_pairs(0, 0)?;
        ensure!(ov.dim() == (o, v, o, v), "cBSE (ia|jb) window mismatch");
        let bare = Matrix::from_shape_fn((n, n), |(ia, jb)| ov[(ia / v, ia % v, jb / v, jb % v)]);
        drop(ov);
        let b = (!tda).then(|| {
            // Screen the uncrossed charge pairs with one weighted GEMM,
            // and then exchange only the virtual indices of the attraction.
            // The two time orderings and the closed-shell spin sum give 4.
            // At zero frequency W = v - rho diag(4*omega/(omega^2+eta^2)) rho^T.
            // The broadening eta and the pole energies are both in hartree.
            let poles = Matrix::from_shape_fn((n, n), |(ia, m)| {
                let w = omega[m];
                density[(ia / v, o + ia % v, m)] * (4.0 * w / (w*w + eta*eta)).sqrt()
            });
            let w = &bare - &poles.dot(&poles.t());
            Matrix::from_shape_fn((n, n), |(ia, jb)| {
                -w[(ia / v * v + jb % v, jb / v * v + ia % v)]
            })
        });
        Ok(Self { bare, a, b })
    }

    /// Insert the final QP energy differences exactly once, in A only.
    /// The QP array and spin-adapted kernel matrices use the W window.
    pub fn with_gaps(
        mut self,
        window: &OrbitalWindow,
        qp: &[f64],
        correlation: (Matrix, Option<Matrix>),
    ) -> Result<CbseBlocks> {
        let o = window.active_occupied_count();
        let v = window.active_virtual_count();
        let n = o * v;
        ensure!(
            qp.len() == o + v
                && self.a.dim() == (n, n)
                && correlation.0.dim() == (n, n)
                && correlation.1.iter().all(|t| t.dim() == (n, n)),
            "cBSE KS screening, QP gaps and correlation kernel windows disagree"
        );
        for ia in 0..n {
            self.a[(ia, ia)] += qp[o + ia % v] - qp[ia / v];
        }
        Ok(CbseBlocks {
            ks: self,
            correlation,
        })
    }
}

/// The KS attractions with the final QP diagonal and both spin projections
/// of the correlation kernel (only the singlet if triplets were disabled).
pub(super) struct CbseBlocks {
    ks: KsAttraction,
    correlation: (Matrix, Option<Matrix>),
}

impl CbseBlocks {
    /// A and B receive identical c_sigma(ia|jb) + K_c^sigma for real orbitals.
    /// The bare charge factor is 2/0 for singlet/triplet. K_c^sigma
    /// already has the spin normalization of (aa +/- ab), so it must
    /// survive in the triplet even though the Hartree term vanishes.
    pub fn matrices(&self, spin: BseSpin) -> Result<(Matrix, Option<Matrix>)> {
        let fc = match spin {
            BseSpin::Singlet => &self.correlation.0,
            BseSpin::Triplet => self.correlation.1.as_ref().context("missing triplet f_c")?,
        };
        let augment = |block: &Matrix| {
            let mut out = block + fc;
            if spin == BseSpin::Singlet {
                out.scaled_add(spin.coulomb_factor(), &self.ks.bare);
            }
            out
        };
        Ok((augment(&self.ks.a), self.ks.b.as_ref().map(augment)))
    }
}
