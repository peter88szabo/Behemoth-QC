//! Common KS screening for both cBSE spin channels on evGW.
//! This is an inverse in the SCF transition-product basis.
//! In eigenvalue-only GW both frames have the same orbitals. Build the
//! static inverse from SCF gaps while leaving the dynamical GW poles alone.
//! A one-shot or frozen-W calculation already has this dielectric.

use super::spectral_adjoint::{SpectralG0W0Adjoint, SpectralG0W0Forward, StaticKernelSeed};
use crate::correlation::bse::BseSpin;
use anyhow::{ensure, Context, Result};
use ndarray::{linalg::general_mat_mul, s, Array2, ArrayView2};
use ndarray_linalg::InverseCInto;

type Mat = Array2<f64>;

/// Static direct-RPA inverse in occupied-major transition order. Energies
/// and broadening are in hartree. Positive gaps and a positive Coulomb
/// metric make T positive definite. The cached inverse serves many pair
/// rows and both first-derivative contractions.
#[derive(Clone, Debug)]
pub(super) struct InitialScreen {
    pub gaps: Vec<f64>,
    pub inverse: Mat,
}

impl InitialScreen {
    /// Factor T = 4 V + diag(d + eta^2/d) once. A vanishing starting
    /// gap or a failed Cholesky factorization is a physical/numerical
    /// failure, never an instruction to substitute the GW dielectric.
    pub(super) fn new(gaps: Vec<f64>, mut v: Mat, eta: f64) -> Result<Self> {
        ensure!(
            !gaps.is_empty()
                && v.dim() == (gaps.len(), gaps.len())
                && gaps.iter().all(|d| d.is_finite() && *d > 0.)
                && eta.is_finite()
                && eta >= 0.,
            "invalid initial BSE screening gaps, Coulomb matrix or kernel broadening"
        );
        v *= 4.;
        for (i, &d) in gaps.iter().enumerate() {
            v[(i, i)] += d + eta * eta / d;
        }
        let inverse = v
            .invc_into()
            .context("initial BSE screening matrix is not positive definite")?;
        Ok(Self { gaps, inverse })
    }

    /// The absolute MO indices of the screening window can differ from
    /// both Green and frontier windows. No scissor acts on these gaps.
    pub(super) fn from_scf(gw: &SpectralG0W0Forward, eta: f64) -> Result<Self> {
        let w = gw.windows.screening();
        let m = w.particle_hole_dimension();
        let gaps = w
            .active_occupied()
            .flat_map(|i| {
                w.active_virtual()
                    .map(move |a| gw.orbital_energies[a] - gw.orbital_energies[i])
            })
            .collect();
        Self::new(
            gaps,
            gw.coulomb
                .as_standard_layout()
                .to_owned()
                .into_shape((m, m))?,
            eta,
        )
    }

    /// Form 4 u_ij^T T^-1 u_ab in optical (ia,jb) order. Tile the
    /// virtual pairs, avoiding a second (vv,ov) copy of the GW vertex.
    pub(super) fn resonant(&self, gw: &SpectralG0W0Forward) -> Mat {
        let (oo, vv, _, _) = sectors(gw);
        let (o, v) = (oo.width, vv.width);
        let m = o * v;
        let left = oo.rows(gw, 0, o * o).dot(&self.inverse);
        let mut kernel = Mat::zeros((m, m));
        for start in (0..v * v).step_by(tile(m)) {
            let end = (start + tile(m)).min(v * v);
            let block = left.dot(&vv.rows(gw, start, end).t());
            for ((ij, ab), &value) in block.indexed_iter() {
                let col = start + ab;
                kernel[(ij / o * v + col / v, ij % o * v + col % v)] = 4. * value;
            }
        }
        kernel
    }

    /// Cross only the virtual indices of the attraction, retaining
    /// ordinary bare singlet exchange. This is absent for outer TDA.
    pub(super) fn coupling(&self, gw: &SpectralG0W0Forward, spin: BseSpin) -> Mat {
        let (_, _, ov, vo) = sectors(gw);
        let v = ov.width;
        let m = self.gaps.len();
        let left = ov.rows(gw, 0, m).dot(&self.inverse);
        let cross = left.dot(&vo.rows(gw, 0, m).t());
        let c = if spin == BseSpin::Singlet { 2. } else { 0. };
        Mat::from_shape_fn((m, m), |(ia, jb)| {
            let (i, a, j, b) = (ia / v, ia % v, jb / v, jb % v);
            c * gw.coulomb[(i, a, j, b)] - gw.coulomb[(i, b, j, a)]
                + 4. * cross[(i * v + b, a * vo.width + j)]
        })
    }

    /// Reverse 4 S : U_l T^-1 U_r^T at fixed BSE amplitudes. Both
    /// rectangular vertices have weight 4 (8 after folding equal pairs).
    /// Only the symmetric part of the T weight contributes. In particular
    /// its diagonal acts on bare SCF energies *after* the GW adjoint solve.
    pub(super) fn add_adjoint(
        &self,
        gw: &SpectralG0W0Forward,
        seed: &StaticKernelSeed<'_>,
        adj: &mut SpectralG0W0Adjoint,
    ) {
        let (oo, vv, ov, vo) = sectors(gw);
        let m = self.gaps.len();
        let mut dt = Mat::zeros((m, m));
        let mut pull = |s: ArrayView2<f64>, l: Sector, r: Sector| {
            let rl = l.rows(gw, 0, s.nrows()).dot(&self.inverse);
            let mut dl = Mat::zeros(rl.dim());
            for start in (0..s.ncols()).step_by(tile(m)) {
                let end = (start + tile(m)).min(s.ncols());
                let panel = s.slice(s![.., start..end]);
                let rr = r.rows(gw, start, end).dot(&self.inverse);
                general_mat_mul(4., &panel, &rr, 1., &mut dl);
                r.add(adj, start, &(panel.t().dot(&rl) * 4.));
            }
            general_mat_mul(-1., &rl.t(), &dl, 1., &mut dt);
            l.add(adj, 0, &dl);
        };
        pull(seed.resonant, oo, vv);
        if let Some(b) = &seed.coupling {
            pull(b.view(), ov, vo);
        }
        let w = gw.windows.screening();
        let v = vv.width;
        for (k, &d) in self.gaps.iter().enumerate() {
            let dd = dt[(k, k)] * (1. - seed.broadening.powi(2) / d.powi(2));
            adj.orbital_energies[w.active_occupied().start + k / v] -= dd;
            adj.orbital_energies[w.active_virtual().start + k % v] += dd;
            for l in 0..m {
                adj.coulomb[(k / v, k % v, l / v, l % v)] += 2. * (dt[(k, l)] + dt[(l, k)]);
            }
        }
    }
}

/// About two MiB per temporary pair panel (at least one row).
fn tile(m: usize) -> usize {
    (262144 / m).max(1)
}

/// Index rectangle of ordered pairs in the Green-function window.
#[derive(Clone, Copy)]
struct Sector {
    first: usize,
    second: usize,
    width: usize,
}

/// Ordered OO, VV, OV, VO blocks. Mixed blocks in the optical B term
/// have opposite storage order, even though the orbitals are real.
fn sectors(gw: &SpectralG0W0Forward) -> (Sector, Sector, Sector, Sector) {
    let w = gw.windows.screening();
    let g = gw.windows.green().active_orbitals().start;
    let a = w.active_occupied().start - g;
    let b = w.active_virtual().start - g;
    let (o, v) = (w.active_occupied_count(), w.active_virtual_count());
    let make = |first, second, width| Sector {
        first,
        second,
        width,
    };
    (make(a, a, o), make(b, b, v), make(a, b, v), make(b, a, o))
}

impl Sector {
    /// Read only the requested rows of the existing ordered GW vertex.
    fn rows(self, gw: &SpectralG0W0Forward, start: usize, end: usize) -> Mat {
        let (_, _, o, v) = gw.vertex.dim();
        Mat::from_shape_fn((end - start, o * v), |(i, j)| {
            gw.vertex[(
                self.first + (start + i) / self.width,
                self.second + (start + i) % self.width,
                j / v,
                j % v,
            )]
        })
    }

    /// Add each adjoint to the same (p,q,i,a) used in the forward pass.
    fn add(self, adj: &mut SpectralG0W0Adjoint, start: usize, rows: &Mat) {
        let v = adj.vertex.dim().3;
        for ((i, j), &x) in rows.indexed_iter() {
            adj.vertex[(
                self.first + (start + i) / self.width,
                self.second + (start + i) % self.width,
                j / v,
                j % v,
            )] += x;
        }
    }
}
