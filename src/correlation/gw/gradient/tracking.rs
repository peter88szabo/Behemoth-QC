//! State matching for independent spin sectors at a crossing.
//!
//! Only the choice of eigenvector uses the inter-geometry metric. The
//! eigenvalue and gradient always come from the ordinary BSE evaluator.

use super::{BseFollowStep, BseForward, BseRootFollower};
use crate::hamiltonian::{
    hartree_fock::RhfBasisRepresentation,
    tddft::state_overlap::{mixed_ao_overlap, ResponseWavefunction},
};
use crate::molecule::Molecule;
use anyhow::{ensure, Context, Result};
use ndarray::{s, Array2};

/// The frame is small compared with the quasiparticle intermediates.
/// It contains occupied and virtual coefficients and only the accepted
/// state's normalized response density. Trial anchors can be cloned.
#[derive(Clone, Debug)]
pub(super) struct Frames {
    previous: Option<ResponseWavefunction>,
    next: Option<(Molecule, bool, usize)>,
    diagnostics: Option<(f64, f64, Option<f64>)>,
}

impl BseRootFollower {
    /// Prepare a comparison with an accepted geometry using mixed Gaussian
    /// overlaps and normalized X+Y amplitudes. Call before each gradient
    /// evaluation on a dedicated follower. The initial root is zero based.
    /// Search only the lowest `roots` of the given spin, with at most as
    /// many candidates as there are particle-hole pairs. Discard a trial
    /// follower if the optimizer rejects its geometry.
    pub fn prepare_geometry(
        &mut self,
        mol: &Molecule,
        rep: RhfBasisRepresentation,
        roots: usize,
    ) -> Result<()> {
        ensure!(
            roots > self.initial,
            "initial BSE root outside the tracking window"
        );
        ensure!(
            self.previous.is_none(),
            "cannot switch BSE tracking metrics mid-trajectory"
        );
        let frames = self.frames.get_or_insert_with(|| {
            Box::new(Frames {
                previous: None,
                next: None,
                diagnostics: None,
            })
        });
        frames.next = Some((mol.clone(), rep == RhfBasisRepresentation::Spherical, roots));
        frames.diagnostics = None;
        Ok(())
    }

    /// Return the smallest occupied-space cosine, the largest competing
    /// absolute state overlap, and the distance in Eh to the nearest other
    /// root of this spin (absent for a one-dimensional sector).
    pub fn geometry_diagnostics(&self) -> Option<(f64, f64, Option<f64>)> {
        self.frames.as_ref()?.diagnostics
    }

    /// Project the previous transition density onto the current MOs once,
    /// then form all overlaps in the requested root window. MO signs and
    /// occupied/virtual rotations cancel. The positive metric is used here
    /// only for identity, never to renormalize an energy or its derivative.
    pub(super) fn select_geometry(
        &mut self,
        spectrum: &BseForward,
        c: &Array2<f64>,
    ) -> Result<usize> {
        let frames = self.frames.as_mut().context("missing BSE tracking frame")?;
        let (mol, spherical, roots) = frames
            .next
            .take()
            .context("prepare each geometry before BSE root following")?;
        let w = spectrum.gw.windows.screening();
        let occ = c.slice(s![.., w.active_occupied()]).to_owned();
        let vir = c.slice(s![.., w.active_virtual()]).to_owned();
        let shape = (occ.ncols(), vir.ncols());
        let n = roots.min(spectrum.excitations.len());
        ensure!(
            n > self.initial && spectrum.x.ncols() == shape.0 * shape.1,
            "insufficient active BSE states"
        );
        let mut current = ResponseWavefunction::new(vec![occ], vec![vir], vec![], &mol, spherical);
        let transition = |k: usize| -> Result<Array2<f64>> {
            let mut x = spectrum.x.row(k).to_owned();
            if let Some(y) = spectrum.y.as_ref() {
                x += &y.row(k);
            }
            let norm = x.dot(&x).sqrt();
            ensure!(
                norm.is_finite() && norm > 0.0,
                "invalid BSE transition norm"
            );
            x /= norm;
            Ok(x.into_shape(shape)?)
        };
        let (state, value, occupied, runner_up) = if let Some(previous) = &frames.previous {
            use ndarray_linalg::SVD;
            let ao = mixed_ao_overlap(previous, &current)?;
            ensure!(
                previous.occupied[0].ncols() == shape.0 && previous.virtuals[0].ncols() == shape.1,
                "changed BSE window during state following"
            );
            let so = previous.occupied[0].t().dot(&ao).dot(&current.occupied[0]);
            let sv = previous.virtuals[0].t().dot(&ao).dot(&current.virtuals[0]);
            let min_occ = so
                .svd(false, false)?
                .1
                .iter()
                .copied()
                .fold(1.0_f64, f64::min);
            let projected = so.t().dot(&previous.roots[0][0]).dot(&sv);
            let mut best = (0, 0.0);
            let mut second = 0.0_f64;
            for k in 0..n {
                let score = (&projected * &transition(k)?).sum().abs();
                ensure!(score.is_finite(), "non-finite BSE state overlap");
                if score > best.1 {
                    second = best.1;
                    best = (k, score);
                } else {
                    second = second.max(score);
                }
            }
            (best.0, best.1, min_occ, second)
        } else {
            (self.initial, 1., 1., 0.)
        };
        let isolation = spectrum
            .excitations
            .iter()
            .enumerate()
            .filter(|(k, _)| *k != state)
            .map(|(_, e)| (e - spectrum.excitations[state]).abs())
            .reduce(f64::min);
        current.roots.push(vec![transition(state)?]);
        frames.previous = Some(current);
        frames.diagnostics = Some((occupied, runner_up, isolation));
        self.last = Some(BseFollowStep {
            state,
            overlap: value,
            switched_from: self.last.map(|s| s.state).filter(|k| *k != state),
        });
        Ok(state)
    }
}
