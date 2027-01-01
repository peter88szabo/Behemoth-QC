//! Incremental two-electron builds for integral-direct SCF.
//!
//! The two-electron part of a Fock matrix, G[P] = J[P] - K[P]/2 (or its
//! spin-resolved open-shell form), is linear in the density. A direct SCF can
//! therefore keep the last density it represented, P_r, together with G[P_r],
//! and form the next matrix as
//!
//!   G[P] = G[P_r] + G[P - P_r].
//!
//! The density difference shrinks as the SCF converges, so density-weighted
//! Schwarz screening removes more and more shell quartets from the second
//! term while the integral threshold itself stays fixed. Screening errors of
//! the successive increments add up, so a complete rebuild is made every
//! [`FULL_REBUILD_EVERY`] builds (the reset interval of LQCC's direct SCF) and
//! once more when the SCF reports convergence, so the final energy and Fock
//! matrix never contain accumulated increments.
//!
//! Only a few AO matrices are stored: one density and one G matrix per spin.

use anyhow::{bail, Result};
use ndarray::Array2;

/// Builds made from density differences between two complete rebuilds.
pub(crate) const FULL_REBUILD_EVERY: usize = 20;

/// The last represented densities and their two-electron matrices.
pub(crate) struct IncrementalFock {
    represented: Option<(Vec<Array2<f64>>, Vec<Array2<f64>>)>,
    increments_since_full: usize,
    last_was_incremental: bool,
    /// Complete builds made so far.
    pub(crate) full_builds: usize,
    /// Builds made from a density difference.
    pub(crate) incremental_builds: usize,
}

impl IncrementalFock {
    pub(crate) fn new() -> Self {
        Self {
            represented: None,
            increments_since_full: 0,
            last_was_incremental: false,
            full_builds: 0,
            incremental_builds: 0,
        }
    }

    /// Makes the next build a complete one.
    pub(crate) fn force_full_rebuild(&mut self) {
        self.represented = None;
    }

    /// True when the most recent matrices came from a density difference.
    pub(crate) const fn last_was_incremental(&self) -> bool {
        self.last_was_incremental
    }

    /// Returns G for `densities`, one matrix per spin channel.
    ///
    /// `two_electron` must return the two-electron matrices of whatever
    /// densities it is given (no core Hamiltonian). It is called with the
    /// density differences for an incremental build and with the densities
    /// themselves for a complete one.
    pub(crate) fn build<F>(
        &mut self,
        densities: &[&Array2<f64>],
        mut two_electron: F,
    ) -> Result<Vec<Array2<f64>>>
    where
        F: FnMut(&[Array2<f64>]) -> Result<Vec<Array2<f64>>>,
    {
        let incremental = self.increments_since_full < FULL_REBUILD_EVERY
            && self.represented.as_ref().is_some_and(|(old, _)| {
                old.len() == densities.len()
                    && old.iter().zip(densities).all(|(a, b)| a.dim() == b.dim())
            });
        let matrices = if incremental {
            let (old_densities, old_matrices) =
                self.represented.as_ref().expect("checked above");
            let differences = densities
                .iter()
                .zip(old_densities)
                .map(|(new, old)| *new - old)
                .collect::<Vec<_>>();
            let increments = two_electron(&differences)?;
            if increments.len() != old_matrices.len() {
                bail!("incremental Fock build returned the wrong number of spin matrices");
            }
            self.increments_since_full += 1;
            self.incremental_builds += 1;
            old_matrices
                .iter()
                .zip(increments)
                .map(|(old, increment)| old + &increment)
                .collect::<Vec<_>>()
        } else {
            let owned = densities.iter().map(|p| (*p).clone()).collect::<Vec<_>>();
            let matrices = two_electron(&owned)?;
            if matrices.len() != densities.len() {
                bail!("direct Fock build returned the wrong number of spin matrices");
            }
            self.increments_since_full = 0;
            self.full_builds += 1;
            matrices
        };
        self.last_was_incremental = incremental;
        self.represented = Some((
            densities.iter().map(|p| (*p).clone()).collect(),
            matrices.clone(),
        ));
        Ok(matrices)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    /// A linear map stands in for G: increments must reproduce it exactly,
    /// and the counters must show the periodic complete rebuild.
    #[test]
    fn increments_reproduce_a_linear_map_and_reset_periodically() {
        let map = |p: &Array2<f64>| p.dot(&array![[2.0, 0.5], [0.5, 1.0]]) + p.t();
        let mut state = IncrementalFock::new();
        let mut density = array![[1.0, 0.2], [0.2, 0.5]];
        for step in 0..(2 * FULL_REBUILD_EVERY + 3) {
            density = &density * 0.9 + &array![[0.01, 0.0], [0.0, 0.02]] * step as f64;
            let built = state
                .build(&[&density], |d| Ok(d.iter().map(map).collect()))
                .unwrap();
            let exact = map(&density);
            assert!((&built[0] - &exact).iter().all(|x| x.abs() < 1.0e-12));
        }
        assert_eq!(state.full_builds, 3);
        assert_eq!(state.incremental_builds, 2 * FULL_REBUILD_EVERY);
        state.force_full_rebuild();
        state.build(&[&density], |d| Ok(d.iter().map(map).collect())).unwrap();
        assert!(!state.last_was_incremental());
        assert_eq!(state.full_builds, 4);
    }
}
