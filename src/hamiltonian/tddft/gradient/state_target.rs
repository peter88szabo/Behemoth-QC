//! Choice of the (possibly multidimensional) eigenspace behind
//! stationary excited-state derivatives. A pure gradient retains
//! its ordinary root policy. A Hessian also checks both boundaries.
use anyhow::{ensure, Result};
use ndarray::Array2;

type Mat = Array2<f64>;
/// Limit for identifying a single common excitation energy, in Eh.
/// Do not merge spectroscopically distinct near neighbours. All response
/// residuals are checked again against the unsplit pencil.
pub(super) const SAME_ENERGY: f64 = 1e-8;

#[derive(Clone, Copy)]
pub(super) struct Target {
    pub first: usize,
    /// Zero for a standard gradient. One means an isolated Hessian.
    pub count: usize,
}
impl From<usize> for Target {
    fn from(first: usize) -> Self {
        Self { first, count: 0 }
    }
}

impl Target {
    /// Extra storage in bytes for the electronic block, all independent
    /// polarization probes and their retained AO and Cartesian results.
    /// Bound both the count and its triangular number before allocation.
    pub fn extra(self, n: u128, m: u128, nc: usize) -> u128 {
        if self.count <= 1 {
            return 0;
        }
        let k = self.count as u128;
        let probes = k * (k + 1) / 2;
        let q = nc as u128 + 3;
        let per_probe = 10 * n * n + 4 * m + q * q + 8 * q;
        (probes - 1)
            .saturating_mul(per_probe)
            .saturating_add(12 * m * k + 8 * k * k)
            .saturating_mul(8)
    }

    /// Reject impractically large probe lists even before the central
    /// eigensolve. The main Hessian budget includes these again with
    /// all other simultaneous workspaces.
    pub fn check_storage(self, n: usize, m: usize, nc: usize, mb: usize) -> Result<()> {
        ensure!(
            self.extra(n as u128, m as u128, nc) < mb as u128 * 1048576,
            "insufficient memory for {} degenerate states and their pair probes",
            self.count
        );
        Ok(())
    }

    /// Include the next eigenpair, when it exists. Otherwise a truncated
    /// iterative eigensolve could hide the second partner of a multiplet,
    /// even if the nuclear RHS happens to have no component along it.
    pub fn window(self, available: usize) -> Result<usize> {
        let end = self
            .first
            .checked_add(self.count)
            .filter(|&i| i <= available);
        ensure!(
            end.is_some(),
            "state block exceeds the {available} available excitations"
        );
        Ok(end.unwrap().saturating_add(1).min(available))
    }

    /// The primary root is already present. Also solve the adjoint
    /// equations at each remaining basis vector and at each normalized
    /// sum (i+j)/sqrt(2). Real polarization then recovers off-diagonal
    /// matrix elements of the effective force and curvature. All amplitudes
    /// come from this same solve, so their phase and gauge cannot drift.
    pub fn probes(
        self,
        root: usize,
        energies: &[f64],
        p: &Mat,
        n: &Mat,
    ) -> Result<Vec<(Mat, Mat)>> {
        if self.count == 0 {
            return Ok(vec![]);
        }
        let end = root
            .checked_add(self.count)
            .filter(|&i| i <= energies.len() && i <= p.ncols() && i <= n.ncols());
        ensure!(
            end.is_some(),
            "incomplete excitation block for the state Hessian"
        );
        let end = end.unwrap();
        ensure!(
            energies.iter().all(|e| e.is_finite()),
            "nonfinite state energy"
        );
        for i in root..end {
            ensure!((energies[i]-energies[root]).abs()<=SAME_ENERGY,
                "states {} and {} are split by {:.4e} Eh. A degenerate block requires a common energy within {SAME_ENERGY:.1e} Eh",
                root+1,i+1,(energies[i]-energies[root]).abs());
            for (j, &energy) in energies.iter().enumerate() {
                if !(root..end).contains(&j) {
                    ensure!((energies[i]-energy).abs()>SAME_ENERGY,
                        "state {} is unresolved from state {}. Include the complete degenerate space using @tddft root and degenerate_roots. An individual Hessian is undefined",i+1,j+1);
                }
            }
        }
        let mut probes = Vec::new();
        let col = |m: &Mat, i: usize| m.column(i).to_owned().insert_axis(ndarray::Axis(1));
        for i in root + 1..end {
            probes.push((col(p, i), col(n, i)));
        }
        for i in root..end {
            for j in i + 1..end {
                let pair = |m: &Mat| (col(m, i) + col(m, j)) * std::f64::consts::FRAC_1_SQRT_2;
                probes.push((pair(p), pair(n)));
            }
        }
        Ok(probes)
    }
}
