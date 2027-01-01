//! Peak storage of the in-core EOM-CCSD sweeps, in f64 elements.
//!
//! Replay the schedule on tensor sizes before computing any amplitudes.
//! The traditional implementation retains whole graphs, so it continues
//! to use its original estimates. All counts here are additive upper
//! bounds on simultaneously live numerical arrays, not RSS measurements.

use super::{
    compact::{inputs, Schedule},
    equations::Model,
    spin::Space,
    EomSpin,
};
use crate::correlation::cc2::plan::{Id, Op};

/// Keep headroom outside the explicitly counted f64 arrays. The native
/// eight-core executable mapped about 26 MiB of code and libraries and
/// exceeded the array count by 36 MiB on the small aug-cc-pVDZ example.
/// Reserve 32 MiB for that baseline, 3 MiB per worker for BLAS and
/// thread-local buffers, plus 5% for allocator retention and alignment.
/// This empirical allowance is a planning guard, not a hard RSS limit.
pub(super) fn with_headroom(elements: u128) -> u128 {
    let workers = rayon::current_num_threads() as u128;
    elements + elements.div_ceil(20) + (32 + 3 * workers) * 131072
}

/// Counts for a forward interval. Held entries are the only ones that
/// need to survive across the next Krylov solve or reverse traversal.
struct Forward {
    peak: u128,
    held: u128,
}

impl Schedule {
    /// Count all live leaves and follow the primal release schedule.
    fn forward_storage(&self, m: &Model, end: usize) -> Forward {
        let ops = &m.plan.ops;
        let size = |i: Id| m.sizes[i] as u128;
        let leaf = |i: Id| matches!(ops[i], Op::Leaf);
        let mut held = (0..end).filter(|&i| leaf(i)).map(size).sum::<u128>();
        let mut peak = held;
        for i in 0..end {
            if self.live[i] && !leaf(i) {
                held += size(i);
                peak = peak.max(held);
            }
            for &j in &self.release[i] {
                if !leaf(j) {
                    held -= size(j);
                }
            }
        }
        Forward { peak, held }
    }

    /// Start with all objective and residual seeds. Include live weights
    /// and newly created input adjoints in the bound for a reverse pass.
    fn reverse_storage(&self, m: &Model) -> u128 {
        let ops = &m.plan.ops;
        let size = |i: Id| m.sizes[i] as u128;
        let mut seen = vec![false; ops.len()];
        seen[m.energy] = true;
        for i in m.omega.0 {
            seen[i] = true;
        }
        if let Some(eq) = self.equation {
            for i in eq.sigma.0 {
                seen[i] = true;
            }
        }
        let mut held = (0..ops.len()).filter(|&i| seen[i]).map(size).sum::<u128>();
        let mut peak = held;
        for i in (0..ops.len()).rev() {
            if !self.live[i] || matches!(ops[i], Op::Leaf) {
                continue;
            }
            inputs(&ops[i], |j| {
                if !seen[j] {
                    held += size(j);
                    seen[j] = true;
                }
            });
            peak = peak.max(held);
            held -= size(i);
        }
        peak
    }

    /// Energy-only, including the prefix part of a derivative run. The
    /// full transform, extraction of unique spatial pairs, and Davidson
    /// iterations occur in separate phases. The factor 40 allows one
    /// 32-row AO-pair tile plus private matrices and vectors per worker
    /// in integrals/ao_to_mo.rs. CCSD itself has a separate admission check.
    pub fn energy(&self, m: &Model, s: Space, n: u128, davidson: u128) -> u128 {
        let prefix = self.forward_storage(m, m.end);
        let q = s.singles() as u128;
        let active = (s.o + s.v) as u128;
        let pairs = active * (active + 1) / 2;
        if let Some(fit) = m.inputs.fit {
            let k = fit.k as u128;
            let sigma =
                m.sigma[usize::from(s.spin == EomSpin::Triplet)].workspace(&m.plan, &m.sizes);
            let tile = crate::correlation::cc2::plan::RiLadder::scratch(s.v);
            // RI replaces both the n^4 AO-to-MO transform and the
            // active pair square. Include the MO factors, metric,
            // intermediate transforms and AO factors shared with CCSD.
            let shared = 6 * n * n * k + 12 * k * k + 32 * n * n;
            return shared
                + 6 * q * q
                + tile
                + (prefix.peak + 2 * pairs * k).max(prefix.held + davidson + sigma);
        }
        let workers = rayon::current_num_threads() as u128;
        let transform = active.pow(4)
            + (active.pow(2) * n * (n + 1) / 2 + 40 * workers * n * n).max(pairs * pairs);
        let jac = m.sigma[usize::from(s.spin == EomSpin::Triplet)].workspace(&m.plan, &m.sizes);
        // The pair square is still alive while forming the initial
        // CIS guesses and is released before building any sigma vectors.
        let build = prefix.peak + pairs * pairs;
        let search = prefix.held + davidson + (pairs * pairs).max(jac);
        transform.max(build).max(search) + 6 * q * q + 32 * n * n
    }

    /// Account for the ground or excited gradient. The caller budgets
    /// the AO response and the iterative orbital solver separately.
    pub fn gradient(&self, m: &Model, s: Space) -> u128 {
        let ops = &m.plan.ops;
        let jac = m.sigma[..=usize::from(s.spin == EomSpin::Triplet)]
            .iter()
            .map(|x| x.workspace(&m.plan, &m.sizes))
            .max()
            .unwrap();
        let pass = self.forward_storage(m, ops.len());
        let active = (s.o + s.v) as u128;
        let pairs = active * (active + 1) / 2;
        let factors = m.inputs.fit.map(|x| 2 * pairs * x.k as u128);
        let adjoint_size = factors.unwrap_or(pairs * pairs);
        let size = |i: Id| m.sizes[i] as u128;
        let seeded = 2 * m.omega.0.into_iter().map(size).sum::<u128>() + 1;
        let adjoint = self.reverse_storage(m);
        pass.peak
            .max(pass.held + seeded + jac.max(adjoint + adjoint_size))
    }
}
