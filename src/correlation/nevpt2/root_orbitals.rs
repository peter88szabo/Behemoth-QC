//! The inactive and virtual orbitals one root's SC-NEVPT2 is written in.
//!
//! The Dyall `H0` of root `m` needs the inactive and the virtual block of
//!
//! ```text
//! F = F^I + F^A[gamma_m]
//! ```
//!
//! diagonal, with the eigenvalues as orbital energies (Angeli, Cimiraglia and
//! Malrieu, JCP 117, 9138 (2002): `eps_i`, `eps_r` are root `m`'s own). A
//! state-averaged CASSCF canonicalises with the average density, which is
//! right for no individual root. PySCF (`NEVPT(mc, root=i)`) and OpenMolcas
//! (`qdnevpt.F`, one core and one virtual Fock per state) both re-canonicalise.
//!
//! Choices made here, and why:
//!
//! * **Both Fock pieces come from the three-index factors** the classes use,
//!   so orbital energies, canonical orbitals and integrals are mutually
//!   consistent, and no four-index array is needed. `F^I` (`h + G[D^I]`) is the
//!   same for every root and built once; only `F^A[gamma_m]` is per root
//!   (OpenMolcas splits it the same way).
//! * **The active orbitals are not rotated.** SC-NEVPT2 is invariant to active
//!   rotations and the CI vectors refer to these orbitals. PySCF's
//!   `cas_natorb` additionally folds an active orbital with occupation exactly
//!   2 (0) into the inactive (virtual) block and refills the slots by energy,
//!   which can swap an active orbital for an inactive one; OpenMolcas does not,
//!   and neither does this.
//! * **Orbitals the CASSCF kept frozen stay as they are**, as in the CASSCF's
//!   own canonicalisation (PySCF's `mc.frozen` convention), so one root of a
//!   one-state CASSCF lands on the orbitals the single-state path uses.
//! * **Degenerate sets get the fixed convention per root**: without point-group
//!   symmetry the eigensolver's choice inside a degenerate set depends on
//!   rounding, and SC-NEVPT2 is not invariant to it.

use anyhow::{ensure, Result};
use ndarray::Array2;

use crate::correlation::casscf::canonicalise::diagonalise_block;
use crate::correlation::casscf::degenerate_convention::{fix_degenerate_sets, DEGENERACY_TOLERANCE};
use crate::correlation::casscf::integral_source::CasscfIntegralSource;
use crate::hamiltonian::hartree_fock::RhfResult;
use crate::integrals::cholesky_eri::CholeskyFactors;

/// One root's orbitals, the diagonal of its Fock matrix, and `F^I` in them.
#[derive(Debug, Clone)]
pub(crate) struct RootOrbitals {
    pub orbitals: Array2<f64>,
    pub energies: Vec<f64>,
    pub inactive_fock: Array2<f64>,
    /// Orbitals put in the degenerate-set convention.
    pub degenerate_rotated: usize,
}

pub(crate) struct RootCanonicaliser<'a> {
    cholesky: &'a CholeskyFactors,
    overlap: &'a Array2<f64>,
    orbitals: &'a Array2<f64>,
    inactive: &'a [usize],
    active: &'a [usize],
    virtuals: &'a [usize],
    /// Leading inactive orbitals left unrotated.
    fixed_inactive: usize,
    fix_degenerate: bool,
    /// `h + J[D^I] - K[D^I]/2`, AO basis; the same for every root.
    inactive_fock_ao: Array2<f64>,
}

impl<'a> RootCanonicaliser<'a> {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        reference: &'a RhfResult,
        cholesky: &'a CholeskyFactors,
        orbitals: &'a Array2<f64>,
        inactive: &'a [usize],
        active: &'a [usize],
        virtuals: &'a [usize],
        fixed_inactive: usize,
        fix_degenerate: bool,
    ) -> Result<Self> {
        ensure!(fixed_inactive <= inactive.len(), "cannot keep {fixed_inactive} of {} inactive orbitals fixed", inactive.len());
        let c_inactive = columns(orbitals, inactive);
        let inactive_density = c_inactive.dot(&c_inactive.t()) * 2.0;
        let inactive_fock_ao = cholesky.fock(&reference.core_hamiltonian, &inactive_density)?;
        Ok(Self {
            cholesky,
            overlap: &reference.overlap,
            orbitals,
            inactive,
            active,
            virtuals,
            fixed_inactive,
            fix_degenerate,
            inactive_fock_ao,
        })
    }

    /// Canonical inactive and virtual orbitals for the active density `gamma`
    /// (`gamma[(u, v)] = <E_uv>` over the active orbitals, in their order).
    pub(crate) fn canonicalise(&self, gamma: &Array2<f64>) -> Result<RootOrbitals> {
        let n_act = self.active.len();
        ensure!(gamma.dim() == (n_act, n_act), "active density is {:?}, the active space has {n_act} orbitals", gamma.dim());
        // gamma is symmetric for a real wave function; symmetrising makes
        // D^A exactly so, which the J/K builders assume.
        let symmetric = (gamma + &gamma.t()) * 0.5;
        let c_active = columns(self.orbitals, self.active);
        let active_density = c_active.dot(&symmetric).dot(&c_active.t());
        let zero = Array2::<f64>::zeros(self.inactive_fock_ao.dim());
        let fock_ao = &self.inactive_fock_ao + &self.cholesky.fock(&zero, &active_density)?;

        let mut orbitals = self.orbitals.clone();
        let fock = self.orbitals.t().dot(&fock_ao).dot(self.orbitals);
        let rotated_inactive = &self.inactive[self.fixed_inactive..];
        let inactive_energies = diagonalise_block(&mut orbitals, &fock, rotated_inactive)?;
        let virtual_energies = diagonalise_block(&mut orbitals, &fock, self.virtuals)?;
        let mut degenerate_rotated = 0;
        if self.fix_degenerate {
            degenerate_rotated = fix_degenerate_sets(&mut orbitals, self.overlap, rotated_inactive, &inactive_energies, DEGENERACY_TOLERANCE)?
                + fix_degenerate_sets(&mut orbitals, self.overlap, self.virtuals, &virtual_energies, DEGENERACY_TOLERANCE)?;
        }
        // Diagonal of F in the final basis for every block, as the CASSCF
        // canonicalisation reports it.
        let fock = orbitals.t().dot(&fock_ao).dot(&orbitals);
        let energies = (0..orbitals.ncols()).map(|p| fock[(p, p)]).collect();
        let inactive_fock = orbitals.t().dot(&self.inactive_fock_ao).dot(&orbitals);
        Ok(RootOrbitals { orbitals, energies, inactive_fock, degenerate_rotated })
    }
}

fn columns(orbitals: &Array2<f64>, list: &[usize]) -> Array2<f64> {
    Array2::from_shape_fn((orbitals.nrows(), list.len()), |(mu, k)| orbitals[(mu, list[k])])
}
