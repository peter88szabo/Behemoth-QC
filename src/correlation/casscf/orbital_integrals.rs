//! One set of integrals per set of orbitals, shared by the CI and the gradient.
//!
//! A macro-iteration needs two things at every new set of orbitals: the
//! active-space Hamiltonian for the CI, and the generalised Fock for the
//! orbital gradient. They were built independently -- the CI through the
//! CASCI transform (inactive Fock, then `(tu|vw)` by a four-index AO -> MO
//! transformation), the gradient through its own inactive Fock and the block
//! `(n v|w x)` -- so the inactive Fock was built twice, and `(tu|vw)` was
//! transformed although it is the active slice of `(n v|w x)`:
//!
//! ```text
//! core energy  E_core = E_nuc + (1/2) sum D^I (h + F^I)   = E_nuc + sum_i (h_ii + F^I_ii)
//! h_eff        h_tu   = F^I_tu                            (MO basis)
//! (tu|vw)             = (n v|w x) at n = t
//! ```
//!
//! PySCF builds its `_ERIS` object once per macro-iteration for the same
//! reason. Nothing here depends on the CI densities, so the bundle is built
//! before the CI and handed to the gradient afterwards; only the active Fock,
//! which needs `gamma`, is left to the gradient.

use anyhow::Result;
use ndarray::{Array2, Array4};

use super::generalised_fock::general_active_integrals;
use crate::correlation::casci::common::build_common_orbital_active_space_hamiltonian;
use crate::correlation::casci::AbInitioCasciActiveSpace;
use crate::correlation::xtb_correlation_methods::casci::ActiveSpaceIntegrals;
use crate::hamiltonian::hartree_fock::build_fock_matrix_with_exact_exchange_fraction;
use super::integral_source::CasscfIntegralSource;
use crate::molecule_integrals::PackedAoEri;

/// The density-independent integrals at one set of orbitals.
#[derive(Debug, Clone)]
pub struct OrbitalIntegrals {
    /// `F^I = h + J - K/2` of the inactive density, MO basis.
    pub inactive_fock: Array2<f64>,
    /// `(n v|w x)`: one general index, three active (local) ones.
    pub general: Array4<f64>,
    /// Nuclear repulsion plus the inactive electrons' energy.
    pub core_energy: f64,
}

impl OrbitalIntegrals {
    pub fn build(
        molecular_orbitals: &Array2<f64>,
        core_hamiltonian: &Array2<f64>,
        nuclear_repulsion_energy: f64,
        ao_eris: &dyn CasscfIntegralSource,
        inactive: &[usize],
        active: &[usize],
    ) -> Result<Self> {
        let n_ao = molecular_orbitals.nrows();
        let mut inactive_density = Array2::<f64>::zeros((n_ao, n_ao));
        for &i in inactive {
            let column = molecular_orbitals.column(i);
            for mu in 0..n_ao {
                for nu in 0..n_ao {
                    inactive_density[(mu, nu)] += 2.0 * column[mu] * column[nu];
                }
            }
        }
        let inactive_fock_ao = ao_eris.fock(core_hamiltonian, &inactive_density)?;
        let core_energy = nuclear_repulsion_energy
            + inactive_density
                .iter()
                .zip(core_hamiltonian.iter())
                .zip(inactive_fock_ao.iter())
                .map(|((d, h), f)| 0.5 * d * (h + f))
                .sum::<f64>();
        let inactive_fock = molecular_orbitals.t().dot(&inactive_fock_ao).dot(molecular_orbitals);
        let general = general_active_integrals(molecular_orbitals, active, ao_eris)?;
        Ok(Self {
            inactive_fock,
            general,
            core_energy,
        })
    }

    /// The active-space Hamiltonian, by slicing.
    pub fn active_space(&self, active: &[usize], n_alpha: usize, n_beta: usize) -> Result<ActiveSpaceIntegrals> {
        let n = active.len();
        let one_body = Array2::from_shape_fn((n, n), |(t, u)| self.inactive_fock[(active[t], active[u])]);
        let two_body = Array4::from_shape_fn((n, n, n, n), |(t, u, v, w)| self.general[(active[t], u, v, w)]);
        ActiveSpaceIntegrals::new(n, n_alpha, n_beta, self.core_energy, one_body, two_body)
    }
}

/// The active-space Hamiltonian at some orbitals, and the shared integrals
/// when they were built.
pub struct PreparedActiveSpace {
    pub integrals: ActiveSpaceIntegrals,
    pub orbital: Option<OrbitalIntegrals>,
    pub inactive: Vec<usize>,
    pub active: Vec<usize>,
    pub seconds: f64,
}

/// Build the active-space Hamiltonian, either from the shared bundle
/// (`fused`) or by the CASCI transform.
#[allow(clippy::too_many_arguments)]
pub fn prepare(
    molecular_orbitals: &Array2<f64>,
    core_hamiltonian: &Array2<f64>,
    nuclear_repulsion_energy: f64,
    ao_eris: &dyn CasscfIntegralSource,
    active_space: &AbInitioCasciActiveSpace,
    occupied_orbitals: usize,
    max_memory_mb: usize,
    fused: bool,
) -> Result<PreparedActiveSpace> {
    let start = std::time::Instant::now();
    let resolved = active_space.validate_and_resolve_rhf(molecular_orbitals.ncols(), occupied_orbitals)?;
    let inactive = resolved.core_orbitals.clone();
    let active = resolved.active_orbitals.clone();
    if fused {
        let orbital = OrbitalIntegrals::build(
            molecular_orbitals,
            core_hamiltonian,
            nuclear_repulsion_energy,
            ao_eris,
            &inactive,
            &active,
        )?;
        let integrals = orbital.active_space(&active, resolved.n_alpha, resolved.n_beta)?;
        return Ok(PreparedActiveSpace {
            integrals,
            orbital: Some(orbital),
            inactive,
            active,
            seconds: start.elapsed().as_secs_f64(),
        });
    }
    let packed = ao_eris.packed().ok_or_else(|| {
        anyhow::anyhow!("the unfused CASCI transform needs the four-index integrals; use fused integrals with {}", ao_eris.describe())
    })?;
    let prepared = build_common_orbital_active_space_hamiltonian(
        molecular_orbitals,
        core_hamiltonian,
        nuclear_repulsion_energy,
        packed,
        resolved,
        max_memory_mb,
    )?;
    Ok(PreparedActiveSpace {
        integrals: prepared.integrals,
        orbital: None,
        inactive,
        active,
        seconds: prepared.timings.core_hamiltonian_seconds
            + prepared.timings.active_eri_transformation_seconds,
    })
}
