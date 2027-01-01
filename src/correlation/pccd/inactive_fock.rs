//! Screening the active space by a frozen core.
//!
//! # Freezing is not deleting
//!
//! A frozen core is still there. Its electrons still repel the valence ones,
//! and the active orbitals must feel them. The standard construction replaces
//! the bare one-electron Hamiltonian by the **inactive Fock operator**
//!
//! ```text
//! f_pq = h_pq + sum_{c in core} [ 2 <pc|qc> - <pc|cq> ]
//! ```
//!
//! and adds a constant core energy to the reference. Every active-space
//! quantity -- the pair denominators, the determinant energy, the orbital
//! gradient -- then reads `f` where it used to read `h`, and nothing else
//! changes.
//!
//! Omitting this is the subtle failure: the calculation runs, converges, and
//! returns a correlation energy that looks entirely plausible while the active
//! orbitals move in the field of a molecule that has lost its core electrons.
//!
//! # The core is not rotated
//!
//! PyBEST's documentation is explicit that frozen core orbitals "are neither
//! optimized during the orbital optimization, nor are they included in the
//! amplitude equations". So orbital optimisation with a frozen core needs **no
//! core-active gradient block**: the rotation space is the active window, as it
//! already was. The only thing a frozen core changes is which Hamiltonian the
//! active space sees, which is what this file supplies.

use anyhow::{ensure, Result};
use ndarray::Array2;

use crate::hamiltonian::hartree_fock::matrices::build_fock_matrix_with_exact_exchange_fraction;
use crate::integrals::ri_jk::InCoreRiJk;
use crate::molecule_integrals::PackedAoEri;

/// The frozen core's effect on everything else.
#[derive(Clone, Debug)]
pub(super) struct CoreScreening {
    /// Inactive Fock in the atomic-orbital basis.
    pub(super) fock_ao: Array2<f64>,
    /// Energy of the frozen core, a constant to add to the reference.
    pub(super) energy: f64,
}

impl CoreScreening {
    /// No frozen core: the bare Hamiltonian and no constant.
    pub(super) fn none(core_hamiltonian: &Array2<f64>) -> Self {
        Self {
            fock_ao: core_hamiltonian.clone(),
            energy: 0.0,
        }
    }
}

/// Closed-shell AO density of the frozen core orbitals, occupancy two.
fn core_density(coefficients: &Array2<f64>, frozen: usize) -> Array2<f64> {
    let block = coefficients.slice(ndarray::s![.., ..frozen]).to_owned();
    block.dot(&block.t()) * 2.0
}

/// Core energy from a density and the inactive Fock it produced.
///
/// `E_core = 1/2 sum_munu D_munu (h + f)_munu`, the ordinary closed-shell
/// expression -- the frozen core is a closed-shell determinant in its own
/// right, so its energy is the Hartree-Fock one.
fn core_energy(
    density: &Array2<f64>,
    core_hamiltonian: &Array2<f64>,
    fock_ao: &Array2<f64>,
) -> f64 {
    0.5 * density
        .iter()
        .zip(core_hamiltonian.iter().zip(fock_ao.iter()))
        .map(|(d, (h, f))| d * (h + f))
        .sum::<f64>()
}

/// Builds the core screening from exact four-centre integrals.
pub(super) fn exact_core_screening(
    core_hamiltonian: &Array2<f64>,
    coefficients: &Array2<f64>,
    frozen: usize,
    eris: &PackedAoEri,
) -> Result<CoreScreening> {
    if frozen == 0 {
        return Ok(CoreScreening::none(core_hamiltonian));
    }
    ensure!(
        frozen <= coefficients.ncols(),
        "pCCD was asked to freeze {frozen} orbitals but the reference has only {}",
        coefficients.ncols()
    );
    let density = core_density(coefficients, frozen);
    // Full exact exchange: the core is a Hartree-Fock closed shell.
    let fock_ao =
        build_fock_matrix_with_exact_exchange_fraction(core_hamiltonian, &density, eris, 1.0)?;
    let energy = core_energy(&density, core_hamiltonian, &fock_ao);
    Ok(CoreScreening { fock_ao, energy })
}

/// Builds the core screening from three-index factors (Cholesky or RI), whose
/// CASSCF Fock build is already `h + J - K/2` for a spin-summed density.
pub(super) fn factor_core_screening(
    core_hamiltonian: &Array2<f64>,
    coefficients: &Array2<f64>,
    frozen: usize,
    factors: &crate::integrals::cholesky_eri::CholeskyFactors,
) -> Result<CoreScreening> {
    use crate::correlation::casscf::integral_source::CasscfIntegralSource;
    if frozen == 0 {
        return Ok(CoreScreening::none(core_hamiltonian));
    }
    ensure!(
        frozen <= coefficients.ncols(),
        "pCCD was asked to freeze {frozen} orbitals but the reference has only {}",
        coefficients.ncols()
    );
    let density = core_density(coefficients, frozen);
    let fock_ao = factors.fock(core_hamiltonian, &density)?;
    let energy = core_energy(&density, core_hamiltonian, &fock_ao);
    Ok(CoreScreening { fock_ao, energy })
}

/// Builds the core screening from density-fitted integrals.
///
/// The provider returns `coulomb` and `exchange` in the convention where the
/// closed-shell two-electron Fock contribution is `coulomb - exchange`, i.e.
/// its `exchange` already carries the factor of one half.
pub(super) fn fitted_core_screening(
    core_hamiltonian: &Array2<f64>,
    coefficients: &Array2<f64>,
    frozen: usize,
    provider: &InCoreRiJk,
) -> Result<CoreScreening> {
    if frozen == 0 {
        return Ok(CoreScreening::none(core_hamiltonian));
    }
    ensure!(
        frozen <= coefficients.ncols(),
        "pCCD was asked to freeze {frozen} orbitals but the reference has only {}",
        coefficients.ncols()
    );
    let density = core_density(coefficients, frozen);
    let columns: Vec<usize> = (0..frozen).collect();
    let build = provider.build(&density, coefficients, &columns)?;
    let fock_ao = core_hamiltonian + &build.coulomb - &build.exchange;
    let energy = core_energy(&density, core_hamiltonian, &fock_ao);
    Ok(CoreScreening { fock_ao, energy })
}
