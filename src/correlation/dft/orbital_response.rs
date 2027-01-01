//! Stationary orbital spaces for ground-state Kohn–Sham derivatives.
//! The occupied projectors define both the exchange fit in the analytical
//! gradient and the independent rotations used in the Hessian.

use super::{DftTwoElectronMode, RksOptions, RksResult, UksResult};
use crate::hamiltonian::hartree_fock::hessian::{separated_ri_gradient, Orbitals, Reference};
use crate::integrals::range_separated::CoulombKernel;
use crate::molecule::Molecule;
use crate::numeric::memory::MemoryBudget;
use anyhow::{Context, Result};

/// Closed-shell reference with a single occupation-two projector. Recover
/// the physical Fock from the converged solution and validate stationarity
/// in the same AO metric used by the SCF.
pub(super) fn restricted<'a>(mol: &Molecule, scf: &'a RksResult) -> Result<Reference<'a>> {
    let mut r = Reference::build(
        mol,
        &scf.overlap,
        &[Orbitals {
            c: &scf.molecular_orbitals,
            f: &scf.kohn_sham_matrix,
            p: &scf.density,
            occ: scf.occupied_orbitals,
        }],
        false,
        scf.total_energy,
    )?;
    r.packed = scf.packed_ao_electron_repulsion_integrals.as_ref();
    Ok(r)
}

/// Unrestricted reference. Both spin blocks have unit occupation and
/// independent rotations, including when one occupied space is empty.
pub(super) fn unrestricted<'a>(mol: &Molecule, scf: &'a UksResult) -> Result<Reference<'a>> {
    let mut r = Reference::build(
        mol,
        &scf.overlap,
        &[
            Orbitals {
                c: &scf.alpha_molecular_orbitals,
                f: &scf.alpha_kohn_sham_matrix,
                p: &scf.alpha_density,
                occ: scf.alpha_electrons,
            },
            Orbitals {
                c: &scf.beta_molecular_orbitals,
                f: &scf.beta_kohn_sham_matrix,
                p: &scf.beta_density,
                occ: scf.beta_electrons,
            },
        ],
        false,
        scf.total_energy,
    )?;
    r.packed = scf.packed_ao_electron_repulsion_integrals.as_ref();
    Ok(r)
}

/// Complete J and K gradient (Eh/bohr) from the separated SCF fits.
/// Recreate the fits sequentially, reserving half the budget for the
/// retained wave function, grid and common gradient work.
pub(super) fn separated_fit(
    mol: &mut Molecule,
    r: &Reference,
    options: &RksOptions,
    kernel: Option<CoulombKernel>,
) -> Result<Vec<[f64; 3]>> {
    let DftTwoElectronMode::Rijk(fit) = &options.two_electron_mode else {
        anyhow::bail!("separated fit requires an RI-JK reference")
    };
    let available = MemoryBudget::from_megabytes(options.max_memory_mb)?.max_bytes() / 2;
    separated_ri_gradient(
        mol,
        r,
        options.basis_representation,
        &fit.auxiliary_basis_name,
        kernel.context("missing separated exchange interaction")?,
        available,
    )
}
