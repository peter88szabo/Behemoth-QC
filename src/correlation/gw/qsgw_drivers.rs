//! Reference-specific entry points for quasiparticle-self-consistent GW.
//!
//! # Why there is one driver rather than four
//!
//! `qsGW` builds its own effective Fock matrix from exact exchange and the GW
//! self-energy. Nothing from the reference functional survives into it, so a
//! Hartree-Fock and a Kohn-Sham starting point differ only in the initial
//! guess for `C`. The four entry points below therefore all unpack their
//! result into the same [`QsGwMeanField`] and call the same driver; keeping
//! them separate is a matter of taking the fields off four different structs,
//! not of four different methods.

use anyhow::{bail, Result};
use ndarray::Array2;

use crate::correlation::dft::{RksResult, UksResult};
use crate::hamiltonian::hartree_fock::matrices::build_fock_matrix_with_exact_exchange_fraction;
use crate::hamiltonian::hartree_fock::{RhfResult, UhfResult};
use crate::integrals::ri_jk::InCoreRiJk;
use crate::molecule_integrals::PackedAoEri;
use crate::numeric::memory::default_max_memory_mb;

use super::evgw::EvGwOptions;
use super::g0w0::G0W0Options;
use super::integrals::GwIntegrals;
use super::integrals_four_centre::FourCentreGwIntegrals;
use super::integrals_ri::FittedGwIntegrals;
use super::orbital_windows::GwOrbitalWindows;
use super::qsgw::{restricted_qsgw, QsGwIntegralSource, QsGwMeanField, QsGwResult};
use super::qsgw_unrestricted::{
    unrestricted_qsgw, UnrestrictedQsGwIntegrals, UnrestrictedQsGwMeanField,
    UnrestrictedQsGwResult,
};
use super::reference::GwReference;

/// Exact four-centre integrals, reused across cycles.
///
/// The AO integrals never change -- only the orbitals that contract them do --
/// so the packed tensor is built once and the molecular-orbital transform is
/// what repeats.
pub struct FourCentreQsGwSource<'a> {
    pub ao_eris: &'a PackedAoEri,
}

impl QsGwIntegralSource for FourCentreQsGwSource<'_> {
    fn integrals<'a>(
        &'a self,
        reference: &'a GwReference,
        windows: &GwOrbitalWindows,
    ) -> Result<Box<dyn GwIntegrals + 'a>> {
        Ok(Box::new(FourCentreGwIntegrals::with_split_windows(
            self.ao_eris,
            reference,
            [windows.clone(), windows.clone()],
        )?))
    }

    fn fock_matrix(
        &self,
        core_hamiltonian: &Array2<f64>,
        density: &Array2<f64>,
        _orbitals: &Array2<f64>,
        _occupied: usize,
    ) -> Result<Array2<f64>> {
        // Full exact exchange, whatever the reference was: `qsGW` replaces the
        // exchange-correlation potential rather than correcting it.
        build_fock_matrix_with_exact_exchange_fraction(
            core_hamiltonian,
            density,
            self.ao_eris,
            1.0,
        )
    }
}

/// Density-fitted integrals for both the GW transform and the Fock rebuild.
///
/// The transform is the reason to want this: `qsGW` redoes it every cycle
/// because the orbitals move, and density fitting turns a four-index transform
/// into a three-index one.
pub struct FittedQsGwSource<'a> {
    pub provider: &'a InCoreRiJk,
}

impl QsGwIntegralSource for FittedQsGwSource<'_> {
    fn integrals<'a>(
        &'a self,
        reference: &'a GwReference,
        windows: &GwOrbitalWindows,
    ) -> Result<Box<dyn GwIntegrals + 'a>> {
        Ok(Box::new(FittedGwIntegrals::with_split_windows(
            self.provider,
            reference,
            [windows.clone(), windows.clone()],
            default_max_memory_mb(),
        )?))
    }

    fn fock_matrix(
        &self,
        core_hamiltonian: &Array2<f64>,
        density: &Array2<f64>,
        orbitals: &Array2<f64>,
        occupied: usize,
    ) -> Result<Array2<f64>> {
        // `RiJkBuild::exchange` is the bare `sum_i (mu i|nu i)`, and the
        // closed-shell Fock matrix is `H + J - K` with that convention -- the
        // relation `ri_jk`'s own tests assert against an exact build.
        let occupied_columns: Vec<usize> = (0..occupied).collect();
        let fitted = self.provider.build(density, orbitals, &occupied_columns)?;
        Ok(core_hamiltonian + &fitted.coulomb - &fitted.exchange)
    }
}

/// `qsGW` on a converged restricted Hartree-Fock reference, four-centre.
pub fn closed_shell_qsgw(
    result: &RhfResult,
    windows: &GwOrbitalWindows,
    g0w0: &G0W0Options,
    options: &EvGwOptions,
) -> Result<QsGwResult> {
    let _clock = crate::correlation::gw::clock::GwClock::start();
    let Some(ao_eris) = result.packed_ao_electron_repulsion_integrals.as_ref() else {
        bail!(
            "qsGW needs the packed AO integrals both for the molecular-orbital transform and to \
             rebuild the Fock matrix each cycle; this reference did not keep them, so re-run the \
             SCF with a conventional ERI algorithm"
        );
    };
    let source = FourCentreQsGwSource { ao_eris };
    let mean_field = QsGwMeanField {
        core_hamiltonian: &result.core_hamiltonian,
        overlap: &result.overlap,
        coefficients: &result.molecular_orbitals,
        orbital_energies: &result.orbital_energies,
        occupied_orbitals: result.occupied_orbitals,
        overlap_eigenvalue_floor: OVERLAP_FLOOR,
    };
    restricted_qsgw(&source, &mean_field, windows, g0w0, options)
}

/// `qsGW` on a converged restricted Kohn-Sham reference, four-centre.
///
/// The functional supplies the initial orbitals and nothing else: the
/// effective Fock matrix `qsGW` converges to contains exact exchange and the
/// GW self-energy, so there is no `Sig_x - v_xc` correction here.
pub fn closed_shell_kohn_sham_qsgw(
    result: &RksResult,
    windows: &GwOrbitalWindows,
    g0w0: &G0W0Options,
    options: &EvGwOptions,
) -> Result<QsGwResult> {
    let _clock = crate::correlation::gw::clock::GwClock::start();
    let Some(ao_eris) = result.packed_ao_electron_repulsion_integrals.as_ref() else {
        bail!(
            "qsGW needs the packed AO integrals both for the molecular-orbital transform and to \
             rebuild the Fock matrix each cycle; this Kohn-Sham reference did not keep them, so \
             re-run it with exact two-electron integrals"
        );
    };
    let source = FourCentreQsGwSource { ao_eris };
    let mean_field = QsGwMeanField {
        core_hamiltonian: &result.core_hamiltonian,
        overlap: &result.overlap,
        coefficients: &result.molecular_orbitals,
        orbital_energies: &result.orbital_energies,
        occupied_orbitals: result.occupied_orbitals,
        overlap_eigenvalue_floor: OVERLAP_FLOOR,
    };
    restricted_qsgw(&source, &mean_field, windows, g0w0, options)
}

/// `qsGW` on a converged unrestricted Hartree-Fock reference.
///
/// Genuinely spin-polarised: two effective Fock matrices, two sets of relaxed
/// orbitals, one shared screening. See [`super::qsgw_unrestricted`].
pub fn open_shell_qsgw(
    result: &UhfResult,
    integrals: &UnrestrictedQsGwIntegrals<'_>,
    split: &[GwOrbitalWindows; 2],
    g0w0: &G0W0Options,
    options: &EvGwOptions,
) -> Result<UnrestrictedQsGwResult> {
    let _clock = crate::correlation::gw::clock::GwClock::start();
    let mean_field = UnrestrictedQsGwMeanField {
        core_hamiltonian: &result.core_hamiltonian,
        overlap: &result.overlap,
        coefficients: [
            &result.alpha_molecular_orbitals,
            &result.beta_molecular_orbitals,
        ],
        orbital_energies: [
            &result.alpha_orbital_energies,
            &result.beta_orbital_energies,
        ],
        occupied: [result.alpha_electrons, result.beta_electrons],
        overlap_eigenvalue_floor: OVERLAP_FLOOR,
    };
    unrestricted_qsgw(integrals, &mean_field, split, g0w0, options)
}

/// `qsGW` on a converged unrestricted Kohn-Sham reference.
///
/// The functional supplies the initial orbitals and nothing else: the
/// converged Fock matrices carry exact exchange and the GW self-energy.
pub fn open_shell_kohn_sham_qsgw(
    result: &UksResult,
    integrals: &UnrestrictedQsGwIntegrals<'_>,
    split: &[GwOrbitalWindows; 2],
    g0w0: &G0W0Options,
    options: &EvGwOptions,
) -> Result<UnrestrictedQsGwResult> {
    let _clock = crate::correlation::gw::clock::GwClock::start();
    let mean_field = UnrestrictedQsGwMeanField {
        core_hamiltonian: &result.core_hamiltonian,
        overlap: &result.overlap,
        coefficients: [
            &result.alpha_molecular_orbitals,
            &result.beta_molecular_orbitals,
        ],
        orbital_energies: [
            &result.alpha_orbital_energies,
            &result.beta_orbital_energies,
        ],
        occupied: [result.alpha_electrons, result.beta_electrons],
        overlap_eigenvalue_floor: OVERLAP_FLOOR,
    };
    unrestricted_qsgw(integrals, &mean_field, split, g0w0, options)
}

/// The Lowdin overlap-eigenvalue floor the SCF uses.
const OVERLAP_FLOOR: f64 = 1.0e-10;
