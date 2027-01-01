//! BSE@G0W0 on a closed-shell reference.
//!
//! # Why this does not simply call `closed_shell_g0w0`
//!
//! The Bethe-Salpeter matrix needs three things the GW step already built --
//! the quasiparticle energies, the screening's excitations, and `rho(p,q,m)`
//! -- plus two integral blocks GW never asks for. Going through the packaged
//! GW entry point would construct the integrals, throw them away, and force
//! this file to build a second identical set. So the integrals are built here
//! once and handed to both.
//!
//! # Which window the excitations live in
//!
//! The particle-hole space of a BSE calculation is the **screening** window's,
//! following MolGW, where `ncorew`/`nvirtualw` govern `W`, TD-DFT and BSE
//! alike. The quasiparticle energies come from the Green's function window,
//! which is generally wider, so they are sliced down to the screening window's
//! range before entering the diagonal.
//!
//! That slice is the one place the two windows have to be reconciled, and it
//! is why `W` is required to sit inside `G`: a screening orbital with no
//! quasiparticle energy would have nothing to put on the BSE diagonal.

use std::time::Instant;

use anyhow::{ensure, Context, Result};

use super::bse_timings::BseTimings;
use super::cbse::{CbseBlocks, KsAttraction};
use super::coupling::bse_coupling_matrix;
use super::dynamical::{dynamical_corrections, DynamicalCorrection};
use super::linear_response::solve_linear_response;
use super::oscillator::{
    configuration_dipoles, transition_properties, TransitionProperties, SINGLET_FACTOR,
};
use super::static_kernel::static_screened_kernel;
use super::tda::{bse_tda_matrix, solve_bse_tda, solve_bse_tda_roots, BseSpin, BseTdaSolution};
use crate::correlation::dft::RksResult;
use crate::correlation::gw::{
    kohn_sham_static_shift, kohn_sham_windows_for, reference_from_restricted_hartree_fock,
    reference_from_restricted_kohn_sham, restricted_evgw_with_modes, restricted_g0w0_with_modes,
    windows_for, EvGwIteration, EvGwOptions, ExchangeCorrelationShift, FittedGwIntegrals,
    FourCentreGwIntegrals, G0W0Result, GwIntegrals, GwOptions, GwOrbitalWindows, ResponseKernel,
};
use crate::hamiltonian::hartree_fock::RhfResult;
use crate::integrals::ri_jk::InCoreRiJk;
use crate::molecule::Molecule;
use crate::numeric::memory::default_max_memory_mb;
use crate::properties::dipolemoment::ao_dipole_matrices;

/// Everything a Tamm-Dancoff BSE calculation can be told.
#[derive(Clone, Debug)]
pub struct BseOptions {
    /// The underlying GW calculation, windows included.
    pub gw: GwOptions,
    pub singlet: bool,
    pub triplet: bool,
    /// The `eta` in the static kernel's `Om/(Om^2 + eta^2)`. Normally zero.
    pub kernel_broadening: f64,
    /// Number of poles for the dynamical correction and the low-root TDA
    /// solver. For a static dipole response use zero to force all TDA poles.
    /// Full BSE always solves the entire particle-hole space.
    pub roots: usize,
    /// Apply the first-order dynamical correction on top of the static roots.
    ///
    /// Off by default: it costs one `nS x nS` kernel build per root, so it is
    /// linear in the number of roots asked for where the static solve is not.
    pub dynamical: bool,
    /// Holzer-Klopper cBSE, Eq. (4). Use the KS dielectric and add the
    /// spin-adapted PBE correlation kernel to the static electron-hole blocks.
    pub cbse: bool,
    /// Keep only the resonant block.
    ///
    /// `true` is the Tamm-Dancoff approximation and cannot fail; `false`
    /// solves the full problem, which needs `A - B` positive definite and so
    /// refuses on an unstable reference rather than returning imaginary
    /// energies.
    pub tamm_dancoff: bool,
    /// Quasiparticle energies for the BSE diagonal, overriding the GW solve.
    ///
    /// # Why `BSE@qsGW` needs this
    ///
    /// `qsGW` converges a **static**, Hermitian effective self-energy; its
    /// quasiparticle energies are the eigenvalues of that converged Fock
    /// matrix. Solving the *frequency-dependent* quasiparticle equation again
    /// on the relaxed orbitals gives a different answer -- on the NH2 radical
    /// in 6-31G, a gap of 10.505 eV against the converged 13.223 eV -- and
    /// putting that on the BSE diagonal shifts every root by electronvolts.
    /// On that system it drove the lowest root negative and the calculation
    /// refused outright.
    ///
    /// One entry for a restricted reference, two for an unrestricted one, each
    /// spanning **all** orbitals; the driver slices out its screening window.
    /// This is what QuAcK passes as the second `eGW` argument to its BSE.
    pub quasiparticle_energies: Option<Vec<Vec<f64>>>,
    /// Run the GW step eigenvalue-self-consistently instead of one-shot.
    ///
    /// `BSE@evGW` rather than `BSE@G0W0`. The whole point is that the BSE
    /// spectrum stops inheriting the functional that produced the reference:
    /// on water/cc-pVDZ the `G0W0` gap moves 625 meV between a Hartree-Fock
    /// and a PBE0 starting point, and the `evGW` gap moves 0.8 meV.
    pub self_consistency: Option<EvGwOptions>,
}

impl Default for BseOptions {
    fn default() -> Self {
        Self {
            gw: GwOptions {
                frozen_core: 0,
                frozen_virtual: 0,
                screening_frozen_core: None,
                screening_frozen_virtual: None,
                virtual_cutoff: None,
                screening_virtual_cutoff: None,
                g0w0: Default::default(),
            },
            singlet: true,
            triplet: false,
            kernel_broadening: 0.0,
            roots: 10,
            dynamical: false,
            cbse: false,
            tamm_dancoff: true,
            self_consistency: None,
            quasiparticle_energies: None,
        }
    }
}

impl BseOptions {
    /// The HF gradient has no KS correlation functional to differentiate.
    pub(crate) fn require_standard_derivatives(&self) -> Result<()> {
        ensure!(!self.cbse, "cBSE gradients require restricted PBE or PBE0");
        Ok(())
    }

    /// The mode dual requires the direct singlet RPA normalization. A
    /// dynamical correction would also require a new frequency-dependent W.
    pub(crate) fn validate_screening(&self) -> Result<()> {
        if self.cbse {
            ensure!(!self.dynamical, "cBSE is incompatible with dynamical BSE");
            ensure!(
                self.gw.g0w0.screening.kernel == ResponseKernel::Direct
                    && !self.gw.g0w0.screening.tamm_dancoff,
                "cBSE requires full direct-RPA screening, even for cBSE-TDA"
            );
        }
        Ok(())
    }
}

/// What a static or dynamically corrected BSE calculation produces.
#[derive(Clone, Debug)]
pub struct BseResult {
    /// True for a KS-screened and correlation-augmented spectrum.
    pub cbse: bool,
    pub singlet: Option<BseTdaSolution>,
    pub triplet: Option<BseTdaSolution>,
    /// Singlet transition dipoles and oscillator strengths.
    ///
    /// Triplets are dark from a singlet ground state -- the electric dipole
    /// operator does not change spin -- so they have no entry here rather than
    /// an entry of zeros that might be mistaken for a computed result.
    pub singlet_transitions: Option<TransitionProperties>,
    /// First-order dynamical corrections, one entry per requested root, per
    /// channel: `[singlet, triplet]`.
    pub dynamical: [Option<Vec<DynamicalCorrection>>; 2],
    /// The GW calculation underneath, with its own timing breakdown.
    pub gw: G0W0Result,
    /// The self-consistency history, when the GW step was iterated.
    ///
    /// `None` for `BSE@G0W0`, which has no cycles to report.
    pub self_consistency: Option<BseSelfConsistency>,
    /// Requested channels left out because the reference is unstable in them
    /// (a negative Tamm-Dancoff eigenvalue, or `A - B` not positive definite),
    /// with the reason. Filled only when the other channel was requested too
    /// and is stable: a triplet instability used to abort the run and discard
    /// the singlets with it.
    pub unstable_channels: Vec<(BseSpin, String)>,
    pub timings: BseTimings,
}

/// The GW self-consistency underneath a BSE spectrum.
#[derive(Clone, Debug)]
pub struct BseSelfConsistency {
    pub history: Vec<EvGwIteration>,
    pub iterations: usize,
    pub converged: bool,
    /// Whether `W` was frozen at the reference spectrum (`evGW0`).
    pub frozen_screening: bool,
}

impl BseSelfConsistency {
    /// The name the report should use for the underlying GW.
    pub fn name(&self) -> &'static str {
        if self.frozen_screening {
            "evGW0"
        } else {
            "evGW"
        }
    }
}

impl BseResult {
    /// The lowest excitation energy of either requested channel, in hartree.
    pub fn lowest_excitation(&self) -> Option<f64> {
        [self.singlet.as_ref(), self.triplet.as_ref()]
            .into_iter()
            .flatten()
            .filter_map(|solution| solution.excitations.first().copied())
            .min_by(f64::total_cmp)
    }
}

/// Full or TDA BSE on G0W0 or evGW from a relaxed MP2 density fit.
/// Use the ordinary restricted BSE solver, with the fitted orbital
/// energies (Eh) and the static shift C^T F_HF[D] C - diag(epsilon).
/// D is the spin-summed determinant density of *all* fitted occupied
/// orbitals, including the core. Using the MP2 target density in F or
/// skipping the shift as for canonical HF would change the GW problem.
/// Only the G window needs to retain the diagonal of this shift.
/// qsGW instead takes the fitted orbitals as its initial mean field.
pub fn closed_shell_mp2_reference_bse(
    molecule: &mut Molecule,
    rhf: &RhfResult,
    fit: &super::Mp2DensityReference,
    options: &BseOptions,
) -> Result<BseResult> {
    mp2_reference_bse(molecule, rhf, fit, None, options)
}

/// Density-fitted GW and BSE on the same MP2 density fit. The response
/// uses the supplied RI factors, while RHF, MP2 and the static shift use
/// the conventional AO integrals, as on the four-centre route.
pub fn closed_shell_mp2_reference_bse_fitted(
    molecule: &mut Molecule,
    rhf: &RhfResult,
    fit: &super::Mp2DensityReference,
    provider: &InCoreRiJk,
    options: &BseOptions,
) -> Result<BseResult> {
    mp2_reference_bse(molecule, rhf, fit, Some(provider), options)
}

/// Evaluate the static part of the evGW self-energy for a local potential
/// in the same AO basis as h and the packed ERIs. The spin-summed density
/// contains *all* occupied fitted orbitals. Return only the active diagonal
/// of C^T F_HF[D_fit] C - diag(e_fit), in hartree. This is also the shift
/// when replaying the molecular calculations from a saved MP2 potential.
pub fn local_reference_static_shift(
    h: &ndarray::Array2<f64>,
    ao: &crate::molecule_integrals::PackedAoEri,
    c: &ndarray::Array2<f64>,
    energies: &[f64],
    window: &crate::correlation::gw::OrbitalWindow,
) -> Result<Vec<f64>> {
    use crate::hamiltonian::hartree_fock::build_fock_matrix_with_exact_exchange_fraction;
    let n = ao.number_of_aos();
    ensure!(
        h.dim() == (n, n)
            && c.dim() == (n, energies.len())
            && energies.len() == window.total_orbitals(),
        "the local potential, one-body Hamiltonian and GW window must have matching dimensions"
    );
    let occ = c.slice(ndarray::s![.., ..window.occupied_orbitals()]);
    let density = 2.0 * occ.dot(&occ.t());
    let fock = build_fock_matrix_with_exact_exchange_fraction(h, &density, ao, 1.0)?;
    let active = window.active_orbitals();
    let fc = fock.dot(&c.slice(ndarray::s![.., active.clone()]));
    Ok(active
        .enumerate()
        .map(|(i, p)| c.column(p).dot(&fc.column(i)) - energies[p])
        .collect())
}

/// Form the fitted-potential subtraction once, in hartree, for the Green's
/// function window. All static spin projections use the same GW solve.
fn mp2_reference_bse(
    molecule: &mut Molecule,
    rhf: &RhfResult,
    fit: &super::Mp2DensityReference,
    provider: Option<&InCoreRiJk>,
    options: &BseOptions,
) -> Result<BseResult> {
    use crate::correlation::gw::GwReference;
    let ao = rhf
        .packed_ao_electron_repulsion_integrals
        .as_ref()
        .context("BSE on the MP2 reference requires conventional AO integrals")?;
    let c = fit.coefficients();
    let occupied = rhf.occupied_orbitals;
    ensure!(
        c.nrows() == rhf.overlap.nrows() && occupied < c.ncols(),
        "MP2 fit has inconsistent orbitals"
    );
    let reference =
        GwReference::try_restricted(c.clone(), fit.energies().to_vec(), occupied, true, 0.0)?;
    let windows = fit.windows(occupied, &options.gw)?;
    let shift = local_reference_static_shift(
        &rhf.core_hamiltonian,
        ao,
        c,
        fit.energies(),
        windows.green(),
    )?;
    let split = [windows.clone(), windows.clone()];
    let integrals: Box<dyn GwIntegrals + '_> = match provider {
        Some(ri) => Box::new(FittedGwIntegrals::with_split_windows(
            ri,
            &reference,
            split,
            default_max_memory_mb(),
        )?),
        None => Box::new(FourCentreGwIntegrals::with_split_windows(
            ao, &reference, split,
        )?),
    };
    let orbitals = ReferenceOrbitals {
        rotated: None,
        rks: None,
        coefficients: c,
        occupied,
        basis_representation: rhf.basis_representation,
    };
    run(
        integrals.as_ref(),
        molecule,
        orbitals,
        &ExchangeCorrelationShift::PerOrbital(shift),
        &reference,
        &windows,
        options,
    )
}

/// BSE@G0W0 on a restricted Hartree-Fock reference, exact four-centre.
pub fn closed_shell_bse_tda(
    molecule: &mut Molecule,
    result: &RhfResult,
    options: &BseOptions,
) -> Result<BseResult> {
    let ao_eris = result
        .packed_ao_electron_repulsion_integrals
        .as_ref()
        .ok_or_else(|| {
            anyhow::anyhow!(
                "the four-centre BSE backend needs the packed AO integrals the SCF retains; \
                 re-run the SCF with a conventional ERI algorithm or use the RI backend"
            )
        })?;
    let reference = reference_from_restricted_hartree_fock(result)?;
    let windows = windows_for(result, &options.gw)?;
    let integrals = FourCentreGwIntegrals::with_split_windows(
        ao_eris,
        &reference,
        [windows.clone(), windows.clone()],
    )?;
    run(
        &integrals,
        molecule,
        hartree_fock_orbitals(result),
        &ExchangeCorrelationShift::NotNeeded,
        &reference,
        &windows,
        options,
    )
}

/// BSE@G0W0 on a restricted Hartree-Fock reference, density-fitted.
pub fn closed_shell_bse_tda_fitted(
    molecule: &mut Molecule,
    result: &RhfResult,
    provider: &InCoreRiJk,
    options: &BseOptions,
) -> Result<BseResult> {
    let reference = reference_from_restricted_hartree_fock(result)?;
    let windows = windows_for(result, &options.gw)?;
    let integrals = FittedGwIntegrals::with_split_windows(
        provider,
        &reference,
        [windows.clone(), windows.clone()],
        default_max_memory_mb(),
    )?;
    run(
        &integrals,
        molecule,
        hartree_fock_orbitals(result),
        &ExchangeCorrelationShift::NotNeeded,
        &reference,
        &windows,
        options,
    )
}

/// `BSE@qsGW`: the Bethe-Salpeter problem on quasiparticle-self-consistent
/// orbitals.
///
/// # What comes from where
///
/// The screening, the excitation densities and the kernel are rebuilt from the
/// **relaxed orbitals** -- that is the whole point, since `BSE@evGW` still
/// builds `W` from the reference functional's orbitals and that is what leaves
/// its spectrum starting-point dependent.
///
/// The BSE **diagonal**, however, takes the converged `qsGW` eigenvalues,
/// supplied through [`BseOptions::quasiparticle_energies`]. It would be
/// natural to assume that a one-shot GW on the relaxed orbitals reproduces
/// them -- "that is what self-consistency means" -- and it does not. `qsGW`
/// converges a *static* Hermitian self-energy; the frequency-dependent
/// quasiparticle equation is a different equation and has a different answer.
/// On the NH2 radical in 6-31G the two gaps are 10.505 eV and 13.223 eV, and
/// using the wrong one drove the lowest BSE root negative. QuAcK passes its
/// converged `eGW` for both roles, and so does this.
///
/// `shift` is [`ExchangeCorrelationShift::NotNeeded`] because the effective
/// Fock matrix `qsGW` converged carries exact exchange, not a density
/// functional: there is no `v_xc` left to correct for.
pub fn closed_shell_bse_tda_on_orbitals(
    molecule: &mut Molecule,
    ao_eris: &crate::molecule_integrals::PackedAoEri,
    coefficients: &ndarray::Array2<f64>,
    orbital_energies: &[f64],
    occupied: usize,
    basis_representation: crate::hamiltonian::hartree_fock::RhfBasisRepresentation,
    options: &BseOptions,
) -> Result<BseResult> {
    bse_on_canonical(
        molecule,
        Some(ao_eris),
        None,
        coefficients,
        orbital_energies,
        occupied,
        basis_representation,
        options,
        None,
    )
}

/// Static BSE spectrum on relaxed qsGW orbitals with the *same* RI
/// provider as in the qsGW fixed point. This conventional spectral
/// energy driver is independent of the analytic derivative code.
pub fn closed_shell_bse_tda_on_orbitals_fitted(
    molecule: &mut Molecule,
    provider: &InCoreRiJk,
    coefficients: &ndarray::Array2<f64>,
    orbital_energies: &[f64],
    occupied: usize,
    basis_representation: crate::hamiltonian::hartree_fock::RhfBasisRepresentation,
    options: &BseOptions,
) -> Result<BseResult> {
    bse_on_canonical(
        molecule,
        None,
        Some(provider),
        coefficients,
        orbital_energies,
        occupied,
        basis_representation,
        options,
        None,
    )
}

/// Vertical RI-cBSE on a converged, closed-shell qsGW determinant.
/// The KS reference defines a single static screening for the two spin
/// channels. The PBE correlation kernel and electron-hole products use
/// the density and orbitals of the final determinant.
pub fn closed_shell_qsgw_cbse_fitted(
    molecule: &mut Molecule,
    provider: &InCoreRiJk,
    start: &RksResult,
    qs: &crate::correlation::gw::QsGwResult,
    options: &BseOptions,
) -> Result<BseResult> {
    ensure!(
        start.converged && qs.converged && options.cbse,
        "cBSE requires converged KS and qsGW orbitals"
    );
    ensure!(
        options.self_consistency.is_none() && options.quasiparticle_energies.is_none(),
        "the quasiparticle spectrum is already specified by qsGW"
    );
    bse_on_canonical(
        molecule,
        None,
        Some(provider),
        &qs.coefficients,
        &qs.orbital_energies,
        start.occupied_orbitals,
        start.basis_representation,
        options,
        Some(start),
    )
}

/// Build the screened interaction from these orbitals and pass the
/// static eigenvalues as the BSE diagonal. The frequency-dependent
/// quasiparticle solution in the spectral report is diagnostic only.
#[allow(clippy::too_many_arguments)]
fn bse_on_canonical(
    molecule: &mut Molecule,
    ao_eris: Option<&crate::molecule_integrals::PackedAoEri>,
    fitted: Option<&InCoreRiJk>,
    coefficients: &ndarray::Array2<f64>,
    orbital_energies: &[f64],
    occupied: usize,
    basis_representation: crate::hamiltonian::hartree_fock::RhfBasisRepresentation,
    options: &BseOptions,
    initial: Option<&RksResult>,
) -> Result<BseResult> {
    let reference = crate::correlation::gw::GwReference::try_restricted(
        coefficients.clone(),
        orbital_energies.to_vec(),
        occupied,
        false,
        1.0,
    )?;
    // The same G and W windows as every other closed-shell GW: this used to
    // build one shared window and so dropped gw_screening_frozen_core /
    // _virtual and the virtual cutoffs.
    let windows = crate::correlation::gw::split_windows(
        orbital_energies,
        occupied,
        coefficients.ncols(),
        &options.gw,
    )?;
    let split = [windows.clone(), windows.clone()];
    let integrals: Box<dyn GwIntegrals + '_> = match (ao_eris, fitted) {
        (Some(ao), None) => Box::new(FourCentreGwIntegrals::with_split_windows(
            ao, &reference, split,
        )?),
        (None, Some(ri)) => Box::new(FittedGwIntegrals::with_split_windows(
            ri,
            &reference,
            split,
            default_max_memory_mb(),
        )?),
        _ => anyhow::bail!("choose one source of qsGW integrals"),
    };
    // The screening and kernel are rebuilt from the relaxed orbitals, but the
    // BSE diagonal takes the **converged qsGW eigenvalues**. Re-solving the
    // frequency-dependent quasiparticle equation here would give a different
    // spectrum: qsGW converged a static self-energy, not that equation.
    let mut options = options.clone();
    options.self_consistency = None;
    options.quasiparticle_energies = Some(vec![orbital_energies.to_vec()]);
    run(
        integrals.as_ref(),
        molecule,
        ReferenceOrbitals {
            rks: initial,
            rotated: initial.and(fitted),
            coefficients,
            occupied,
            basis_representation,
        },
        &ExchangeCorrelationShift::NotNeeded,
        &reference,
        &windows,
        &options,
    )
}

fn hartree_fock_orbitals(result: &RhfResult) -> ReferenceOrbitals<'_> {
    ReferenceOrbitals {
        rks: None,
        rotated: None,
        coefficients: &result.molecular_orbitals,
        occupied: result.occupied_orbitals,
        basis_representation: result.basis_representation,
    }
}

fn kohn_sham_orbitals(result: &RksResult) -> ReferenceOrbitals<'_> {
    ReferenceOrbitals {
        rks: Some(result),
        rotated: None,
        coefficients: &result.molecular_orbitals,
        occupied: result.occupied_orbitals,
        basis_representation: result.basis_representation,
    }
}

/// BSE@G0W0 on a restricted Kohn-Sham reference, exact four-centre.
///
/// The `Sig_x - v_xc` correction is built here rather than asked for: a
/// Kohn-Sham reference's orbital energies carry `v_xc`, and running GW -- and
/// therefore BSE -- without putting the exchange self-energy back shifts every
/// quasiparticle energy, and so every excitation, by electronvolts.
pub fn closed_shell_kohn_sham_bse_tda(
    molecule: &mut Molecule,
    result: &RksResult,
    options: &BseOptions,
) -> Result<BseResult> {
    let ao_eris = result
        .packed_ao_electron_repulsion_integrals
        .as_ref()
        .ok_or_else(|| {
            anyhow::anyhow!(
                "the four-centre BSE backend needs the packed AO integrals the SCF retains; \
                 re-run the SCF with a conventional ERI algorithm or use the RI backend"
            )
        })?;
    let reference = reference_from_restricted_kohn_sham(result)?;
    let windows = kohn_sham_windows_for(result, &options.gw)?;
    let shift = kohn_sham_static_shift(result, windows.green())?;
    let integrals = FourCentreGwIntegrals::with_split_windows(
        ao_eris,
        &reference,
        [windows.clone(), windows.clone()],
    )?;
    run(
        &integrals,
        molecule,
        kohn_sham_orbitals(result),
        &ExchangeCorrelationShift::PerOrbital(shift),
        &reference,
        &windows,
        options,
    )
}

/// BSE@G0W0 on a restricted Kohn-Sham reference, density-fitted.
///
/// As in the GW driver, `Sig_x - v_xc` is still built from **exact**
/// integrals: fitting it would put an error directly into a term worth tens of
/// electronvolts.
pub fn closed_shell_kohn_sham_bse_tda_fitted(
    molecule: &mut Molecule,
    result: &RksResult,
    provider: &InCoreRiJk,
    options: &BseOptions,
) -> Result<BseResult> {
    let reference = reference_from_restricted_kohn_sham(result)?;
    let windows = kohn_sham_windows_for(result, &options.gw)?;
    let shift = kohn_sham_static_shift(result, windows.green())?;
    let integrals = FittedGwIntegrals::with_split_windows(
        provider,
        &reference,
        [windows.clone(), windows.clone()],
        default_max_memory_mb(),
    )?;
    run(
        &integrals,
        molecule,
        kohn_sham_orbitals(result),
        &ExchangeCorrelationShift::PerOrbital(shift),
        &reference,
        &windows,
        options,
    )
}

/// The occupied-virtual coefficients and orbital count a BSE run needs from
/// whichever reference it was given.
struct ReferenceOrbitals<'a> {
    /// The original full density and XC quadrature are needed only by cBSE.
    rks: Option<&'a RksResult>,
    rotated: Option<&'a InCoreRiJk>,
    coefficients: &'a ndarray::Array2<f64>,
    occupied: usize,
    basis_representation: crate::hamiltonian::hartree_fock::RhfBasisRepresentation,
}

/// The ordinary pole correction and the replacement screened blocks are
/// mutually exclusive. Only the former has a dynamical extension.
enum StaticInteraction {
    Ordinary(ndarray::Array2<f64>),
    Correlation(Box<CbseBlocks>),
}

/// Build one GW reference and a common static interaction in the narrower
/// W window. Spin adaptation, root selection and dipole conventions are
/// shared by both interactions. Energies and matrix elements are in hartree.
fn run(
    integrals: &dyn GwIntegrals,
    molecule: &mut Molecule,
    orbitals: ReferenceOrbitals<'_>,
    shift: &ExchangeCorrelationShift,
    reference: &crate::correlation::gw::GwReference,
    windows: &GwOrbitalWindows,
    options: &BseOptions,
) -> Result<BseResult> {
    options.validate_screening()?;
    ensure!(!options.cbse || options.quasiparticle_energies.is_none() || orbitals.rotated.is_some(),
        "cBSE with relaxed quasiparticles needs the original KS reference and the fitted interaction");
    ensure!(
        options.singlet || options.triplet,
        "a BSE calculation with neither singlets nor triplets requested would solve nothing"
    );

    let green = windows.green();
    let screening = windows.screening();
    ensure!(
        screening.active_orbitals().start >= green.active_orbitals().start
            && screening.active_orbitals().end <= green.active_orbitals().end,
        "the screening window ({}..{}) must lie inside the Green's function window ({}..{}): a \
         screening orbital with no quasiparticle energy has nothing to put on the BSE diagonal",
        screening.active_orbitals().start,
        screening.active_orbitals().end,
        green.active_orbitals().start,
        green.active_orbitals().end
    );

    let overall = Instant::now();
    let mut timings = BseTimings::default();

    let mut gw_options = options.gw.g0w0;
    gw_options.retain_excitation_densities = true;

    // The W particle-hole space can be strictly smaller than G. Both
    // orbital indices of every transition density must use the same slice.
    let offset = screening.active_orbitals().start - green.active_orbitals().start;
    let count = screening.active_orbital_count();
    let fc = if options.cbse {
        let stage = Instant::now();
        let rks = orbitals
            .rks
            .ok_or_else(|| anyhow::anyhow!("cBSE requires restricted Kohn-Sham orbitals"))?;
        let projected = crate::correlation::dft::correlation_kernel::pbe_correlation(
            molecule,
            rks,
            orbitals.rotated.map(|_| orbitals.coefficients),
            screening.active_occupied(),
            screening.active_virtual(),
            options.triplet,
        )?;
        timings.static_kernel += stage.elapsed().as_secs_f64();
        Some(projected)
    } else {
        None
    };
    let mut initial = None;
    let mut initial_seconds = 0.0;
    let stage = Instant::now();
    // The only difference between `BSE@G0W0` and `BSE@evGW`: which GW is run.
    // Everything downstream reads the same `G0W0Result`, because that is what
    // the self-consistent driver converges to.
    let (gw, self_consistency, _) = match options.self_consistency.as_ref() {
        Some(evgw) => {
            // In evGW the *first* set of poles belongs to the KS spectrum.
            // Retain only its static contractions. GW still updates G and W.
            let mut capture = |rho: &ndarray::Array3<f64>, poles: &[f64]| -> Result<()> {
                let start = Instant::now();
                let view = rho.slice(ndarray::s![
                    offset..offset + count,
                    offset..offset + count,
                    ..
                ]);
                initial = Some(KsAttraction::from_poles(
                    integrals,
                    screening,
                    view,
                    poles,
                    options.kernel_broadening,
                    options.tamm_dancoff,
                )?);
                initial_seconds = start.elapsed().as_secs_f64();
                Ok(())
            };
            let (converged, modes) = restricted_evgw_with_modes(
                integrals,
                reference,
                windows,
                shift,
                &gw_options,
                evgw,
                if options.cbse {
                    Some(&mut capture)
                } else {
                    None
                },
            )?;
            // Reject the last unconverged iterate before constructing either BSE block.
            evgw.require_converged(converged.name(), converged.converged, &converged.history)?;
            let record = BseSelfConsistency {
                history: converged.history,
                iterations: converged.iterations,
                converged: converged.converged,
                frozen_screening: converged.frozen_screening,
            };
            (converged.g0w0, Some(record), modes)
        }
        None => {
            let (gw, modes) =
                restricted_g0w0_with_modes(integrals, reference, windows, shift, &gw_options)?;
            (gw, None, modes)
        }
    };
    timings.gw = stage.elapsed().as_secs_f64() - initial_seconds;

    let density = gw.excitation_densities.as_ref().ok_or_else(|| {
        anyhow::anyhow!("the GW step was asked to retain rho(p,q,m) but did not return it")
    })?;

    // `rho` spans the Green's function window; the kernel is indexed in the
    // screening window's orbitals, so take that corner when they differ.
    let density = density.slice(ndarray::s![
        offset..offset + count,
        offset..offset + count,
        ..
    ]);

    let stage = Instant::now();
    let quasiparticle: Vec<f64> = match options.quasiparticle_energies.as_ref() {
        Some(supplied) => {
            let range = screening.active_orbitals();
            ensure!(
                supplied.len() == 1 && supplied[0].len() >= range.end,
                "the supplied quasiparticle energies must be one channel spanning at least {} \
                 orbitals, got {} channel(s) of {} ",
                range.end,
                supplied.len(),
                supplied.first().map_or(0, |values| values.len())
            );
            supplied[0][range].to_vec()
        }
        None => gw.quasiparticle.energies[offset..offset + count].to_vec(),
    };

    let interaction = if let Some(fc) = fc {
        let ks = if let Some(ri) = orbitals.rotated {
            let rks = orbitals
                .rks
                .ok_or_else(|| anyhow::anyhow!("missing initial cBSE orbitals"))?;
            KsAttraction::in_qsgw_basis(
                ri,
                rks,
                orbitals.coefficients,
                screening,
                options.kernel_broadening,
                options.tamm_dancoff,
            )?
        } else if options.self_consistency.is_some() {
            initial.ok_or_else(|| anyhow::anyhow!("evGW did not provide initial KS screening"))?
        } else {
            KsAttraction::from_poles(
                integrals,
                screening,
                density,
                &gw.excitations,
                options.kernel_broadening,
                options.tamm_dancoff,
            )?
        };
        StaticInteraction::Correlation(Box::new(ks.with_gaps(screening, &quasiparticle, fc)?))
    } else {
        let kernel = static_screened_kernel(
            &density,
            &gw.excitations,
            screening,
            options.kernel_broadening,
        )?;
        StaticInteraction::Ordinary(kernel)
    };
    timings.static_kernel += stage.elapsed().as_secs_f64() + initial_seconds;
    let mut solutions = [None, None];
    let mut unstable_channels = Vec::new();
    let both_requested = options.singlet && options.triplet;
    // Full BSE keeps `X+Y` in `amplitudes` (oscillator strengths); the
    // dynamical correction is a dynamical-TDA one and contracts the resonant
    // `X` alone, as QuAcK's RGW_phBSE_dynamic_perturbation does with dTDA.
    let mut resonant: [Option<ndarray::Array2<f64>>; 2] = [None, None];
    for (slot, spin, wanted) in [
        (0usize, BseSpin::Singlet, options.singlet),
        (1usize, BseSpin::Triplet, options.triplet),
    ] {
        if !wanted {
            continue;
        }
        let stage = Instant::now();
        let (matrix, coupling) = match &interaction {
            StaticInteraction::Correlation(blocks) => blocks.matrices(spin)?,
            StaticInteraction::Ordinary(kernel) => {
                let a = bse_tda_matrix(integrals, &quasiparticle, screening, kernel, spin)?;
                let b = if options.tamm_dancoff {
                    None
                } else {
                    Some(bse_coupling_matrix(
                        integrals,
                        screening,
                        &density,
                        &gw.excitations,
                        options.kernel_broadening,
                        spin,
                    )?)
                };
                (a, b)
            }
        };
        timings.matrix_build += stage.elapsed().as_secs_f64();

        let stage = Instant::now();
        let solved = match coupling {
            // Only the requested roots are read, so the Tamm-Dancoff solve
            // can stop there instead of diagonalising the whole `nS x nS`
            // problem. The dynamical correction needs the same set and no
            // more.
            None => solve_bse_tda_roots(&matrix, spin, Some(options.roots)),
            Some(coupling) => solve_linear_response(&matrix, &coupling).map(|full| {
                if options.dynamical {
                    resonant[slot] = Some((&full.x_plus_y + &full.x_minus_y) * 0.5);
                }
                // The oscillator strengths contract `X+Y`, which reduces to
                // `X` when `B` vanishes.
                BseTdaSolution {
                    excitations: full.excitations,
                    amplitudes: full.x_plus_y,
                    spin,
                }
            }),
        };
        timings.diagonalisation += stage.elapsed().as_secs_f64();
        match solved {
            Ok(solution) => solutions[slot] = Some(solution),
            // An instability in one channel says nothing against the other:
            // keep the stable channel and report this one.
            Err(error) if both_requested && is_instability(&error) => {
                unstable_channels.push((spin, error.to_string()));
            }
            Err(error) => return Err(error),
        }
    }

    let [singlet, triplet] = solutions;

    // The dynamical correction reuses the static kernel and `rho`, so it is a
    // post-processing step rather than a second calculation.
    let mut dynamical: [Option<Vec<DynamicalCorrection>>; 2] = [None, None];
    if options.dynamical {
        let StaticInteraction::Ordinary(kernel) = &interaction else {
            anyhow::bail!("cBSE applies a static correction only");
        };
        let stage = Instant::now();
        for (slot, solution) in [singlet.as_ref(), triplet.as_ref()].into_iter().enumerate() {
            let Some(solution) = solution else { continue };
            dynamical[slot] = Some(dynamical_corrections(
                resonant[slot].as_ref().unwrap_or(&solution.amplitudes),
                &solution.excitations,
                kernel,
                &density,
                &gw.excitations,
                &quasiparticle,
                screening,
                options.kernel_broadening,
                options.roots,
            )?);
        }
        timings.dynamical = stage.elapsed().as_secs_f64();
    }

    // Only the singlets carry intensity; see `BseResult::singlet_transitions`.
    let singlet_transitions = match singlet.as_ref() {
        Some(solution) => {
            let configuration = restricted_dipoles(molecule, &orbitals, screening)?;
            Some(transition_properties(
                &solution.excitations,
                &solution.amplitudes,
                &configuration,
                SINGLET_FACTOR,
            )?)
        }
        None => None,
    };

    timings.total = overall.elapsed().as_secs_f64();
    Ok(BseResult {
        cbse: options.cbse,
        singlet,
        triplet,
        dynamical,
        singlet_transitions,
        gw,
        self_consistency,
        unstable_channels,
        timings,
    })
}

/// Whether a BSE solve failed because the reference is unstable in that
/// channel, as opposed to failing for any other reason.
fn is_instability(error: &anyhow::Error) -> bool {
    let message = error.to_string();
    message.contains("negative eigenvalue")
        || message.contains("not positive definite")
        || message.contains("negative squared excitation energy")
}

/// Occupied-virtual dipole blocks in particle-hole pair order.
fn restricted_dipoles(
    molecule: &mut Molecule,
    reference: &ReferenceOrbitals<'_>,
    window: &crate::correlation::gw::OrbitalWindow,
) -> Result<ndarray::Array2<f64>> {
    let ao = ao_dipole_matrices(molecule, reference.basis_representation)?;
    let coefficients = reference.coefficients;
    let orbitals = coefficients.ncols();
    let occupied = reference.occupied;
    let occ = coefficients.slice(ndarray::s![.., 0..occupied]);
    let virt = coefficients.slice(ndarray::s![.., occupied..orbitals]);
    let transformed: [ndarray::Array2<f64>; 3] =
        std::array::from_fn(|axis| occ.t().dot(&ao[axis].dot(&virt)));
    configuration_dipoles(&transformed, window)
}
