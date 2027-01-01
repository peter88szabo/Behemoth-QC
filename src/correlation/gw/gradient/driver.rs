//! G0W0@RHF quasiparticle-energy gradient, and the plumbing shared with BSE
//! and the Kohn-Sham drivers: integral choice and MO-adjoint assembly.

use anyhow::{anyhow, ensure, Result};
use ndarray::{Array2, Array3, Array4};

use crate::hamiltonian::hartree_fock::{RhfEriAlgorithm, RhfResult};
use crate::integrals::cholesky_eri::CholeskyFactors;
use crate::integrals::ri_jk::InCoreRiJk;
use crate::molecule::Molecule;
use crate::molecule_integrals::{EriShellScreening, PackedAoEri};
use crate::numeric::memory::default_max_memory_mb;

use super::super::integrals::GwIntegrals;
use super::super::integrals_four_centre::FourCentreGwIntegrals;
use super::super::integrals_ri::FittedGwIntegrals;
use super::super::orbital_windows::GwOrbitalWindows;
use super::super::reference::GwReference;
use super::super::restricted_driver::{
    reference_from_restricted_hartree_fock, windows_for, GwOptions,
};
use super::factorised::{
    pair_list, FactorAdjointAccumulator, MoFactors, ThreeIndexSource, WhitenedFactorIntegrals,
};
use super::orbital_response::{
    rhf_relaxed_gradient, FittedIntegralAdjoint, IntegralAdjoint, MolecularOrbitalAdjoint,
    RelaxedGradient,
};
use super::super::evgw::EvGwOptions;
use super::evgw::gw_forward;
use super::spectral_adjoint::{SpectralG0W0Adjoint, SpectralG0W0Forward};

/// Numerical controls of the orbital-relaxation and AO-derivative stages.
#[derive(Clone, Debug)]
pub struct GwGradientOptions {
    pub eri_algorithm: RhfEriAlgorithm,
    pub eri_screening_tolerance: f64,
    pub eri_shell_screening: EriShellScreening,
    pub z_maximum_iterations: usize,
    pub z_relative_tolerance: f64,
    pub z_maximum_tolerance: f64,
    pub z_gmres_restart: usize,
    pub z_preconditioner_floor: f64,
    /// Orbital pairs closer than this (hartree) are treated as degenerate:
    /// their canonical rotation multiplier is set to zero.
    pub degeneracy_tolerance: f64,
    /// Memory budget of the three-index transforms and exact BSE pair
    /// contraction, MiB. Other stages have their own workspace checks.
    pub max_memory_mb: usize,
    /// Frontier scissor: solve the quasiparticle equation only for these
    /// orbitals and shift the rest of the Green's window with the HOMO/LUMO
    /// correction (BSE and evGW surfaces). `None` solves every orbital.
    pub quasiparticle_window: Option<QuasiparticleWindow>,
}

/// The orbitals whose quasiparticle equations are solved: `occupied` counted
/// down from the HOMO (inclusive), `virtuals` up from the LUMO (inclusive).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QuasiparticleWindow {
    pub occupied: usize,
    pub virtuals: usize,
}

impl GwGradientOptions {
    /// The solved absolute MO range inside the Green's window, if scissored.
    pub(crate) fn solved_range(&self, windows: &GwOrbitalWindows) -> Option<std::ops::Range<usize>> {
        let window = self.quasiparticle_window?;
        let green = windows.green();
        let homo = green.active_occupied().end - 1;
        let lumo = green.active_virtual().start;
        let start = (homo + 1).saturating_sub(window.occupied.max(1)).max(green.active_orbitals().start);
        let end = (lumo + window.virtuals.max(1)).min(green.active_orbitals().end);
        Some(start..end)
    }
}

impl Default for GwGradientOptions {
    fn default() -> Self {
        Self {
            eri_algorithm: RhfEriAlgorithm::HybridObaraSaika,
            eri_screening_tolerance: 1.0e-12,
            eri_shell_screening: EriShellScreening::Schwarz,
            z_maximum_iterations: 100,
            z_relative_tolerance: 1.0e-10,
            z_maximum_tolerance: 1.0e-9,
            z_gmres_restart: 24,
            z_preconditioner_floor: 1.0e-6,
            degeneracy_tolerance: 1.0e-8,
            max_memory_mb: default_max_memory_mb(),
            quasiparticle_window: None,
        }
    }
}

/// Which two-electron integrals the GW (and BSE) correlation part uses.
///
/// The reference part of the gradient (orbital Hessian, Fock derivatives)
/// always uses the exact integrals the SCF used, so the reference must have
/// retained its packed AO integrals.
#[derive(Clone, Copy)]
pub enum GwIntegralSource<'a> {
    /// Exact four-centre integrals. BSE uses packed real pair weights.
    /// The standalone quasiparticle gradient keeps its ordered adjoint.
    Exact,
    /// Density fitting with this provider (a correlation-fitting basis).
    Ri(&'a InCoreRiJk),
    /// Pivoted Cholesky vectors of the AO integrals; the threshold sets the
    /// error of energy and gradient.
    Cholesky(&'a CholeskyFactors),
}

impl<'a> GwIntegralSource<'a> {
    pub(crate) fn three_index(&self) -> Option<ThreeIndexSource<'a>> {
        match *self {
            GwIntegralSource::Exact => None,
            GwIntegralSource::Ri(provider) => Some(ThreeIndexSource::Ri(provider)),
            GwIntegralSource::Cholesky(factors) => Some(ThreeIndexSource::Cholesky(factors)),
        }
    }

    /// MO factors when the source is factorised.
    pub(crate) fn factors(
        &self,
        coefficients: &Array2<f64>,
        options: &GwGradientOptions,
    ) -> Result<Option<MoFactors>> {
        self.three_index()
            .map(|source| source.mo_factors(coefficients, options.max_memory_mb))
            .transpose()
    }

    /// Only pivoted Cholesky needs all MO factors during the BSE
    /// forward solve. RI uses its own block transform, so postpone the
    /// gradient's full MO factors until the spectral arrays are gone.
    pub(super) fn bse_forward_factors(
        &self,
        coefficients: &Array2<f64>,
        options: &GwGradientOptions,
    ) -> Result<Option<MoFactors>> {
        match self {
            Self::Cholesky(_) => self.factors(coefficients, options),
            Self::Ri(provider) => {
                // Check before spending time solving for the BSE root.
                ensure!(
                    provider.metric.rank() == provider.metric.dimension(),
                    "the BSE gradient needs a full-rank auxiliary metric"
                );
                Ok(None)
            }
            Self::Exact => {
                // Check actual pair dimensions in place of the old dense
                // orbital count cutoff. At the second half-transform the
                // MO weight, AO/MO panel, packed AO ERIs and canonical AO
                // weights coexist. This is a lower bound, excluding small
                // worker workspaces and SCF objects. C may be rectangular.
                let budget = crate::numeric::memory::MemoryBudget::from_megabytes(
                    options.max_memory_mb,
                )?;
                let pairs = |n: u128| n * (n + 1) / 2;
                let ao = pairs(coefficients.nrows() as u128);
                let mo = pairs(coefficients.ncols() as u128);
                let required = 8 * (mo * mo + ao * mo + 2 * pairs(ao));
                ensure!(
                    required <= budget.max_bytes() as u128,
                    "exact BSE gradient pair arrays alone need {:.1} MiB, exceeding the {} MiB limit",
                    required as f64 / 1048576.,
                    options.max_memory_mb,
                );
                Ok(None)
            }
        }
    }

    /// The forward integral backend.
    pub(crate) fn integrals<'b>(
        &self,
        packed: &'b PackedAoEri,
        reference: &'b GwReference,
        windows: &GwOrbitalWindows,
        factors: Option<&'b MoFactors>,
        options: &GwGradientOptions,
    ) -> Result<Box<dyn GwIntegrals + 'b>>
    where
        'a: 'b,
    {
        let pair = [windows.clone(), windows.clone()];
        Ok(match *self {
            GwIntegralSource::Exact => {
                Box::new(FourCentreGwIntegrals::with_split_windows(packed, reference, pair)?)
            }
            GwIntegralSource::Ri(provider) => Box::new(FittedGwIntegrals::with_split_windows(
                provider,
                reference,
                pair,
                options.max_memory_mb,
            )?),
            GwIntegralSource::Cholesky(_) => Box::new(WhitenedFactorIntegrals {
                whitened: &factors
                    .ok_or_else(|| anyhow!("Cholesky factors were not prepared"))?
                    .whitened,
                windows: windows.clone(),
            }),
        })
    }
}

/// Gradient of `sum_p seed_p E_p^QP`.
#[derive(Clone, Debug)]
pub struct G0W0GradientResult {
    /// Quasiparticle energies of the Green's-function window.
    pub quasiparticle_energies: Vec<f64>,
    /// `sum_p seed_p E_p`.
    pub objective: f64,
    /// `d objective / dR`, hartree per bohr.
    pub gradient: Vec<[f64; 3]>,
    pub relaxation: RelaxedGradient,
}

/// Analytic nuclear gradient of a weighted sum of G0W0@RHF quasiparticle
/// energies.
///
/// `seed` is indexed by the Green's-function window (active orbitals), so the
/// HOMO of an all-electron window is `seed[n_occ - 1]`.
pub fn closed_shell_g0w0_gradient(
    molecule: &mut Molecule,
    reference: &RhfResult,
    gw: &GwOptions,
    integrals: GwIntegralSource<'_>,
    seed: &[f64],
    options: &GwGradientOptions,
) -> Result<G0W0GradientResult> {
    rhf_quasiparticle_gradient(molecule, reference, gw, None, integrals, seed, options)
}

/// [`closed_shell_g0w0_gradient`] for evGW (or evGW0 with
/// `evgw.frozen_screening`): the gradient of the self-consistent fixed point.
pub fn closed_shell_evgw_gradient(
    molecule: &mut Molecule,
    reference: &RhfResult,
    gw: &GwOptions,
    evgw: &EvGwOptions,
    integrals: GwIntegralSource<'_>,
    seed: &[f64],
    options: &GwGradientOptions,
) -> Result<G0W0GradientResult> {
    rhf_quasiparticle_gradient(molecule, reference, gw, Some(evgw), integrals, seed, options)
}

fn rhf_quasiparticle_gradient(
    molecule: &mut Molecule,
    reference: &RhfResult,
    gw: &GwOptions,
    self_consistency: Option<&EvGwOptions>,
    integrals: GwIntegralSource<'_>,
    seed: &[f64],
    options: &GwGradientOptions,
) -> Result<G0W0GradientResult> {
    let packed = reference
        .packed_ao_electron_repulsion_integrals
        .as_ref()
        .ok_or_else(|| anyhow!("the G0W0 gradient needs the packed AO ERIs of the SCF"))?;
    let gw_reference = reference_from_restricted_hartree_fock(reference)?;
    let windows = windows_for(reference, gw)?;
    let factors = integrals.factors(&reference.molecular_orbitals, options)?;
    let backend = integrals.integrals(packed, &gw_reference, &windows, factors.as_ref(), options)?;
    let shift = vec![0.0; windows.green().active_orbital_count()];
    let scissor = options.solved_range(&windows);
    let forward = gw_forward(
        backend.as_ref(),
        &gw_reference,
        &windows,
        &shift,
        None,
        &gw.g0w0,
        self_consistency,
        scissor.as_ref(),
    )?;
    let adjoint = forward.full_adjoint(seed, None)?;
    let mo_adjoint =
        assemble_molecular_orbital_adjoint(&forward, &adjoint, None, integrals, factors.as_ref())?;
    let relaxation = rhf_relaxed_gradient(molecule, reference, &mo_adjoint, options)?;
    Ok(G0W0GradientResult {
        quasiparticle_energies: forward.energies(),
        objective: forward.objective(seed),
        gradient: relaxation.gradient.clone(),
        relaxation,
    })
}

/// Maps the window-local adjoint blocks onto the MO-level adjoint.
///
/// `exchange` is the BSE `(ij|ab)` adjoint over the screening window.
pub(crate) fn assemble_molecular_orbital_adjoint<'a>(
    forward: &SpectralG0W0Forward,
    adjoint: &SpectralG0W0Adjoint,
    exchange: Option<&Array4<f64>>,
    integrals: GwIntegralSource<'a>,
    factors: Option<&MoFactors>,
) -> Result<MolecularOrbitalAdjoint<'a>> {
    assemble_window_adjoint(
        &forward.windows,
        forward.kohn_sham_exchange,
        adjoint,
        exchange,
        integrals,
        factors.map(|f| (&f.fitted, f.raw.clone())),
    )
}

/// Convert the three spectral blocks to canonical-orbital weights after
/// the forward propagators have been released. Only window offsets and the
/// KS exchange fraction are needed here. In the fitted case the caller
/// supplies (T V^-1, T) and transfers T directly to orbital relaxation.
pub(super) fn assemble_window_adjoint<'a>(
    windows: &GwOrbitalWindows,
    kohn_sham_exchange: Option<f64>,
    adjoint: &SpectralG0W0Adjoint,
    exchange: Option<&Array4<f64>>,
    integrals: GwIntegralSource<'a>,
    factors: Option<(&Array3<f64>, Array3<f64>)>,
) -> Result<MolecularOrbitalAdjoint<'a>> {
    let orbitals = adjoint.orbital_energies.len();
    let screening = windows.screening();
    let green = windows.green();
    let occ = screening.active_occupied();
    let vir = screening.active_virtual();
    let g0 = green.active_orbitals().start;
    let (o, v, o2, v2) = adjoint.coulomb.dim();
    ensure!(o == o2 && v == v2, "screening adjoint is not square");
    ensure!(o == occ.len() && v == vir.len(), "screening adjoint does not match the window");

    let integral_adjoint = match (integrals.three_index(), factors, exchange) {
        (None, _, Some(exchange)) => {
            let weights = super::orbital_response::pairs::fold(
                orbitals,
                (g0, occ.start, vir.start),
                &adjoint.coulomb,
                &adjoint.vertex,
                exchange,
            );
            IntegralAdjoint::Packed(weights)
        }
        (None, _, None) => {
            let mut dense = Array4::<f64>::zeros((orbitals, orbitals, orbitals, orbitals));
            for ((i, a, j, b), value) in adjoint.coulomb.indexed_iter() {
                dense[(occ.start + i, vir.start + a, occ.start + j, vir.start + b)] += value;
            }
            for ((p, q, j, b), value) in adjoint.vertex.indexed_iter() {
                dense[(g0 + p, g0 + q, occ.start + j, vir.start + b)] += value;
            }
            IntegralAdjoint::Dense(dense)
        }
        (Some(source), Some((fitted, raw)), exchange) => {
            let mut accumulator = FactorAdjointAccumulator::from_fitted(fitted);
            let ov = pair_list(occ.clone(), vir.clone());
            let coulomb = adjoint
                .coulomb
                .view()
                .into_shape((o * v, o * v))
                .map_err(|error| anyhow!("coulomb adjoint reshape: {error}"))?;
            accumulator.add_block(&coulomb, &ov, &ov);
            let n_green = adjoint.vertex.dim().0;
            let green_pairs = pair_list(g0..g0 + n_green, g0..g0 + n_green);
            let vertex = adjoint
                .vertex
                .view()
                .into_shape((n_green * n_green, o * v))
                .map_err(|error| anyhow!("vertex adjoint reshape: {error}"))?;
            accumulator.add_block(&vertex, &green_pairs, &ov);
            if let Some(exchange) = exchange {
                let oo = pair_list(occ.clone(), occ.clone());
                let vv = pair_list(vir.clone(), vir.clone());
                let block = exchange
                    .view()
                    .into_shape((o * o, v * v))
                    .map_err(|error| anyhow!("exchange adjoint reshape: {error}"))?;
                accumulator.add_block(&block, &oo, &vv);
            }
            IntegralAdjoint::Fitted(FittedIntegralAdjoint {
                source,
                raw,
                three_center: accumulator.three_center,
                metric: accumulator.metric,
            })
        }
        (Some(_), None, _) => return Err(anyhow!("three-index factors were not prepared")),
    };

    let mut total = MolecularOrbitalAdjoint {
        orbital_energies: adjoint.orbital_energies.clone(),
        xc_potential: vec![0.0; orbitals],
        exchange_self_energy: vec![0.0; orbitals],
        integrals: integral_adjoint,
        exchange_only_energy: 0.0,
    };
    // Kohn-Sham shift (1 - a_x) Sig_x(p) - <p|V_xc|p>.
    if let Some(exact_exchange) = kohn_sham_exchange {
        for (p, shift_bar) in adjoint.static_shift.iter().enumerate() {
            total.xc_potential[g0 + p] -= shift_bar;
            total.exchange_self_energy[g0 + p] += (1.0 - exact_exchange) * shift_bar;
        }
    }
    Ok(total)
}
