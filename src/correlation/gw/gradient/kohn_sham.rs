//! G0W0 and BSE gradients on a closed-shell Kohn-Sham reference.
//!
//! Differences from the Hartree-Fock path, all in the orbital-relaxation layer
//! or the shift:
//!
//! * the quasiparticle equation carries `(1 - a_x) Sig_x(p) - <p|V_xc|p>`,
//!   whose adjoint lands on `(pk|pk)` and on the diagonal of `V_xc`;
//! * the orbital Hessian and every density response use
//!   `G(D) = J(D) - (a_x/2) K(D) + f_xc[D]`;
//! * the fixed-orbital Fock derivative gains the full geometric derivative of
//!   `tr(gamma V_xc)`, Becke weight derivatives included.
//!
//! GGA and hybrid-GGA functionals (LibXC), exact four-centre integrals.

use anyhow::{anyhow, bail, Context, Result};
use ndarray::Array2;

use crate::correlation::bse::{BseOptions, BseSpin};
use crate::correlation::dft::functionals::{
    GgaFunctional, GgaThirdDerivativeFunctional, LibxcGga, LibxcGgaPair, LibxcHybridGga,
};
use crate::correlation::dft::{
    potential_geometric_gradient, BeckePartition, MolecularGrid, PreparedGgaXcIntegrator,
    PreparedRestrictedGgaKernelAction, RksOptions, RksResult,
};
use crate::hamiltonian::hartree_fock::RhfBasisRepresentation;
use crate::molecule::Molecule;

use super::super::evgw::EvGwOptions;
use super::super::restricted_driver::{
    kohn_sham_windows_for, reference_from_restricted_kohn_sham, GwOptions,
};
use super::super::vxc_correction::kohn_sham_static_shift;
use super::bse::{bse_forward, select_state, BseGradientResult, BseModel, BseStateSelection};
use super::driver::{assemble_molecular_orbital_adjoint, G0W0GradientResult, GwIntegralSource};
use super::evgw::gw_forward;
use super::orbital_response::{
    relaxed_gradient_with_local, ExchangeCorrelationResponse, MolecularOrbitalAdjoint,
    ReferenceModel, RelaxedGradient,
};
use super::GwGradientOptions;

/// The semilocal response of one GGA functional around the reference density.
struct GgaResponse<'a, F>
where
    F: GgaThirdDerivativeFunctional + GgaFunctional,
{
    action: PreparedRestrictedGgaKernelAction<'a, F>,
    functional: &'a F,
    grid: &'a MolecularGrid,
    partition: &'a BeckePartition,
    density: &'a Array2<f64>,
    representation: RhfBasisRepresentation,
    potential: &'a Array2<f64>,
}

impl<F> ExchangeCorrelationResponse for GgaResponse<'_, F>
where
    F: GgaThirdDerivativeFunctional + GgaFunctional,
{
    fn kernel(&self, direction: &Array2<f64>) -> Result<Array2<f64>> {
        self.action.apply(direction)
    }

    fn potential_gradient(
        &self,
        molecule: &Molecule,
        density: &Array2<f64>,
    ) -> Result<Vec<[f64; 3]>> {
        potential_geometric_gradient(
            molecule,
            self.representation,
            self.grid,
            self.functional,
            self.density,
            density,
            molecule.atom.len(),
            Some(self.partition),
        )
    }

    fn potential_matrix(&self) -> &Array2<f64> {
        self.potential
    }
}

/// Builds the GGA response for `specification` and hands it to `body`.
fn with_gga_response<R>(
    geometry: &Molecule,
    reference: &RksResult,
    rks_options: &RksOptions,
    specification: &str,
    body: &mut dyn FnMut(&dyn ExchangeCorrelationResponse) -> Result<R>,
) -> Result<R> {
    let lowered = specification.trim().to_ascii_lowercase();
    if lowered.starts_with("lda_") || lowered.contains("mgga_") {
        bail!(
            "the Kohn-Sham GW gradient supports GGA and hybrid-GGA functionals; \
             `{specification}` is not one"
        );
    }
    if let Some((exchange, correlation)) = specification.split_once('+') {
        let pair = LibxcGgaPair::new(exchange.trim(), correlation.trim())
            .with_context(|| format!("`{specification}` is not a pair of LibXC GGAs"))?;
        return build_gga_response(geometry, reference, rks_options, &pair, body);
    }
    match LibxcHybridGga::new(specification) {
        Ok(hybrid) => build_gga_response(geometry, reference, rks_options, &hybrid, body),
        Err(_) => {
            let gga = LibxcGga::new(specification)
                .with_context(|| format!("`{specification}` is not a LibXC GGA or hybrid GGA"))?;
            build_gga_response(geometry, reference, rks_options, &gga, body)
        }
    }
}

fn build_gga_response<F, R>(
    geometry: &Molecule,
    reference: &RksResult,
    rks_options: &RksOptions,
    functional: &F,
    body: &mut dyn FnMut(&dyn ExchangeCorrelationResponse) -> Result<R>,
) -> Result<R>
where
    F: GgaThirdDerivativeFunctional + GgaFunctional + Clone,
{
    if !rks_options.grid_response {
        bail!(
            "the Kohn-Sham GW gradient needs `grid_response = true`: the XC potential \
             derivative includes the Becke weight derivatives"
        );
    }
    let integrator = PreparedGgaXcIntegrator::new(
        geometry,
        reference.basis_representation,
        MolecularGrid::build(geometry, &rks_options.grid)?,
        functional.clone(),
        rks_options.max_memory_mb,
    )?;
    let grid = MolecularGrid::build(geometry, &rks_options.grid)?;
    let partition = BeckePartition::new(
        &geometry
            .atom
            .iter()
            .map(|atom| atom.coord)
            .collect::<Vec<_>>(),
        &geometry
            .atom
            .iter()
            .map(|atom| atom.nproton)
            .collect::<Vec<_>>(),
        rks_options.grid.radius_adjustment,
    )?;
    let action = integrator
        .prepare_restricted_kernel_action(&reference.density)
        .context("failed to prepare the GGA response kernel")?;
    let response = GgaResponse {
        action,
        functional,
        grid: &grid,
        partition: &partition,
        density: &reference.density,
        representation: reference.basis_representation,
        potential: &reference.xc_matrix,
    };
    body(&response)
}

/// Relaxes `adjoint` around a Kohn-Sham reference.
fn kohn_sham_relaxed_gradient(
    molecule: &mut Molecule,
    reference: &RksResult,
    rks_options: &RksOptions,
    functional: &str,
    adjoint: &MolecularOrbitalAdjoint<'_>,
    options: &GwGradientOptions,
) -> Result<RelaxedGradient> {
    relax_with_local(
        molecule,
        reference,
        rks_options,
        functional,
        adjoint,
        options,
        None,
    )
}

/// Add the explicit cBSE quadrature derivative and its orbital adjoint
/// to the ordinary GW Z-vector problem before the final contraction.
fn relax_with_local(
    molecule: &mut Molecule,
    reference: &RksResult,
    rks_options: &RksOptions,
    functional: &str,
    adjoint: &MolecularOrbitalAdjoint<'_>,
    options: &GwGradientOptions,
    local: Option<&super::optical::Local>,
) -> Result<RelaxedGradient> {
    let packed = reference
        .packed_ao_electron_repulsion_integrals
        .as_ref()
        .ok_or_else(|| anyhow!("the exact Kohn-Sham GW gradient needs the packed AO ERIs"))?;
    let geometry = molecule.clone();
    with_gga_response(&geometry, reference, rks_options, functional, &mut |xc| {
        let model = ReferenceModel {
            coefficients: &reference.molecular_orbitals,
            orbital_energies: &reference.orbital_energies,
            occupied: reference.occupied_orbitals,
            density: &reference.density,
            packed,
            representation: reference.basis_representation,
            exact_exchange: reference.exact_exchange_fraction,
            xc: Some(xc),
        };
        relaxed_gradient_with_local(molecule, &model, adjoint, options, local)
    })
}

/// Analytic nuclear gradient of `sum_p seed_p E_p^QP`, G0W0 on a closed-shell
/// Kohn-Sham reference (GGA or hybrid GGA), exact four-centre integrals.
///
/// `reference` must be the converged result for `molecule` with
/// `rks_options` and `functional`; the options supply the grid.
#[allow(clippy::too_many_arguments)]
pub fn closed_shell_kohn_sham_g0w0_gradient(
    molecule: &mut Molecule,
    reference: &RksResult,
    rks_options: &RksOptions,
    functional: &str,
    gw: &GwOptions,
    integrals: GwIntegralSource<'_>,
    seed: &[f64],
    options: &GwGradientOptions,
) -> Result<G0W0GradientResult> {
    kohn_sham_quasiparticle_gradient(
        molecule,
        reference,
        rks_options,
        functional,
        gw,
        None,
        integrals,
        seed,
        options,
    )
}

/// [`closed_shell_kohn_sham_g0w0_gradient`] for evGW (or evGW0).
#[allow(clippy::too_many_arguments)]
pub fn closed_shell_kohn_sham_evgw_gradient(
    molecule: &mut Molecule,
    reference: &RksResult,
    rks_options: &RksOptions,
    functional: &str,
    gw: &GwOptions,
    evgw: &EvGwOptions,
    integrals: GwIntegralSource<'_>,
    seed: &[f64],
    options: &GwGradientOptions,
) -> Result<G0W0GradientResult> {
    kohn_sham_quasiparticle_gradient(
        molecule,
        reference,
        rks_options,
        functional,
        gw,
        Some(evgw),
        integrals,
        seed,
        options,
    )
}

#[allow(clippy::too_many_arguments)]
fn kohn_sham_quasiparticle_gradient(
    molecule: &mut Molecule,
    reference: &RksResult,
    rks_options: &RksOptions,
    functional: &str,
    gw: &GwOptions,
    self_consistency: Option<&EvGwOptions>,
    integrals: GwIntegralSource<'_>,
    seed: &[f64],
    options: &GwGradientOptions,
) -> Result<G0W0GradientResult> {
    let packed = reference
        .packed_ao_electron_repulsion_integrals
        .as_ref()
        .ok_or_else(|| anyhow!("the Kohn-Sham GW gradient needs the packed AO ERIs"))?;
    let gw_reference = reference_from_restricted_kohn_sham(reference)?;
    let windows = kohn_sham_windows_for(reference, gw)?;
    let shift = kohn_sham_static_shift(reference, windows.green())?;
    let factors = integrals.factors(&reference.molecular_orbitals, options)?;
    let backend =
        integrals.integrals(packed, &gw_reference, &windows, factors.as_ref(), options)?;
    let scissor = options.solved_range(&windows);
    let forward = gw_forward(
        backend.as_ref(),
        &gw_reference,
        &windows,
        &shift,
        Some(reference.exact_exchange_fraction),
        &gw.g0w0,
        self_consistency,
        scissor.as_ref(),
    )?;
    let adjoint = forward.full_adjoint(seed, None)?;
    let mo_adjoint =
        assemble_molecular_orbital_adjoint(&forward, &adjoint, None, integrals, factors.as_ref())?;
    let relaxation = kohn_sham_relaxed_gradient(
        molecule,
        reference,
        rks_options,
        functional,
        &mo_adjoint,
        options,
    )?;
    Ok(G0W0GradientResult {
        quasiparticle_energies: forward.energies(),
        objective: forward.objective(seed),
        gradient: relaxation.gradient.clone(),
        relaxation,
    })
}

/// Analytic nuclear gradient of one static BSE@G0W0 excitation energy on a
/// closed-shell Kohn-Sham reference (GGA or hybrid GGA).
#[allow(clippy::too_many_arguments)]
pub fn closed_shell_kohn_sham_bse_gradient<'s>(
    molecule: &mut Molecule,
    reference: &RksResult,
    rks_options: &RksOptions,
    functional: &str,
    options: &BseOptions,
    integrals: GwIntegralSource<'_>,
    spin: BseSpin,
    state: impl Into<BseStateSelection<'s>>,
    gradient_options: &GwGradientOptions,
) -> Result<BseGradientResult> {
    if options.quasiparticle_energies.is_some() {
        bail!("the BSE gradient cannot differentiate externally supplied quasiparticle energies");
    }
    let packed = reference
        .packed_ao_electron_repulsion_integrals
        .as_ref()
        .ok_or_else(|| anyhow!("the Kohn-Sham BSE gradient needs the packed AO ERIs"))?;
    let gw_reference = reference_from_restricted_kohn_sham(reference)?;
    let windows = kohn_sham_windows_for(reference, &options.gw)?;
    let shift = kohn_sham_static_shift(reference, windows.green())?;
    let factors = integrals.bse_forward_factors(&reference.molecular_orbitals, gradient_options)?;
    let backend = integrals.integrals(
        packed,
        &gw_reference,
        &windows,
        factors.as_ref(),
        gradient_options,
    )?;
    let scissor = gradient_options.solved_range(&windows);
    options.validate_screening()?;
    let screening = windows.screening();
    let block = if options.cbse {
        let triplet = spin == BseSpin::Triplet;
        let (s, t) = crate::correlation::dft::correlation_kernel::pbe_correlation(
            molecule,
            reference,
            None,
            screening.active_occupied(),
            screening.active_virtual(),
            triplet,
        )?;
        Some(if triplet {
            t.context("missing cBSE magnetic correlation block")?
        } else {
            s
        })
    } else {
        None
    };
    let forward = bse_forward(
        backend.as_ref(),
        &gw_reference,
        &windows,
        BseModel {
            scissor: scissor.as_ref(),
            static_shift: &shift,
            kohn_sham_exchange: Some(reference.exact_exchange_fraction),
            g0w0: &options.gw.g0w0,
            self_consistency: options.self_consistency.as_ref(),
            tamm_dancoff: options.tamm_dancoff,
            spin,
            local: block.as_ref(),
            kernel_broadening: options.kernel_broadening,
        },
    )?;
    let state = select_state(
        &forward,
        &reference.molecular_orbitals,
        &reference.overlap,
        state.into(),
    )?;
    drop(backend);
    let leading_configuration = forward.leading_configuration(state)?;
    let excitation_energies = forward.excitations.clone();
    let local = super::optical::local(
        molecule,
        reference,
        spin,
        &reference.molecular_orbitals,
        screening,
        block,
        &forward.x,
        forward.y.as_ref(),
        state,
        gradient_options.max_memory_mb,
    )?;
    let mo_adjoint = forward.molecular_orbital_adjoint(
        state,
        integrals,
        factors,
        &reference.molecular_orbitals,
        gradient_options.max_memory_mb,
    )?;
    let relaxation = relax_with_local(
        molecule,
        reference,
        rks_options,
        functional,
        &mo_adjoint,
        gradient_options,
        local.as_ref(),
    )?;
    Ok(BseGradientResult {
        state,
        leading_configuration,
        excitation_energy: excitation_energies[state],
        excitation_energies,
        gradient: relaxation.gradient.clone(),
        relaxation,
    })
}

#[cfg(test)]
pub(super) mod tests_support {
    use super::*;

    /// The orbital-relaxation layer alone, on a Kohn-Sham reference.
    pub(in super::super) fn relax(
        molecule: &mut Molecule,
        reference: &RksResult,
        rks_options: &RksOptions,
        functional: &str,
        adjoint: &MolecularOrbitalAdjoint<'_>,
    ) -> Result<RelaxedGradient> {
        kohn_sham_relaxed_gradient(
            molecule,
            reference,
            rks_options,
            functional,
            adjoint,
            &GwGradientOptions::default(),
        )
    }
}

/// Analytic gradient of `sum_p seed_p E_p` for contour-deformation G0W0 on a
/// closed-shell Kohn-Sham reference (RI, Newton, fixed quadrature).
#[allow(clippy::too_many_arguments)]
pub fn closed_shell_kohn_sham_g0w0_contour_gradient(
    molecule: &mut Molecule,
    reference: &RksResult,
    rks_options: &RksOptions,
    functional: &str,
    provider: &crate::integrals::ri_jk::InCoreRiJk,
    gw: &GwOptions,
    quadrature: &super::super::imaginary_quadrature::ImaginaryQuadratureOptions,
    seed: &[f64],
    options: &GwGradientOptions,
) -> Result<G0W0GradientResult> {
    let gw_reference = reference_from_restricted_kohn_sham(reference)?;
    let window = *kohn_sham_windows_for(reference, gw)?.green();
    let shift = kohn_sham_static_shift(reference, &window)?;
    let forward = super::contour::contour_forward(
        provider,
        &gw_reference,
        &window,
        shift,
        Some(reference.exact_exchange_fraction),
        gw,
        quadrature,
        options.max_memory_mb,
    )?;
    let factors = super::factorised::ThreeIndexSource::Ri(provider)
        .mo_factors(&reference.molecular_orbitals, options.max_memory_mb)?;
    let adjoint = super::contour::contour_molecular_orbital_adjoint(&forward, &factors, seed)?;
    let relaxation = kohn_sham_relaxed_gradient(
        molecule,
        reference,
        rks_options,
        functional,
        &adjoint,
        options,
    )?;
    Ok(G0W0GradientResult {
        objective: seed
            .iter()
            .zip(&forward.quasiparticle)
            .map(|(s, e)| s * e)
            .sum(),
        quasiparticle_energies: forward.quasiparticle.clone(),
        gradient: relaxation.gradient.clone(),
        relaxation,
    })
}

/// Analytic nuclear gradient of `E_EXX[D] + E_c^dRPA` on a closed-shell
/// Kohn-Sham reference (GGA or hybrid GGA): RPA@KS. `E_EXX` is the
/// Hartree-Fock energy expression on the Kohn-Sham density.
#[allow(clippy::too_many_arguments)]
pub fn closed_shell_kohn_sham_rpa_gradient(
    molecule: &mut Molecule,
    reference: &RksResult,
    rks_options: &RksOptions,
    functional: &str,
    gw: &GwOptions,
    integrals: GwIntegralSource<'_>,
    options: &GwGradientOptions,
) -> Result<super::rpa::RpaGradientResult> {
    use super::rpa::{rpa_forward, rpa_molecular_orbital_adjoint, with_nuclear_repulsion};
    let packed = reference
        .packed_ao_electron_repulsion_integrals
        .as_ref()
        .ok_or_else(|| anyhow!("the Kohn-Sham dRPA gradient needs the packed AO ERIs"))?;
    let gw_reference = reference_from_restricted_kohn_sham(reference)?;
    let windows = kohn_sham_windows_for(reference, gw)?;
    let factors = integrals.factors(&reference.molecular_orbitals, options)?;
    let correlation = rpa_forward(
        packed,
        &gw_reference,
        &windows,
        integrals,
        factors.as_ref(),
        options,
    )?;
    let adjoint =
        rpa_molecular_orbital_adjoint(&correlation, &windows, integrals, factors.as_ref())?;
    let relaxation = kohn_sham_relaxed_gradient(
        molecule,
        reference,
        rks_options,
        functional,
        &adjoint,
        options,
    )?;
    let gradient = with_nuclear_repulsion(molecule, relaxation.gradient.clone())?;
    let reference_energy =
        super::super::total_energy::restricted_kohn_sham_reference_energy(reference)?.total();
    Ok(super::rpa::RpaGradientResult {
        reference_energy,
        correlation_energy: correlation.energy,
        total_energy: reference_energy + correlation.energy,
        gradient,
        relaxation,
    })
}
