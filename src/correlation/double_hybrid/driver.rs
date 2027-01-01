//! Ground-state double hybrids with independent JK and perturbation fits.
//! PT2 changes the total energy. The returned orbitals, eigenvalues and
//! determinant density remain those of the variational hybrid reference.
use super::functional::Semilocal;
use super::pt2::{self, Orbitals};
use super::{DoubleHybridEnergy, DoubleHybridMethod, DoubleHybridOptions};
use crate::correlation::dft::{DftTwoElectronMode, RksOptions, RksResult, UksResult};
use crate::dispersion::{
    evaluate_molecular_corrections, MolecularCorrectionOptions, MolecularCorrectionResult,
};
use crate::molecule::Molecule;
use anyhow::{ensure, Context, Result};
use std::time::Instant;

#[derive(Debug)]
pub struct RestrictedDoubleHybridResult {
    pub reference: RksResult,
    pub energy: DoubleHybridEnergy,
}
#[derive(Debug)]
pub struct UnrestrictedDoubleHybridResult {
    pub reference: UksResult,
    pub energy: DoubleHybridEnergy,
}

/// Reject extraneous nonlocal correlation so that
/// a reused RksOptions cannot silently change the functional definition.
fn validate(scf: &RksOptions, options: &DoubleHybridOptions) -> Result<()> {
    ensure!(
        scf.nonlocal_correlation.is_none(),
        "GGA double hybrids do not contain VV10 correlation"
    );
    ensure!(
        options.denominator_tolerance.is_finite() && options.denominator_tolerance > 0.0,
        "PT2 denominator tolerance must be finite and positive"
    );
    Ok(())
}

/// Keep additive geometry-only corrections outside the stationary KS
/// reference and apply them once to the final PT2 observable. Energy and
/// derivatives must agree on both the named recipe and optional overrides.
pub(super) fn settings(
    method: DoubleHybridMethod,
    scf: &RksOptions,
    options: &DoubleHybridOptions,
) -> Result<(RksOptions, MolecularCorrectionOptions)> {
    ensure!(
        scf.range_cholesky_threshold.is_none(),
        "Double-hybrid derivatives require a conventional or RI-JK reference without range Cholesky"
    );
    energy_settings(method, scf, options)
}

/// Isolate the SCF part of the recipe once for either reference.
fn energy_settings(
    method: DoubleHybridMethod,
    scf: &RksOptions,
    options: &DoubleHybridOptions,
) -> Result<(RksOptions, MolecularCorrectionOptions)> {
    validate(scf, options)?;
    let corrections = method.corrections(&scf.molecular_corrections)?;
    let mut scf = scf.clone();
    scf.molecular_corrections = Default::default();
    scf.functional_display_name = Some(format!("{} SCF reference", method.name()));
    Ok((scf, corrections))
}

/// Compute only the closed-shell stationary reference. The derivative
/// engine builds its own amplitudes and does not repeat the energy transform.
pub(super) fn rks(
    molecule: &mut Molecule,
    method: DoubleHybridMethod,
    scf: &RksOptions,
) -> Result<RksResult> {
    let local = Semilocal::new(method)?;
    let reference = match method.range_separation() {
        Some(kernel) => crate::correlation::dft::restricted_kohn_sham_range_separated_gga(
            molecule,
            scf,
            local,
            method.name(),
            kernel,
        )?,
        None => molecule.density_functional_closed_shell_hybrid_gga(
            scf,
            local,
            method.name(),
            method.exact_exchange(),
        )?,
    };
    ensure!(
        reference.converged,
        "double-hybrid PT2 requires a converged RKS reference"
    );
    Ok(reference)
}

/// Use the identical weighted spin functional and exact exchange
/// coefficient for unrestricted energies and all UKS derivatives.
pub(super) fn uks(
    molecule: &mut Molecule,
    method: DoubleHybridMethod,
    scf: &RksOptions,
) -> Result<UksResult> {
    let local = Semilocal::new(method)?;
    ensure!(
        matches!(scf.two_electron_mode, DftTwoElectronMode::Exact),
        "unrestricted double hybrids require conventional SCF integrals"
    );
    let reference = match method.range_separation() {
        Some(kernel) => crate::correlation::dft::unrestricted_kohn_sham_range_separated_gga(
            molecule,
            scf,
            local,
            method.name(),
            kernel,
        )?,
        None => molecule.density_functional_unrestricted_hybrid_gga(
            scf,
            local,
            method.name(),
            method.exact_exchange(),
        )?,
    };
    ensure!(
        reference.converged,
        "double-hybrid PT2 requires a converged UKS reference"
    );
    Ok(reference)
}

/// A frozen core must be paired. Permit a spin channel without electrons
/// only if the selected core policy freezes zero orbitals.
pub(super) fn open_core(
    molecule: &Molecule,
    reference: &UksResult,
    options: &DoubleHybridOptions,
) -> Result<usize> {
    let minimum = reference.alpha_electrons.min(reference.beta_electrons);
    let frozen = if minimum == 0 {
        let n = options.frozen_core.requested_orbitals(molecule)?;
        ensure!(
            n == 0,
            "cannot freeze a paired core in an empty spin channel"
        );
        0
    } else {
        options.frozen_core.frozen_occupied(molecule, minimum)?
    };
    Ok(frozen)
}

/// Construct the total once. No singles correction, extra HF calculation, or
/// second dispersion addition belongs in this published energy expression.
/// Effective OS/SS weights already contain the parent a_c. Spin scaling is
/// applied only here, after the prescribed reference has converged; changing
/// the SCF correlation fraction to 1-c_OS would give the wrong SOS1 orbitals.
fn finish(
    method: DoubleHybridMethod,
    reference_energy: f64,
    corrections: &MolecularCorrectionResult,
    frozen: usize,
    components: (f64, f64, f64),
    started: Instant,
    verbosity: u8,
) -> Result<DoubleHybridEnergy> {
    let (opposite_spin, same_spin, smallest_denominator) = components;
    let (c_os, c_ss) = method.pt2_coefficients();
    let scaled_pt2 = c_os * opposite_spin + c_ss * same_spin;
    let dispersion_energy = corrections.chg_energy + corrections.d3_energy + corrections.d4_energy;
    let total_energy = reference_energy + scaled_pt2 + corrections.energy;
    ensure!(
        total_energy.is_finite(),
        "nonfinite double-hybrid total energy"
    );
    let energy = DoubleHybridEnergy {
        method,
        reference_energy,
        opposite_spin,
        same_spin,
        scaled_pt2,
        dispersion_energy,
        gcp_energy: corrections.gcp_energy,
        total_energy,
        frozen_occupied: frozen,
        smallest_denominator,
        pt2_seconds: started.elapsed().as_secs_f64(),
    };
    if verbosity > 0 {
        energy.print();
    }
    Ok(energy)
}

/// Regenerate *bare* integrals only when a conventional doubles
/// correction follows a fitted reference. Keep this storage separate
/// from the SCF result so it cannot change the orbital response.
pub(super) fn pair_tensor(
    molecule: &mut Molecule,
    reference: &RksResult,
    scf: &RksOptions,
    auxiliary: Option<&str>,
) -> Result<Option<crate::molecule_integrals::PackedAoEri>> {
    if auxiliary.is_some() || !matches!(scf.two_electron_mode, DftTwoElectronMode::Rijk(_)) {
        return Ok(None);
    }
    use crate::hamiltonian::hartree_fock::{conventional_eris_after_rijk, RhfOptions};
    let integrals = RhfOptions {
        basis_representation: scf.basis_representation,
        eri_algorithm: scf.eri_algorithm,
        eri_screening_tolerance: scf.eri_screening_tolerance,
        eri_shell_screening: scf.eri_shell_screening,
        max_memory_mb: scf.max_memory_mb,
        verbosity: scf.verbosity,
        ..RhfOptions::default()
    };
    Ok(Some(
        conventional_eris_after_rijk(molecule, &integrals, reference.overlap.nrows())?.0,
    ))
}

/// Converge the restricted hybrid reference and add canonical doubles PT2.
/// Frozen-core selection affects PT2 only; SCF retains every explicit electron.
/// All energies/eigenvalues are in Hartree and molecular coordinates follow
/// the usual Molecule contract. The derivative drivers use this same reference.
pub fn restricted(
    molecule: &mut Molecule,
    method: DoubleHybridMethod,
    scf: &RksOptions,
    options: &DoubleHybridOptions,
) -> Result<RestrictedDoubleHybridResult> {
    restricted_with_aux(molecule, method, scf, options, Some("auto"))
}

/// Select RI-PT2 on the same restricted KS orbitals. Use `Some("auto")`
/// for the default matching fit and `None` for four-center PT2. This auxiliary
/// basis is for the full Coulomb doubles operator only. RI-JK is an
/// independent setting on the reference. Energies are in hartree.
pub fn restricted_with_aux(
    molecule: &mut Molecule,
    method: DoubleHybridMethod,
    scf: &RksOptions,
    options: &DoubleHybridOptions,
    auxiliary: Option<&str>,
) -> Result<RestrictedDoubleHybridResult> {
    let resolved = super::fitting::for_molecule(molecule, auxiliary)?;
    let auxiliary = resolved.as_deref();
    let (scf, geometry) = energy_settings(method, scf, options)?;
    let corrections = evaluate_molecular_corrections(molecule, &geometry)?;
    let reference = rks(molecule, method, &scf)?;
    let frozen = options
        .frozen_core
        .frozen_occupied(molecule, reference.occupied_orbitals)?;
    let started = Instant::now();
    let components = if let Some(name) = auxiliary {
        pt2::fitted(
            molecule,
            &reference,
            name,
            frozen,
            options.denominator_tolerance,
            scf.max_memory_mb,
        )?
    } else {
        let rebuilt = pair_tensor(molecule, &reference, &scf, None)?;
        let ao = rebuilt
            .as_ref()
            .or(reference.packed_ao_electron_repulsion_integrals.as_ref())
            .context("double-hybrid PT2 requires retained or regenerated packed AO integrals")?;
        pt2::restricted(
            ao,
            Orbitals {
                coefficients: &reference.molecular_orbitals,
                energies: &reference.orbital_energies,
                occupied: reference.occupied_orbitals,
            },
            frozen,
            options.denominator_tolerance,
            scf.max_memory_mb,
        )?
    };
    let energy = finish(
        method,
        reference.total_energy,
        &corrections,
        frozen,
        components,
        started,
        scf.verbosity,
    )?;
    Ok(RestrictedDoubleHybridResult { reference, energy })
}

/// Open-shell counterpart: independent canonical alpha/beta orbitals and
/// correct aa/bb/ab spin factors. In the closed-shell limit this reproduces
/// the restricted expression. A one-electron reference has zero doubles PT2.
pub fn unrestricted(
    molecule: &mut Molecule,
    method: DoubleHybridMethod,
    scf: &RksOptions,
    options: &DoubleHybridOptions,
) -> Result<UnrestrictedDoubleHybridResult> {
    unrestricted_with_aux(molecule, method, scf, options, Some("auto"))
}

/// Compute UKS PT2 with a separately selected fit, in Eh. The JK
/// reference stays conventional. The same auxiliary enters both spin
/// sectors, their cross term and all corresponding derivative drivers.
pub fn unrestricted_with_aux(
    molecule: &mut Molecule,
    method: DoubleHybridMethod,
    scf: &RksOptions,
    options: &DoubleHybridOptions,
    auxiliary: Option<&str>,
) -> Result<UnrestrictedDoubleHybridResult> {
    let auxiliary = super::fitting::for_molecule(molecule, auxiliary)?;
    let (scf, geometry) = settings(method, scf, options)?;
    let corrections = evaluate_molecular_corrections(molecule, &geometry)?;
    let reference = uks(molecule, method, &scf)?;
    let frozen = open_core(molecule, &reference, options)?;
    let started = Instant::now();
    let components = if let Some(name) = auxiliary.as_deref() {
        pt2::fitted_unrestricted(
            molecule,
            &reference,
            name,
            frozen,
            options.denominator_tolerance,
            scf.max_memory_mb,
        )?
    } else {
        let ao = reference
            .packed_ao_electron_repulsion_integrals
            .as_ref()
            .context("double-hybrid PT2 requires retained packed AO integrals")?;
        pt2::unrestricted(
            ao,
            Orbitals {
                coefficients: &reference.alpha_molecular_orbitals,
                energies: &reference.alpha_orbital_energies,
                occupied: reference.alpha_electrons,
            },
            Orbitals {
                coefficients: &reference.beta_molecular_orbitals,
                energies: &reference.beta_orbital_energies,
                occupied: reference.beta_electrons,
            },
            frozen,
            options.denominator_tolerance,
            scf.max_memory_mb,
        )?
    };
    let energy = finish(
        method,
        reference.total_energy,
        &corrections,
        frozen,
        components,
        started,
        scf.verbosity,
    )?;
    Ok(UnrestrictedDoubleHybridResult { reference, energy })
}
