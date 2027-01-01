//! Excitation energies of an unrestricted reference in a polarizable
//! continuum.
//!
//! Separate from the gradient driver for one reason: a spectrum wants the
//! **non-equilibrium** treatment and a gradient cannot have it. A vertical
//! excitation outruns the solvent's nuclei but not its electrons, so only the
//! fast part of the polarization follows, and that is what the optical
//! dielectric describes. A stable excited-state *geometry*, by contrast,
//! implies a solvent that has relaxed around it, which is why the gradient
//! path forces equilibrium and refuses anything else.
//!
//! Every surveyed code makes the same split. ORCA defaults to non-equilibrium
//! for energies and switches to equilibrium the moment a gradient is
//! requested, warning as it does so.

use anyhow::{Context, Result};
use ndarray::Array2;

use super::integral_source::PreparedIntegrals;
use super::stratmann::{solve_stratmann, StratmannOptions};
use super::types::{ExactReferenceMethod, ExactResponseOptions};
use super::unrestricted_coupled_operator::UnrestrictedAoCoupledOperator;
use crate::correlation::dft::functionals::{
    LibxcAssembledMgga, LibxcGga, LibxcGgaPair, LibxcHybridGga, LibxcLda, LibxcLdaPair,
};
use crate::correlation::dft::{
    MolecularGrid, PreparedGgaXcIntegrator, PreparedMggaXcIntegrator, PreparedXcIntegrator,
    RksOptions, UksResult,
};
use crate::molecule::Molecule;
use crate::solvation::{
    unrestricted_in_continuum, ContinuumSolvation, ReactionFieldResponse, SolventResponse,
};

/// A spectrum computed in a continuum.
pub struct ContinuumSpectrum {
    /// Excitation energies in hartree, lowest first.
    ///
    /// A closed shell solved unrestricted interleaves triplets and singlets.
    /// The triplets carry no total density change, so the continuum does not
    /// respond to them at all -- their energies shift only through the
    /// solvated orbitals.
    pub excitation_energies: Vec<f64>,
    /// The ground-state free energy in solution, `G = E_scf - 1/2 V.q`.
    pub ground_state_free_energy: f64,
    /// Which polarization was allowed to follow the excitation.
    pub treatment: SolventResponse,
}

/// Excitation energies of an unrestricted reference in a continuum.
///
/// The reference is converged self-consistently with the reaction field first;
/// the field is then attached to the response operator with `treatment`'s
/// dielectric.
#[allow(clippy::too_many_arguments)]
pub fn unrestricted_excitations_in_continuum(
    molecule: &mut Molecule,
    uks_options: &RksOptions,
    response_options: &ExactResponseOptions,
    functional_specification: &str,
    solvation: &ContinuumSolvation,
    epsilon: f64,
    scaling: crate::solvation::conductor::Scaling,
    treatment: SolventResponse,
    roots: usize,
) -> Result<ContinuumSpectrum> {
    anyhow::ensure!(roots > 0, "a spectrum needs at least one root");
    anyhow::ensure!(
        response_options.solvent_response == Some(treatment),
        "`ExactResponseOptions::solvent_response` must be set to the same treatment this call \
         uses, so that the response path and its environment guard agree"
    );

    let converged = unrestricted_in_continuum(
        molecule,
        solvation,
        uks_options.basis_representation,
        epsilon,
        scaling,
        |mol| mol.density_functional_unrestricted_libxc(uks_options, functional_specification),
    )?;
    let uks = converged.reference;

    let field = ReactionFieldResponse::new(
        molecule,
        solvation.cavity(),
        uks_options.basis_representation,
        epsilon,
        scaling,
        treatment,
    )?;
    let integrals = PreparedIntegrals::prepare(
        molecule,
        uks.basis_representation,
        uks.packed_ao_electron_repulsion_integrals.as_ref(),
        response_options,
    )?;

    let energies = with_xc_kernel(
        molecule,
        uks_options,
        &uks,
        functional_specification,
        &mut |kernel: &dyn Fn(&Array2<f64>, &Array2<f64>) -> Result<(Array2<f64>, Array2<f64>)>,
              exact_exchange: f64| {
            let operator = UnrestrictedAoCoupledOperator::new(
                ExactReferenceMethod::Gga,
                &uks.alpha_orbital_energies,
                &uks.beta_orbital_energies,
                uks.alpha_electrons,
                uks.beta_electrons,
                &uks.alpha_molecular_orbitals,
                &uks.beta_molecular_orbitals,
                &integrals,
                exact_exchange,
                |alpha: &Array2<f64>, beta: &Array2<f64>| kernel(alpha, beta),
            )?
            .with_reaction_field(|density: &Array2<f64>| field.apply(density));
            let solution = solve_stratmann(
                &operator,
                roots,
                &StratmannOptions {
                    tolerance: 1.0e-9,
                    ..StratmannOptions::default()
                },
            )
            .context("the solvated response solve failed")?;
            Ok(solution.excitation_energies.to_vec())
        },
    )?;

    Ok(ContinuumSpectrum {
        excitation_energies: energies,
        ground_state_free_energy: converged.continuum.free_energy,
        treatment,
    })
}

/// Builds the exchange-correlation kernel for whichever family the functional
/// belongs to, and hands it to `action` together with the exact-exchange
/// fraction.
///
/// A callback rather than a return value because the kernel borrows an
/// integrator that has to outlive it; owning that integrator here is what lets
/// the four families share one call site.
fn with_xc_kernel<R>(
    molecule: &mut Molecule,
    uks_options: &RksOptions,
    uks: &UksResult,
    specification: &str,
    action: &mut dyn FnMut(
        &dyn Fn(&Array2<f64>, &Array2<f64>) -> Result<(Array2<f64>, Array2<f64>)>,
        f64,
    ) -> Result<R>,
) -> Result<R> {
    let lowered = specification.to_ascii_lowercase();
    let grid = MolecularGrid::build(molecule, &uks_options.grid)?;
    let representation = uks.basis_representation;
    let memory = uks_options.max_memory_mb;
    let alpha = uks.alpha_density.clone();
    let beta = uks.beta_density.clone();

    if lowered.starts_with("mgga_") {
        let functional = LibxcAssembledMgga::parse(specification)?;
        let integrator =
            PreparedMggaXcIntegrator::new(molecule, representation, grid, functional, memory)?;
        return action(
            &|a, b| integrator.apply_unrestricted_kernel(&alpha, &beta, a, b),
            0.0,
        );
    }
    if lowered.starts_with("lda_") {
        // The two LDA cases are written out rather than shared through a
        // closure: `LibxcLda` and `LibxcLdaPair` are different types, so one
        // closure cannot serve both.
        return match specification.split_once('+') {
            Some((x, c)) => {
                let integrator = PreparedXcIntegrator::new(
                    molecule,
                    representation,
                    grid,
                    LibxcLdaPair::new(x.trim(), c.trim())?,
                    memory,
                )?;
                action(
                    &|a, b| integrator.apply_unrestricted_kernel(&alpha, &beta, a, b),
                    0.0,
                )
            }
            None => {
                let integrator = PreparedXcIntegrator::new(
                    molecule,
                    representation,
                    grid,
                    LibxcLda::new(specification)?,
                    memory,
                )?;
                action(
                    &|a, b| integrator.apply_unrestricted_kernel(&alpha, &beta, a, b),
                    0.0,
                )
            }
        };
    }
    if let Some((x, c)) = specification.split_once('+') {
        let integrator = PreparedGgaXcIntegrator::new(
            molecule,
            representation,
            grid,
            LibxcGgaPair::new(x.trim(), c.trim())?,
            memory,
        )?;
        return action(
            &|a, b| integrator.apply_unrestricted_kernel(&alpha, &beta, a, b),
            0.0,
        );
    }
    match LibxcHybridGga::new(specification) {
        Ok(hybrid) => {
            let exact_exchange = hybrid.exact_exchange_fraction();
            let integrator =
                PreparedGgaXcIntegrator::new(molecule, representation, grid, hybrid, memory)?;
            action(
                &|a, b| integrator.apply_unrestricted_kernel(&alpha, &beta, a, b),
                exact_exchange,
            )
        }
        Err(_) => {
            let gga = LibxcGga::new(specification)
                .with_context(|| format!("`{specification}` is not a LibXC functional"))?;
            let integrator =
                PreparedGgaXcIntegrator::new(molecule, representation, grid, gga, memory)?;
            action(
                &|a, b| integrator.apply_unrestricted_kernel(&alpha, &beta, a, b),
                0.0,
            )
        }
    }
}
