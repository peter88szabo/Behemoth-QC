//! Build the UKS derivative in the surface field that actually converged.
//!
//! The ordinary single-point and force SCF paths can use different
//! accelerators and stopping tests. Even if both energies agree to 1e-10
//! Eh, small differences in the spin densities can still move a tessera
//! potential by more than the acceptance tolerance. Use the same
//! derivative-ready SCF throughout the solvent loop. Only the last
//! accepted state needs a nuclear gradient.

use super::{
    prepare_gga_gradient, prepare_mgga_gradient, print_gradient, run_uks_prepared,
    uks_gga_gradient_from_result, uks_lda_gradient_from_result, uks_mgga_gradient_from_result,
    DftTwoElectronMode, GgaFunctional, LdaFunctional, MggaFunctional, Molecule,
    PreparedUksGradient, PreparedXcIntegrator, RksOptions, UksGradientResult, UksResult,
};
use crate::solvation::{unrestricted_in_continuum, ContinuumResult, ContinuumSolvation};
use anyhow::{ensure, Context, Result};
use std::time::Instant;

/// A vacuum or externally embedded gradient has no solvent result.
/// The continuum variant keeps the particular cavity that owns the
/// converged charges, for the explicit force and response terms.
type GradientAndField<'a> = (
    UksGradientResult,
    Option<(&'a ContinuumSolvation, ContinuumResult)>,
);

/// Keep only the most recent grid and RI-JK provider. The electronic
/// solve returns E(q) in Eh, including the interaction with the fixed
/// charges q in e. The caller adds the solvent's charging work to the
/// energy and its moving-surface terms to the fixed-charge gradient.
/// The gradient closure consumes the accepted determinant and its own
/// preparation once. No new reference can enter between those two steps.
fn calculate<'a>(
    molecule: &mut Molecule,
    options: &RksOptions,
    name: &str,
    solvent: Option<&'a ContinuumSolvation>,
    mut prepare: impl FnMut(&mut Molecule) -> Result<(UksResult, PreparedUksGradient)>,
    differentiate: impl FnOnce(
        &mut Molecule,
        UksResult,
        PreparedUksGradient,
    ) -> Result<UksGradientResult>,
) -> Result<GradientAndField<'a>> {
    let start = Instant::now();
    let (uks, prepared, field) = if let Some(medium) = solvent {
        let (epsilon, scaling) = medium.dielectric_model();
        let mut last = None;
        let solved = unrestricted_in_continuum(
            molecule,
            medium,
            options.basis_representation,
            epsilon,
            scaling,
            |mol| {
                // In particular, do not hold two fitting domains during
                // the next fixed-point iteration.
                drop(last.take());
                let (electronic, data) = prepare(mol)?;
                last = Some(data);
                Ok(electronic)
            },
        )?;
        let data = last.context("missing gradient data for the final continuum reference")?;
        (solved.reference, data, Some((medium, solved.continuum)))
    } else {
        let (electronic, data) = prepare(molecule)?;
        (electronic, data, None)
    };
    let mut result = differentiate(molecule, uks, prepared)?;
    result.wall_time_seconds = start.elapsed().as_secs_f64();
    if options.verbosity > 0 {
        print_gradient(molecule, name, &result);
    }
    Ok((result, field))
}

/// A pure functional supplies no exchange fraction. A named global
/// hybrid must supply a finite nonzero fraction in (0,1].
fn exchange_fraction(fraction: Option<f64>, family: &str) -> Result<f64> {
    let Some(x) = fraction else { return Ok(0.0) };
    ensure!(
        x.is_finite() && x > 0.0 && x <= 1.0,
        "a {family} UKS gradient requires an exchange fraction in (0,1]"
    );
    Ok(x)
}

impl UksGradientResult {
    /// UKS LDA gradient in Eh/bohr with the input charges held fixed.
    /// The local XC integral and the analytic derivatives use the same
    /// functional, spin populations, quadrature and basis representation.
    pub(crate) fn lda_with_optional_solvent<'a, F: LdaFunctional + 'static>(
        molecule: &mut Molecule,
        options: &RksOptions,
        functional: F,
        name: &str,
        solvent: Option<&'a ContinuumSolvation>,
    ) -> Result<GradientAndField<'a>> {
        calculate(
            molecule,
            options,
            name,
            solvent,
            |mol| {
                run_uks_prepared(
                    mol,
                    options,
                    name,
                    0.0,
                    matches!(options.two_electron_mode, DftTwoElectronMode::Rijk(_)),
                    |mol, grid, memory_mb| {
                        Ok(Box::new(PreparedXcIntegrator::new(
                            mol,
                            options.basis_representation,
                            grid,
                            functional.clone(),
                            memory_mb,
                        )?))
                    },
                )
            },
            |mol, uks, data| uks_lda_gradient_from_result(mol, uks, options, &functional, data),
        )
    }

    /// Pure or global hybrid GGA. The fixed-field derivative in Eh/bohr
    /// uses the occupied projectors and fitting factors of the last SCF.
    pub(crate) fn gga_with_optional_solvent<'a, F: GgaFunctional + 'static>(
        molecule: &mut Molecule,
        options: &RksOptions,
        functional: F,
        name: &str,
        exchange: Option<f64>,
        solvent: Option<&'a ContinuumSolvation>,
    ) -> Result<GradientAndField<'a>> {
        let fraction = exchange_fraction(exchange, "global-hybrid")?;
        calculate(
            molecule,
            options,
            name,
            solvent,
            |mol| prepare_gga_gradient(mol, options, functional.clone(), name, fraction),
            |mol, uks, data| uks_gga_gradient_from_result(mol, uks, options, &functional, data),
        )
    }

    /// For meta-GGAs the kinetic-energy density also depends on the
    /// orbitals. Use the final grid and retain the same exchange fraction
    /// through the entire fixed point and derivative in Eh/bohr.
    pub(crate) fn mgga_with_optional_solvent<'a, F: MggaFunctional + 'static>(
        molecule: &mut Molecule,
        options: &RksOptions,
        functional: F,
        name: &str,
        exchange: Option<f64>,
        solvent: Option<&'a ContinuumSolvation>,
    ) -> Result<GradientAndField<'a>> {
        let fraction = exchange_fraction(exchange, "hybrid meta-GGA")?;
        calculate(
            molecule,
            options,
            name,
            solvent,
            |mol| prepare_mgga_gradient(mol, options, functional.clone(), name, fraction),
            |mol, uks, data| uks_mgga_gradient_from_result(mol, uks, options, &functional, data),
        )
    }
}

#[cfg(feature = "libxc")]
impl UksGradientResult {
    /// Combine the same derivative-ready, fixed-omega UKS reference as
    /// the vacuum gradient with equilibrium surface charges. GGA and
    /// tau-meta-GGA use different quadratures. Only the semilocal part
    /// is on the grid, exchange weights enter the screened ERIs once.
    /// No derivative of the empirical omega parameter is included.
    pub(crate) fn separated_in_continuum<'a>(
        molecule: &mut Molecule,
        options: &RksOptions,
        spec: &str,
        solvent: &'a ContinuumSolvation,
    ) -> Result<GradientAndField<'a>> {
        use super::super::scf::run_uks_with_range_separation;
        use super::{PreparedGgaXcIntegrator, PreparedMggaXcIntegrator};
        use crate::correlation::dft::functionals::{
            libxc_semilocal_family, LibxcAssembledHybridMgga, LibxcHybridGga, LibxcSemilocalFamily,
        };
        ensure!(matches!(options.two_electron_mode,DftTwoElectronMode::Exact)
            && options.range_cholesky_threshold.is_none() && options.nonlocal_correlation.is_none(),
            "a separated UKS solvent response requires exact exchange integrals and a semilocal grid");
        let name = options.display_functional_name(spec);
        if matches!(
            libxc_semilocal_family(spec)?,
            LibxcSemilocalFamily::HybridGga
        ) {
            let f = LibxcHybridGga::new_for_scf(spec)?;
            let kernel = f.range_separation().context("missing GGA range kernel")?;
            ensure!(
                f.vv10_parameters()?.is_none(),
                "nonlocal response unavailable"
            );
            calculate(
                molecule,
                options,
                name,
                Some(solvent),
                |mol| {
                    run_uks_with_range_separation(
                        mol,
                        options,
                        name,
                        f.exact_exchange_fraction(),
                        true,
                        None,
                        None,
                        None,
                        |mol, grid, mb| {
                            Ok(Box::new(PreparedGgaXcIntegrator::new_unrestricted(
                                mol,
                                options.basis_representation,
                                grid,
                                f.clone(),
                                mb,
                            )?))
                        },
                        Some(kernel),
                    )
                },
                |mol, uks, data| uks_gga_gradient_from_result(mol, uks, options, &f, data),
            )
        } else {
            let f = LibxcAssembledHybridMgga::parse_for_scf(spec)?;
            let kernel = f.range_separation().context("missing tau range kernel")?;
            ensure!(
                f.vv10_parameters()?.is_none(),
                "nonlocal response unavailable"
            );
            calculate(
                molecule,
                options,
                name,
                Some(solvent),
                |mol| {
                    run_uks_with_range_separation(
                        mol,
                        options,
                        name,
                        f.exact_exchange_fraction(),
                        true,
                        None,
                        None,
                        None,
                        |mol, grid, mb| {
                            Ok(Box::new(PreparedMggaXcIntegrator::new(
                                mol,
                                options.basis_representation,
                                grid,
                                f.clone(),
                                mb,
                            )?))
                        },
                        Some(kernel),
                    )
                },
                |mol, uks, data| uks_mgga_gradient_from_result(mol, uks, options, &f, data),
            )
        }
    }
}
