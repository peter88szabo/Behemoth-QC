//! Frontend for analytical second-order perturbation theory. The energy,
//! optimiser, numerical stencil and Hessian paths share the reference,
//! auxiliary basis, spin partition and frozen orbitals.

use super::{energy_ledger, optimization::AoEvaluator, Cli, MethodChoice};
use crate::advanced::{
    ab_initio_dipole_moment, auxiliary_basis_for, build_packed_eris_for_reference,
    print_atomic_gradient, print_dipole_moment, print_ts_dispersion, report_vibrations,
    rhf_options_from_cli, run_numerical_hessian_and_frequencies,
    run_reference_population_and_localization, unrestricted_hartree_fock,
    use_analytical_hf_hessian,
};
use anyhow::{ensure, Result};
use behemoth::correlation::{
    frozen_core::FrozenCorePolicy,
    mp2::{Pt2Gradient, Pt2Hessian},
    ri_mp2::{unrestricted_ri_mp2, unrestricted_ri_mp2_gradient, unrestricted_ri_mp2_hessian},
    ump2::{unrestricted_mp2, unrestricted_mp2_gradient, unrestricted_mp2_hessian, UmpOptions},
};
use behemoth::hamiltonian::hartree_fock::{RhfOptions, RhfResult, UhfResult};
use behemoth::molecule::Molecule;
use behemoth::reference::OrbitalReferenceAdapter;

/// Single-point restricted HF-RIJK gradients. Pass the original total
/// limit in MiB to PT2, including for conventional pair integrals. The
/// derivative planner accounts for all retained integrals itself. The
/// reduced AO-to-MO scratch limit is only for the energy-only driver.
pub(crate) fn fitted_reference_gradient(
    mol: &mut Molecule,
    cli: &Cli,
    reference: &RhfResult,
    hf: &RhfOptions,
    frozen: usize,
    fit: Option<&behemoth::correlation::ri_mp2::RiMp2Options>,
) -> Result<()> {
    use behemoth::correlation::mp2::{derivatives::closed_shell_rijk_mp2_gradient, Mp2Options};
    let mut pt = Mp2Options {
        max_memory_mb: hf.max_memory_mb,
        frozen_occupied_orbitals: frozen,
        ..Default::default()
    };
    let method = if let Some(ri) = fit {
        pt.denominator_tolerance = ri.denominator_tolerance;
        println!("  RI basis for ground PT2       {}", ri.auxiliary_basis);
        "RI-MP2"
    } else {
        println!("  Ground PT2 uses conventional pair integrals.");
        "MP2"
    };
    let g = closed_shell_rijk_mp2_gradient(
        mol,
        reference,
        hf,
        &pt,
        fit.map(|ri| ri.auxiliary_basis.as_str()),
    )?;
    energy_ledger::record("RHF", g.energy.reference);
    energy_ledger::record(method, g.energy.total);
    println!(
        "  {method} opposite-spin correlation {:>20.12} Hartree",
        g.energy.opposite_spin
    );
    println!(
        "  {method} same-spin correlation     {:>20.12} Hartree",
        g.energy.same_spin
    );
    println!("  Z-vector residual                 {:12.4e}", g.z_residual);
    println!("{method} total energy {:>20.12} Hartree", g.energy.total);
    print_atomic_gradient(
        &format!("Analytical {method} nuclear gradient"),
        &g.gradient,
    );
    let half = &g.relaxed_density[0] * 0.5;
    print_dipole_moment(mol, hf.basis_representation, &half, &half)?;
    super::embedding::write_engrad(cli, g.energy.total, &g.gradient)
}

/// Print the original Cartesian Hessian and correlated IR response.
/// Check that the independent energy calculation used the same surface.
pub(crate) fn report(
    mol: &Molecule,
    cli: &Cli,
    method: &str,
    energy: f64,
    h: Pt2Hessian,
) -> Result<()> {
    ensure!(
        (energy - h.energy.total).abs() < 2e-8,
        "{method} energy and Hessian references differ ({energy:.12} vs {:.12} hartree)",
        h.energy.total
    );
    println!(
        "Analytical {method} Hessian (orbital and amplitude response, {:?}, {} rotations)",
        h.solver, h.rotations
    );
    println!(
        "  Maximum orbital response residual {:12.4e}",
        h.maximum_residual
    );
    println!("  Z-vector residual                 {:12.4e}", h.z_residual);
    println!(
        "  Translation residual              {:12.4e} Eh/bohr^2",
        h.translation_residual
    );
    if cli.freq {
        println!("  IR intensities from analytical dipole derivatives (relaxed {method} density)");
    }
    report_vibrations(
        mol,
        cli,
        energy,
        &h.hessian,
        None,
        Some(&h.dipole_derivatives),
    )
}

/// UMP2 and RI-UMP2 share the independently selected UHF J/K model.
/// An empty auxiliary option selects conventional four-centre pair
/// integrals even when the UHF determinant was obtained with RI-JK.
struct Unrestricted {
    hf: RhfOptions,
    core: FrozenCorePolicy,
    aux: Option<String>,
}

impl Unrestricted {
    /// Resolve explicit or atom-wise auxiliary bases as for RHF RI-MP2.
    fn new(cli: &Cli) -> Result<Self> {
        let aux = if cli.method == MethodChoice::RiUmp2 {
            Some(match &cli.ri_mp2_auxiliary_basis {
                Some(basis) => basis.clone(),
                None => auxiliary_basis_for(
                    cli.basis
                        .as_deref()
                        .ok_or_else(|| anyhow::anyhow!("RI-UMP2 needs an orbital basis"))?,
                )?,
            })
        } else {
            None
        };
        Ok(Self {
            hf: rhf_options_from_cli(cli),
            core: cli.mp2_frozen_core,
            aux,
        })
    }

    /// The frozen core is doubly occupied and bounded by the smaller
    /// occupation. Keep the memory cap on the correlation calculation.
    fn options(&self, mol: &Molecule, hf: &UhfResult) -> Result<UmpOptions> {
        let frozen = self
            .core
            .frozen_occupied(mol, hf.alpha_electrons.min(hf.beta_electrons))?;
        Ok(UmpOptions {
            frozen_alpha_occupied_orbitals: frozen,
            frozen_beta_occupied_orbitals: frozen,
            max_memory_mb: self.hf.max_memory_mb,
            verbosity: self.hf.verbosity,
            ..Default::default()
        })
    }

    /// Full relaxed gradient at fixed, converged orbitals (Eh/bohr).
    fn gradient(&self, m: &mut Molecule, hf: &UhfResult, o: &UmpOptions) -> Result<Pt2Gradient> {
        match &self.aux {
            Some(aux) => unrestricted_ri_mp2_gradient(m, hf, &self.hf, o, aux),
            None => unrestricted_mp2_gradient(m, hf, &self.hf, o),
        }
    }

    /// Rebuild the unrestricted reference at a displaced geometry. This
    /// callback also supplies the total spin density for numerical IR.
    fn displaced(&self, m: &mut Molecule) -> Result<Pt2Gradient> {
        let hf = unrestricted_hartree_fock(m, &self.hf)?;
        let o = self.options(m, &hf)?;
        self.gradient(m, &hf, &o)
    }
}

/// Geometry workflows consume the total energy and Cartesian gradient
/// returned by the same Lagrangian used for a single point.
pub(crate) fn unrestricted_evaluator(cli: &Cli) -> Result<(String, AoEvaluator)> {
    let mut surface = Unrestricted::new(cli)?;
    surface.hf.verbosity = 0;
    Ok((
        cli.method.name().to_ascii_uppercase(),
        Box::new(move |m| {
            let result = surface.displaced(m)?;
            Ok((result.energy.total, result.gradient))
        }),
    ))
}

/// Summarize the resolved molecular core once for the requested job.
/// A frozen occupied index removes one electron from each spin channel.
/// The policy printed beside the result retains the input's units.
pub(crate) fn print_frozen_core(method: &str, frozen: usize, policy: FrozenCorePolicy) {
    println!(
        "{method} frozen occupied orbitals: {frozen} ({} electrons, frozen_core = {policy})",
        2 * frozen
    );
}

/// Run UHF once. The energy-only path streams spin sectors or fitted
/// occupied pairs. An analytical Hessian reuses the stationary energy
/// from the derivative calculation, avoiding a second integral transform.
pub(crate) fn run_unrestricted(mol: &mut Molecule, cli: &Cli) -> Result<()> {
    let mut surface = Unrestricted::new(cli)?;
    let method = if surface.aux.is_some() {
        "RI-UMP2"
    } else {
        "UMP2"
    };
    let hf = unrestricted_hartree_fock(mol, &surface.hf)?;
    ensure!(hf.converged, "the {method} UHF reference did not converge");
    let o = surface.options(mol, &hf)?;
    crate::advanced::records::scf(hf.total_energy, hf.iterations, None);
    crate::advanced::records::correlation(o.frozen_alpha_occupied_orbitals, surface.aux.as_deref());
    energy_ledger::record("UHF", hf.total_energy);
    print_frozen_core(method, o.frozen_alpha_occupied_orbitals, surface.core);
    if cli.gradient {
        let g = surface.gradient(mol, &hf, &o)?;
        energy_ledger::record(method, g.energy.total);
        println!("{method} total energy {:>20.12} Hartree", g.energy.total);
        print_atomic_gradient(
            &format!("Analytical {method} nuclear gradient"),
            &g.gradient,
        );
        return Ok(());
    }
    let hessian = cli.hessian || cli.freq;
    let analytic = hessian && use_analytical_hf_hessian(mol, cli, &surface.hf);
    let response = if analytic {
        Some(match &surface.aux {
            Some(aux) => unrestricted_ri_mp2_hessian(mol, &hf, &surface.hf, &o, aux)?,
            None => unrestricted_mp2_hessian(mol, &hf, &surface.hf, &o)?,
        })
    } else {
        None
    };
    let total = if let Some(h) = &response {
        println!(
            "  {method} opposite-spin correlation {:>20.12} Hartree",
            h.energy.opposite_spin
        );
        println!(
            "  {method} same-spin correlation     {:>20.12} Hartree",
            h.energy.same_spin
        );
        println!(
            "  {method} total energy              {:>20.12} Hartree",
            h.energy.total
        );
        h.energy.total
    } else if let Some(aux) = &surface.aux {
        unrestricted_ri_mp2(mol, &hf, &o, aux)?.ump2.total_energy
    } else {
        // The determinant fit must not be used as the conventional
        // UMP2 interaction. Preflight the packed tensor, then give UMP2
        // the total limit as it counts that tensor in its resident bytes.
        use behemoth::hamiltonian::hartree_fock::{
            conventional_eris_after_rijk, HartreeFockTwoElectronMode,
        };
        let eris = match surface.hf.two_electron_mode {
            HartreeFockTwoElectronMode::Rijk(_) => {
                conventional_eris_after_rijk(mol, &surface.hf, hf.overlap.nrows())?.0
            }
            HartreeFockTwoElectronMode::Exact => build_packed_eris_for_reference(mol, &surface.hf),
        };
        unrestricted_mp2(&hf, &eris, &o)?.total_energy
    };
    energy_ledger::record(method, total);
    print_dipole_moment(
        mol,
        surface.hf.basis_representation,
        &hf.alpha_density,
        &hf.beta_density,
    )?;
    print_ts_dispersion(
        mol,
        surface.hf.basis_representation,
        &hf.alpha_density,
        &hf.beta_density,
    )?;
    let reference = hf.to_orbital_reference(mol)?;
    run_reference_population_and_localization(mol, cli, &reference)?;
    if let Some(h) = response {
        return report(mol, cli, method, total, h);
    }
    if hessian {
        surface.hf.verbosity = 0;
        run_numerical_hessian_and_frequencies(
            mol,
            cli,
            total,
            |m| Ok(surface.displaced(&mut m.clone())?.gradient),
            |m| {
                let mut m = m.clone();
                let g = surface.displaced(&mut m)?;
                Ok(ab_initio_dipole_moment(
                    &mut m,
                    surface.hf.basis_representation,
                    &g.relaxed_density[0],
                    &g.relaxed_density[1],
                )?
                .mu_total)
            },
        )?;
    }
    Ok(())
}
