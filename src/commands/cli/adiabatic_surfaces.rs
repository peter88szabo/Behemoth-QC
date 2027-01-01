//! Matched ground and excited analytical surfaces for electronic gaps.

use super::super::{
    cc2, eom, gw_geometry,
    optimization::{self, AoEvaluator, StateEvaluator},
    Cli, MethodChoice,
};
use anyhow::{bail, Result};

/// Resolve the excited surface first. This catches unsupported gradient
/// combinations before paying for the ground-state optimization. TDDFT
/// already returns a complete energy. The other raw adapters need the
/// same state-independent geometric corrections as the ordinary Opt path.
pub(super) fn excited(cli: &Cli) -> Result<(String, StateEvaluator)> {
    let (label, mut raw) = match cli.method {
        MethodChoice::Cc2 | MethodChoice::RiCc2 | MethodChoice::Adc2 { .. } => {
            cc2::state_evaluator(cli)?
        }
        MethodChoice::EomCcsd | MethodChoice::RiEomCcsd | MethodChoice::EomCcsdStar => eom::state_evaluator(cli)?,
        _ if cli.gw.bse => gw_geometry::state_evaluator(cli)?,
        #[cfg(feature = "libxc")]
        _ if cli.exact_response.enabled => {
            return super::super::excited_state_derivatives::state_evaluator(cli, "Adiabatic")
        }
        _ => bail!(
            "Adiabatic requires a supported neutral state gradient. TDDFT needs the libxc feature"
        ),
    };
    let settings = cli.clone();
    Ok((
        label,
        Box::new(move |mol| {
            let mut p = raw(mol)?;
            (p.energy, p.gradient) =
                optimization::finish_geometry_point(&settings, mol, p.energy, p.gradient)?;
            Ok(p)
        }),
    ))
}

/// Select the reference used in E_I = E_0 + Omega_I. Do not relax RHF in
/// place of a correlated ground state. EOM-CCSD* adds a state-specific
/// triples shift to the excitation but retains the CCSD ground state.
pub(super) fn ground(cli: &Cli) -> Result<AoEvaluator> {
    let mut c = cli.clone();
    c.adiabatic = None;
    match c.method {
        MethodChoice::EomCcsd | MethodChoice::RiEomCcsd | MethodChoice::EomCcsdStar => {
            // The uncorrected ground reference of EOM-CCSD* is CCSD.
            // Retain the fitted interaction on *both* RI-EOM surfaces.
            if c.method == MethodChoice::EomCcsdStar {
                c.method = MethodChoice::EomCcsd;
            }
            c.eom.root = Some(0);
            c.eom.roots = None;
            c.eom.spin = None;
        }
        MethodChoice::Adc2 { .. } | MethodChoice::Cc2 | MethodChoice::RiCc2 => {
            let controls = if matches!(c.method, MethodChoice::Adc2 { .. }) {
                &mut c.adc2
            } else {
                &mut c.cc2
            };
            controls.root = Some(0);
            controls.roots = None;
            controls.spin = None;
        }
        _ if c.gw.bse => return gw_geometry::adiabatic_ground(&c),
        #[cfg(feature = "libxc")]
        _ if c.exact_response.enabled => return kohn_sham_ground(c),
        _ => bail!("no matching analytical ground surface for Adiabatic"),
    }
    Ok(optimization::build_ao_evaluator(&c, "Adiabatic ground relaxation")?.1)
}

/// Use the response driver's LibXC specification and integral settings
/// even for functionals with an alternative ground-state implementation.
/// At equilibrium in a continuum the reference is G_0 = E_in_field - V.q/2.
/// Rebuild the cavity at each geometry, verify the self-consistent field,
/// and add its explicit derivative once to the fixed-field nuclear gradient.
/// Never retain trial cavity charges on the optimizer's molecule.
#[cfg(feature = "libxc")]
fn kohn_sham_ground(cli: Cli) -> Result<AoEvaluator> {
    use anyhow::ensure;
    use behemoth::solvation::{
        restricted_in_continuum, unrestricted_in_continuum, ContinuumSolvation,
    };

    let options = optimization::dft_options_for_cli(&cli);
    let specification = optimization::libxc_specification(&cli)?;
    let unrestricted = cli.method == MethodChoice::Uks;
    let solvent = cli
        .solvation
        .enabled
        .then(|| cli.solvation.options())
        .transpose()?;
    Ok(Box::new(move |mol| {
        let mut trial = solvent.as_ref().map(|_| mol.clone());
        let target = trial.as_mut().unwrap_or(mol);
        let basis = options.basis_representation;
        let environment = if let Some(model) = &solvent {
            let medium = ContinuumSolvation::new(target, model.clone())?;
            let state = if unrestricted {
                unrestricted_in_continuum(
                    target,
                    &medium,
                    basis,
                    model.epsilon,
                    model.scaling,
                    |m| m.density_functional_unrestricted_libxc(&options, &specification),
                )?
                .continuum
            } else {
                restricted_in_continuum(
                    target,
                    &medium,
                    basis,
                    model.epsilon,
                    model.scaling,
                    |m| m.density_functional_closed_shell_libxc(&options, &specification),
                )?
                .continuum
            };
            ensure!(
                state.converged,
                "Adiabatic ground reaction field failed to converge"
            );
            Some((medium, state))
        } else {
            None
        };
        let (mut energy, mut gradient, density) = if unrestricted {
            let g =
                target.density_functional_unrestricted_libxc_gradient(&options, &specification)?;
            ensure!(
                g.uks.converged,
                "Adiabatic UKS reference failed to converge"
            );
            (g.uks.total_energy, g.gradient, g.uks.density)
        } else {
            let g =
                target.density_functional_closed_shell_libxc_gradient(&options, &specification)?;
            ensure!(
                g.rks.converged,
                "Adiabatic RKS reference failed to converge"
            );
            (g.rks.total_energy, g.gradient, g.rks.density)
        };
        if let Some((medium, state)) = environment {
            medium.check_field_energy(&state, energy)?;
            let cavity = medium.gradient(target, basis, &density, &state.charges)?;
            ensure!(
                cavity.len() == gradient.len(),
                "Adiabatic solvent gradient size mismatch"
            );
            for (g, contribution) in gradient.iter_mut().zip(cavity) {
                for axis in 0..3 {
                    g[axis] += contribution[axis];
                }
            }
            energy = state.free_energy;
        }
        optimization::finish_geometry_point(&cli, mol, energy, gradient)
    }))
}
