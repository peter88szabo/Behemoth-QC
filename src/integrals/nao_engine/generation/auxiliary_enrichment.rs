//! OBS+ auxiliary generators: append independently solved, confined,
//! nodeless hydrogenic shells without changing any molecular orbital.
//!
//! The on-site product/Coulomb compression stage removes redundancy, so no
//! orbital-basis reorthogonalization or second atomic SCF is needed here.
//! Method: Ihrig et al., NJP 17, 093020 (2015), sections 2.3 and 3.
use super::super::{
    basis::{NaoShell, SpeciesBasis},
    radial::RadialSpline,
};
use super::{logarithmic_mesh, solve_bound_state, GenerationOptions};
use anyhow::{ensure, Context, Result};
use std::sync::Arc;

pub fn enriched_auxiliary_generator(
    orbital: &SpeciesBasis,
    options: &GenerationOptions,
    angular_momenta: &[usize],
    effective_charge: f64,
) -> Result<SpeciesBasis> {
    ensure!(
        effective_charge.is_finite() && effective_charge > 0.0,
        "auxiliary-only effective charge must be finite and positive"
    );
    options.confinement.validate()?;
    let cutoff = options
        .confinement
        .cutoff_radius()
        .context("OBS+ requires finite support")?;
    let radii = logarithmic_mesh(options.first_radius, cutoff, options.mesh_points)?;
    let active = radii.iter().take_while(|&&r| r < cutoff).count();
    let potential: Vec<_> = radii[..active]
        .iter()
        .map(|&r| -effective_charge / r + options.confinement.value(r))
        .collect();
    let mut shells = orbital.shells.clone();
    for &l in angular_momenta {
        ensure!(
            l <= super::super::conventions::MAX_ANGULAR_MOMENTUM,
            "OBS+ angular momentum exceeds supported range"
        );
        let state = solve_bound_state(&radii[..active], &potential, l, 0, &options.scf.solver)?;
        let mut u = state.u;
        u.resize(radii.len(), 0.0);
        shells.push(NaoShell {
            radial: Arc::new(RadialSpline::from_samples(l, radii.clone(), u, cutoff)?),
            label: format!("auxiliary-only-nodeless-l{l}"),
        });
    }
    SpeciesBasis::new(orbital.element_z, format!("{}-OBS+", orbital.name), shells)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn auxiliary_enrichment_preserves_original_orbitals() {
        let options = GenerationOptions::for_element(1);
        let generated = super::super::minimal_species_basis(1, &options).unwrap();
        let extra = enriched_auxiliary_generator(&generated.basis, &options, &[3, 4], 1.0).unwrap();
        assert_eq!(generated.basis.orbital_count(), 1);
        assert_eq!(extra.shells.len(), generated.basis.shells.len() + 2);
        assert!(Arc::ptr_eq(
            &extra.shells[0].radial,
            &generated.basis.shells[0].radial
        ));
        for shell in &extra.shells[1..] {
            assert_eq!(shell.radial.eval_u(shell.r_cut()).0, 0.0);
        }
    }
}
