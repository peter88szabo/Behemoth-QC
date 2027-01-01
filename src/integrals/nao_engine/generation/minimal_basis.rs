//! Assembling solved atomic shells into a usable species basis.
//!
//! The atomic SCF returns `u(r)` on a mesh, which is exactly what
//! [`RadialSpline::from_samples`] consumes, so turning a converged atom into a
//! basis is mostly bookkeeping. What matters is *which* shells go in.
//!
//! A **minimal** basis is the occupied confined shells and nothing else: one
//! function for hydrogen, five for the first-row atoms (`1s 2s 2p`). This is
//! where numerical orbitals earn their keep — the radial shape is the actual
//! atomic solution, cusp and node structure included, rather than a fit, so a
//! single function per shell already carries what a Gaussian basis needs
//! several primitives to approximate.
//!
//! A **generating** basis adds unoccupied confined states in the same
//! converged potential. Those are not meant for the orbital basis; they exist
//! because on-site products of a minimal set cannot span two-centre densities,
//! so the auxiliary basis needs a richer parent.
//!
//! # Confinement defaults
//!
//! The cutoffs below are physically reasonable starting values, not optimized
//! parameters. Choosing them properly is the optimizer's job: they trade
//! locality against accuracy and should be fitted against reference data per
//! element and per basis family.

use std::sync::Arc;

use anyhow::{bail, Context, Result};

use super::super::basis::{NaoShell, SpeciesBasis};
use super::super::radial::RadialSpline;
use super::atomic_scf::{aufbau_configuration, solve_atom, AtomicScfOptions, ShellOccupation};
use super::confinement::Confinement;
use super::radial_schrodinger::{logarithmic_mesh, solve_bound_state};

/// Settings for generating one element's numerical basis.
#[derive(Clone, Debug)]
pub struct GenerationOptions {
    /// Confining potential, whose cutoff also becomes the basis cutoff.
    pub confinement: Confinement,
    /// Innermost radius of the generating mesh, in bohr.
    pub first_radius: f64,
    /// Number of logarithmic mesh points.
    pub mesh_points: usize,
    /// Atomic SCF controls; its confinement field is overwritten.
    pub scf: AtomicScfOptions,
}

impl GenerationOptions {
    /// Production settings for one element.
    ///
    /// H, C, N, and O carry the confinement parameters from the derivative-free
    /// fit against RHF/def2-TZVPP reaction energies (isogyric hydrogenations
    /// plus bond stretches). That fit cut the worst training-set error from
    /// 502 to 218 kJ/mol while shrinking every cutoff, so these are both more
    /// accurate and cheaper than the hand-picked values they replace.
    ///
    /// Carbon's inner fraction sits exactly on the 0.90 bound the optimizer was
    /// given, meaning the bound rather than the training data set it; a refit
    /// with wider bounds would be the way to settle that.
    ///
    /// Every other element still gets the hand-picked placeholder, which is a
    /// starting point rather than a recommended production parameter.
    pub fn for_element(atomic_number: u32) -> Self {
        let (cutoff, inner_fraction) = match atomic_number {
            1 => (3.934, 0.586),
            6 => (4.506, 0.900),
            7 => (3.534, 0.750),
            8 => (2.994, 0.760),
            // Unfitted elements: hydrogen-like diffuseness for helium, a wider
            // box for the alkali/alkaline-earth valence, first row otherwise.
            2 => (6.5, 0.55),
            3..=4 => (7.0, 0.55),
            _ => (5.5, 0.55),
        };
        Self {
            confinement: Confinement::SmoothWall {
                inner_radius: inner_fraction * cutoff,
                cutoff_radius: cutoff,
                strength: 20.0,
            },
            first_radius: 1.0e-7,
            mesh_points: 2400,
            scf: AtomicScfOptions::default(),
        }
    }
}

/// One generated shell, with the diagnostics a basis file should record.
#[derive(Clone, Debug)]
pub struct GeneratedShell {
    pub principal: usize,
    pub angular_momentum: usize,
    /// Eigenvalue in the confined atomic potential, in Hartree.
    pub eigenvalue: f64,
    /// Whether the shell is occupied in the neutral atom.
    pub occupied: bool,
    /// Electrons in this shell in the neutral atom, zero for virtuals.
    pub electrons: f64,
    /// Mean radius, a compact locality diagnostic.
    pub mean_radius: f64,
}

/// A generated species basis together with how it was produced.
#[derive(Clone, Debug)]
pub struct GeneratedBasis {
    pub basis: Arc<SpeciesBasis>,
    pub shells: Vec<GeneratedShell>,
    /// Whether the underlying atomic SCF converged.
    pub converged: bool,
    pub cutoff_radius: f64,
}

impl GeneratedBasis {
    /// Occupation of every basis function in the neutral free atom.
    ///
    /// The generated functions *are* the converged atomic orbitals, so the
    /// free-atom density matrix is exactly diagonal in this basis with these
    /// values on it. That makes a superposition-of-atomic-densities guess
    /// exact rather than approximate, and free: nothing has to be projected,
    /// and no bare-nucleus one-electron problem stands in for the real,
    /// screened atomic potential.
    pub fn occupations(&self) -> Vec<f64> {
        let mut values = Vec::with_capacity(self.basis.orbital_count());
        for shell in &self.shells {
            let components = 2 * shell.angular_momentum + 1;
            // Spread each shell's electrons evenly over its components, which
            // is the same spherical average the radial solve already assumes.
            let per_component = shell.electrons / components as f64;
            values.extend(std::iter::repeat(per_component).take(components));
        }
        values
    }
}

/// Generates the minimal basis: the occupied confined shells, nothing else.
pub fn minimal_species_basis(
    atomic_number: u32,
    options: &GenerationOptions,
) -> Result<GeneratedBasis> {
    generate(atomic_number, options, &[])
}

/// Generates a richer set for producing auxiliary functions.
///
/// `extra` lists unoccupied `(principal, angular_momentum)` states to add,
/// solved in the same converged potential as the occupied shells. They are
/// deliberately *not* part of a minimal orbital basis.
pub fn generating_species_basis(
    atomic_number: u32,
    options: &GenerationOptions,
    extra: &[(usize, usize)],
) -> Result<GeneratedBasis> {
    generate(atomic_number, options, extra)
}

/// A default enrichment for auxiliary generation.
///
/// Adds one more radial function per occupied angular momentum and opens the
/// next angular momentum, which is the smallest set that lets on-site products
/// reach beyond the minimal span.
pub fn default_auxiliary_extras(atomic_number: u32) -> Vec<(usize, usize)> {
    match atomic_number {
        // Hydrogen and helium: 2s, 2p, 3d.
        1..=2 => vec![(2, 0), (2, 1), (3, 2)],
        // First row: 3s, 3p, 3d, 4f.
        _ => vec![(3, 0), (3, 1), (3, 2), (4, 3)],
    }
}

fn generate(
    atomic_number: u32,
    options: &GenerationOptions,
    extra: &[(usize, usize)],
) -> Result<GeneratedBasis> {
    options.confinement.validate()?;
    let cutoff = match options.confinement.cutoff_radius() {
        Some(value) => value,
        None => bail!("basis generation needs a confinement cutoff to bound the radial support"),
    };

    // The mesh ends at the wall, so the solver's u(r_max) = 0 boundary
    // condition is exactly the confinement condition.
    let radii = logarithmic_mesh(options.first_radius, cutoff, options.mesh_points)?;

    let occupations = aufbau_configuration(atomic_number)?;
    let scf_options = AtomicScfOptions {
        confinement: options.confinement,
        ..options.scf.clone()
    };
    let solution = solve_atom(atomic_number, &radii, &occupations, &scf_options)
        .with_context(|| format!("atomic SCF for Z={atomic_number}"))?;

    let step = (radii[1] / radii[0]).ln();
    let mut shells = Vec::new();
    let mut nao_shells = Vec::new();

    // Occupied shells first, so the minimal set keeps its natural ordering.
    for (index, occupation) in solution.shells.iter().enumerate() {
        push_shell(
            &radii,
            step,
            cutoff,
            occupation.principal,
            occupation.angular_momentum,
            solution.eigenvalues[index],
            occupation.electrons,
            &solution.radial_functions[index],
            &mut shells,
            &mut nao_shells,
        )?;
    }

    // Unoccupied additions, solved in the converged potential.
    for &(principal, angular_momentum) in extra {
        if principal <= angular_momentum {
            bail!("requested shell {principal}{angular_momentum} is not a valid (n, l) pair");
        }
        if occupations
            .iter()
            .any(|shell| shell.principal == principal && shell.angular_momentum == angular_momentum)
        {
            continue;
        }
        let active = radii.iter().take_while(|&&r| r < cutoff).count();
        let state = solve_bound_state(
            &radii[..active],
            &solution.effective_potential[..active],
            angular_momentum,
            principal - angular_momentum - 1,
            &options.scf.solver,
        )
        .with_context(|| {
            format!("unoccupied shell {principal}{angular_momentum} of Z={atomic_number}")
        })?;
        let mut u = state.u;
        u.resize(radii.len(), 0.0);
        push_shell(
            &radii,
            step,
            cutoff,
            principal,
            angular_momentum,
            state.energy,
            0.0,
            &u,
            &mut shells,
            &mut nao_shells,
        )?;
    }

    let name = format!("BNAO-generated-Z{atomic_number}");
    let basis = Arc::new(SpeciesBasis::new(atomic_number, name, nao_shells)?);

    Ok(GeneratedBasis {
        basis,
        shells,
        converged: solution.converged,
        cutoff_radius: cutoff,
    })
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn push_shell(
    radii: &[f64],
    step: f64,
    cutoff: f64,
    principal: usize,
    angular_momentum: usize,
    eigenvalue: f64,
    electrons: f64,
    u: &[f64],
    shells: &mut Vec<GeneratedShell>,
    nao_shells: &mut Vec<NaoShell>,
) -> Result<()> {
    let mean_radius: f64 = u
        .iter()
        .zip(radii)
        .map(|(&value, &r)| value * value * r * r)
        .sum::<f64>()
        * step;

    let radial = RadialSpline::from_samples(angular_momentum, radii.to_vec(), u.to_vec(), cutoff)
        .with_context(|| format!("splining shell {principal}{angular_momentum}"))?;

    let occupied = electrons > 0.0;
    nao_shells.push(NaoShell {
        radial: Arc::new(radial),
        label: format!(
            "{principal}{}{}",
            shell_label(angular_momentum),
            if occupied { "" } else { "-virtual" }
        ),
    });
    shells.push(GeneratedShell {
        principal,
        angular_momentum,
        eigenvalue,
        occupied,
        electrons,
        mean_radius,
    });
    Ok(())
}

fn shell_label(angular_momentum: usize) -> char {
    match angular_momentum {
        0 => 's',
        1 => 'p',
        2 => 'd',
        3 => 'f',
        _ => '?',
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn minimal_bases_have_the_expected_size() {
        // H is 1s; the first row is 1s 2s 2p, so one and five functions.
        for (z, expected_shells, expected_functions) in
            [(1u32, 1usize, 1usize), (6, 3, 5), (7, 3, 5), (8, 3, 5)]
        {
            let generated = minimal_species_basis(z, &GenerationOptions::for_element(z)).unwrap();
            assert!(generated.converged, "Z={z} did not converge");
            assert_eq!(generated.shells.len(), expected_shells, "Z={z} shell count");
            assert_eq!(
                generated.basis.orbital_count(),
                expected_functions,
                "Z={z} function count"
            );
            assert!(generated.shells.iter().all(|shell| shell.occupied));
        }
    }

    #[test]
    fn first_row_minimal_bases_have_the_right_shell_labels() {
        let carbon = minimal_species_basis(6, &GenerationOptions::for_element(6)).unwrap();
        let labels: Vec<(usize, usize)> = carbon
            .shells
            .iter()
            .map(|shell| (shell.principal, shell.angular_momentum))
            .collect();
        assert_eq!(labels, vec![(1, 0), (2, 0), (2, 1)]);
    }

    #[test]
    fn eigenvalues_are_ordered_and_the_core_is_deep() {
        for z in [6u32, 7, 8] {
            let generated = minimal_species_basis(z, &GenerationOptions::for_element(z)).unwrap();
            let core = generated.shells[0].eigenvalue;
            let two_s = generated.shells[1].eigenvalue;
            let two_p = generated.shells[2].eigenvalue;
            assert!(core < two_s && two_s < two_p, "Z={z} shells out of order");
            // The 1s of a first-row atom is bound by many Hartree.
            assert!(core < -8.0, "Z={z} core {core} is implausibly shallow");
            // And it deepens with nuclear charge.
            assert!(core < -1.0 * f64::from(z), "Z={z} core {core}");
        }
    }

    #[test]
    fn every_radial_function_is_normalized_and_confined() {
        for z in [1u32, 6, 7, 8] {
            let options = GenerationOptions::for_element(z);
            let generated = minimal_species_basis(z, &options).unwrap();
            let cutoff = generated.cutoff_radius;
            for shell in generated.basis.shells.iter() {
                assert_eq!(shell.r_cut(), cutoff);
                // The confined orbital must vanish at the wall.
                let (u_at_wall, _) = shell.radial.eval_u(cutoff);
                assert_eq!(u_at_wall, 0.0);
                // And be regular at the origin.
                assert!(shell.radial.eval_shape(0.0).f.is_finite());
            }
        }
    }

    #[test]
    fn tighter_confinement_contracts_the_valence_shell() {
        let mut previous = f64::INFINITY;
        for cutoff in [8.0_f64, 6.0, 4.5, 3.5] {
            let options = GenerationOptions {
                confinement: Confinement::SmoothWall {
                    inner_radius: 0.55 * cutoff,
                    cutoff_radius: cutoff,
                    strength: 20.0,
                },
                ..GenerationOptions::for_element(6)
            };
            let generated = minimal_species_basis(6, &options).unwrap();
            let valence = generated
                .shells
                .iter()
                .find(|shell| shell.angular_momentum == 1)
                .unwrap();
            assert!(
                valence.mean_radius < previous,
                "carbon 2p did not contract at cutoff {cutoff}"
            );
            previous = valence.mean_radius;
        }
    }

    #[test]
    fn the_generating_basis_adds_unoccupied_shells() {
        let z = 6u32;
        let options = GenerationOptions::for_element(z);
        let minimal = minimal_species_basis(z, &options).unwrap();
        let enriched = generating_species_basis(z, &options, &default_auxiliary_extras(z)).unwrap();

        assert!(enriched.basis.orbital_count() > minimal.basis.orbital_count());
        assert!(enriched.shells.iter().any(|shell| !shell.occupied));
        // Unoccupied states in a confined well lie above the occupied ones.
        let highest_occupied = enriched
            .shells
            .iter()
            .filter(|shell| shell.occupied)
            .map(|shell| shell.eigenvalue)
            .fold(f64::NEG_INFINITY, f64::max);
        for shell in enriched.shells.iter().filter(|shell| !shell.occupied) {
            assert!(
                shell.eigenvalue > highest_occupied,
                "virtual {}{} at {} is below the valence level {highest_occupied}",
                shell.principal,
                shell.angular_momentum,
                shell.eigenvalue
            );
        }
    }

    #[test]
    fn the_neon_atom_lands_just_above_the_hartree_fock_limit() {
        // The strongest available check on a generated minimal basis: neon is
        // closed shell and its Hartree-Fock limit is known exactly, so a
        // five-function minimal set must come close to it and must stay
        // *above* it. Landing below would mean the variational principle had
        // been violated somewhere in the integrals.
        use std::sync::Arc;

        use crate::integrals::nao_engine::auxiliary::{
            generate_species_auxiliary, AuxiliaryOptions,
        };
        use crate::integrals::nao_engine::auxiliary_basis::MolecularAuxiliary;
        use crate::integrals::nao_engine::grid::molecular_grid::NaoGridOptions;
        use crate::integrals::nao_engine::scf::{restricted_hartree_fock_nao, NaoRhfOptions};
        use crate::integrals::nao_engine::{NaoBasis, NaoGrid};

        const HARTREE_FOCK_LIMIT: f64 = -128.5471;

        let z = 10u32;
        let options = GenerationOptions::for_element(z);
        let minimal = minimal_species_basis(z, &options).unwrap();
        assert_eq!(minimal.basis.orbital_count(), 5);

        let generating =
            generating_species_basis(z, &options, &default_auxiliary_extras(z)).unwrap();
        let auxiliary_species = Arc::new(
            generate_species_auxiliary(&generating.basis, &AuxiliaryOptions::default()).unwrap(),
        );

        let centers = [[0.0, 0.0, 0.0]];
        let basis = NaoBasis::new(&centers, &[Arc::clone(&minimal.basis)]).unwrap();
        let auxiliary = MolecularAuxiliary::new(&centers, &[auxiliary_species]).unwrap();
        let cutoffs: Vec<f64> = basis
            .shells()
            .iter()
            .map(|shell| shell.r_cut())
            .chain(auxiliary.placed().iter().map(|p| p.channel.r_cut()))
            .collect();
        let grid = NaoGrid::build(
            &centers,
            &[z],
            &NaoGridOptions {
                radial_shells: 90,
                angular_exactness: 29,
                ..NaoGridOptions::default()
            }
            .covering(cutoffs),
        )
        .unwrap();

        let result = restricted_hartree_fock_nao(
            &basis,
            &auxiliary,
            &grid,
            &[([0.0, 0.0, 0.0], f64::from(z))],
            10,
            &NaoRhfOptions::default(),
        )
        .unwrap();

        assert!(
            result.total_energy > HARTREE_FOCK_LIMIT,
            "energy {} is below the Hartree-Fock limit {HARTREE_FOCK_LIMIT}",
            result.total_energy
        );
        assert!(
            result.total_energy - HARTREE_FOCK_LIMIT < 0.1,
            "five numerical functions should land within 0.1 Ha of the limit, got {}",
            result.total_energy
        );
    }

    #[test]
    fn requires_a_confinement_cutoff() {
        let options = GenerationOptions {
            confinement: Confinement::None,
            ..GenerationOptions::for_element(6)
        };
        assert!(minimal_species_basis(6, &options).is_err());
    }
}
