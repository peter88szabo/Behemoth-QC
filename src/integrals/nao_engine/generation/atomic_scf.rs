//! Spherically averaged atomic Kohn-Sham SCF.
//!
//! This produces `v_atom(r)`, the self-consistent one-electron effective
//! potential whose eigenfunctions become the NAO basis:
//!
//! ```text
//! v_atom(r) = -Z/r + v_H[n](r) + v_xc[n](r)  (+ v_conf(r))
//! n(r)      = sum_{nl} N_nl |u_nl(r)|² / (4 pi r²)
//! ```
//!
//! # Why this is solved here rather than imported
//!
//! For a spherically symmetric atom the angular part is exactly `Y_00`, so the
//! radial mesh is the *only* discretization: a converged log-mesh solve is the
//! complete-basis-set limit. A Gaussian-basis atomic calculation, however
//! large, still has the wrong nuclear cusp and the wrong exponential tail, so
//! importing `v_atom` from one would be strictly less accurate. The marginal
//! cost is small because both of the expensive ingredients already exist: the
//! radial Poisson solve supplies `v_H`, the pointwise LDA kernels supply
//! `v_xc`, and the radial eigensolver is needed for basis generation whether
//! or not the potential came from outside.
//!
//! # Scope
//!
//! Restricted (spin-unpolarized) LDA on the spherically averaged density, with
//! Aufbau occupations. That is the standard basis-generation setting: the
//! resulting radial functions are a *basis*, and the fine details of the
//! atomic spin state do not survive into a molecular calculation. Spin
//! polarization and fractional occupations would be additions, not rewrites.

use anyhow::{bail, Context, Result};

use crate::correlation::dft::functionals::{LdaFunctional, Svwn5};

use super::super::poisson::RadialCoulomb;
use super::confinement::Confinement;
use super::radial_schrodinger::{solve_bound_state, SolverOptions};
use rayon::prelude::*;

/// One occupied atomic shell.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ShellOccupation {
    pub principal: usize,
    pub angular_momentum: usize,
    /// Electrons in the shell, at most `2(2l+1)`.
    pub electrons: f64,
}

impl ShellOccupation {
    #[inline]
    pub fn radial_nodes(&self) -> usize {
        self.principal - self.angular_momentum - 1
    }
}

/// Aufbau filling order, sufficient for the light elements this targets.
const AUFBAU_ORDER: [(usize, usize); 15] = [
    (1, 0),
    (2, 0),
    (2, 1),
    (3, 0),
    (3, 1),
    (4, 0),
    (3, 2),
    (4, 1),
    (5, 0),
    (4, 2),
    (5, 1),
    (6, 0),
    (4, 3),
    (5, 2),
    (6, 1),
];

/// Ground-state configuration of a neutral atom by the Aufbau principle.
///
/// Exact for H-Ar. From the first transition series onward the true ground
/// states have well known Aufbau exceptions (Cr, Cu and others), which this
/// does not model; it is refused above argon rather than returning a
/// configuration that is quietly wrong.
pub fn aufbau_configuration(atomic_number: u32) -> Result<Vec<ShellOccupation>> {
    if atomic_number == 0 {
        bail!("atomic number must be positive");
    }
    if atomic_number > 18 {
        bail!(
            "Aufbau configurations are only trusted through argon; Z={atomic_number} needs an \
             explicit configuration because of the transition-metal exceptions"
        );
    }
    let mut remaining = f64::from(atomic_number);
    let mut shells = Vec::new();
    for (principal, angular_momentum) in AUFBAU_ORDER {
        if remaining <= 0.0 {
            break;
        }
        let capacity = 2.0 * (2 * angular_momentum + 1) as f64;
        let electrons = remaining.min(capacity);
        shells.push(ShellOccupation {
            principal,
            angular_momentum,
            electrons,
        });
        remaining -= electrons;
    }
    if remaining > 0.0 {
        bail!("could not place {remaining} electrons for Z={atomic_number}");
    }
    Ok(shells)
}

/// Settings for the atomic SCF.
#[derive(Clone, Debug)]
pub struct AtomicScfOptions {
    pub confinement: Confinement,
    /// Solve independent occupied shells in the caller's Rayon pool. Opt-in;
    /// density mixing and the ordered density reduction remain unchanged.
    pub parallel_shells: bool,
    /// Fraction of the previous density retained each cycle.
    pub density_mixing: f64,
    pub max_iterations: usize,
    /// Convergence on the integrated absolute density change, in electrons.
    pub density_tolerance: f64,
    pub solver: SolverOptions,
}

impl Default for AtomicScfOptions {
    fn default() -> Self {
        Self {
            confinement: Confinement::None,
            parallel_shells: false,
            density_mixing: 0.7,
            max_iterations: 200,
            density_tolerance: 1.0e-8,
            solver: SolverOptions::default(),
        }
    }
}

/// A converged spherical atom.
#[derive(Clone, Debug)]
pub struct AtomicSolution {
    pub atomic_number: u32,
    pub radii: Vec<f64>,
    /// Self-consistent effective potential, confinement included.
    pub effective_potential: Vec<f64>,
    /// Spherically averaged electron density `n(r)`.
    pub density: Vec<f64>,
    /// Converged shells, in the order they were filled.
    pub shells: Vec<ShellOccupation>,
    /// Eigenvalue of each shell, aligned with `shells`.
    pub eigenvalues: Vec<f64>,
    /// Reduced radial function of each shell, aligned with `shells`.
    pub radial_functions: Vec<Vec<f64>>,
    pub iterations: usize,
    pub converged: bool,
}

impl AtomicSolution {
    /// The reduced radial function of one shell, if present.
    pub fn shell(&self, principal: usize, angular_momentum: usize) -> Option<&[f64]> {
        self.shells
            .iter()
            .position(|shell| {
                shell.principal == principal && shell.angular_momentum == angular_momentum
            })
            .map(|index| self.radial_functions[index].as_slice())
    }
}

/// Runs the spherically averaged atomic Kohn-Sham SCF.
pub fn solve_atom(
    atomic_number: u32,
    radii: &[f64],
    shells: &[ShellOccupation],
    options: &AtomicScfOptions,
) -> Result<AtomicSolution> {
    if shells.is_empty() {
        bail!("an atomic SCF needs at least one occupied shell");
    }
    options.confinement.validate()?;
    if !(0.0..1.0).contains(&options.density_mixing) {
        bail!("density mixing must lie in [0, 1)");
    }
    let count = radii.len();
    if count < 16 {
        bail!("the atomic mesh needs at least sixteen points");
    }
    let step = (radii[1] / radii[0]).ln();

    // A confining cutoff is a hard wall, and the solver already imposes
    // u(r_max) = 0 at the end of whatever mesh it is given. Solving on the
    // sub-mesh inside the cutoff therefore *is* the boundary condition, and it
    // avoids evaluating the divergent part of the wall at all. Keeping the
    // full mesh instead would put a huge `v` into `g = ... + 2 r² (v - eps)`,
    // and Numerov needs `h²|g|` of order one, not tens of thousands.
    let active = match options.confinement.cutoff_radius() {
        Some(cutoff) => radii.iter().take_while(|&&r| r < cutoff).count(),
        None => count,
    };
    if active < 16 {
        bail!(
            "the confinement cutoff leaves only {active} mesh points; extend the mesh inward or \
             widen the cutoff"
        );
    }

    let nuclear: Vec<f64> = radii
        .iter()
        .map(|&r| -f64::from(atomic_number) / r)
        .collect();
    let confining = options.confinement.sample(radii);
    let functional = Svwn5;

    // Start from the bare nucleus, which already has the right cusp and the
    // right shell structure; the Hartree and exchange-correlation terms then
    // relax it. A Thomas-Fermi guess converges no faster here.
    let mut density = vec![0.0; count];
    let mut effective_potential: Vec<f64> = nuclear
        .iter()
        .zip(&confining)
        .map(|(&v, &c)| v + c)
        .collect();

    let mut eigenvalues = vec![0.0; shells.len()];
    let mut radial_functions = vec![Vec::new(); shells.len()];
    let mut converged = false;
    let mut iterations = 0usize;

    while iterations < options.max_iterations {
        iterations += 1;

        let solve_shell = |shell: &ShellOccupation| -> Result<_> {
            let state = solve_bound_state(
                &radii[..active],
                &effective_potential[..active],
                shell.angular_momentum,
                shell.radial_nodes(),
                &options.solver,
            )
            .with_context(|| {
                format!(
                    "atomic shell {}{} of Z={atomic_number}",
                    shell.principal,
                    shell_label(shell.angular_momentum)
                )
            })?;
            // Zero-pad back onto the full mesh: the orbital is identically
            // zero beyond the wall.
            let mut u = state.u;
            u.resize(count, 0.0);
            Ok((state.energy, u))
        };
        if options.parallel_shells && shells.len() > 1 && rayon::current_num_threads() > 1 {
            // Every solve reads the same fixed potential and owns its Numerov
            // scratch. Indexed collection restores shell order before density
            // accumulation. Nested species/shell jobs share one Rayon pool.
            let states = shells
                .par_iter()
                .map(solve_shell)
                .collect::<Result<Vec<_>>>()?;
            for (index, (energy, u)) in states.into_iter().enumerate() {
                eigenvalues[index] = energy;
                radial_functions[index] = u;
            }
        } else {
            for (index, shell) in shells.iter().enumerate() {
                let (energy, u) = solve_shell(shell)?;
                eigenvalues[index] = energy;
                radial_functions[index] = u;
            }
        }

        // n(r) = sum_nl N_nl |u_nl|^2 / (4 pi r^2)
        let mut updated = vec![0.0; count];
        for (shell, u) in shells.iter().zip(&radial_functions) {
            for point in 0..count {
                let r = radii[point];
                updated[point] +=
                    shell.electrons * u[point] * u[point] / (4.0 * std::f64::consts::PI * r * r);
            }
        }

        // Integrated absolute change, in electrons, is a physical convergence
        // measure that does not depend on the mesh point count.
        let change: f64 = updated
            .iter()
            .zip(&density)
            .zip(radii)
            .map(|((&new, &old), &r)| (new - old).abs() * 4.0 * std::f64::consts::PI * r * r * r)
            .sum::<f64>()
            * step;

        for (target, &new) in density.iter_mut().zip(&updated) {
            *target = options.density_mixing * *target + (1.0 - options.density_mixing) * new;
        }

        effective_potential =
            build_effective_potential(radii, &density, &nuclear, &confining, &functional)?;

        if iterations > 1 && change < options.density_tolerance {
            converged = true;
            break;
        }
    }

    Ok(AtomicSolution {
        atomic_number,
        radii: radii.to_vec(),
        effective_potential,
        density,
        shells: shells.to_vec(),
        eigenvalues,
        radial_functions,
        iterations,
        converged,
    })
}

/// Assembles `-Z/r + v_H[n] + v_xc[n] + v_conf`.
fn build_effective_potential(
    radii: &[f64],
    density: &[f64],
    nuclear: &[f64],
    confining: &[f64],
    functional: &impl LdaFunctional,
) -> Result<Vec<f64>> {
    let hartree = hartree_potential(radii, density)?;
    Ok(radii
        .iter()
        .enumerate()
        .map(|(index, _)| {
            let n = density[index].max(0.0);
            // Spin-unpolarized: both channels carry half the density, and the
            // two potentials are then equal.
            let xc = functional.evaluate(0.5 * n, 0.5 * n);
            nuclear[index] + hartree[index] + xc.potential_alpha + confining[index]
        })
        .collect())
}

/// Classical Hartree potential of a spherically symmetric density.
///
/// Reuses the engine's radial Poisson solver. Writing the density as the
/// `L = 0` auxiliary form `P = xi(r)/r * Y_00` requires
/// `xi = r n(r) sqrt(4 pi)`, and the returned potential carries the matching
/// `Y_00`, which is divided back out here.
pub fn hartree_potential(radii: &[f64], density: &[f64]) -> Result<Vec<f64>> {
    let root_four_pi = (4.0 * std::f64::consts::PI).sqrt();
    let xi: Vec<f64> = radii
        .iter()
        .zip(density)
        .map(|(&r, &n)| r * n * root_four_pi)
        .collect();
    let solution = RadialCoulomb::solve(0, radii, &xi)?;
    Ok(radii
        .iter()
        .map(|&r| solution.potential(r) / root_four_pi)
        .collect())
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
    use super::super::radial_schrodinger::logarithmic_mesh;
    use super::*;

    #[test]
    fn aufbau_fills_the_light_elements_correctly() {
        let hydrogen = aufbau_configuration(1).unwrap();
        assert_eq!(hydrogen.len(), 1);
        assert_eq!(hydrogen[0].electrons, 1.0);

        let carbon = aufbau_configuration(6).unwrap();
        // 1s2 2s2 2p2
        assert_eq!(carbon.len(), 3);
        assert_eq!(carbon[2].angular_momentum, 1);
        assert_eq!(carbon[2].electrons, 2.0);
        assert_eq!(carbon.iter().map(|s| s.electrons).sum::<f64>(), 6.0);

        let argon = aufbau_configuration(18).unwrap();
        assert_eq!(argon.iter().map(|s| s.electrons).sum::<f64>(), 18.0);
        assert_eq!(argon.last().unwrap().angular_momentum, 1);
    }

    #[test]
    fn aufbau_refuses_the_transition_metals_rather_than_guessing() {
        assert!(aufbau_configuration(24).is_err());
        assert!(aufbau_configuration(0).is_err());
    }

    #[test]
    fn radial_nodes_follow_the_hydrogenic_label() {
        let shell = ShellOccupation {
            principal: 3,
            angular_momentum: 1,
            electrons: 2.0,
        };
        assert_eq!(shell.radial_nodes(), 1);
    }

    #[test]
    fn the_hartree_potential_of_a_one_electron_density_is_asymptotically_one_over_r() {
        let radii = logarithmic_mesh(1.0e-6, 40.0, 1600).unwrap();
        // Hydrogenic 1s density, normalized to one electron.
        let density: Vec<f64> = radii
            .iter()
            .map(|&r| (-2.0 * r).exp() / std::f64::consts::PI)
            .collect();
        let hartree = hartree_potential(&radii, &density).unwrap();
        for (index, &r) in radii.iter().enumerate() {
            if r < 15.0 {
                continue;
            }
            // Outside the charge the potential must be exactly 1/r.
            assert!(
                (hartree[index] - 1.0 / r).abs() < 1.0e-6 / r,
                "v_H({r}) = {} vs {}",
                hartree[index],
                1.0 / r
            );
        }
    }

    #[test]
    fn hydrogen_reproduces_its_exact_eigenvalue_when_the_functional_is_removed() {
        // A one-electron atom with no Hartree and no XC is exactly hydrogenic,
        // which isolates the SCF plumbing from the functional.
        let radii = logarithmic_mesh(1.0e-7, 60.0, 3000).unwrap();
        let shells = aufbau_configuration(1).unwrap();
        let potential: Vec<f64> = radii.iter().map(|&r| -1.0 / r).collect();
        let state = solve_bound_state(
            &radii,
            &potential,
            shells[0].angular_momentum,
            shells[0].radial_nodes(),
            &SolverOptions::default(),
        )
        .unwrap();
        assert!((state.energy + 0.5).abs() < 1.0e-7, "{}", state.energy);
    }

    #[test]
    fn the_helium_atom_converges_and_integrates_to_two_electrons() {
        let radii = logarithmic_mesh(1.0e-7, 40.0, 2400).unwrap();
        let shells = aufbau_configuration(2).unwrap();
        let solution = solve_atom(2, &radii, &shells, &AtomicScfOptions::default()).unwrap();
        assert!(solution.converged, "helium did not converge");

        let step = (radii[1] / radii[0]).ln();
        let electrons: f64 = solution
            .density
            .iter()
            .zip(&radii)
            .map(|(&n, &r)| n * 4.0 * std::f64::consts::PI * r * r * r)
            .sum::<f64>()
            * step;
        assert!(
            (electrons - 2.0).abs() < 1.0e-6,
            "density integrates to {electrons}"
        );
        // The 1s level must be far above the bare-nucleus -2 Ha once the other
        // electron screens it, and still bound.
        let eigenvalue = solution.eigenvalues[0];
        assert!(
            (-1.0..0.0).contains(&eigenvalue),
            "helium 1s eigenvalue {eigenvalue} is not a screened bound state"
        );
    }

    #[test]
    fn carbon_converges_with_the_expected_shell_structure() {
        let radii = logarithmic_mesh(1.0e-7, 40.0, 2400).unwrap();
        let shells = aufbau_configuration(6).unwrap();
        let solution = solve_atom(6, &radii, &shells, &AtomicScfOptions::default()).unwrap();
        assert!(solution.converged, "carbon did not converge");

        let step = (radii[1] / radii[0]).ln();
        let electrons: f64 = solution
            .density
            .iter()
            .zip(&radii)
            .map(|(&n, &r)| n * 4.0 * std::f64::consts::PI * r * r * r)
            .sum::<f64>()
            * step;
        assert!(
            (electrons - 6.0).abs() < 1.0e-5,
            "density gives {electrons}"
        );

        // Core below valence, and the 2s below the 2p.
        let core = solution.eigenvalues[0];
        let two_s = solution.eigenvalues[1];
        let two_p = solution.eigenvalues[2];
        assert!(core < two_s, "1s {core} is not below 2s {two_s}");
        assert!(two_s < two_p, "2s {two_s} is not below 2p {two_p}");
        assert!(two_p < 0.0, "2p {two_p} is not bound");
        assert!(core < -8.0, "carbon 1s {core} is implausibly shallow");
    }

    #[test]
    fn parallel_atomic_shells_match_serial_carbon_and_confined_chlorine() {
        for (z, confinement, outer) in [
            (6, Confinement::None, 40.0),
            (
                17,
                Confinement::SmoothWall {
                    inner_radius: 3.5,
                    cutoff_radius: 5.0,
                    strength: 20.0,
                },
                5.0,
            ),
        ] {
            let radii = logarithmic_mesh(1.0e-7, outer, 2400).unwrap();
            let shells = aufbau_configuration(z).unwrap();
            let mut options = AtomicScfOptions {
                confinement,
                ..Default::default()
            };
            assert!(!options.parallel_shells);
            let serial = solve_atom(z, &radii, &shells, &options).unwrap();
            assert!(serial.converged);
            options.parallel_shells = true;
            for threads in [1, 4, 8] {
                let parallel = rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build()
                    .unwrap()
                    .install(|| solve_atom(z, &radii, &shells, &options).unwrap());
                assert_eq!(parallel.converged, serial.converged);
                assert_eq!(parallel.iterations, serial.iterations);
                assert_eq!(parallel.eigenvalues, serial.eigenvalues);
                assert_eq!(parallel.radial_functions, serial.radial_functions);
                assert_eq!(parallel.density, serial.density);
                assert_eq!(parallel.effective_potential, serial.effective_potential);
            }
        }
    }

    #[test]
    fn confinement_raises_the_valence_level_and_localizes_it() {
        let radii = logarithmic_mesh(1.0e-7, 20.0, 2000).unwrap();
        let shells = aufbau_configuration(6).unwrap();

        let free = solve_atom(6, &radii, &shells, &AtomicScfOptions::default()).unwrap();
        let confined = solve_atom(
            6,
            &radii,
            &shells,
            &AtomicScfOptions {
                confinement: Confinement::SmoothWall {
                    inner_radius: 2.0,
                    cutoff_radius: 5.0,
                    strength: 20.0,
                },
                ..AtomicScfOptions::default()
            },
        )
        .unwrap();
        assert!(confined.converged);

        // The 2p is the most diffuse occupied level, so confinement moves it most.
        let free_2p = free.eigenvalues[2];
        let confined_2p = confined.eigenvalues[2];
        assert!(
            confined_2p > free_2p,
            "confinement did not raise the 2p: {confined_2p} vs {free_2p}"
        );

        // And the confined function must actually be localized.
        let confined_u = confined.shell(2, 1).unwrap();
        for (index, &r) in radii.iter().enumerate() {
            if r > 6.0 {
                assert!(
                    confined_u[index].abs() < 1.0e-5,
                    "confined 2p has weight {} at r={r}",
                    confined_u[index]
                );
            }
        }
    }

    #[test]
    fn rejects_degenerate_settings() {
        let radii = logarithmic_mesh(1.0e-6, 20.0, 500).unwrap();
        let shells = aufbau_configuration(2).unwrap();
        assert!(solve_atom(2, &radii, &[], &AtomicScfOptions::default()).is_err());
        assert!(solve_atom(
            2,
            &radii,
            &shells,
            &AtomicScfOptions {
                density_mixing: 1.0,
                ..AtomicScfOptions::default()
            }
        )
        .is_err());
    }
}
