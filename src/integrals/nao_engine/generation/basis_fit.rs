//! Training set and objective function for optimizing confinement parameters.
//!
//! Implements the ground-state objective from the design notes,
//!
//! ```text
//! L(theta) = sum_k w_k [ (dE_k(theta) - dE_k*) / eps_k ]²
//!          + lambda_R sum_mu r_c,mu³
//!          + lambda_S sum_M [ -log(s_min,M / s_0) ]_+²
//! ```
//!
//! # Why energy *differences*
//!
//! A total energy is variational in the cutoff, so fitting it would drive every
//! `r_c` to infinity and discard the locality that motivates numerical orbitals
//! in the first place. It is also dominated by the core, which these bases
//! already describe extremely well: neon lands 0.015 Ha from the Hartree-Fock
//! limit with no tuning at all. Differences put the optimizer's effort in the
//! valence region, where the remaining error actually is.
//!
//! # Why the reactions look the way they do
//!
//! Two constraints shape the set. Only closed-shell RHF is available, so
//! atomization energies are out: carbon, nitrogen and oxygen atoms are
//! open-shell. And *isodesmic* reactions, the usual closed-shell substitute,
//! are specifically constructed so basis-set error cancels, which makes them
//! nearly blind to the thing being fitted.
//!
//! What remains are **isogyric reactions that change bond order** — spin
//! conserving, so RHF applies, but genuinely basis sensitive because the
//! bonding is different on the two sides. Hydrogenations of multiple bonds are
//! the natural family. Bond-stretch energies are included as well, because a
//! set evaluated only at equilibrium says nothing about the valence tail that
//! `r_c` directly controls.
//!
//! # References
//!
//! Computed by Behemoth's own Gaussian backend at the same level of theory
//! (RHF) in a large basis. Using our own code avoids any external dependency
//! and guarantees identical conventions; using the same method matters because
//! this fits a *basis*, not a method. Fitting to experiment would absorb
//! Hartree-Fock's missing correlation into the radial functions and destroy
//! transferability.

use std::collections::HashMap;
use std::sync::Arc;

use anyhow::{bail, Context, Result};

use crate::hamiltonian::hartree_fock::{RhfBasisRepresentation, RhfOptions};
use crate::molecule::Molecule;

use super::super::auxiliary::{generate_species_auxiliary, AuxiliaryOptions};
use super::super::auxiliary_basis::MolecularAuxiliary;
use super::super::grid::molecular_grid::NaoGridOptions;
use super::super::scf::{restricted_hartree_fock_nao, AtomicOccupations, NaoRhfOptions};
use super::super::{NaoBasis, NaoGrid};
use super::confinement::Confinement;
use super::minimal_basis::{
    default_auxiliary_extras, generating_species_basis, minimal_species_basis, GenerationOptions,
};

/// Basis used for the Hartree-Fock reference energies.
///
/// Reaction energies converge much faster with basis size than total energies
/// do, and the errors being fitted here are minimal-basis sized, so a
/// triple-zeta reference is far more converged than the fit needs.
pub const REFERENCE_BASIS: &str = "def2-tzvpp";

/// Thread cap for any single reference job run from this module, matching
/// the four-cores-per-job budget the optimizer driver uses for NAO systems.
const REFERENCE_JOB_THREADS: usize = 4;

/// Per-worker stack size for any pool built in this module.
const WORKER_STACK_BYTES: usize = 32 * 1024 * 1024;

/// One closed-shell system in the training set.
#[derive(Clone, Debug)]
pub struct TrainingSystem {
    pub name: &'static str,
    pub geometry: &'static str,
    pub electrons: usize,
}

/// A weighted energy difference the fit tries to reproduce.
///
/// `terms` lists `(system name, stoichiometric coefficient)`, so the quantity
/// is `sum_i c_i E_i`. Products carry positive coefficients and reactants
/// negative ones.
#[derive(Clone, Debug)]
pub struct TrainingTarget {
    pub name: &'static str,
    pub terms: Vec<(&'static str, f64)>,
    /// Weight `w_k`.
    pub weight: f64,
    /// Expected accuracy scale `eps_k`, in Hartree.
    pub tolerance: f64,
}

/// The systems and targets used for the first-pass fit.
pub fn default_training_set() -> (Vec<TrainingSystem>, Vec<TrainingTarget>) {
    let systems = vec![
        TrainingSystem {
            name: "H2",
            geometry: "2
h2
H 0.0 0.0 0.0
H 0.0 0.0 0.7414
",
            electrons: 2,
        },
        TrainingSystem {
            name: "CH4",
            geometry: "5
methane
C 0.0000 0.0000 0.0000
H 0.6276 0.6276 0.6276
H 0.6276 -0.6276 -0.6276
H -0.6276 0.6276 -0.6276
H -0.6276 -0.6276 0.6276
",
            electrons: 10,
        },
        TrainingSystem {
            name: "NH3",
            geometry: "4
ammonia
N 0.0000 0.0000 0.1173
H 0.0000 0.9377 -0.2737
H 0.8121 -0.4689 -0.2737
H -0.8121 -0.4689 -0.2737
",
            electrons: 10,
        },
        TrainingSystem {
            name: "H2O",
            geometry: "3
water
O 0.0000 0.0000 0.1173
H 0.0000 0.7572 -0.4692
H 0.0000 -0.7572 -0.4692
",
            electrons: 10,
        },
        TrainingSystem {
            name: "N2",
            geometry: "2
nitrogen
N 0.0 0.0 0.0
N 0.0 0.0 1.0977
",
            electrons: 14,
        },
        TrainingSystem {
            name: "CO",
            geometry: "2
carbon monoxide
C 0.0 0.0 0.0
O 0.0 0.0 1.1282
",
            electrons: 14,
        },
        TrainingSystem {
            name: "C2H2",
            geometry: "4
acetylene
C 0.0 0.0 0.6013
C 0.0 0.0 -0.6013
H 0.0 0.0 1.6644
H 0.0 0.0 -1.6644
",
            electrons: 14,
        },
        TrainingSystem {
            name: "C2H4",
            geometry: "6
ethylene
C 0.0000 0.0000 0.6695
C 0.0000 0.0000 -0.6695
H 0.0000 0.9289 1.2321
H 0.0000 -0.9289 1.2321
H 0.0000 0.9289 -1.2321
H 0.0000 -0.9289 -1.2321
",
            electrons: 16,
        },
        TrainingSystem {
            name: "HCN",
            geometry: "3
hydrogen cyanide
H 0.0 0.0 -1.0640
C 0.0 0.0 0.0000
N 0.0 0.0 1.1560
",
            electrons: 14,
        },
        // Stretched geometries: the valence tail is exactly what r_c controls,
        // and an equilibrium-only set cannot see it.
        TrainingSystem {
            name: "H2O_stretched",
            geometry: "3
water stretched
O 0.0000 0.0000 0.1760
H 0.0000 1.1358 -0.7038
H 0.0000 -1.1358 -0.7038
",
            electrons: 10,
        },
        TrainingSystem {
            name: "N2_stretched",
            geometry: "2
nitrogen stretched
N 0.0 0.0 0.0
N 0.0 0.0 1.6466
",
            electrons: 14,
        },
    ];

    let targets = vec![
        TrainingTarget {
            name: "C2H2 + 3H2 -> 2CH4",
            terms: vec![("CH4", 2.0), ("C2H2", -1.0), ("H2", -3.0)],
            weight: 1.0,
            tolerance: 0.005,
        },
        TrainingTarget {
            name: "C2H4 + 2H2 -> 2CH4",
            terms: vec![("CH4", 2.0), ("C2H4", -1.0), ("H2", -2.0)],
            weight: 1.0,
            tolerance: 0.005,
        },
        TrainingTarget {
            name: "N2 + 3H2 -> 2NH3",
            terms: vec![("NH3", 2.0), ("N2", -1.0), ("H2", -3.0)],
            weight: 1.0,
            tolerance: 0.005,
        },
        TrainingTarget {
            name: "CO + 3H2 -> CH4 + H2O",
            terms: vec![("CH4", 1.0), ("H2O", 1.0), ("CO", -1.0), ("H2", -3.0)],
            weight: 1.0,
            tolerance: 0.005,
        },
        TrainingTarget {
            name: "HCN + 3H2 -> CH4 + NH3",
            terms: vec![("CH4", 1.0), ("NH3", 1.0), ("HCN", -1.0), ("H2", -3.0)],
            weight: 1.0,
            tolerance: 0.005,
        },
        TrainingTarget {
            name: "H2O stretch",
            terms: vec![("H2O_stretched", 1.0), ("H2O", -1.0)],
            weight: 1.0,
            tolerance: 0.005,
        },
        TrainingTarget {
            name: "N2 stretch",
            terms: vec![("N2_stretched", 1.0), ("N2", -1.0)],
            weight: 1.0,
            tolerance: 0.005,
        },
    ];

    (systems, targets)
}

/// Confinement parameters being fitted, two per element.
#[derive(Clone, Debug, PartialEq)]
pub struct ConfinementParameters {
    /// `(atomic number, cutoff radius, inner-radius fraction)`.
    pub per_element: Vec<(u32, f64, f64)>,
    /// Wall strength, shared and held fixed.
    pub strength: f64,
}

impl ConfinementParameters {
    /// The hand-picked starting point these bases were generated with.
    pub fn defaults(elements: &[u32]) -> Self {
        Self {
            per_element: elements
                .iter()
                .map(|&z| {
                    let options = GenerationOptions::for_element(z);
                    match options.confinement {
                        Confinement::SmoothWall {
                            inner_radius,
                            cutoff_radius,
                            ..
                        } => (z, cutoff_radius, inner_radius / cutoff_radius),
                        _ => (z, 5.5, 0.55),
                    }
                })
                .collect(),
            strength: 20.0,
        }
    }

    /// Flattens to the vector an optimizer works on.
    pub fn to_vector(&self) -> Vec<f64> {
        self.per_element
            .iter()
            .flat_map(|&(_, cutoff, fraction)| [cutoff, fraction])
            .collect()
    }

    /// Rebuilds from an optimizer vector, keeping the element order.
    pub fn from_vector(&self, values: &[f64]) -> Result<Self> {
        if values.len() != 2 * self.per_element.len() {
            bail!(
                "expected {} parameters, got {}",
                2 * self.per_element.len(),
                values.len()
            );
        }
        Ok(Self {
            per_element: self
                .per_element
                .iter()
                .enumerate()
                .map(|(index, &(z, _, _))| (z, values[2 * index], values[2 * index + 1]))
                .collect(),
            strength: self.strength,
        })
    }

    /// Generation settings for one element under these parameters.
    pub fn options_for(&self, atomic_number: u32) -> Result<GenerationOptions> {
        let &(_, cutoff, fraction) = self
            .per_element
            .iter()
            .find(|&&(z, _, _)| z == atomic_number)
            .with_context(|| format!("no confinement parameters for Z={atomic_number}"))?;
        Ok(GenerationOptions {
            confinement: Confinement::SmoothWall {
                inner_radius: fraction * cutoff,
                cutoff_radius: cutoff,
                strength: self.strength,
            },
            ..GenerationOptions::for_element(atomic_number)
        })
    }

    /// Sum of cubed cutoffs, the locality proxy in the objective.
    pub fn locality_penalty(&self) -> f64 {
        self.per_element
            .iter()
            .map(|&(_, cutoff, _)| cutoff.powi(3))
            .sum()
    }
}

/// Weights of the regularization terms.
#[derive(Clone, Copy, Debug)]
pub struct ObjectiveWeights {
    /// `lambda_R`, penalizing wide cutoffs.
    pub locality: f64,
    /// `lambda_S`, penalizing near-linear dependence.
    pub conditioning: f64,
    /// `s_0`, the overlap eigenvalue below which conditioning is penalized.
    pub overlap_floor: f64,
}

impl Default for ObjectiveWeights {
    fn default() -> Self {
        Self {
            locality: 0.0,
            conditioning: 1.0e-2,
            overlap_floor: 1.0e-4,
        }
    }
}

/// Breakdown of one objective evaluation.
#[derive(Clone, Debug)]
pub struct ObjectiveValue {
    pub total: f64,
    pub residual: f64,
    pub locality: f64,
    pub conditioning: f64,
    /// Signed error of each target, in Hartree, in training-set order.
    pub target_errors: Vec<f64>,
    /// Largest absolute target error, in Hartree.
    pub worst_error: f64,
}

/// Hartree-Fock reference energies from the Gaussian backend.
pub fn reference_energies(systems: &[TrainingSystem]) -> Result<HashMap<String, f64>> {
    // One system at a time, but still capped to the same four-core budget
    // as every other job in this fit: Behemoth's Gaussian RHF otherwise
    // falls through to rayon's uncapped default pool.
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(REFERENCE_JOB_THREADS)
        // A worker thread's default stack is much smaller than the main
        // thread's; the recursive Fock-build/ERI code needs headroom a
        // freshly spawned pool does not get for free.
        .stack_size(WORKER_STACK_BYTES)
        .build()
        .expect("reference thread pool");
    let mut energies = HashMap::new();
    for system in systems {
        let mut molecule = Molecule::new(system.geometry)
            .charge(0)
            .multi(1)
            .basis(REFERENCE_BASIS);
        let result = pool
            .install(|| {
                molecule.hartree_fock_closed_shell(&RhfOptions {
                    basis_representation: RhfBasisRepresentation::Spherical,
                    verbosity: 0,
                    ..RhfOptions::default()
                })
            })
            .with_context(|| format!("reference Hartree-Fock for {}", system.name))?;
        energies.insert(system.name.to_string(), result.total_energy);
    }
    Ok(energies)
}

/// Runs one system on the NAO backend under the given parameters.
pub fn nao_energy(
    system: &TrainingSystem,
    parameters: &ConfinementParameters,
) -> Result<(f64, f64)> {
    let molecule = Molecule::new(system.geometry).charge(0).multi(1);
    let centers: Vec<[f64; 3]> = molecule.atom.iter().map(|atom| atom.coord).collect();
    let atomic_numbers: Vec<u32> = molecule
        .atom
        .iter()
        .map(|atom| u32::from(atom.nproton))
        .collect();
    let nuclei: Vec<([f64; 3], f64)> = molecule
        .atom
        .iter()
        .map(|atom| (atom.coord, f64::from(atom.nproton)))
        .collect();

    let mut orbital_species = Vec::with_capacity(centers.len());
    let mut auxiliary_species = Vec::with_capacity(centers.len());
    // Free-atom occupations, concatenated in the same atom-major order the
    // basis uses, so the SCF can start from the exact atomic density.
    let mut occupations: Vec<f64> = Vec::new();
    let mut cache: Vec<(u32, Arc<_>, Arc<_>, Vec<f64>)> = Vec::new();
    for &z in &atomic_numbers {
        if let Some((_, orbital, auxiliary, atomic)) =
            cache.iter().find(|(cached, _, _, _)| *cached == z)
        {
            orbital_species.push(Arc::clone(orbital));
            auxiliary_species.push(Arc::clone(auxiliary));
            occupations.extend_from_slice(atomic);
            continue;
        }
        let options = parameters.options_for(z)?;
        let minimal = minimal_species_basis(z, &options)?;
        let generating = generating_species_basis(z, &options, &default_auxiliary_extras(z))?;
        let auxiliary = Arc::new(generate_species_auxiliary(
            &generating.basis,
            &AuxiliaryOptions::default(),
        )?);
        let atomic = minimal.occupations();
        cache.push((
            z,
            Arc::clone(&minimal.basis),
            Arc::clone(&auxiliary),
            atomic.clone(),
        ));
        occupations.extend_from_slice(&atomic);
        orbital_species.push(minimal.basis);
        auxiliary_species.push(auxiliary);
    }

    let basis = NaoBasis::new(&centers, &orbital_species)?;
    let auxiliary = MolecularAuxiliary::new(&centers, &auxiliary_species)?;
    let cutoffs: Vec<f64> = basis
        .shells()
        .iter()
        .map(|shell| shell.r_cut())
        .chain(auxiliary.placed().iter().map(|p| p.channel.r_cut()))
        .collect();
    let grid = NaoGrid::build(
        &centers,
        &atomic_numbers,
        &NaoGridOptions {
            radial_shells: 90,
            angular_exactness: 29,
            ..NaoGridOptions::default()
        }
        .covering(cutoffs),
    )?;

    let result = restricted_hartree_fock_nao(
        &basis,
        &auxiliary,
        &grid,
        &nuclei,
        system.electrons,
        &NaoRhfOptions {
            atomic_occupations: Some(AtomicOccupations(occupations)),
            ..NaoRhfOptions::default()
        },
    )
    .with_context(|| format!("NAO Hartree-Fock for {}", system.name))?;

    // The smallest overlap eigenvalue is not exposed by the SCF result, so the
    // metric's own smallest eigenvalue stands in as the conditioning probe:
    // both degrade together when functions become linearly dependent.
    Ok((result.total_energy, result.smallest_metric_eigenvalue))
}

/// Assembles the objective from already-computed NAO energies.
pub fn objective_from_energies(
    targets: &[TrainingTarget],
    nao: &HashMap<String, f64>,
    reference: &HashMap<String, f64>,
    parameters: &ConfinementParameters,
    smallest_overlap: f64,
    weights: &ObjectiveWeights,
) -> Result<ObjectiveValue> {
    let mut residual = 0.0;
    let mut target_errors = Vec::with_capacity(targets.len());
    let mut worst_error: f64 = 0.0;

    for target in targets {
        let mut predicted = 0.0;
        let mut expected = 0.0;
        for &(system, coefficient) in &target.terms {
            predicted += coefficient
                * nao
                    .get(system)
                    .with_context(|| format!("missing NAO energy for {system}"))?;
            expected += coefficient
                * reference
                    .get(system)
                    .with_context(|| format!("missing reference energy for {system}"))?;
        }
        let error = predicted - expected;
        target_errors.push(error);
        worst_error = worst_error.max(error.abs());
        residual += target.weight * (error / target.tolerance).powi(2);
    }

    let locality = weights.locality * parameters.locality_penalty();
    let conditioning = if smallest_overlap > 0.0 && smallest_overlap < weights.overlap_floor {
        weights.conditioning * (-(smallest_overlap / weights.overlap_floor).ln()).powi(2)
    } else if smallest_overlap <= 0.0 {
        // A non-positive metric eigenvalue means the basis has gone singular;
        // make that decisively unattractive rather than merely expensive.
        weights.conditioning * 1.0e6
    } else {
        0.0
    };

    Ok(ObjectiveValue {
        total: residual + locality + conditioning,
        residual,
        locality,
        conditioning,
        target_errors,
        worst_error,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_target_refers_to_a_defined_system() {
        let (systems, targets) = default_training_set();
        for target in &targets {
            for &(name, _) in &target.terms {
                assert!(
                    systems.iter().any(|system| system.name == name),
                    "target '{}' refers to unknown system '{name}'",
                    target.name
                );
            }
        }
    }

    #[test]
    fn every_system_is_closed_shell_and_used() {
        let (systems, targets) = default_training_set();
        for system in &systems {
            assert_eq!(
                system.electrons % 2,
                0,
                "{} has an odd electron count and cannot be run with RHF",
                system.name
            );
            assert!(
                targets
                    .iter()
                    .any(|target| target.terms.iter().any(|&(name, _)| name == system.name)),
                "{} is never used by a target",
                system.name
            );
        }
    }

    #[test]
    fn reactions_conserve_every_element() {
        // A stoichiometric slip would silently turn a reaction energy into a
        // meaningless number, so balance is checked rather than assumed.
        let (systems, targets) = default_training_set();
        for target in &targets {
            let mut counts: HashMap<u8, f64> = HashMap::new();
            for &(name, coefficient) in &target.terms {
                let system = systems.iter().find(|s| s.name == name).unwrap();
                let molecule = Molecule::new(system.geometry).charge(0).multi(1);
                for atom in &molecule.atom {
                    *counts.entry(atom.nproton).or_insert(0.0) += coefficient;
                }
            }
            for (element, count) in counts {
                assert!(
                    count.abs() < 1.0e-12,
                    "target '{}' is unbalanced for Z={element} by {count}",
                    target.name
                );
            }
        }
    }

    #[test]
    fn parameters_round_trip_through_the_optimizer_vector() {
        let parameters = ConfinementParameters::defaults(&[1, 6, 7, 8]);
        let vector = parameters.to_vector();
        assert_eq!(vector.len(), 8);
        let rebuilt = parameters.from_vector(&vector).unwrap();
        assert_eq!(rebuilt, parameters);
        assert!(parameters.from_vector(&vector[..3]).is_err());
    }

    #[test]
    fn options_reflect_the_fitted_parameters() {
        let parameters = ConfinementParameters {
            per_element: vec![(1, 4.0, 0.25)],
            strength: 20.0,
        };
        let options = parameters.options_for(1).unwrap();
        match options.confinement {
            Confinement::SmoothWall {
                inner_radius,
                cutoff_radius,
                strength,
            } => {
                assert!((cutoff_radius - 4.0).abs() < 1.0e-12);
                assert!((inner_radius - 1.0).abs() < 1.0e-12);
                assert!((strength - 20.0).abs() < 1.0e-12);
            }
            other => panic!("unexpected confinement {other:?}"),
        }
        assert!(parameters.options_for(6).is_err());
    }

    #[test]
    fn a_perfect_fit_has_zero_residual() {
        let (_, targets) = default_training_set();
        let parameters = ConfinementParameters::defaults(&[1, 6, 7, 8]);
        let mut energies = HashMap::new();
        for name in [
            "H2",
            "CH4",
            "NH3",
            "H2O",
            "N2",
            "CO",
            "C2H2",
            "C2H4",
            "HCN",
            "H2O_stretched",
            "N2_stretched",
        ] {
            energies.insert(name.to_string(), -1.0 * name.len() as f64);
        }
        let value = objective_from_energies(
            &targets,
            &energies,
            &energies,
            &parameters,
            1.0,
            &ObjectiveWeights {
                locality: 0.0,
                conditioning: 1.0,
                overlap_floor: 1.0e-4,
            },
        )
        .unwrap();
        assert!(value.residual.abs() < 1.0e-20);
        assert!(value.worst_error.abs() < 1.0e-20);
        assert_eq!(value.total, 0.0);
    }

    #[test]
    fn a_singular_metric_is_heavily_penalized() {
        let (_, targets) = default_training_set();
        let parameters = ConfinementParameters::defaults(&[1]);
        let mut energies = HashMap::new();
        for name in [
            "H2",
            "CH4",
            "NH3",
            "H2O",
            "N2",
            "CO",
            "C2H2",
            "C2H4",
            "HCN",
            "H2O_stretched",
            "N2_stretched",
        ] {
            energies.insert(name.to_string(), 0.0);
        }
        let healthy = objective_from_energies(
            &targets,
            &energies,
            &energies,
            &parameters,
            1.0,
            &ObjectiveWeights::default(),
        )
        .unwrap();
        let singular = objective_from_energies(
            &targets,
            &energies,
            &energies,
            &parameters,
            -1.0e-9,
            &ObjectiveWeights::default(),
        )
        .unwrap();
        assert!(singular.total > healthy.total + 1.0);
    }
}
