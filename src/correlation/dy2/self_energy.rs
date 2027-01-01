//! Diagonal second-order self-energy for closed-shell Hartree-Fock references.
//!
//! The self-energy is evaluated in the spin-summed spatial-orbital form. For a
//! spatial orbital `M` it reads
//!
//! ```text
//! Sigma_M(w) = sum_{I,J,A} J(2J - K) / (w + eps_A - eps_I - eps_J)
//!            + sum_{I,A,B} J(2J - K) / (w + eps_I - eps_A - eps_B)
//! ```
//!
//! where the first sum runs over two-hole-one-particle intermediate states and
//! the second over two-particle-one-hole intermediate states. The direct and
//! exchange integrals are, in physicists' notation,
//!
//! ```text
//! J_MA^IJ = <MA|IJ>,  K_MA^IJ = <MA|JI>,
//! J_MI^AB = <MI|AB>,  K_MI^AB = <MI|BA>.
//! ```
//!
//! Behemoth's transformation produces chemists-notation integrals, and the two
//! conventions are related by `<pq|rs> = (pr|qs)`. Applying that mapping gives
//! exactly two required integral blocks,
//!
//! ```text
//! (M I | A J)  for the two-hole-one-particle term,
//! (M A | I B)  for the two-particle-one-hole term,
//! ```
//! because the exchange partner of each block is the same tensor read with two
//! indices interchanged. The convention mapping is unit-tested against an
//! explicit spin-orbital implementation: a silent mismatch here produces
//! plausible but incorrect self-energies.

use std::ops::Range;

use anyhow::{bail, Result};
use ndarray::{Array2, Array4};
use rayon::prelude::*;

use crate::integrals::ao_to_mo::transform_ao_eri_block_with_memory;
use crate::molecule_integrals::PackedAoEri;

/// One evaluation of the diagonal self-energy and its frequency derivative.
#[derive(Debug, Clone)]
pub struct SelfEnergyValues {
    /// Self-energy value at the requested frequency, per solved orbital.
    pub sigma: Vec<f64>,

    /// Frequency derivative of the self-energy, per solved orbital.
    pub derivative: Vec<f64>,

    /// Distance to the nearest self-energy pole, per solved orbital.
    pub nearest_pole_distance: Vec<f64>,

    /// Number of poles below the requested frequency, per solved orbital.
    ///
    /// A change in this count between two iterations is an exact detection of a
    /// pole crossing, which would mean the iteration left the branch it started
    /// on. It is obtained in the same pass as the self-energy itself.
    pub poles_below: Vec<usize>,
}

impl SelfEnergyValues {
    /// Allocates value buffers for the supplied number of solved orbitals.
    pub fn new(solved_orbitals: usize) -> Self {
        Self {
            sigma: vec![0.0; solved_orbitals],
            derivative: vec![0.0; solved_orbitals],
            nearest_pole_distance: vec![f64::INFINITY; solved_orbitals],
            poles_below: vec![0; solved_orbitals],
        }
    }
}

/// Backend-independent diagonal second-order self-energy.
///
/// The conventional and any future density-fitted backend implement this trait,
/// so the root solver and the energy assembly never depend on how the integrals
/// were produced.
pub trait DiagonalSecondOrderSelfEnergy {
    /// Returns the number of orbitals for which roots are solved.
    fn solved_orbitals(&self) -> usize;

    /// Returns the molecular-orbital index of the first solved orbital.
    fn first_solved_orbital(&self) -> usize;

    /// Evaluates the self-energy at one frequency per solved orbital.
    ///
    /// A positive `damping` replaces every pole term by its real part under an
    /// imaginary shift, smoothing the map for branch continuation. Zero damping
    /// gives the physical self-energy that the reported result must use.
    fn evaluate(&self, omega: &[f64], damping: f64, values: &mut SelfEnergyValues) -> Result<()>;
}

/// Conventional four-index implementation of the diagonal self-energy.
///
/// Both integral blocks are held in core. This is the intended first
/// implementation: it is simple enough to validate against a spin-orbital
/// oracle, and the memory-aware transformation refuses the job rather than
/// silently thrashing when the two-particle-one-hole block does not fit.
pub struct ConventionalSelfEnergy {
    /// Chemists-notation `(M I | A J)` block.
    two_hole_one_particle: Array4<f64>,

    /// Chemists-notation `(M A | I B)` block.
    two_particle_one_hole: Array4<f64>,

    /// Hartree-Fock energies of the active occupied orbitals.
    occupied_energies: Vec<f64>,

    /// Hartree-Fock energies of the virtual orbitals.
    virtual_energies: Vec<f64>,

    /// Molecular-orbital index of the first solved orbital.
    first_solved_orbital: usize,
}

impl ConventionalSelfEnergy {
    /// Builds both self-energy integral blocks from retained packed AO integrals.
    ///
    /// Conventional MP2 needs only the occupied-virtual block. Dressing an
    /// orbital additionally requires an `ooov`-type and an `ovvv`-type block,
    /// which is the principal integral-infrastructure difference from MP2.
    ///
    /// `external` selects which orbitals are dressed and therefore how large
    /// the external index of both blocks is. This is where the cost of the
    /// occupied-only `DY2-occ` variant collapses: with `external` confined to
    /// the occupied block, the second block's dimensions become
    /// `occ x virt x occ x virt`, the same size as the ordinary MP2
    /// occupied-virtual block, and no genuine `ovvv` tensor is ever formed.
    pub fn build(
        ao_eris: &PackedAoEri,
        molecular_orbitals: &Array2<f64>,
        orbital_energies: &[f64],
        occupied_orbitals: usize,
        frozen_occupied_orbitals: usize,
        external: Range<usize>,
        max_memory_mb: usize,
    ) -> Result<Self> {
        let number_of_mos = molecular_orbitals.ncols();
        if orbital_energies.len() != number_of_mos {
            bail!("self-energy orbital energies and orbital coefficients do not match");
        }
        if frozen_occupied_orbitals >= occupied_orbitals {
            bail!("the self-energy requires at least one active occupied orbital");
        }
        if occupied_orbitals >= number_of_mos {
            bail!("the self-energy requires at least one virtual orbital");
        }
        if external.start >= external.end {
            bail!("the self-energy requires at least one dressed orbital");
        }
        if external.start < frozen_occupied_orbitals {
            bail!("dressed orbitals must exclude frozen occupied orbitals");
        }
        if external.end > number_of_mos {
            bail!("the dressed orbital range exceeds the molecular-orbital count");
        }

        let first_solved_orbital = external.start;
        let solved: Range<usize> = external;
        let active_occupied: Range<usize> = frozen_occupied_orbitals..occupied_orbitals;
        let virtuals: Range<usize> = occupied_orbitals..number_of_mos;

        let two_hole_one_particle = transform_ao_eri_block_with_memory(
            ao_eris,
            molecular_orbitals,
            solved.clone(),
            active_occupied.clone(),
            virtuals.clone(),
            active_occupied.clone(),
            max_memory_mb,
        )?;
        let two_particle_one_hole = transform_ao_eri_block_with_memory(
            ao_eris,
            molecular_orbitals,
            solved,
            virtuals.clone(),
            active_occupied.clone(),
            virtuals.clone(),
            max_memory_mb,
        )?;

        Ok(Self {
            two_hole_one_particle,
            two_particle_one_hole,
            occupied_energies: orbital_energies[active_occupied].to_vec(),
            virtual_energies: orbital_energies[virtuals].to_vec(),
            first_solved_orbital,
        })
    }

    /// Returns the number of active occupied orbitals entering the self-energy.
    pub fn active_occupied_orbitals(&self) -> usize {
        self.occupied_energies.len()
    }

    /// Returns the number of virtual orbitals entering the self-energy.
    pub fn virtual_orbitals(&self) -> usize {
        self.virtual_energies.len()
    }

    /// Accumulates the self-energy of one solved orbital at one frequency.
    ///
    /// Loop order is fixed, so the summation sequence and therefore the result
    /// are independent of how the orbitals are distributed over threads.
    fn accumulate_orbital(&self, local: usize, omega: f64, damping: f64) -> OrbitalAccumulator {
        let mut accumulator = OrbitalAccumulator::new(damping);
        let occupied = self.occupied_energies.len();
        let virtuals = self.virtual_energies.len();

        for i in 0..occupied {
            for j in 0..occupied {
                for a in 0..virtuals {
                    let pole = self.occupied_energies[i] + self.occupied_energies[j]
                        - self.virtual_energies[a];
                    let direct = self.two_hole_one_particle[(local, i, a, j)];
                    let exchange = self.two_hole_one_particle[(local, j, a, i)];
                    accumulator.add(
                        direct * (2.0 * direct - exchange),
                        omega - pole,
                        pole,
                        omega,
                    );
                }
            }
        }

        for i in 0..occupied {
            for a in 0..virtuals {
                for b in 0..virtuals {
                    let pole = self.virtual_energies[a] + self.virtual_energies[b]
                        - self.occupied_energies[i];
                    let direct = self.two_particle_one_hole[(local, a, i, b)];
                    let exchange = self.two_particle_one_hole[(local, b, i, a)];
                    accumulator.add(
                        direct * (2.0 * direct - exchange),
                        omega - pole,
                        pole,
                        omega,
                    );
                }
            }
        }

        accumulator
    }
}

impl DiagonalSecondOrderSelfEnergy for ConventionalSelfEnergy {
    fn solved_orbitals(&self) -> usize {
        self.two_hole_one_particle.dim().0
    }

    fn first_solved_orbital(&self) -> usize {
        self.first_solved_orbital
    }

    fn evaluate(&self, omega: &[f64], damping: f64, values: &mut SelfEnergyValues) -> Result<()> {
        let solved = self.solved_orbitals();
        if omega.len() != solved {
            bail!(
                "the self-energy expects one frequency per solved orbital, but received {} for {solved}",
                omega.len()
            );
        }
        if values.sigma.len() != solved
            || values.derivative.len() != solved
            || values.nearest_pole_distance.len() != solved
            || values.poles_below.len() != solved
        {
            bail!("self-energy output buffers do not match the number of solved orbitals");
        }
        if !damping.is_finite() || damping < 0.0 {
            bail!("self-energy damping must be finite and nonnegative");
        }
        if omega.iter().any(|frequency| !frequency.is_finite()) {
            bail!("self-energy frequencies must all be finite");
        }

        // Orbitals are independent, so each worker owns one output element and
        // performs its inner sums in the fixed order above. Thread count can
        // therefore never change a value or a selected branch.
        values
            .sigma
            .par_iter_mut()
            .zip(values.derivative.par_iter_mut())
            .zip(values.nearest_pole_distance.par_iter_mut())
            .zip(values.poles_below.par_iter_mut())
            .enumerate()
            .for_each(
                |(local, (((sigma, derivative), nearest_pole_distance), poles_below))| {
                    let accumulator = self.accumulate_orbital(local, omega[local], damping);
                    *sigma = accumulator.sigma;
                    *derivative = accumulator.derivative;
                    *nearest_pole_distance = accumulator.nearest_pole_distance;
                    *poles_below = accumulator.poles_below;
                },
            );
        Ok(())
    }
}

/// Running sums for one orbital at one frequency.
struct OrbitalAccumulator {
    sigma: f64,
    derivative: f64,
    nearest_pole_distance: f64,
    poles_below: usize,
    damping: f64,
}

impl OrbitalAccumulator {
    fn new(damping: f64) -> Self {
        Self {
            sigma: 0.0,
            derivative: 0.0,
            nearest_pole_distance: f64::INFINITY,
            poles_below: 0,
            damping,
        }
    }

    /// Adds one pole term of weight `weight` at signed distance `offset`.
    fn add(&mut self, weight: f64, offset: f64, pole: f64, omega: f64) {
        self.nearest_pole_distance = self.nearest_pole_distance.min(offset.abs());
        if pole < omega {
            self.poles_below += 1;
        }
        if self.damping == 0.0 {
            self.sigma += weight / offset;
            self.derivative -= weight / (offset * offset);
        } else {
            // Real part of the pole term under an imaginary shift. This is a
            // homotopy device for branch tracking, never part of a reported
            // result, because the final continuation stage uses zero damping.
            let squared = offset * offset + self.damping * self.damping;
            self.sigma += weight * offset / squared;
            self.derivative +=
                weight * (self.damping * self.damping - offset * offset) / (squared * squared);
        }
    }
}
