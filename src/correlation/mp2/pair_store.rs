//! Canonical closed-shell MP2 pair integrals and amplitudes.
//!
//! The gradient equations contain several closely related four-index objects.
//! Keeping their index order in one type prevents silent transpositions which
//! otherwise produce plausible but incorrect exchange terms. Occupied-pair
//! indices are outer indices and the final virtual or occupied index is
//! contiguous in memory.

use anyhow::{anyhow, bail, Result};
use ndarray::Array4;
use std::time::Instant;

use crate::hamiltonian::hartree_fock::RhfResult;
use crate::integrals::ao_to_mo::transform_ao_eri_block_with_memory;

use super::options::Mp2Options;

/// Integral and amplitude blocks required by the conventional MP2 gradient.
#[derive(Debug)]
pub(crate) struct Mp2PairStore {
    /// Integral block K(i,j,a,b) = (i a | j b).
    kvv: Array4<f64>,
    /// Mixed block Kvo(i,j,a,k) = (i a | k j).
    kvo: Array4<f64>,
    /// Canonical MP2 amplitude T(i,j,a,b).
    amplitudes: Array4<f64>,
    /// Spin-adapted amplitude 2 T(i,j,a,b) minus T(i,j,b,a).
    spin_adapted_amplitudes: Array4<f64>,
    occupied_orbitals: usize,
    virtual_orbitals: usize,
    correlation_energy: f64,
    opposite_spin_energy: f64,
    same_spin_energy: f64,
    smallest_denominator: f64,
    transformation_seconds: f64,
    amplitude_formation_seconds: f64,
}

impl Mp2PairStore {
    /// Builds all pair data from one converged all-electron RHF reference.
    ///
    /// The general selected-block transformer is used for both blocks in the
    /// correctness implementation. A shared-first-half specialization can
    /// later replace these calls without changing the gradient equations.
    pub(crate) fn build(reference: &RhfResult, options: &Mp2Options) -> Result<Self> {
        if options.frozen_occupied_orbitals != 0 {
            bail!(
                "analytical MP2 gradients currently require an all-electron MP2 reference; frozen-core gradients will be implemented separately"
            );
        }
        let packed = reference
            .packed_ao_electron_repulsion_integrals
            .as_ref()
            .ok_or_else(|| anyhow!("MP2 gradients require retained packed AO ERIs"))?;
        let occupied_orbitals = reference.occupied_orbitals;
        let number_of_mos = reference.molecular_orbitals.ncols();
        let virtual_orbitals = number_of_mos - occupied_orbitals;

        let transformation_start = Instant::now();
        let kvv = transform_ao_eri_block_with_memory(
            packed,
            &reference.molecular_orbitals,
            0..occupied_orbitals,
            occupied_orbitals..number_of_mos,
            0..occupied_orbitals,
            occupied_orbitals..number_of_mos,
            options.max_memory_mb,
        )?;

        // The raw order is i,a,k,j. Reorder once to the pair-oriented order
        // i,j,a,k used by the Saebo working equations.
        let raw_kvo = transform_ao_eri_block_with_memory(
            packed,
            &reference.molecular_orbitals,
            0..occupied_orbitals,
            occupied_orbitals..number_of_mos,
            0..occupied_orbitals,
            0..occupied_orbitals,
            options.max_memory_mb,
        )?;
        let mut kvo = Array4::<f64>::zeros((
            occupied_orbitals,
            occupied_orbitals,
            virtual_orbitals,
            occupied_orbitals,
        ));
        for i in 0..occupied_orbitals {
            for j in 0..occupied_orbitals {
                for a in 0..virtual_orbitals {
                    for k in 0..occupied_orbitals {
                        kvo[(i, j, a, k)] = raw_kvo[(i, a, k, j)];
                    }
                }
            }
        }

        let transformation_seconds = transformation_start.elapsed().as_secs_f64();
        let mut result = Self::from_transformed_blocks(
            kvv,
            kvo,
            &reference.orbital_energies,
            occupied_orbitals,
            options.denominator_tolerance,
        )?;
        result.transformation_seconds = transformation_seconds;
        Ok(result)
    }

    /// Forms amplitudes from already transformed integral blocks.
    ///
    /// This separate constructor makes the amplitude convention testable
    /// without building a molecule or running an SCF calculation.
    pub(crate) fn from_transformed_blocks(
        kvv: Array4<f64>,
        kvo: Array4<f64>,
        orbital_energies: &[f64],
        occupied_orbitals: usize,
        denominator_tolerance: f64,
    ) -> Result<Self> {
        let amplitude_start = Instant::now();
        let virtual_orbitals = orbital_energies
            .len()
            .checked_sub(occupied_orbitals)
            .ok_or_else(|| anyhow!("occupied MP2 space exceeds the orbital count"))?;
        if kvv.dim()
            != (
                occupied_orbitals,
                virtual_orbitals,
                occupied_orbitals,
                virtual_orbitals,
            )
        {
            bail!("MP2 Kvv block has an unexpected dimension");
        }
        if kvo.dim()
            != (
                occupied_orbitals,
                occupied_orbitals,
                virtual_orbitals,
                occupied_orbitals,
            )
        {
            bail!("MP2 Kvo block has an unexpected dimension");
        }

        let mut amplitudes = Array4::<f64>::zeros((
            occupied_orbitals,
            occupied_orbitals,
            virtual_orbitals,
            virtual_orbitals,
        ));
        let mut spin_adapted_amplitudes = amplitudes.clone();
        let mut smallest_denominator = f64::INFINITY;

        for i in 0..occupied_orbitals {
            for j in 0..occupied_orbitals {
                for a in 0..virtual_orbitals {
                    let a_mo = occupied_orbitals + a;
                    for b in 0..virtual_orbitals {
                        let b_mo = occupied_orbitals + b;
                        let denominator = orbital_energies[i] + orbital_energies[j]
                            - orbital_energies[a_mo]
                            - orbital_energies[b_mo];
                        let magnitude = denominator.abs();
                        if magnitude < denominator_tolerance {
                            bail!(
                                "MP2 denominator below tolerance for i={}, j={}, a={}, b={}: {:.6e} Hartree",
                                i + 1,
                                j + 1,
                                a_mo + 1,
                                b_mo + 1,
                                denominator
                            );
                        }
                        smallest_denominator = smallest_denominator.min(magnitude);
                        amplitudes[(i, j, a, b)] = kvv[(i, a, j, b)] / denominator;
                    }
                }
            }
        }

        let mut opposite_spin_energy = 0.0;
        let mut same_spin_energy = 0.0;
        for i in 0..occupied_orbitals {
            for j in 0..occupied_orbitals {
                for a in 0..virtual_orbitals {
                    for b in 0..virtual_orbitals {
                        let tbar = 2.0 * amplitudes[(i, j, a, b)] - amplitudes[(i, j, b, a)];
                        spin_adapted_amplitudes[(i, j, a, b)] = tbar;
                        let integral = kvv[(i, a, j, b)];
                        opposite_spin_energy += integral * amplitudes[(i, j, a, b)];
                        same_spin_energy +=
                            integral * (amplitudes[(i, j, a, b)] - amplitudes[(i, j, b, a)]);
                    }
                }
            }
        }

        Ok(Self {
            kvv,
            kvo,
            amplitudes,
            spin_adapted_amplitudes,
            occupied_orbitals,
            virtual_orbitals,
            correlation_energy: opposite_spin_energy + same_spin_energy,
            opposite_spin_energy,
            same_spin_energy,
            smallest_denominator,
            transformation_seconds: 0.0,
            amplitude_formation_seconds: amplitude_start.elapsed().as_secs_f64(),
        })
    }

    pub(crate) fn occupied_orbitals(&self) -> usize {
        self.occupied_orbitals
    }

    pub(crate) fn virtual_orbitals(&self) -> usize {
        self.virtual_orbitals
    }

    pub(crate) fn correlation_energy(&self) -> f64 {
        self.correlation_energy
    }

    pub(crate) fn opposite_spin_energy(&self) -> f64 {
        self.opposite_spin_energy
    }

    pub(crate) fn same_spin_energy(&self) -> f64 {
        self.same_spin_energy
    }

    pub(crate) fn smallest_denominator(&self) -> f64 {
        self.smallest_denominator
    }

    pub(crate) fn transformation_seconds(&self) -> f64 {
        self.transformation_seconds
    }

    pub(crate) fn amplitude_formation_seconds(&self) -> f64 {
        self.amplitude_formation_seconds
    }

    /// Amplitude block T(i,j,a,b) for contractions that reach BLAS directly.
    pub(crate) fn amplitude_block(&self) -> &Array4<f64> {
        &self.amplitudes
    }

    /// Spin-adapted amplitude block Tbar(i,j,a,b) in the same layout.
    pub(crate) fn spin_adapted_amplitude_block(&self) -> &Array4<f64> {
        &self.spin_adapted_amplitudes
    }

    /// Mixed integral block Kvo(i,j,a,k) in the same occupied-pair layout.
    pub(crate) fn kvo_block(&self) -> &Array4<f64> {
        &self.kvo
    }

    #[inline]
    pub(crate) fn k(&self, i: usize, j: usize, a: usize, b: usize) -> f64 {
        self.kvv[(i, a, j, b)]
    }

    #[inline]
    pub(crate) fn kvo(&self, i: usize, j: usize, a: usize, k: usize) -> f64 {
        self.kvo[(i, j, a, k)]
    }

    #[inline]
    pub(crate) fn t(&self, i: usize, j: usize, a: usize, b: usize) -> f64 {
        self.amplitudes[(i, j, a, b)]
    }

    #[inline]
    pub(crate) fn tbar(&self, i: usize, j: usize, a: usize, b: usize) -> f64 {
        self.spin_adapted_amplitudes[(i, j, a, b)]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spin_adapted_amplitudes_reproduce_the_existing_closed_shell_energy() {
        let occupied = 2usize;
        let virtuals = 3usize;
        let kvv = Array4::from_shape_fn((occupied, virtuals, occupied, virtuals), |index| {
            let (i, a, j, b) = index;
            (3 + 5 * i + 7 * a + 11 * j + 13 * b) as f64 / 101.0
        });
        let kvo = Array4::zeros((occupied, occupied, virtuals, occupied));
        let energies = [-1.2, -0.7, 0.2, 0.8, 1.4];
        let pairs =
            Mp2PairStore::from_transformed_blocks(kvv.clone(), kvo, &energies, occupied, 1.0e-12)
                .unwrap();

        let mut direct = 0.0;
        for i in 0..occupied {
            for j in 0..occupied {
                for a in 0..virtuals {
                    for b in 0..virtuals {
                        let denominator = energies[i] + energies[j]
                            - energies[occupied + a]
                            - energies[occupied + b];
                        let coulomb = kvv[(i, a, j, b)];
                        let exchange = kvv[(i, b, j, a)];
                        direct += coulomb * (2.0 * coulomb - exchange) / denominator;
                    }
                }
            }
        }
        assert!((pairs.correlation_energy() - direct).abs() < 1.0e-14);
    }
}
