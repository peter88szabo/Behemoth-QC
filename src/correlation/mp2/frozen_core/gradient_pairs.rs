//! Integral and amplitude blocks for a frozen-core MP2 gradient.
//!
//! The energy needs only the active occupied--virtual block.  Its analytical
//! gradient additionally needs integrals coupling frozen and active occupied
//! orbitals and mixed integrals whose final occupied index spans the complete
//! RHF occupied space.  Keeping these blocks in a frozen-core-specific type
//! leaves the established all-electron pair store unchanged.

use std::time::Instant;

use anyhow::{anyhow, bail, Result};
use ndarray::{Array2, Array4};

use crate::hamiltonian::hartree_fock::RhfResult;
use crate::integrals::ao_to_mo::transform_ao_eri_block_with_memory;

use super::orbital_spaces::FrozenCoreOrbitalSpaces;

/// Selected MP2 integrals and amplitudes in compact local orbital spaces.
pub(crate) struct FrozenCoreGradientPairs {
    /// Chemists-notation integrals K(i,a,j,b) over active occupied orbitals.
    kvv: Array4<f64>,
    /// Mixed integrals Kvo(i,j,a,I) = (i a|I j), with I all occupied.
    kvo: Array4<f64>,
    /// Core-containing integrals Kca(K,a,j,b) = (K a|j b).
    core_active: Array4<f64>,
    amplitudes: Array4<f64>,
    spin_adapted_amplitudes: Array4<f64>,
    active_occupied_mos: Vec<usize>,
    frozen_occupied_mos: Vec<usize>,
    virtual_mos: Vec<usize>,
    total_occupied_orbitals: usize,
    correlation_energy: f64,
    opposite_spin_energy: f64,
    same_spin_energy: f64,
    smallest_denominator: f64,
    transformation_seconds: f64,
    amplitude_formation_seconds: f64,
}

impl FrozenCoreGradientPairs {
    /// Builds exactly the integral classes required by the frozen-core gradient.
    pub(crate) fn build(
        reference: &RhfResult,
        spaces: &FrozenCoreOrbitalSpaces,
        denominator_tolerance: f64,
        max_memory_mb: usize,
    ) -> Result<Self> {
        let packed = reference
            .packed_ao_electron_repulsion_integrals
            .as_ref()
            .ok_or_else(|| anyhow!("frozen-core MP2 gradients require retained packed AO ERIs"))?;
        let nocc = reference.occupied_orbitals;
        let nmo = reference.molecular_orbitals.ncols();
        if spaces.total_occupied_orbitals() != nocc || spaces.total_orbitals() != nmo {
            bail!("frozen-core gradient orbital spaces do not match the RHF reference");
        }

        // A common compact ordering supports both the usual lowest-core choice
        // and an explicit noncontiguous frozen-MO list:
        //
        //     frozen occupied | active occupied | all virtual
        //
        // Every transformed block can consequently use checked contiguous
        // ranges while absolute canonical MO labels remain stored separately.
        let coefficients = compact_gradient_coefficients(reference, spaces)?;
        let nfrozen = spaces.frozen_occupied().len();
        let nactive = spaces.active_occupied().len();
        let nvir = spaces.active_virtual().len();
        let active_start = nfrozen;
        let virtual_start = nocc;

        let transformation_start = Instant::now();
        let kvv = transform_ao_eri_block_with_memory(
            packed,
            &coefficients,
            active_start..nocc,
            virtual_start..nmo,
            active_start..nocc,
            virtual_start..nmo,
            max_memory_mb,
        )?;

        // The raw order is i,a,I,j.  Reorder once into the pair-oriented
        // i,j,a,I layout used by the AO-direct gradient contractions.
        let raw_kvo = transform_ao_eri_block_with_memory(
            packed,
            &coefficients,
            active_start..nocc,
            virtual_start..nmo,
            0..nocc,
            active_start..nocc,
            max_memory_mb,
        )?;
        let mut kvo = Array4::<f64>::zeros((nactive, nactive, nvir, nocc));
        for i in 0..nactive {
            for j in 0..nactive {
                for a in 0..nvir {
                    for occupied in 0..nocc {
                        kvo[(i, j, a, occupied)] = raw_kvo[(i, a, occupied, j)];
                    }
                }
            }
        }

        // This block is absent from a frozen-core energy calculation but is
        // indispensable for the core--active occupied density P(K,i).
        let core_active = transform_ao_eri_block_with_memory(
            packed,
            &coefficients,
            0..nfrozen,
            virtual_start..nmo,
            active_start..nocc,
            virtual_start..nmo,
            max_memory_mb,
        )?;
        let transformation_seconds = transformation_start.elapsed().as_secs_f64();

        let amplitude_start = Instant::now();
        let mut amplitudes = Array4::<f64>::zeros((nactive, nactive, nvir, nvir));
        let mut spin_adapted_amplitudes = amplitudes.clone();
        let mut smallest_denominator = f64::INFINITY;
        let mut opposite_spin_energy = 0.0;
        let mut same_spin_energy = 0.0;

        for (i, &i_mo) in spaces.active_occupied().iter().enumerate() {
            for (j, &j_mo) in spaces.active_occupied().iter().enumerate() {
                for (a, &a_mo) in spaces.active_virtual().iter().enumerate() {
                    for (b, &b_mo) in spaces.active_virtual().iter().enumerate() {
                        let denominator = reference.orbital_energies[i_mo]
                            + reference.orbital_energies[j_mo]
                            - reference.orbital_energies[a_mo]
                            - reference.orbital_energies[b_mo];
                        let magnitude = denominator.abs();
                        if magnitude < denominator_tolerance {
                            bail!(
                                "frozen-core MP2 denominator below tolerance for orbitals i={}, j={}, a={}, b={}: {:.6e} Hartree",
                                i_mo + 1,
                                j_mo + 1,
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

        for i in 0..nactive {
            for j in 0..nactive {
                for a in 0..nvir {
                    for b in 0..nvir {
                        let t = amplitudes[(i, j, a, b)];
                        let exchanged = amplitudes[(i, j, b, a)];
                        spin_adapted_amplitudes[(i, j, a, b)] = 2.0 * t - exchanged;
                        let integral = kvv[(i, a, j, b)];
                        opposite_spin_energy += integral * t;
                        same_spin_energy += integral * (t - exchanged);
                    }
                }
            }
        }
        let amplitude_formation_seconds = amplitude_start.elapsed().as_secs_f64();

        Ok(Self {
            kvv,
            kvo,
            core_active,
            amplitudes,
            spin_adapted_amplitudes,
            active_occupied_mos: spaces.active_occupied().to_vec(),
            frozen_occupied_mos: spaces.frozen_occupied().to_vec(),
            virtual_mos: spaces.active_virtual().to_vec(),
            total_occupied_orbitals: nocc,
            correlation_energy: opposite_spin_energy + same_spin_energy,
            opposite_spin_energy,
            same_spin_energy,
            smallest_denominator,
            transformation_seconds,
            amplitude_formation_seconds,
        })
    }

    /// Forms the symmetric occupied-space correlation density P(K,i).
    ///
    /// This is Eq. 176 of Aikens et al.  The returned matrix is expressed in
    /// the complete canonical occupied MO basis and has zero core--core and
    /// active--active elements; those latter blocks are built separately from
    /// the ordinary MP2 amplitudes.
    pub(crate) fn core_active_density(
        &self,
        orbital_energies: &[f64],
        denominator_tolerance: f64,
    ) -> Result<Array2<f64>> {
        let mut density =
            Array2::<f64>::zeros((self.total_occupied_orbitals, self.total_occupied_orbitals));
        for (core_local, &core_mo) in self.frozen_occupied_mos.iter().enumerate() {
            for (i, &i_mo) in self.active_occupied_mos.iter().enumerate() {
                let gap = orbital_energies[i_mo] - orbital_energies[core_mo];
                if gap.abs() < denominator_tolerance {
                    bail!(
                        "frozen-core occupied energy gap below tolerance for orbitals K={} and i={}: {:.6e} Hartree",
                        core_mo + 1,
                        i_mo + 1,
                        gap
                    );
                }
                let mut contraction = 0.0;
                for j in 0..self.active_occupied_orbitals() {
                    for a in 0..self.virtual_orbitals() {
                        for b in 0..self.virtual_orbitals() {
                            contraction +=
                                self.tbar(i, j, a, b) * self.core_active[(core_local, a, j, b)];
                        }
                    }
                }
                let value = 2.0 * contraction / gap;
                density[(core_mo, i_mo)] = value;
                density[(i_mo, core_mo)] = value;
            }
        }
        Ok(density)
    }

    pub(crate) fn active_occupied_orbitals(&self) -> usize {
        self.active_occupied_mos.len()
    }

    pub(crate) fn total_occupied_orbitals(&self) -> usize {
        self.total_occupied_orbitals
    }

    pub(crate) fn virtual_orbitals(&self) -> usize {
        self.virtual_mos.len()
    }

    pub(crate) fn active_occupied_mos(&self) -> &[usize] {
        &self.active_occupied_mos
    }

    pub(crate) fn frozen_occupied_mos(&self) -> &[usize] {
        &self.frozen_occupied_mos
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

    /// Active amplitude block T(i,j,a,b) for contractions that reach BLAS.
    pub(crate) fn amplitude_block(&self) -> &Array4<f64> {
        &self.amplitudes
    }

    /// Active spin-adapted amplitude block Tbar(i,j,a,b) in the same layout.
    pub(crate) fn spin_adapted_amplitude_block(&self) -> &Array4<f64> {
        &self.spin_adapted_amplitudes
    }

    /// Mixed block Kvo(i,j,a,I) with I running over all occupied orbitals.
    pub(crate) fn kvo_block(&self) -> &Array4<f64> {
        &self.kvo
    }

    #[inline]
    pub(crate) fn t(&self, i: usize, j: usize, a: usize, b: usize) -> f64 {
        self.amplitudes[(i, j, a, b)]
    }

    #[inline]
    pub(crate) fn tbar(&self, i: usize, j: usize, a: usize, b: usize) -> f64 {
        self.spin_adapted_amplitudes[(i, j, a, b)]
    }

    #[inline]
    pub(crate) fn kvo(&self, i: usize, j: usize, a: usize, occupied: usize) -> f64 {
        self.kvo[(i, j, a, occupied)]
    }
}

fn compact_gradient_coefficients(
    reference: &RhfResult,
    spaces: &FrozenCoreOrbitalSpaces,
) -> Result<Array2<f64>> {
    let coefficients = &reference.molecular_orbitals;
    if coefficients.ncols() != spaces.total_orbitals() {
        bail!("frozen-core gradient coefficients do not match the orbital partition");
    }
    let mut ordering = Vec::with_capacity(spaces.total_orbitals());
    ordering.extend_from_slice(spaces.frozen_occupied());
    ordering.extend_from_slice(spaces.active_occupied());
    ordering.extend_from_slice(spaces.active_virtual());
    let mut compact = Array2::<f64>::zeros(coefficients.dim());
    for (target, &source) in ordering.iter().enumerate() {
        for ao in 0..coefficients.nrows() {
            compact[(ao, target)] = coefficients[(ao, source)];
        }
    }
    Ok(compact)
}
