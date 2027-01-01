//! RI factors, amplitudes, and selected fitted integrals for a frozen-core gradient.

use std::time::Instant;

use anyhow::{bail, Result};
use ndarray::{s, Array2, Array4};
use rayon::prelude::*;

use crate::correlation::mp2::frozen_core::FrozenCoreOrbitalSpaces;
use crate::hamiltonian::hartree_fock::RhfResult;
use crate::integrals::ri_three_center::PackedThreeCenterIntegrals;
use crate::numeric::linalg::{Backend, LinAlg};
use crate::numeric::memory::{array_bytes, MemoryBudget};

use super::factors::{transform_retained_ao_index, transform_three_center_left_to_ao};
use super::metric::CoulombMetricFactor;

/// Integral adjoints contracted with derivative three-center and metric blocks.
pub(crate) struct FittedIntegralAdjoints {
    pub(crate) three_center: Array2<f64>,
    pub(crate) metric: Array2<f64>,
}

/// Fitted integral blocks and stationary MP2 amplitudes.
pub(crate) struct RiGradientPairs {
    kvo: Array4<f64>,
    core_active: Array4<f64>,
    amplitudes: Array4<f64>,
    spin_adapted_amplitudes: Array4<f64>,
    active_ov_factors: Array2<f64>,
    raw_active_ov: Array2<f64>,
    whitened_mo_ao: Array2<f64>,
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

impl RiGradientPairs {
    /// Builds every fitted block needed by the frozen-core stationary Lagrangian.
    ///
    /// The active factors and pair matrices follow Hattig et al., Phys. Chem.
    /// Chem. Phys. 8, 1159 (2006), DOI 10.1039/B515355G, Eqs. 2 through 4 and 10.
    /// Frozen-active blocks follow the general frozen-core construction of
    /// DiStasio et al., Journal of Computational Chemistry 28, 839 (2007),
    /// DOI 10.1002/jcc.20604, Eqs. 6 through 9 and 22.
    pub(crate) fn build(
        reference: &RhfResult,
        spaces: &FrozenCoreOrbitalSpaces,
        integrals: &PackedThreeCenterIntegrals,
        metric: &CoulombMetricFactor,
        denominator_tolerance: f64,
        max_memory_mb: usize,
    ) -> Result<Self> {
        let nao = reference.molecular_orbitals.nrows();
        let nmo = reference.molecular_orbitals.ncols();
        let nocc = reference.occupied_orbitals;
        let nactive = spaces.active_occupied().len();
        let nfrozen = spaces.frozen_occupied().len();
        let nvir = spaces.active_virtual().len();
        if integrals.number_of_aos() != nao
            || spaces.total_orbitals() != nmo
            || spaces.total_occupied_orbitals() != nocc
        {
            bail!("RI gradient factors do not match the RHF orbital spaces");
        }

        let transformation_start = Instant::now();
        let all_mos = (0..nmo).collect::<Vec<_>>();
        let raw_mo_ao = transform_three_center_left_to_ao(
            integrals,
            &reference.molecular_orbitals,
            &all_mos,
            max_memory_mb,
        )?;
        let whitened_mo_ao = metric.whiten_rows(&raw_mo_ao)?;
        let whitened_mo_virtual = transform_retained_ao_index(
            &whitened_mo_ao,
            nmo,
            &reference.molecular_orbitals,
            spaces.active_virtual(),
        )?;
        let raw_mo_virtual = transform_retained_ao_index(
            &raw_mo_ao,
            nmo,
            &reference.molecular_orbitals,
            spaces.active_virtual(),
        )?;
        let whitened_mo_active_occupied = transform_retained_ao_index(
            &whitened_mo_ao,
            nmo,
            &reference.molecular_orbitals,
            spaces.active_occupied(),
        )?;
        let rank = metric.rank();
        let dimension = metric.dimension();
        let mut active_ov_factors = Array2::<f64>::zeros((nactive * nvir, rank));
        let mut raw_active_ov = Array2::<f64>::zeros((nactive * nvir, dimension));
        for (i, &i_mo) in spaces.active_occupied().iter().enumerate() {
            for a in 0..nvir {
                active_ov_factors
                    .slice_mut(s![i * nvir + a, ..])
                    .assign(&whitened_mo_virtual.slice(s![i_mo * nvir + a, ..]));
                raw_active_ov
                    .slice_mut(s![i * nvir + a, ..])
                    .assign(&raw_mo_virtual.slice(s![i_mo * nvir + a, ..]));
            }
        }

        let linalg = LinAlg::new(Backend::Auto)?;
        let mut kvv = Array4::<f64>::zeros((nactive, nvir, nactive, nvir));
        for i in 0..nactive {
            let factors_i = active_ov_factors.slice(s![i * nvir..(i + 1) * nvir, ..]);
            for j in 0..nactive {
                let factors_j = active_ov_factors.slice(s![j * nvir..(j + 1) * nvir, ..]);
                let pair = linalg.matmul_transpose_right_views(factors_i.view(), factors_j.view());
                for a in 0..nvir {
                    for b in 0..nvir {
                        kvv[(i, a, j, b)] = pair[(a, b)];
                    }
                }
            }
        }

        let mut kvo = Array4::<f64>::zeros((nactive, nactive, nvir, nocc));
        for i in 0..nactive {
            for j in 0..nactive {
                for a in 0..nvir {
                    let left = active_ov_factors.row(i * nvir + a);
                    for occupied_mo in 0..nocc {
                        let right = whitened_mo_active_occupied.row(occupied_mo * nactive + j);
                        kvo[(i, j, a, occupied_mo)] = linalg.cdot(left, right);
                    }
                }
            }
        }

        let mut core_active = Array4::<f64>::zeros((nfrozen, nvir, nactive, nvir));
        for (core, &core_mo) in spaces.frozen_occupied().iter().enumerate() {
            for a in 0..nvir {
                let left = whitened_mo_virtual.row(core_mo * nvir + a);
                for j in 0..nactive {
                    for b in 0..nvir {
                        core_active[(core, a, j, b)] =
                            linalg.cdot(left, active_ov_factors.row(j * nvir + b));
                    }
                }
            }
        }
        let transformation_seconds = transformation_start.elapsed().as_secs_f64();

        let amplitude_start = Instant::now();
        let mut amplitudes = Array4::<f64>::zeros((nactive, nactive, nvir, nvir));
        let mut spin_adapted_amplitudes = amplitudes.clone();
        let mut smallest_denominator = f64::INFINITY;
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
                                "RI-MP2 denominator below tolerance for orbitals i={}, j={}, a={}, b={}: {:.6e} Hartree",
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
        let mut opposite_spin_energy = 0.0;
        let mut same_spin_energy = 0.0;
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
            kvo,
            core_active,
            amplitudes,
            spin_adapted_amplitudes,
            active_ov_factors,
            raw_active_ov,
            whitened_mo_ao,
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

    /// Forms explicit derivative-integral adjoints for J and V.
    ///
    /// This is the analytic reverse contraction described by Hattig et al.,
    /// DOI 10.1039/B515355G, Eqs. 7 through 10, and equivalently by the fitted
    /// identity in Bozkaya, Journal of Chemical Physics 141, 124108 (2014),
    /// DOI 10.1063/1.4896235. The Cholesky factor itself is not differentiated.
    pub(crate) fn fitted_integral_adjoints(
        &self,
        reference: &RhfResult,
        metric: &CoulombMetricFactor,
        max_memory_mb: usize,
    ) -> Result<FittedIntegralAdjoints> {
        let nactive = self.active_occupied_orbitals();
        let nvir = self.virtual_orbitals();
        let pair_count = nactive * nvir;
        let naux = metric.dimension();
        let mut k_bar = Array2::<f64>::zeros((pair_count, pair_count));
        for i in 0..nactive {
            for j in 0..nactive {
                for a in 0..nvir {
                    for b in 0..nvir {
                        k_bar[(i * nvir + a, j * nvir + b)] = 2.0 * self.tbar(i, j, a, b);
                    }
                }
            }
        }
        let inverse_rows = metric.apply_inverse_right(&self.raw_active_ov)?;
        let linalg = LinAlg::new(Backend::Auto)?;
        let symmetric_k_bar = &k_bar + &k_bar.t();
        let mo_three_center_bar = linalg.matmul(&symmetric_k_bar, &inverse_rows);
        let kbar_inverse = linalg.matmul(&k_bar, &inverse_rows);
        let mut metric_bar = linalg.matmul_views(inverse_rows.t(), kbar_inverse.view());
        metric_bar.mapv_inplace(|value| -value);
        for p in 0..naux {
            for q in 0..p {
                let value = 0.5 * (metric_bar[(p, q)] + metric_bar[(q, p)]);
                metric_bar[(p, q)] = value;
                metric_bar[(q, p)] = value;
            }
        }

        let three_center_bar = back_transform_three_center_adjoint(
            &reference.molecular_orbitals,
            &self.active_occupied_mos,
            &self.virtual_mos,
            &mo_three_center_bar,
            max_memory_mb,
        )?;
        Ok(FittedIntegralAdjoints {
            three_center: three_center_bar,
            metric: metric_bar,
        })
    }

    /// Symmetric frozen-active occupied density from fitted core-containing ERIs.
    pub(crate) fn core_active_density(
        &self,
        orbital_energies: &[f64],
        denominator_tolerance: f64,
    ) -> Result<Array2<f64>> {
        let mut density =
            Array2::<f64>::zeros((self.total_occupied_orbitals, self.total_occupied_orbitals));
        for (core, &core_mo) in self.frozen_occupied_mos.iter().enumerate() {
            for (i, &i_mo) in self.active_occupied_mos.iter().enumerate() {
                let gap = orbital_energies[i_mo] - orbital_energies[core_mo];
                if gap.abs() < denominator_tolerance {
                    bail!("RI frozen-active occupied energy gap is below tolerance");
                }
                let mut contraction = 0.0;
                for j in 0..self.active_occupied_orbitals() {
                    for a in 0..self.virtual_orbitals() {
                        for b in 0..self.virtual_orbitals() {
                            contraction +=
                                self.tbar(i, j, a, b) * self.core_active[(core, a, j, b)];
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
    pub(crate) const fn total_occupied_orbitals(&self) -> usize {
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
    pub(crate) const fn correlation_energy(&self) -> f64 {
        self.correlation_energy
    }
    pub(crate) const fn opposite_spin_energy(&self) -> f64 {
        self.opposite_spin_energy
    }
    pub(crate) const fn same_spin_energy(&self) -> f64 {
        self.same_spin_energy
    }
    pub(crate) const fn smallest_denominator(&self) -> f64 {
        self.smallest_denominator
    }
    pub(crate) const fn transformation_seconds(&self) -> f64 {
        self.transformation_seconds
    }
    pub(crate) const fn amplitude_formation_seconds(&self) -> f64 {
        self.amplitude_formation_seconds
    }
    pub(crate) fn active_ov_factors(&self) -> &Array2<f64> {
        &self.active_ov_factors
    }
    pub(crate) fn whitened_mo_ao(&self) -> &Array2<f64> {
        &self.whitened_mo_ao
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

/// Back-transforms the occupied-virtual adjoint from the MO pair basis to the
/// packed AO pair basis.
///
/// The two successive coefficient contractions are the reverse of the
/// three-center transformation in Hattig et al., Phys. Chem. Chem. Phys. 8, 1159
/// (2006), DOI 10.1039/B515355G. Expressing both contractions as matrix
/// products removes the deeply nested scalar contraction from the gradient
/// path. Independent virtual and AO slices are evaluated by Rayon, while the
/// final packed assembly has a fixed order and therefore needs no locks.
fn back_transform_three_center_adjoint(
    molecular_orbitals: &Array2<f64>,
    active_occupied_mos: &[usize],
    virtual_mos: &[usize],
    mo_three_center_bar: &Array2<f64>,
    max_memory_mb: usize,
) -> Result<Array2<f64>> {
    let nao = molecular_orbitals.nrows();
    let nactive = active_occupied_mos.len();
    let nvir = virtual_mos.len();
    let naux = mo_three_center_bar.ncols();
    let pair_rows = nao * (nao + 1) / 2;
    if mo_three_center_bar.nrows() != nactive * nvir {
        bail!("three-center MO adjoint has inconsistent dimensions");
    }

    let budget = MemoryBudget::from_megabytes(max_memory_mb)?;
    let first_elements = nvir
        .checked_mul(nao)
        .and_then(|value| value.checked_mul(naux));
    let second_elements = nao
        .checked_mul(nao)
        .and_then(|value| value.checked_mul(naux));
    let staged_bytes = first_elements
        .and_then(array_bytes::<f64>)
        .and_then(|first| {
            second_elements
                .and_then(array_bytes::<f64>)
                .and_then(|second| first.checked_add(second))
        });
    if !staged_bytes
        .map(|bytes| bytes <= budget.max_bytes())
        .unwrap_or(false)
    {
        return back_transform_three_center_adjoint_low_memory(
            molecular_orbitals,
            active_occupied_mos,
            virtual_mos,
            mo_three_center_bar,
        );
    }

    let mut occupied_coefficients = Array2::<f64>::zeros((nao, nactive));
    for (i, &mo) in active_occupied_mos.iter().enumerate() {
        occupied_coefficients
            .column_mut(i)
            .assign(&molecular_orbitals.column(mo));
    }
    let mut virtual_coefficients = Array2::<f64>::zeros((nao, nvir));
    for (a, &mo) in virtual_mos.iter().enumerate() {
        virtual_coefficients
            .column_mut(a)
            .assign(&molecular_orbitals.column(mo));
    }

    // First contraction: T(a,mu,P) is the occupied coefficient contraction.
    let first_stage = (0..nvir)
        .into_par_iter()
        .map(|a| -> Result<Array2<f64>> {
            let mut mo_slice = Array2::<f64>::zeros((nactive, naux));
            for i in 0..nactive {
                mo_slice
                    .row_mut(i)
                    .assign(&mo_three_center_bar.row(i * nvir + a));
            }
            let linalg = LinAlg::new(Backend::Auto)?;
            Ok(linalg.matmul(&occupied_coefficients, &mo_slice))
        })
        .collect::<Result<Vec<_>>>()?;

    // Second contraction: A(mu,nu,P) is the virtual coefficient contraction.
    let ao_slices = (0..nao)
        .into_par_iter()
        .map(|mu| -> Result<Array2<f64>> {
            let mut virtual_slice = Array2::<f64>::zeros((nvir, naux));
            for a in 0..nvir {
                virtual_slice.row_mut(a).assign(&first_stage[a].row(mu));
            }
            let linalg = LinAlg::new(Backend::Auto)?;
            Ok(linalg.matmul(&virtual_coefficients, &virtual_slice))
        })
        .collect::<Result<Vec<_>>>()?;

    let mut packed = Array2::<f64>::zeros((pair_rows, naux));
    for mu in 0..nao {
        for nu in 0..=mu {
            let pair = ao_pair_index(mu, nu);
            for auxiliary in 0..naux {
                packed[(pair, auxiliary)] = ao_slices[mu][(nu, auxiliary)]
                    + if mu == nu {
                        0.0
                    } else {
                        ao_slices[nu][(mu, auxiliary)]
                    };
            }
        }
    }
    Ok(packed)
}

/// Low-memory reference contraction used when the staged matrix products do
/// not fit inside the caller's memory target.
fn back_transform_three_center_adjoint_low_memory(
    molecular_orbitals: &Array2<f64>,
    active_occupied_mos: &[usize],
    virtual_mos: &[usize],
    mo_three_center_bar: &Array2<f64>,
) -> Result<Array2<f64>> {
    let nao = molecular_orbitals.nrows();
    let nvir = virtual_mos.len();
    let naux = mo_three_center_bar.ncols();
    if mo_three_center_bar.nrows() != active_occupied_mos.len() * nvir {
        bail!("three-center MO adjoint has inconsistent dimensions");
    }

    let pair_rows = nao * (nao + 1) / 2;
    let mut packed = Array2::<f64>::zeros((pair_rows, naux));
    for mu in 0..nao {
        for nu in 0..=mu {
            let pair = ao_pair_index(mu, nu);
            for auxiliary in 0..naux {
                let mut value = 0.0;
                for (i, &i_mo) in active_occupied_mos.iter().enumerate() {
                    for (a, &a_mo) in virtual_mos.iter().enumerate() {
                        let coefficient = molecular_orbitals[(mu, i_mo)]
                            * molecular_orbitals[(nu, a_mo)]
                            + if mu == nu {
                                0.0
                            } else {
                                molecular_orbitals[(nu, i_mo)] * molecular_orbitals[(mu, a_mo)]
                            };
                        value += coefficient * mo_three_center_bar[(i * nvir + a, auxiliary)];
                    }
                }
                packed[(pair, auxiliary)] = value;
            }
        }
    }
    Ok(packed)
}

#[inline]
fn ao_pair_index(first: usize, second: usize) -> usize {
    let (larger, smaller) = if first >= second {
        (first, second)
    } else {
        (second, first)
    };
    larger * (larger + 1) / 2 + smaller
}
