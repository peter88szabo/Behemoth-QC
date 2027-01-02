//! RI factors, amplitudes, and selected fitted integrals for a frozen-core gradient.

use std::time::Instant;

use anyhow::{bail, Result};
use ndarray::{s, Array2, Array4, Axis};
use rayon::prelude::*;

use crate::correlation::mp2::frozen_core::FrozenCoreOrbitalSpaces;
use crate::hamiltonian::hartree_fock::RhfResult;
use crate::integrals::ri_three_center::PackedThreeCenterIntegrals;
use crate::numeric::linalg::{Backend, LinAlg};
use crate::numeric::memory::{packed_eri_bytes, MemoryBudget};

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
        // Only the *half* transform is needed for all MOs in the
        // overlap source. Both fully transformed blocks have an occupied
        // left leg. Never construct or copy a (virtual,virtual,Q) table.
        let raw_mo_virtual = transform_retained_ao_index(
            raw_mo_ao.slice(s![..nocc * nao, ..]),
            nocc,
            &reference.molecular_orbitals,
            spaces.active_virtual(),
        )?;
        // The raw occupied-virtual rows are now separate. Whiten the
        // large (all MO,AO,Q) panel in its original allocation.
        let whitened_mo_ao = metric.whiten_rows_owned(raw_mo_ao)?;
        let whitened_mo_virtual = transform_retained_ao_index(
            whitened_mo_ao.slice(s![..nocc * nao, ..]),
            nocc,
            &reference.molecular_orbitals,
            spaces.active_virtual(),
        )?;
        let whitened_mo_active_occupied = transform_retained_ao_index(
            whitened_mo_ao.slice(s![..nocc * nao, ..]),
            nocc,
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

        drop(raw_mo_virtual);
        // A virtual row and all occupied partners share the auxiliary
        // index. Contract each (i,j) slab directly into the final buffer
        // instead of dispatching one vector dot product per (i,j,a,k).
        // The same layout exposes a whole (a,jb) block for each frozen
        // orbital. Keep the actual MO numbers for non-contiguous cores.
        let mut kvo = Array4::<f64>::zeros((nactive, nactive, nvir, nocc));
        let mut core_active = Array4::<f64>::zeros((nfrozen, nvir, nactive, nvir));
        if nactive != 0 && nvir != 0 {
            use ndarray::linalg::general_mat_mul;
            let _guard = crate::numeric::blas_threads::SingleThreadedBlas::acquire();
            kvo.view_mut()
                .into_shape((nactive * nactive, nvir, nocc))?
                .axis_iter_mut(Axis(0))
                .into_par_iter()
                .enumerate()
                .for_each(|(p, mut out)| {
                    let (i, j) = (p / nactive, p % nactive);
                    let left = active_ov_factors.slice(s![i * nvir..(i + 1) * nvir, ..]);
                    let right = whitened_mo_active_occupied.slice(s![j..;nactive,..]);
                    general_mat_mul(1., &left, &right.t(), 0., &mut out);
                });
            core_active
                .view_mut()
                .into_shape((nfrozen, nvir, nactive * nvir))?
                .axis_iter_mut(Axis(0))
                .into_par_iter()
                .enumerate()
                .for_each(|(core, mut out)| {
                    let i = spaces.frozen_occupied()[core];
                    let left = whitened_mo_virtual.slice(s![i * nvir..(i + 1) * nvir, ..]);
                    general_mat_mul(1., &left, &active_ov_factors.t(), 0., &mut out);
                });
        }
        drop((whitened_mo_virtual, whitened_mo_active_occupied));
        let transformation_seconds = transformation_start.elapsed().as_secs_f64();

        let amplitude_start = Instant::now();
        let mut amplitudes = Array4::<f64>::zeros((nactive, nactive, nvir, nvir));
        let mut spin_adapted_amplitudes = amplitudes.clone();
        let energy = super::energy::evaluate_pairs(
            &active_ov_factors,
            &reference.orbital_energies,
            spaces,
            denominator_tolerance,
            Some((
                amplitudes.as_slice_mut().unwrap(),
                spin_adapted_amplitudes.as_slice_mut().unwrap(),
            )),
        )?;
        let smallest_denominator = energy.smallest_denominator;
        let opposite_spin_energy = energy.opposite_spin;
        let same_spin_energy = energy.same_spin;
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
    pub(crate) fn into_fitted_integral_adjoints(
        self,
        reference: &RhfResult,
        metric: &CoulombMetricFactor,
        max_memory_mb: usize,
    ) -> Result<FittedIntegralAdjoints> {
        let naux = metric.dimension();
        metric.validate_derivative_domain()?;
        // Only the symmetric part of Kbar enters a symmetric metric
        // differential. Reuse Bbar=(Kbar+Kbar^t)U for -U^t Bbar/2,
        // avoiding two (ov)^2 copies and the second Kbar U product.
        let weight = |u: &Array2<f64>| self.contract_amplitudes(u, true);
        let (mo_three_center_bar, mut metric_bar) = if metric.rank() == naux {
            let u = metric.apply_inverse_right(&self.raw_active_ov)?;
            let b = weight(&u);
            let v = metric.full_rank_adjoint(&u, &b);
            (b, v)
        } else {
            let sp = metric.spatial_inverse_weighted(&self.raw_active_ov, 0, weight)?;
            (sp.weighted_solution(), sp.adjoint())
        };
        for p in 0..naux {
            for q in 0..p {
                let value = 0.5 * (metric_bar[(p, q)] + metric_bar[(q, p)]);
                metric_bar[(p, q)] = value;
                metric_bar[(q, p)] = value;
            }
        }

        // The metric differential is now complete. Retain the two
        // small orbital index lists and retire the last pair arrays
        // before allocating the packed derivative coefficient matrix.
        drop((
            self.kvo,
            self.core_active,
            self.amplitudes,
            self.spin_adapted_amplitudes,
            self.active_ov_factors,
            self.raw_active_ov,
            self.whitened_mo_ao,
        ));
        let three_center_bar = back_transform_three_center_adjoint(
            reference,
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

    /// Contract tbar(i,j,a,b) with an (jb,Q) factor, with b fastest
    /// in each virtual slice. For the energy differential use
    /// 2[tbar(ia,jb)+tbar(jb,ia)]. Workers own disjoint result rows,
    /// sharing the existing 128-row packing budget. The integral factors
    /// have units of sqrt(Eh) for the orbital response, and metric-solved
    /// three-centre units for the integral derivative.
    pub(crate) fn contract_amplitudes(&self, u: &Array2<f64>, energy_adjoint: bool) -> Array2<f64> {
        use crate::numeric::{
            blas_threads::SingleThreadedBlas, tensor_contractions::row_major_gemm,
        };
        let nv = self.virtual_orbitals();
        let m = self.active_occupied_orbitals() * nv;
        let n = u.ncols();
        assert_eq!(m, u.nrows());
        let mut out = Array2::zeros(u.dim());
        if m == 0 || n == 0 {
            return out;
        }
        let u = u.as_standard_layout();
        let right = u.as_slice().unwrap();
        let _guard = SingleThreadedBlas::acquire();
        let rows = (128 / rayon::current_num_threads()).max(1);
        let packed = self.spin_adapted_amplitudes.as_slice().unwrap();
        // Bound memory even on machines with more workers than rows
        // in a complete tile.
        for (start, wave) in out.as_slice_mut().unwrap().chunks_mut(128 * n).enumerate() {
            wave.par_chunks_mut(rows * n).enumerate().for_each_init(
                || vec![0.; rows * m],
                |tile, (index, block)| {
                    let count = block.len() / n;
                    for (p, row) in tile.chunks_exact_mut(m).take(count).enumerate() {
                        let ia = start * 128 + index * rows + p;
                        let (i, a) = (ia / nv, ia % nv);
                        for (j, chunk) in row.chunks_exact_mut(nv).enumerate() {
                            let ab = i * m * nv + j * nv * nv + a * nv;
                            let original = &packed[ab..ab + nv];
                            if energy_adjoint {
                                let ba = j * m * nv + i * nv * nv + a;
                                for b in 0..nv {
                                    chunk[b] = 2. * (original[b] + packed[ba + b * nv]);
                                }
                            } else {
                                chunk.copy_from_slice(original);
                            }
                        }
                    }
                    row_major_gemm(
                        false, false, count, n, m, 1., tile, m, right, n, 0., block, n,
                    );
                },
            );
        }
        out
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

/// Apply the adjoint of the two orbital transformations in Hättig et al.,
/// Phys. Chem. Chem. Phys. 8, 1159 (2006), DOI 10.1039/B515355G. Each
/// auxiliary column is independent. A worker forms C_o Z_Q C_v^t and
/// compresses it to unique AO pairs before starting the next column.
/// No (AO,AO,Q) or (virtual,AO,Q) history is retained. The metric adjoint
/// is contracted separately in the same Coulomb metric as the energy.
fn back_transform_three_center_adjoint(
    reference: &RhfResult,
    active_occupied_mos: &[usize],
    virtual_mos: &[usize],
    mo_three_center_bar: &Array2<f64>,
    max_memory_mb: usize,
) -> Result<Array2<f64>> {
    let c = &reference.molecular_orbitals;
    let n = c.nrows();
    let naux = mo_three_center_bar.ncols();
    let pairs = n * (n + 1) / 2;
    if naux == 0 || mo_three_center_bar.nrows() != active_occupied_mos.len() * virtual_mos.len() {
        bail!("three-center MO adjoint has inconsistent dimensions");
    }

    // Only the ordinary RHF driver enters here. Include its resident
    // integrals once, the output, metric and density matrices, and the
    // small products of every concurrent column transform. All pair
    // histories were dropped before this call.
    let budget = MemoryBudget::from_megabytes(max_memory_mb)?;
    let eri = if reference.packed_ao_electron_repulsion_integrals.is_some() {
        packed_eri_bytes(n).ok_or_else(|| anyhow::anyhow!("RI-MP2 packed ERI size overflow"))?
    } else {
        0
    };
    let n2 = (n as u128).pow(2);
    let a = naux as u128;
    let fixed = eri as u128
        + 8 * (reference.ao_electron_repulsion_integrals.len() as u128
            + mo_three_center_bar.len() as u128
            + pairs as u128 * a
            + 6 * a * a
            + 48 * n2);
    let worker = 8 * 5 * n2;
    let room = (budget.max_bytes() as u128).saturating_sub(fixed);
    let workers = rayon::current_num_threads()
        .min(naux)
        .min((room / worker.max(1)) as usize);
    if workers == 0 {
        bail!("RI-MP2 adjoint needs at least {:.1} MiB including the RHF reference, exceeding the {max_memory_mb} MiB limit",
            (fixed + worker) as f64 / 1048576.);
    }

    let occupied = c.select(Axis(1), active_occupied_mos);
    let virtuals = c.select(Axis(1), virtual_mos);
    let mut packed = Array2::zeros((pairs, naux));
    let width = naux.div_ceil(workers);
    let l = LinAlg::new(Backend::Auto)?;
    let _guard = crate::numeric::blas_threads::SingleThreadedBlas::acquire();
    packed
        .axis_chunks_iter_mut(Axis(1), width)
        .into_par_iter()
        .enumerate()
        .for_each(|(task, mut block)| {
            let mut column = vec![0.; pairs];
            for (k, mut dest) in block.axis_iter_mut(Axis(1)).enumerate() {
                column.fill(0.);
                super::factors::add_packed_transition_column(
                    &l,
                    &occupied,
                    &virtuals,
                    mo_three_center_bar.column(task * width + k),
                    &mut column,
                );
                for (value, &x) in dest.iter_mut().zip(&column) {
                    *value = x;
                }
            }
        });
    Ok(packed)
}
