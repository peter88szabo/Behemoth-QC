//! Three-center Coulomb integrals and auxiliary Coulomb metrics.
//!
//! The storage layout is a packed symmetric orbital-AO pair followed by a
//! contiguous auxiliary index. This keeps the physically unique three-center
//! data while allowing every auxiliary row needed by an MO transformation to
//! be expanded without recomputing integrals.

use anyhow::{bail, Result};
use ndarray::{Array2, ArrayView2};
use rayon::prelude::*;

use crate::hamiltonian::hartree_fock::RhfBasisRepresentation;
use crate::integrals::cartesian_to_spherical::n_spherical;
use crate::integrals::eri_mcmurchie::ContractedGaussian;
use crate::integrals::eri_obara_saika::{
    hybrid, n_cart, os_shell_from_normalized_ao, OsEngine, OsShell, PreparedOsShellPair,
};
use crate::integrals::eri_spherical::{SphericalEriAlgorithm, SphericalEriEngine};
use crate::molecule::Molecule;
use crate::numeric::parallel::deterministic_cost_balanced_rows;

use super::range_separated::CoulombKernel;
use super::ri_auxiliary_basis::RiAuxiliaryBasis;

/// Symmetry-packed values of J(mu nu,P) with P contiguous.
#[derive(Clone, Debug)]
pub struct PackedThreeCenterIntegrals {
    number_of_aos: usize,
    number_of_auxiliaries: usize,
    values: Vec<f64>,
}

impl PackedThreeCenterIntegrals {
    /// Internal constructor for a transformed auxiliary axis. The auxiliary
    /// dimension can be the retained metric rank rather than the raw size.
    pub(crate) fn from_pair_values(
        number_of_aos: usize,
        number_of_auxiliaries: usize,
        values: Vec<f64>,
    ) -> Result<Self> {
        let expected = number_of_aos
            .checked_add(1)
            .and_then(|next| number_of_aos.checked_mul(next))
            .map(|pairs| pairs / 2)
            .and_then(|pairs| pairs.checked_mul(number_of_auxiliaries));
        if expected != Some(values.len()) {
            bail!("RI packed tensor dimensions do not match its storage");
        }
        Ok(Self {
            number_of_aos,
            number_of_auxiliaries,
            values,
        })
    }

    fn zeros(number_of_aos: usize, number_of_auxiliaries: usize) -> Self {
        let pair_count = number_of_aos * (number_of_aos + 1) / 2;
        Self {
            number_of_aos,
            number_of_auxiliaries,
            values: vec![0.0; pair_count * number_of_auxiliaries],
        }
    }

    /// Number of orbital AO functions represented by the packed pair axis.
    pub const fn number_of_aos(&self) -> usize {
        self.number_of_aos
    }

    /// Number of functions in the auxiliary fitting basis.
    pub const fn number_of_auxiliaries(&self) -> usize {
        self.number_of_auxiliaries
    }

    /// Returns J(mu nu,P), using symmetry between mu and nu.
    #[inline]
    pub fn get(&self, mu: usize, nu: usize, auxiliary: usize) -> f64 {
        assert!(mu < self.number_of_aos && nu < self.number_of_aos);
        assert!(auxiliary < self.number_of_auxiliaries);
        self.values[ao_pair_index(mu, nu) * self.number_of_auxiliaries + auxiliary]
    }

    /// Complete contiguous auxiliary row for one canonical AO pair.
    #[inline]
    pub(crate) fn pair_row(&self, pair: usize) -> &[f64] {
        let begin = pair * self.number_of_auxiliaries;
        &self.values[begin..begin + self.number_of_auxiliaries]
    }

    /// Borrow the packed AO-pair/auxiliary matrix without copying its data.
    pub(crate) fn pair_matrix(&self) -> ArrayView2<'_, f64> {
        let pairs = self.number_of_aos * (self.number_of_aos + 1) / 2;
        ArrayView2::from_shape((pairs, self.number_of_auxiliaries), &self.values)
            .expect("validated packed RI tensor dimensions")
    }

    /// Transfer the raw Coulomb integrals to a matrix with owned storage.
    /// The (unordered AO pair, auxiliary) layout already has the desired
    /// strides, so no second copy of this three-index array is needed.
    pub(crate) fn into_pair_matrix(self) -> Array2<f64> {
        let shape = self.pair_matrix().dim();
        Array2::from_shape_vec(shape, self.values).expect("validated packed RI tensor dimensions")
    }

    #[cfg(test)]
    fn set(&mut self, mu: usize, nu: usize, auxiliary: usize, value: f64) {
        let index = ao_pair_index(mu, nu) * self.number_of_auxiliaries + auxiliary;
        self.values[index] = value;
    }
}

/// Complete RI Coulomb-integral domain at one geometry.
#[derive(Clone, Debug)]
pub struct RiCoulombIntegrals {
    /// Three-center orbital-product integrals J(mu nu,P).
    pub three_center: PackedThreeCenterIntegrals,
    /// Symmetric two-center Coulomb metric V(P,Q).
    pub metric: Array2<f64>,
}

/// Schwarz bounds used to reject complete three-center shell triples.
#[derive(Clone, Debug)]
pub(crate) struct RiThreeCenterScreening {
    orbital_shells: usize,
    auxiliary_shells: usize,
    orbital_pair_bounds: Vec<f64>,
    orbital_function_bounds: Vec<f64>,
    auxiliary_bounds: Vec<f64>,
}

/// Geometry-fixed AO-pair mask. Each rejected pair has a Schwarz product
/// below `cutoff` with every other orbital pair. Use the same mask on the
/// integral adjoint when differentiating this screened energy.
#[derive(Clone, Debug)]
pub(crate) struct RiOrbitalPairMask {
    shell_active: Vec<bool>,
    pub(crate) pair_active: Vec<bool>,
}

pub(crate) fn build_ri_orbital_pair_mask(
    molecule: &Molecule,
    auxiliary_basis: &RiAuxiliaryBasis,
    representation: RhfBasisRepresentation,
    cutoff: f64,
) -> Result<Option<RiOrbitalPairMask>> {
    if !cutoff.is_finite() || cutoff < 0.0 {
        bail!("RI-JK pair-screening cutoff must be finite and nonnegative");
    }
    if cutoff == 0.0 {
        return Ok(None);
    }
    let bounds = build_ri_three_center_screening(molecule, auxiliary_basis, representation)?;
    let maximum = bounds
        .orbital_pair_bounds
        .iter()
        .copied()
        .fold(0.0_f64, f64::max);
    if !maximum.is_finite() || maximum <= 0.0 {
        bail!("RI-JK pair screening requires finite positive Schwarz bounds");
    }
    let pair_active = bounds
        .orbital_function_bounds
        .iter()
        .map(|&bound| bound * maximum >= cutoff)
        .collect::<Vec<_>>();
    if pair_active.iter().all(|&active| active) {
        return Ok(None);
    }
    let shell_active = bounds
        .orbital_pair_bounds
        .iter()
        .map(|&bound| bound * maximum >= cutoff)
        .collect();
    Ok(Some(RiOrbitalPairMask {
        shell_active,
        pair_active,
    }))
}

impl RiThreeCenterScreening {
    pub(crate) fn screens(
        &self,
        orbital_shell_a: usize,
        orbital_shell_b: usize,
        auxiliary_shell: usize,
        tolerance: f64,
    ) -> bool {
        self.orbital_pair_bounds[shell_pair_index(orbital_shell_a, orbital_shell_b)]
            * self.auxiliary_bounds[auxiliary_shell]
            <= tolerance
    }
}

/// Work statistics from one streamed three-center pass.
#[derive(Clone, Copy, Debug, Default)]
pub struct RiThreeCenterStreamStatistics {
    /// Symmetry-unique orbital-pair/auxiliary-shell triples considered.
    pub shell_triples: usize,
    /// Shell triples for which an integral block was evaluated.
    pub evaluated_shell_triples: usize,
    /// Shell triples rejected by a Schwarz product bound.
    pub screened_shell_triples: usize,
    /// Individual values delivered to the contraction.
    pub emitted_values: usize,
}

#[derive(Clone, Debug)]
struct OrbitalShell {
    first_function: usize,
    shell: OsShell,
}

/// Builds three-center integrals and the auxiliary Coulomb metric.
///
/// The factorization follows Hattig, Hellweg, and Kohn, Molecular Physics 104,
/// 627 (2006), DOI 10.1039/B515355G, Eqs. 2 through 4. The present routine
/// constructs their unfactored J and V objects; whitening is kept in the
/// consuming RI method so no inverse metric is ever formed here.
pub fn build_ri_coulomb_integrals(
    molecule: &Molecule,
    auxiliary_basis: &RiAuxiliaryBasis,
    representation: RhfBasisRepresentation,
) -> Result<RiCoulombIntegrals> {
    build_ri_coulomb_integrals_with_pair_mask(molecule, auxiliary_basis, representation, None)
}

pub(crate) fn build_ri_coulomb_integrals_with_pair_mask(
    molecule: &Molecule,
    auxiliary_basis: &RiAuxiliaryBasis,
    representation: RhfBasisRepresentation,
    pair_mask: Option<&RiOrbitalPairMask>,
) -> Result<RiCoulombIntegrals> {
    build_ri_radial_integrals(molecule, auxiliary_basis, representation, pair_mask, CoulombKernel::Full)
}

/// Evaluate both (mu nu|P)_w and (P|Q)_w for a single radial operator w.
/// The full and erf/erfc fits use the same normalized OS shells, AO order
/// and pure transformations. The range-separated path must use the same w
/// in the two tensors and cannot reuse full-Coulomb screening decisions.
/// The caller checks the storage budget before requesting an in-core fit.
pub(crate) fn build_ri_radial_integrals(
    molecule: &Molecule,
    auxiliary_basis: &RiAuxiliaryBasis,
    representation: RhfBasisRepresentation,
    pair_mask: Option<&RiOrbitalPairMask>,
    kernel: CoulombKernel,
) -> Result<RiCoulombIntegrals> {
    kernel.validate()?;
    if pair_mask.is_some() && kernel != CoulombKernel::Full {
        bail!("orbital shell masks are specific to the full Coulomb interaction");
    }
    let start = std::time::Instant::now();
    let number_of_aos = number_of_orbital_functions(molecule, representation)?;
    let number_of_auxiliaries = auxiliary_basis.number_of_functions();
    let mut three_center = PackedThreeCenterIntegrals::zeros(number_of_aos, number_of_auxiliaries);
    fill_ri_three_center_integrals_in_parallel(
        molecule,
        auxiliary_basis,
        representation,
        &mut three_center,
        pair_mask,
        kernel,
    )?;
    if std::env::var_os("BEHEMOTH_PROFILE_RIJK").is_some() {
        eprintln!(
            "RIJK_PROFILE three_center {:.6}",
            start.elapsed().as_secs_f64()
        );
    }
    let start = std::time::Instant::now();
    let metric = build_ri_radial_metric(auxiliary_basis, representation, kernel)?;
    if std::env::var_os("BEHEMOTH_PROFILE_RIJK").is_some() {
        eprintln!(
            "RIJK_PROFILE auxiliary_metric {:.6}",
            start.elapsed().as_secs_f64()
        );
    }

    Ok(RiCoulombIntegrals {
        three_center,
        metric,
    })
}

/// Evaluates every unmasked three-center integral of the specified kernel and writes it
/// into `three_center`, parallelizing across outer orbital shells.
///
/// Shells partition contiguous ranges of packed AO pairs. Split the final
/// tensor into disjoint mutable slices before scheduling: workers write
/// directly to their own rows without unsafe aliases, locks, integral-sized
/// staging buffers or a serial merge. Coulomb permutation symmetry selects
/// the same cheaper recurrence orientation as the molecular Gaussian engine;
/// output indices are mapped back to the original AO order. This can change
/// rounding, but not the integral definition. Nonfinite blocks are errors.
///
/// `shell_a_index` work is triangular (it processes `shell_b_index` in
/// `0..=shell_a_index`), so a naive one-item-per-shell parallel split leaves
/// early, cheap shells idle while late, expensive shells dominate; small
/// molecular bases with few shells feel this badly enough to erase most of
/// the parallel speedup. [`deterministic_cost_balanced_rows`] fixes that by
/// grouping shells into tasks balanced by estimated cost rather than by
/// count, mirroring the same longest-processing-time scheduling already used
/// for shell-pair rows elsewhere in the crate.
///
/// The separate streamed implementation remains memory-conscious and is not
/// changed by this in-core optimization.
fn fill_ri_three_center_integrals_in_parallel(
    molecule: &Molecule,
    auxiliary_basis: &RiAuxiliaryBasis,
    representation: RhfBasisRepresentation,
    three_center: &mut PackedThreeCenterIntegrals,
    pair_mask: Option<&RiOrbitalPairMask>,
    kernel: CoulombKernel,
) -> Result<()> {
    if auxiliary_basis.representation() != representation {
        bail!("orbital and auxiliary angular representations must match in an RI domain");
    }
    let orbital_shells = orbital_shells(molecule, representation)?;
    if orbital_shells.is_empty() {
        bail!("RI integrals require a nonempty orbital basis");
    }

    let shell_costs = orbital_shells
        .iter()
        .enumerate()
        .map(|(shell_a_index, shell_a)| {
            let count_a = shell_function_count(shell_a.shell.l, representation) as u64;
            (shell_a_index as u64 + 1) * count_a
        })
        .collect::<Vec<_>>();
    let tasks = deterministic_cost_balanced_rows(&shell_costs);
    let naux = three_center.number_of_auxiliaries();
    let mut remaining = three_center.values.as_mut_slice();
    let mut slices = Vec::with_capacity(orbital_shells.len());
    for shell in &orbital_shells {
        let first = shell.first_function;
        let end = first + shell_function_count(shell.shell.l, representation);
        let pairs = end * (end + 1) / 2 - first * (first + 1) / 2;
        let (rows, tail) = remaining.split_at_mut(pairs * naux);
        slices.push(Some(rows));
        remaining = tail;
    }
    debug_assert!(remaining.is_empty());
    let tasks = tasks
        .into_iter()
        .map(|indices| {
            indices
                .into_iter()
                .map(|i| (i, slices[i].take().expect("unique shell task")))
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let auxiliary_pairs = auxiliary_basis
        .shells()
        .iter()
        .map(|shell| {
            let constant = constant_shell(shell.shell.cent);
            // Either pair can become the bra in the cheaper orientation.
            let mut ket = PreparedOsShellPair::from_shells(&shell.shell, &constant);
            ket.energy_kernel = kernel;
            (constant, ket)
        })
        .collect::<Vec<_>>();

    tasks.into_par_iter().try_for_each(|shell_rows| -> Result<()> {
        let mut engine = RiBlockEngine::new(representation);
        let mut block = Vec::new();
        for (shell_a_index, output) in shell_rows {
            let shell_a = &orbital_shells[shell_a_index];
            let count_a = shell_function_count(shell_a.shell.l, representation);
            let first_pair = shell_a.first_function * (shell_a.first_function + 1) / 2;
            for (shell_b_index, shell_b) in orbital_shells[..=shell_a_index].iter().enumerate() {
                let count_b = shell_function_count(shell_b.shell.l, representation);
                if pair_mask.is_some_and(|mask|
                    !mask.shell_active[shell_pair_index(shell_a_index, shell_b_index)]) {
                    for component_a in 0..count_a {
                        let mu = shell_a.first_function + component_a;
                        for component_b in 0..count_b {
                            let nu = shell_b.first_function + component_b;
                            if nu <= mu {
                                let begin = (ao_pair_index(mu, nu) - first_pair) * naux;
                                output[begin..begin + naux].fill(0.0);
                            }
                        }
                    }
                    continue;
                }
                // Put the larger angular momentum first within the orbital
                // pair, just as the conventional Gaussian ERI driver does.
                let swap_ab = shell_b.shell.l > shell_a.shell.l;
                let (a, b) = if swap_ab {
                    (&shell_b.shell, &shell_a.shell)
                } else {
                    (&shell_a.shell, &shell_b.shell)
                };
                let mut bra = PreparedOsShellPair::from_shells(a, b);
                bra.energy_kernel = kernel;
                // A source coefficient that has already rounded to exact
                // zero cannot contribute to any auxiliary block. Remove it
                // once here, before repeatedly entering the recurrence loops.
                // This is not finite-tolerance primitive screening.
                bra.primitive_pairs
                    .retain(|pair| pair.coefficient_times_inverse_exponent_sum != 0.0);
                if bra.primitive_pairs.is_empty() {
                    for component_a in 0..count_a {
                        let mu = shell_a.first_function + component_a;
                        for component_b in 0..count_b {
                            let nu = shell_b.first_function + component_b;
                            if shell_a_index == shell_b_index && nu > mu {
                                continue;
                            }
                            let begin = (ao_pair_index(mu, nu) - first_pair) * naux;
                            output[begin..begin + naux].fill(0.0);
                        }
                    }
                    continue;
                }
                for (auxiliary_shell, (constant, ket)) in
                    auxiliary_basis.shells().iter().zip(&auxiliary_pairs)
                {
                    let count_p = shell_function_count(auxiliary_shell.shell.l, representation);
                    block.resize(count_a * count_b * count_p, 0.0);
                    block.fill(0.0);
                    let p = &auxiliary_shell.shell;
                    // Larger total degree on the bra reduces ket VRR work.
                    // Descending shell degrees resolve equal-total ties and
                    // expose the existing hybrid explicit kernel orientations.
                    let swap_pairs = (p.l, p.l, 0) > (a.l + b.l, a.l, b.l);
                    if swap_pairs {
                        engine.evaluate_prepared(p, constant, a, b, ket, &bra, &mut block);
                    } else {
                        engine.evaluate_prepared(a, b, p, constant, &bra, ket, &mut block);
                    }
                    if block.iter().any(|value| !value.is_finite()) {
                        bail!(
                            "nonfinite RI three-center block for orbital shells {shell_a_index}/{shell_b_index}, auxiliary AO offset {}",
                            auxiliary_shell.first_function
                        );
                    }
                    for component_a in 0..count_a {
                        let mu = shell_a.first_function + component_a;
                        for component_b in 0..count_b {
                            let nu = shell_b.first_function + component_b;
                            if shell_a_index == shell_b_index && nu > mu {
                                continue;
                            }
                            let begin = (ao_pair_index(mu, nu) - first_pair) * naux
                                + auxiliary_shell.first_function;
                            let pair_source = if swap_ab {
                                component_b * count_a + component_a
                            } else {
                                component_a * count_b + component_b
                            };
                            let target = &mut output[begin..begin + count_p];
                            if pair_mask.is_some_and(|mask| !mask.pair_active[ao_pair_index(mu, nu)]) {
                                target.fill(0.0);
                                continue;
                            }
                            if swap_pairs {
                                for (q, value) in target.iter_mut().enumerate() {
                                    *value = block[q * count_a * count_b + pair_source];
                                }
                            } else {
                                let source = pair_source * count_p;
                                target.copy_from_slice(&block[source..source + count_p]);
                            }
                        }
                    }
                }
            }
        }
        Ok(())
    })
}

/// Builds Schwarz bounds for screened three-center shell triples.
pub(crate) fn build_ri_three_center_screening(
    molecule: &Molecule,
    auxiliary_basis: &RiAuxiliaryBasis,
    representation: RhfBasisRepresentation,
) -> Result<RiThreeCenterScreening> {
    if auxiliary_basis.representation() != representation {
        bail!("orbital and auxiliary angular representations must match in an RI domain");
    }
    let orbital_shells = orbital_shells(molecule, representation)?;
    if orbital_shells.is_empty() {
        bail!("RI screening requires a nonempty orbital basis");
    }
    let mut engine = RiBlockEngine::new(representation);
    let mut orbital_pair_bounds = vec![0.0; orbital_shells.len() * (orbital_shells.len() + 1) / 2];
    let last = orbital_shells
        .last()
        .expect("validated nonempty orbital shells");
    let nao = last.first_function + shell_function_count(last.shell.l, representation);
    let mut orbital_function_bounds = vec![0.0_f64; nao * (nao + 1) / 2];
    for shell_a_index in 0..orbital_shells.len() {
        let shell_a = &orbital_shells[shell_a_index];
        let count_a = shell_function_count(shell_a.shell.l, representation);
        for (shell_b_index, shell_b) in orbital_shells[..=shell_a_index].iter().enumerate() {
            let count_b = shell_function_count(shell_b.shell.l, representation);
            let mut block = vec![0.0; count_a * count_b * count_a * count_b];
            engine.evaluate(
                &shell_a.shell,
                &shell_b.shell,
                &shell_a.shell,
                &shell_b.shell,
                &mut block,
            );
            let mut maximum_diagonal = 0.0_f64;
            for component_a in 0..count_a {
                for component_b in 0..count_b {
                    let index = (((component_a * count_b + component_b) * count_a + component_a)
                        * count_b)
                        + component_b;
                    let diagonal = block[index].abs();
                    if !diagonal.is_finite() {
                        bail!("nonfinite orbital-pair Schwarz bound");
                    }
                    maximum_diagonal = maximum_diagonal.max(diagonal);
                    let pair = ao_pair_index(
                        shell_a.first_function + component_a,
                        shell_b.first_function + component_b,
                    );
                    orbital_function_bounds[pair] =
                        orbital_function_bounds[pair].max(diagonal.sqrt());
                }
            }
            orbital_pair_bounds[shell_pair_index(shell_a_index, shell_b_index)] =
                maximum_diagonal.sqrt();
        }
    }

    let auxiliary_shells = auxiliary_basis.shells();
    let mut auxiliary_bounds = Vec::with_capacity(auxiliary_shells.len());
    for shell_p in auxiliary_shells {
        let count_p = shell_function_count(shell_p.shell.l, representation);
        let constant = constant_shell(shell_p.shell.cent);
        let mut block = vec![0.0; count_p * count_p];
        engine.evaluate(
            &shell_p.shell,
            &constant,
            &shell_p.shell,
            &constant,
            &mut block,
        );
        let maximum_diagonal = (0..count_p)
            .map(|component| block[component * count_p + component].abs())
            .fold(0.0_f64, f64::max);
        auxiliary_bounds.push(maximum_diagonal.sqrt());
    }
    Ok(RiThreeCenterScreening {
        orbital_shells: orbital_shells.len(),
        auxiliary_shells: auxiliary_shells.len(),
        orbital_pair_bounds,
        orbital_function_bounds,
        auxiliary_bounds,
    })
}

/// Returns the orbital AO dimension without constructing three-center data.
pub(crate) fn number_of_orbital_functions(
    molecule: &Molecule,
    representation: RhfBasisRepresentation,
) -> Result<usize> {
    let shells = orbital_shells(molecule, representation)?;
    let number_of_aos = shells
        .last()
        .map(|shell| shell.first_function + shell_function_count(shell.shell.l, representation))
        .unwrap_or(0);
    if number_of_aos == 0 {
        bail!("RI integrals require a nonempty orbital basis");
    }
    Ok(number_of_aos)
}

/// Streams each unique three-center value to a caller-provided contraction.
///
/// Values whose absolute magnitude does not exceed integral_tolerance are
/// omitted after their shell block has been evaluated. The complete packed
/// three-center tensor is never allocated by this routine.
pub(crate) fn stream_ri_three_center_integrals<F>(
    molecule: &Molecule,
    auxiliary_basis: &RiAuxiliaryBasis,
    representation: RhfBasisRepresentation,
    integral_tolerance: f64,
    screening: Option<&RiThreeCenterScreening>,
    mut consume: F,
) -> Result<RiThreeCenterStreamStatistics>
where
    F: FnMut(usize, usize, usize, f64),
{
    if auxiliary_basis.representation() != representation {
        bail!("orbital and auxiliary angular representations must match in an RI domain");
    }
    if !integral_tolerance.is_finite() || integral_tolerance < 0.0 {
        bail!("RI three-center integral tolerance must be finite and nonnegative");
    }
    let orbital_shells = orbital_shells(molecule, representation)?;
    if orbital_shells.is_empty() {
        bail!("RI integrals require a nonempty orbital basis");
    }
    if let Some(bounds) = screening {
        if bounds.orbital_shells != orbital_shells.len()
            || bounds.auxiliary_shells != auxiliary_basis.shells().len()
        {
            bail!("RI three-center screening bounds do not match the shell domain");
        }
    }
    let mut engine = RiBlockEngine::new(representation);
    let mut statistics = RiThreeCenterStreamStatistics::default();

    // A three-center Coulomb integral is exactly the four-center integral
    // (mu nu|P 1), where 1 is an unnormalised zero-exponent s function.
    for shell_a_index in 0..orbital_shells.len() {
        let shell_a = &orbital_shells[shell_a_index];
        let count_a = shell_function_count(shell_a.shell.l, representation);
        for (shell_b_index, shell_b) in orbital_shells[..=shell_a_index].iter().enumerate() {
            let count_b = shell_function_count(shell_b.shell.l, representation);
            for (auxiliary_shell_index, auxiliary_shell) in
                auxiliary_basis.shells().iter().enumerate()
            {
                statistics.shell_triples += 1;
                if let Some(bounds) = screening {
                    if bounds.screens(
                        shell_a_index,
                        shell_b_index,
                        auxiliary_shell_index,
                        integral_tolerance,
                    ) {
                        statistics.screened_shell_triples += 1;
                        continue;
                    }
                }
                statistics.evaluated_shell_triples += 1;
                let count_p = shell_function_count(auxiliary_shell.shell.l, representation);
                let constant = constant_shell(auxiliary_shell.shell.cent);
                let mut block = vec![0.0; count_a * count_b * count_p];
                engine.evaluate(
                    &shell_a.shell,
                    &shell_b.shell,
                    &auxiliary_shell.shell,
                    &constant,
                    &mut block,
                );
                for component_a in 0..count_a {
                    let mu = shell_a.first_function + component_a;
                    for component_b in 0..count_b {
                        let nu = shell_b.first_function + component_b;
                        if shell_a_index == shell_b_index && nu > mu {
                            continue;
                        }
                        for component_p in 0..count_p {
                            let p = auxiliary_shell.first_function + component_p;
                            let index =
                                (component_a * count_b + component_b) * count_p + component_p;
                            let value = block[index];
                            if value.abs() > integral_tolerance {
                                consume(mu, nu, p, value);
                                statistics.emitted_values += 1;
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(statistics)
}

/// Builds only the two-center auxiliary Coulomb metric.
pub(crate) fn build_ri_coulomb_metric(
    auxiliary_basis: &RiAuxiliaryBasis,
    representation: RhfBasisRepresentation,
) -> Result<Array2<f64>> {
    build_ri_radial_metric(auxiliary_basis, representation, CoulombKernel::Full)
}

/// Symmetric auxiliary metric for the same radial kernel as the
/// three-centre integrals. Each auxiliary is paired with the constant 1,
/// leaving its original exponent, contraction and normalization intact.
fn build_ri_radial_metric(
    auxiliary_basis: &RiAuxiliaryBasis,
    representation: RhfBasisRepresentation,
    kernel: CoulombKernel,
) -> Result<Array2<f64>> {
    if auxiliary_basis.representation() != representation {
        bail!("auxiliary angular representation does not match the RI metric request");
    }
    let number_of_auxiliaries = auxiliary_basis.number_of_functions();
    let mut metric = Array2::<f64>::zeros((number_of_auxiliaries, number_of_auxiliaries));
    // The metric is (P 1|Q 1). Only its lower triangle is evaluated, after
    // which numerical symmetry is imposed from the same computed value.
    let auxiliary_shells = auxiliary_basis.shells();
    let prepared = auxiliary_shells
        .iter()
        .map(|shell| {
            let constant = constant_shell(shell.shell.cent);
            let mut pair = PreparedOsShellPair::from_shells(&shell.shell, &constant);
            pair.energy_kernel = kernel;
            (constant, pair)
        })
        .collect::<Vec<_>>();
    let mut remaining = metric.as_slice_mut().expect("contiguous auxiliary metric");
    let mut shell_rows = Vec::with_capacity(auxiliary_shells.len());
    let mut costs = Vec::with_capacity(auxiliary_shells.len());
    for shell in auxiliary_shells {
        let count = shell_function_count(shell.shell.l, representation);
        let (rows, tail) = remaining.split_at_mut(count * number_of_auxiliaries);
        shell_rows.push(Some(rows));
        remaining = tail;
        costs.push(((shell.first_function + count) * count) as u64);
    }
    debug_assert!(remaining.is_empty());
    let tasks = deterministic_cost_balanced_rows(&costs)
        .into_iter()
        .map(|indices| {
            indices
                .into_iter()
                .map(|i| (i, shell_rows[i].take().expect("unique metric shell task")))
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    tasks.into_par_iter().try_for_each(|task| -> Result<()> {
        let mut engine = RiBlockEngine::new(representation);
        let mut block = Vec::new();
        for (shell_p_index, rows) in task {
            let shell_p = &auxiliary_shells[shell_p_index];
            let count_p = shell_function_count(shell_p.shell.l, representation);
            let (constant_p, bra) = &prepared[shell_p_index];
            for (shell_q_index, shell_q) in auxiliary_shells[..=shell_p_index].iter().enumerate() {
                let count_q = shell_function_count(shell_q.shell.l, representation);
                let (constant_q, ket) = &prepared[shell_q_index];
                block.resize(count_p * count_q, 0.0);
                block.fill(0.0);
                engine.evaluate_prepared(
                    &shell_p.shell, constant_p, &shell_q.shell, constant_q,
                    bra, ket, &mut block,
                );
                if block.iter().any(|value| !value.is_finite()) {
                    bail!("nonfinite auxiliary metric block for shells {shell_p_index}/{shell_q_index}");
                }
                for component_p in 0..count_p {
                    let p = shell_p.first_function + component_p;
                    for component_q in 0..count_q {
                        let q = shell_q.first_function + component_q;
                        if q <= p {
                            rows[component_p * number_of_auxiliaries + q] =
                                block[component_p * count_q + component_q];
                        }
                    }
                }
            }
        }
        Ok(())
    })?;
    // The small symmetry copy needs no atomics, aliased writes or second
    // full metric. Every integral above has the original recurrence order.
    for p in 0..number_of_auxiliaries {
        for q in 0..p {
            metric[(q, p)] = metric[(p, q)];
        }
    }

    Ok(metric)
}

fn orbital_shells(
    molecule: &Molecule,
    representation: RhfBasisRepresentation,
) -> Result<Vec<OrbitalShell>> {
    let mut shells = Vec::new();
    let mut first_function = 0usize;
    for atom in &molecule.atom {
        for basis_shell in &atom.basis.shells {
            let reference_angular = basis_shell.lshells.first().ok_or_else(|| {
                anyhow::anyhow!("molecular orbital basis contains an empty shell")
            })?;
            let shell = os_shell_from_normalized_ao(ContractedGaussian::new(
                &atom.coord,
                reference_angular,
                &basis_shell.exponents,
                &basis_shell.coefficients,
            ));
            shells.push(OrbitalShell {
                first_function,
                shell,
            });
            first_function += shell_function_count(
                shells
                    .last()
                    .expect("the orbital shell was just appended")
                    .shell
                    .l,
                representation,
            );
        }
    }
    Ok(shells)
}

#[inline]
fn shell_function_count(angular_momentum: usize, representation: RhfBasisRepresentation) -> usize {
    match representation {
        RhfBasisRepresentation::Cartesian => n_cart(angular_momentum),
        RhfBasisRepresentation::Spherical => n_spherical(angular_momentum),
    }
}

fn constant_shell(center: [f64; 3]) -> OsShell {
    OsShell {
        cent: center,
        l: 0,
        expos: vec![0.0],
        coefs: vec![1.0],
        scale: vec![1.0],
    }
}

struct RiBlockEngine {
    representation: RhfBasisRepresentation,
    cartesian: OsEngine,
    spherical: SphericalEriEngine,
}

impl RiBlockEngine {
    fn new(representation: RhfBasisRepresentation) -> Self {
        Self {
            representation,
            cartesian: OsEngine::new(),
            spherical: SphericalEriEngine::new(),
        }
    }

    fn evaluate(&mut self, a: &OsShell, b: &OsShell, c: &OsShell, d: &OsShell, output: &mut [f64]) {
        let bra = PreparedOsShellPair::from_shells(a, b);
        let ket = PreparedOsShellPair::from_shells(c, d);
        self.evaluate_prepared(a, b, c, d, &bra, &ket, output);
    }

    #[allow(clippy::too_many_arguments)]
    fn evaluate_prepared(
        &mut self,
        a: &OsShell,
        b: &OsShell,
        c: &OsShell,
        d: &OsShell,
        bra: &PreparedOsShellPair,
        ket: &PreparedOsShellPair,
        output: &mut [f64],
    ) {
        match self.representation {
            RhfBasisRepresentation::Cartesian => {
                let used_explicit = hybrid::try_eri_shell_block_prepared_screened(
                    a, b, c, d, bra, ket, 0.0, output,
                );
                if !used_explicit {
                    self.cartesian
                        .eri_shell_block_prepared(a, b, c, d, bra, ket, output);
                }
            }
            RhfBasisRepresentation::Spherical => self.spherical.eri_shell_block_prepared(
                a,
                b,
                c,
                d,
                bra,
                ket,
                0.0,
                SphericalEriAlgorithm::HybridObaraSaika,
                output,
            ),
        }
    }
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

#[inline]
fn shell_pair_index(first: usize, second: usize) -> usize {
    ao_pair_index(first, second)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rijk_pair_mask_preserves_active_rows_and_writes_screened_zeros() {
        let molecule = Molecule::new(
            "2
finite screened products
H 0 0 0
H 10 0 0
",
        )
        .basis("def2-svp");
        for rep in [
            RhfBasisRepresentation::Cartesian,
            RhfBasisRepresentation::Spherical,
        ] {
            let aux =
                RiAuxiliaryBasis::load_coulomb_exchange(&molecule, "def2-universal-jkfit", rep)
                    .unwrap();
            assert!(build_ri_orbital_pair_mask(&molecule, &aux, rep, 0.0)
                .unwrap()
                .is_none());
            assert!(build_ri_orbital_pair_mask(&molecule, &aux, rep, f64::NAN).is_err());
            let mask = build_ri_orbital_pair_mask(&molecule, &aux, rep, 1e-12)
                .unwrap()
                .expect("stretched H2 must screen finite orbital products");
            assert!(mask.pair_active.iter().any(|&keep| keep));
            assert!(mask.pair_active.iter().any(|&keep| !keep));
            let raw = build_ri_coulomb_integrals(&molecule, &aux, rep)
                .unwrap()
                .three_center;
            let mut nonzero_screened = false;
            for threads in [1, 4, 8] {
                let pool = rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build()
                    .unwrap();
                let mut actual = PackedThreeCenterIntegrals::zeros(
                    raw.number_of_aos(),
                    aux.number_of_functions(),
                );
                actual.values.fill(f64::NAN);
                pool.install(|| {
                    fill_ri_three_center_integrals_in_parallel(
                        &molecule,
                        &aux,
                        rep,
                        &mut actual,
                        Some(&mask),
                        CoulombKernel::Full,
                    )
                })
                .unwrap();
                for (pair, &active) in mask.pair_active.iter().enumerate() {
                    if active {
                        assert_eq!(actual.pair_row(pair), raw.pair_row(pair));
                    } else {
                        assert!(actual.pair_row(pair).iter().all(|&v| v == 0.0));
                        nonzero_screened |= raw.pair_row(pair).iter().any(|&v| v != 0.0);
                    }
                }
            }
            assert!(
                nonzero_screened,
                "must test finite screening, not just overlap underflow"
            );
        }
    }

    #[test]
    fn rijk_parallel_metric_matches_serial_at_one_four_eight_threads() {
        for xyz in [
            "3
water
O 0.07 -0.02 0.1
H 0.02 0.77 -0.43
H -0.05 -0.81 -0.49
",
            "2
HCl
H 0.0 0.0 0.0
Cl 0.0 0.0 1.27
",
        ] {
            let molecule = Molecule::new(xyz).basis("def2-svp");
            for rep in [
                RhfBasisRepresentation::Cartesian,
                RhfBasisRepresentation::Spherical,
            ] {
                let aux =
                    RiAuxiliaryBasis::load_coulomb_exchange(&molecule, "def2-universal-jkfit", rep)
                        .unwrap();
                let n = aux.number_of_functions();
                let mut reference = Array2::<f64>::from_elem((n, n), f64::NAN);
                let mut engine = RiBlockEngine::new(rep);
                for (ip, p) in aux.shells().iter().enumerate() {
                    let np = shell_function_count(p.shell.l, rep);
                    for q in &aux.shells()[..=ip] {
                        let nq = shell_function_count(q.shell.l, rep);
                        let mut block = vec![0.0; np * nq];
                        engine.evaluate(
                            &p.shell,
                            &constant_shell(p.shell.cent),
                            &q.shell,
                            &constant_shell(q.shell.cent),
                            &mut block,
                        );
                        for i in 0..np {
                            for j in 0..nq {
                                let row = p.first_function + i;
                                let col = q.first_function + j;
                                if col <= row {
                                    reference[(row, col)] = block[i * nq + j];
                                    reference[(col, row)] = block[i * nq + j];
                                }
                            }
                        }
                    }
                }
                assert!(reference.iter().all(|x| x.is_finite()));
                for threads in [1, 4, 8] {
                    let pool = rayon::ThreadPoolBuilder::new()
                        .num_threads(threads)
                        .build()
                        .unwrap();
                    let actual = pool.install(|| build_ri_coulomb_metric(&aux, rep)).unwrap();
                    assert_eq!(actual, reference, "{rep:?}, {threads} threads");
                }
            }
        }
    }

    #[test]
    fn rijk_direct_three_center_matches_streamed_at_one_four_eight_threads() {
        const WATER: &str = "3
water
O 0.07 -0.02 0.1
H 0.02 0.77 -0.43
H -0.05 -0.81 -0.49
";
        const HCL: &str = "2
HCl
H 0.0 0.0 0.0
Cl 0.0 0.0 1.27
";
        const FAR_H2: &str = "2
exact overlap underflow
H 0.0 0.0 0.0
H 100.0 0.0 0.0
";
        for (xyz, basis) in [
            (WATER, "def2-svp"),
            (HCL, "def2-svp"),
            (WATER, "def2-tzvp"),
            (FAR_H2, "def2-svp"),
        ] {
            let molecule = Molecule::new(xyz).basis(basis);
            for rep in [
                RhfBasisRepresentation::Cartesian,
                RhfBasisRepresentation::Spherical,
            ] {
                if basis == "def2-tzvp" {
                    assert!(orbital_shells(&molecule, rep)
                        .unwrap()
                        .iter()
                        .any(|s| s.shell.l >= 3));
                }
                let aux =
                    RiAuxiliaryBasis::load_coulomb_exchange(&molecule, "def2-universal-jkfit", rep)
                        .unwrap();
                let n = number_of_orbital_functions(&molecule, rep).unwrap();
                if xyz == FAR_H2 {
                    let shells = orbital_shells(&molecule, rep).unwrap();
                    let pair = PreparedOsShellPair::from_shells(
                        &shells[0].shell,
                        &shells[shells.len() / 2].shell,
                    );
                    assert!(pair
                        .primitive_pairs
                        .iter()
                        .all(|p| p.coefficient_times_inverse_exponent_sum == 0.0));
                }
                let mut reference = PackedThreeCenterIntegrals::zeros(n, aux.number_of_functions());
                stream_ri_three_center_integrals(
                    &molecule,
                    &aux,
                    rep,
                    0.0,
                    None,
                    |mu, nu, p, value| reference.set(mu, nu, p, value),
                )
                .unwrap();
                let mut previous = None;
                for threads in [1, 4, 8] {
                    let pool = rayon::ThreadPoolBuilder::new()
                        .num_threads(threads)
                        .build()
                        .unwrap();
                    let mut actual =
                        PackedThreeCenterIntegrals::zeros(n, aux.number_of_functions());
                    // Every canonical element, including zeros, must be written.
                    actual.values.fill(f64::NAN);
                    pool.install(|| {
                        fill_ri_three_center_integrals_in_parallel(
                            &molecule,
                            &aux,
                            rep,
                            &mut actual,
                            None,
                            CoulombKernel::Full,
                        )
                    })
                    .unwrap();
                    // The reference retains the original, unpermuted OS
                    // order. Permutations can change floating-point rounding.
                    for (index, (&value, &expected)) in
                        actual.values.iter().zip(&reference.values).enumerate()
                    {
                        assert!(
                            (value - expected).abs() <= 2e-12 * expected.abs().max(1.0),
                            "{basis}, {rep:?}, {threads} threads, index {index}: {value:e} != {expected:e}"
                        );
                    }
                    if let Some(reference) = &previous {
                        assert_eq!(&actual.values, reference);
                    }
                    previous = Some(actual.values);
                }
            }
        }
    }
}
