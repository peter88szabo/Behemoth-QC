//! Reuse canonical MP2 contractions on the prescribed KS orbitals. This is
//! doubles-only PT2. Exchange-mismatch singles are not
//! part of these global or fixed-range double hybrids. All pairs use 1/r.
use crate::correlation::mp2::energy::evaluate_closed_shell_mp2;
use crate::correlation::ump2::energy::{opposite_spin_sector, same_spin_sector};
use crate::hamiltonian::hartree_fock::correlation_scratch_mb;
use crate::integrals::ao_to_mo::transform_ao_eri_block_with_memory as transform;
use crate::molecule_integrals::PackedAoEri;
use anyhow::{bail, ensure, Result};
use ndarray::{s, Array2};

/// A borrowed canonical spin channel, with eigenvalues in Eh and MO columns
/// in the AO basis of the supplied full-Coulomb packed integrals.
pub(super) struct Orbitals<'a> {
    pub coefficients: &'a Array2<f64>,
    pub energies: &'a [f64],
    pub occupied: usize,
}

impl Orbitals<'_> {
    /// Validate before subtracting dimensions/indexing. Empty spin channels
    /// are valid for one-electron systems; nonempty channels require a gap.
    fn validate(&self, ao: &PackedAoEri, frozen: usize, tolerance: f64) -> Result<()> {
        ensure!(
            tolerance.is_finite() && tolerance > 0.0,
            "PT2 denominator tolerance must be finite and positive"
        );
        let (nao, nmo) = self.coefficients.dim();
        ensure!(
            nao > 0 && nmo > 0 && nao == ao.number_of_aos(),
            "double-hybrid AO and MO dimensions disagree"
        );
        ensure!(
            self.energies.len() == nmo && self.occupied <= nmo && frozen <= self.occupied,
            "invalid double-hybrid orbital partition"
        );
        ensure!(
            self.energies
                .iter()
                .chain(self.coefficients.iter())
                .all(|v| v.is_finite()),
            "double-hybrid orbitals/eigenvalues must be finite"
        );
        if self.occupied > frozen {
            ensure!(
                self.occupied < nmo,
                "double-hybrid PT2 requires virtual orbitals"
            );
            let highest = self.energies[frozen..self.occupied]
                .iter()
                .copied()
                .fold(f64::NEG_INFINITY, f64::max);
            let lowest = self.energies[self.occupied..]
                .iter()
                .copied()
                .fold(f64::INFINITY, f64::min);
            ensure!(
                lowest - highest > tolerance,
                "double-hybrid PT2 requires a positive occupied-virtual gap above tolerance"
            );
        }
        Ok(())
    }
}

/// Reserve retained AO integrals and a conservative allowance for reference
/// matrices/combined coefficients BEFORE giving scratch memory to the AO→MO
/// engine. The latter accounts for output, half transforms and worker tiles.
fn scratch_mb(ao: &PackedAoEri, max_memory_mb: usize) -> Result<usize> {
    correlation_scratch_mb(ao.number_of_aos(), max_memory_mb)
}

/// Return (OS, SS, smallest |denominator|), all in Eh. Only the occupied–
/// virtual MO block is transformed, retaining the existing MP2 conventions.
pub(super) fn restricted(
    ao: &PackedAoEri,
    orbitals: Orbitals<'_>,
    frozen: usize,
    tolerance: f64,
    max_memory_mb: usize,
) -> Result<(f64, f64, f64)> {
    orbitals.validate(ao, frozen, tolerance)?;
    ensure!(
        orbitals.occupied > frozen,
        "double-hybrid PT2 has no correlated occupied orbitals"
    );
    let ov = transform(
        ao,
        orbitals.coefficients,
        frozen..orbitals.occupied,
        orbitals.occupied..orbitals.energies.len(),
        frozen..orbitals.occupied,
        orbitals.occupied..orbitals.energies.len(),
        scratch_mb(ao, max_memory_mb)?,
    )?;
    let e =
        evaluate_closed_shell_mp2(&ov, orbitals.energies, orbitals.occupied, frozen, tolerance)?;
    Ok((e.opposite_spin, e.same_spin, e.smallest_denominator))
}

/// Compute alpha-alpha, beta-beta, then alpha-beta sectors sequentially.
/// Dropping each same-spin tensor before the next transform avoids retaining
/// three O(o²v²) blocks simultaneously. The same core count is frozen in both
/// spins; a fully polarized reference may have an empty beta channel.
pub(super) fn unrestricted(
    ao: &PackedAoEri,
    alpha: Orbitals<'_>,
    beta: Orbitals<'_>,
    frozen: usize,
    tolerance: f64,
    max_memory_mb: usize,
) -> Result<(f64, f64, f64)> {
    alpha.validate(ao, frozen, tolerance)?;
    beta.validate(ao, frozen, tolerance)?;
    let memory = scratch_mb(ao, max_memory_mb)?;
    let mut same = 0.0;
    let mut minimum = f64::INFINITY;
    for channel in [&alpha, &beta] {
        // A same-spin double excitation needs at least two active electrons.
        if channel.occupied - frozen < 2 {
            continue;
        }
        let ov = transform(
            ao,
            channel.coefficients,
            frozen..channel.occupied,
            channel.occupied..channel.energies.len(),
            frozen..channel.occupied,
            channel.occupied..channel.energies.len(),
            memory,
        )?;
        let (e, d, _) =
            same_spin_sector(&ov, channel.energies, channel.occupied, frozen, tolerance)?;
        same += e;
        minimum = minimum.min(d);
    }
    let opposite = if alpha.occupied > frozen && beta.occupied > frozen {
        let na = alpha.energies.len();
        let nb = beta.energies.len();
        let mut combined = Array2::zeros((ao.number_of_aos(), na + nb));
        combined.slice_mut(s![.., ..na]).assign(alpha.coefficients);
        combined.slice_mut(s![.., na..]).assign(beta.coefficients);
        let ov = transform(
            ao,
            &combined,
            frozen..alpha.occupied,
            alpha.occupied..na,
            na + frozen..na + beta.occupied,
            na + beta.occupied..na + nb,
            memory,
        )?;
        let (e, d, _) = opposite_spin_sector(
            &ov,
            alpha.energies,
            beta.energies,
            alpha.occupied,
            frozen,
            beta.occupied,
            frozen,
            tolerance,
        )?;
        minimum = minimum.min(d);
        e
    } else {
        0.0
    };
    if !opposite.is_finite() || !same.is_finite() {
        bail!("nonfinite double-hybrid PT2 energy");
    }
    Ok((opposite, same, minimum))
}

/// RI-PT2 on a restricted KS determinant, with unscaled OS and SS sums
/// in hartree. Use the same packed three-centre integrals and truncation
/// policy as the analytical derivative driver, independent of SCF fitting.
#[cfg(feature = "libxc")]
pub(super) fn fitted(
    mol: &crate::molecule::Molecule,
    ks: &crate::correlation::dft::RksResult,
    name: &str,
    frozen: usize,
    tolerance: f64,
    memory: usize,
) -> Result<(f64, f64, f64)> {
    use crate::correlation::{
        mp2::frozen_core::{FrozenCoreOrbitalSpaces, FrozenCoreSelection},
        ri_mp2::{energy::evaluate_ri_mp2_energy, factors::build_active_ov_factors},
    };
    use crate::integrals::{
        ri_auxiliary_basis::RiAuxiliaryBasis, ri_metric::CoulombMetricFactor,
        ri_three_center::build_ri_coulomb_integrals,
    };
    let n = ks.orbital_energies.len();
    let spaces = FrozenCoreOrbitalSpaces::from_selection(
        &FrozenCoreSelection::LowestOccupied(frozen),
        ks.occupied_orbitals,
        n,
    )?;
    let rep = ks.basis_representation;
    let aux = RiAuxiliaryBasis::load_correlation(mol, name, rep)?;
    let m = aux.number_of_functions() as u128;
    let n = n as u128;
    let live = 8 * (n * (n + 1) / 2 * m + 12 * m * m + 32 * n * n)
        + ks.packed_ao_electron_repulsion_integrals
            .as_ref()
            .map_or(0, |_| n * (n + 1) / 2 * (n * (n + 1) / 2 + 1) * 4);
    ensure!(
        live + 1048576 < (memory as u128) * 1048576,
        "insufficient memory for double-hybrid RI-PT2"
    );
    let raw = build_ri_coulomb_integrals(mol, &aux, rep)?;
    let metric = CoulombMetricFactor::factor(&raw.metric)?;
    let factors = build_active_ov_factors(
        &raw.three_center,
        &ks.molecular_orbitals,
        spaces.active_occupied(),
        spaces.active_virtual(),
        &metric,
        memory - (live.div_ceil(1048576) as usize),
    )?;
    let e = evaluate_ri_mp2_energy(&factors.whitened, &ks.orbital_energies, &spaces, tolerance)?;
    Ok((e.opposite_spin, e.same_spin, e.smallest_denominator))
}

/// Unrestricted analogue of the closed-shell RI sum. Reuse RI-UMP2's
/// spin-resolved energy contraction, with canonical KS spin orbitals in
/// both legs and one common Coulomb metric. The SCF is never repeated.
/// Empty spin sectors have no pair rows. The caller applies the named
/// OS and SS multipliers once, after this unscaled sum in hartree.
#[cfg(feature = "libxc")]
pub(super) fn fitted_unrestricted(
    mol: &crate::molecule::Molecule,
    ks: &crate::correlation::dft::UksResult,
    name: &str,
    frozen: usize,
    tolerance: f64,
    memory: usize,
) -> Result<(f64, f64, f64)> {
    use crate::correlation::ri_mp2::{
        factors::build_active_ov_factors, unrestricted::spin_components,
    };
    use crate::integrals::{
        ri_auxiliary_basis::RiAuxiliaryBasis, ri_metric::CoulombMetricFactor,
        ri_three_center::build_ri_coulomb_integrals,
    };
    let rep = ks.basis_representation;
    let aux = RiAuxiliaryBasis::load_correlation(mol, name, rep)?;
    let m = aux.number_of_functions() as u128;
    let n = ks.alpha_molecular_orbitals.nrows() as u128;
    let pairs = n * (n + 1) / 2;
    let occ = ks.alpha_electrons.max(ks.beta_electrons) as u128;
    // Allow one retained spin transform while building its partner and
    // one virtual panel per worker in addition to the UKS reference.
    let live = 8
        * (pairs * m
            + 12 * m * m
            + (32 + rayon::current_num_threads() as u128) * n * n
            + 2 * occ * n * m)
        + ks.packed_ao_electron_repulsion_integrals
            .as_ref()
            .map_or(0, |_| 4 * pairs * (pairs + 1));
    ensure!(
        live + 1048576 < (memory as u128) * 1048576,
        "insufficient memory for UKS double-hybrid RI-PT2"
    );
    let raw = build_ri_coulomb_integrals(mol, &aux, rep)?;
    let metric = CoulombMetricFactor::factor(&raw.metric)?;
    let transform = |c: &Array2<f64>, o: usize| -> Result<Array2<f64>> {
        ensure!(
            o >= frozen && o <= c.ncols(),
            "invalid UKS PT2 orbital window"
        );
        if o == frozen || o == c.ncols() {
            return Ok(Array2::zeros((0, metric.rank())));
        }
        Ok(build_active_ov_factors(
            &raw.three_center,
            c,
            &(frozen..o).collect::<Vec<_>>(),
            &(o..c.ncols()).collect::<Vec<_>>(),
            &metric,
            memory - live.div_ceil(1048576) as usize,
        )?
        .whitened)
    };
    let a = transform(&ks.alpha_molecular_orbitals, ks.alpha_electrons)?;
    let b = transform(&ks.beta_molecular_orbitals, ks.beta_electrons)?;
    spin_components(
        [
            (ks.alpha_electrons, ks.alpha_orbital_energies.as_slice(), a),
            (ks.beta_electrons, ks.beta_orbital_energies.as_slice(), b),
        ],
        frozen,
        tolerance,
    )
}
