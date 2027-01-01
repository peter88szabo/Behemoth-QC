//! Shared closed-shell CC2 and ADC(2) energy and spectrum driver.
//!
//! The reference is conventional canonical RHF. In RI-CC2 the fit applies
//! only to the fluctuation potential, on *both* the ground and response
//! equations. ADC(2) instead uses the (possibly scaled) MP2 reference
//! and its corresponding second-order Hermitian secular matrix.
use super::equations::{pair, Model};
use super::solve::{amplitudes, spectrum, subspace};
use super::types::{Cc2Options, Cc2Result, Theory};
use crate::correlation::mp2::derivatives::canonical::ri::transform;
use crate::hamiltonian::hartree_fock::RhfBasisRepresentation;
use crate::hamiltonian::hartree_fock::{
    hessian::Reference, HartreeFockTwoElectronMode, RhfOptions, RhfResult,
};
use crate::hamiltonian::tddft::state_overlap::ResponseWavefunction;
use crate::integrals::{
    ao_to_mo::transform_ao_eri_block_with_memory, ri_auxiliary_basis::RiAuxiliaryBasis,
    ri_metric::CoulombMetricFactor, ri_three_center::build_ri_coulomb_integrals,
};
use crate::molecule::Molecule;
use crate::numeric::memory::{packed_eri_bytes, MemoryBudget};
use anyhow::{ensure, Context, Result};
use ndarray::{s, Array2};

/// Full (including the frozen rows) unwhitened MO three-centre integrals
/// and Coulomb metric. The orbital adjoint needs the frozen/active rows
/// even though the CC2 equations use the latter only.
pub(in crate::correlation) struct Fit {
    pub aux: RiAuxiliaryBasis,
    pub metric: CoulombMetricFactor,
    pub t: Array2<f64>,
}

impl Fit {
    /// Common RI primitive for CC2, ADC(2) and the perturbative part of
    /// TD double hybrids. Keep unwhitened MO rows and the same metric
    /// factorization in the energy and derivative passes. Include the
    /// frozen rows because the occupied projector follows the geometry.
    pub(in crate::correlation) fn new(
        mol: &Molecule,
        r: &Reference,
        aux: RiAuxiliaryBasis,
    ) -> Result<Self> {
        let raw = build_ri_coulomb_integrals(mol, &aux, aux.representation())?;
        let metric = CoulombMetricFactor::factor(&raw.metric)?;
        let t = transform(r, raw.three_center.pair_matrix(), false);
        Ok(Self { t, aux, metric })
    }

    /// Return the two distinct active factors T and T V^+ in packed
    /// triangular order. Only products of these factors approximate ERIs.
    pub(in crate::correlation) fn legs(
        &self,
        map: &[(usize, usize)],
    ) -> Result<(Array2<f64>, Array2<f64>)> {
        let a = active(&self.t, map);
        let b = self.metric.apply_inverse_right(&a)?;
        Ok((a, b))
    }

    /// Full unwhitened left leg, inverse-metric right leg only for the
    /// spectator ia pairs of a perturbative double-hybrid correction.
    pub(in crate::correlation) fn ov_legs(
        &self,
        map: &[(usize, usize)],
        rows: &[usize],
    ) -> Result<(Array2<f64>, Array2<f64>)> {
        let a = active(&self.t, map);
        let b = self
            .metric
            .apply_inverse_right_owned(a.select(ndarray::Axis(0), rows))?;
        Ok((a, b))
    }
}

/// Positions of the active occupied-virtual rows in the packed active
/// triangle. The frozen orbitals have already been excluded in both counts.
pub(in crate::correlation) fn ov_rows(o: usize, v: usize) -> Vec<usize> {
    (0..o)
        .flat_map(|i| (o..o + v).map(move |a| pair(i, a)))
        .collect()
}

/// Keep a single consistent set of converged amplitudes, state labels and
/// basis data for post-SCF response. No rounded output enters derivatives.
pub(super) struct Solution {
    pub result: Cc2Result,
    pub model: Model,
    pub fit: Option<Fit>,
}

/// Active pair map in the *full* MO indices. Both within-pair symmetries
/// are accounted for in the unpacking and the corresponding pullback.
pub(in crate::correlation) fn pairs(frozen: usize, n: usize) -> Vec<(usize, usize)> {
    (frozen..n)
        .flat_map(|i| (frozen..=i).map(move |j| (i, j)))
        .collect()
}

/// Return the rows of a packed MO array corresponding to two active
/// orbital labels. Columns (the auxiliary functions) are undisturbed.
pub(super) fn active(t: &Array2<f64>, map: &[(usize, usize)]) -> Array2<f64> {
    let mut a = Array2::zeros((map.len(), t.ncols()));
    for (mut row, &(i, j)) in a.rows_mut().into_iter().zip(map) {
        row.assign(&t.row(pair(i, j)));
    }
    a
}

/// A conventional, symmetric pair integral G is exactly G times I^T.
/// This representation avoids a square root or a derivative of a
/// rank-revealing decomposition. RI is preferable for larger spaces.
pub(in crate::correlation) fn exact(
    r: &Reference,
    frozen: usize,
    budget: MemoryBudget,
) -> Result<Array2<f64>> {
    let packed=r.packed.context("conventional correlation requires packed RHF AO integrals. Use an in-core exact RHF reference")?;
    exact_packed(r, frozen, budget, packed)
}

/// Transform a specific AO operator in the same unique MO-pair order.
/// The TD double hybrid can thus transform its weighted exchange without
/// replacing the full Coulomb tensor borrowed by the correlated reference.
pub(in crate::correlation) fn exact_packed(
    r: &Reference,
    frozen: usize,
    budget: MemoryBudget,
    packed: &crate::molecule_integrals::PackedAoEri,
) -> Result<Array2<f64>> {
    let n = r.nao();
    let c = r.spins[0].c;
    let eri = transform_ao_eri_block_with_memory(
        packed,
        c,
        frozen..n,
        frozen..n,
        frozen..n,
        frozen..n,
        budget.max_memory_mb(),
    )?;
    let labels = pairs(0, n - frozen);
    Ok(Array2::from_shape_fn(
        (labels.len(), labels.len()),
        |(p, q)| {
            let ((i, j), (k, l)) = (labels[p], labels[q]);
            eri[(i, j, k, l)]
        },
    ))
}

/// Estimate the peak of the in-core plan, active integrals and restarted
/// block Davidson space. The second spin channel is never stored alongside
/// the first. Count the already resident AO integrals against the same
/// memory budget and use wide arithmetic before allocating large panels.
fn check_storage(
    r: &Reference,
    opt: &Cc2Options,
    aux: Option<&RiAuxiliaryBasis>,
    budget: MemoryBudget,
    theory: Theory,
) -> Result<()> {
    let name = theory.name();
    let n = r.nao();
    let m = n - opt.frozen_occupied_orbitals;
    let q = ((r.spins[0].occ - opt.frozen_occupied_orbitals) * (n - r.spins[0].occ)) as u128;
    // Conventional ADC gathers only (pq|jb) columns and the CIS
    // exchange panel. The separate AO to MO transform below must
    // still budget the full four-index tensor.
    let k = match (aux, theory) {
        (Some(a), _) => a.number_of_functions() as u128,
        (None, Theory::Adc2(_)) => q,
        (None, Theory::Cc2) => pair(m, 0) as u128,
    };
    let n = n as u128;
    let m = m as u128;
    let excited = opt.roots > 0;
    // Includes the redundant index permutations used by GEMM and the
    // largest add/restart workspaces, in number of real numbers.
    // ADC needs no T1 dressing. Count both integral legs, their
    // permutations, the r-dependent coupling and the extra doubles
    // panels used to apply the two square roots of the spin metric.
    let plan = match (theory, excited) {
        (Theory::Cc2, true) => 40 * m * m * k + 24 * q * q,
        (Theory::Cc2, false) => 21 * m * m * k + 12 * q * q,
        (Theory::Adc2(_), true) => 9 * m * m * k + 36 * q * q,
        (Theory::Adc2(_), false) => 5 * m * m * k + 12 * q * q,
    };
    let nd = subspace(opt.roots) as u128;
    let response = if excited {
        (2 * nd + 2 * opt.roots as u128 + 14) * (q * q + q) + 10 * nd * nd
    } else {
        20 * q
    };
    let fit = if aux.is_some() {
        6 * n * n * k + 6 * k * k
    } else {
        4 * n.pow(4)
    };
    let ao = if r.packed.is_some() {
        packed_eri_bytes(r.nao()).context("packed AO dimension overflow")?
    } else {
        0
    };
    let need = (ao as u128) + (r.retained_bytes as u128) + 8 * (18 * n * n + plan + response + fit);
    ensure!(need<=budget.max_bytes() as u128,"{name} in-core storage estimate {} MiB exceeds max_memory_mb={} ({} active singles and {} integral columns). Reduce the basis, roots or use RI-{name}.",(need+1048575)/1048576,budget.max_memory_mb(),q,k);
    Ok(())
}

/// Construct the two factors and evaluate the ground energy (DIIS for
/// CC2, direct MP2 for ADC). Then solve the spin-resolved secular problem.
pub(super) fn solve(
    mol: &Molecule,
    hf: &RhfResult,
    o: &RhfOptions,
    opt: &Cc2Options,
    r: &Reference,
    theory: Theory,
) -> Result<Solution> {
    let name = theory.name();
    let f = opt.frozen_occupied_orbitals;
    let occ = hf.occupied_orbitals;
    let n = r.nao();
    ensure!(
        f < occ && occ < n,
        "{name} requires at least one active occupied and one virtual orbital"
    );
    ensure!(
        matches!(hf.two_electron_mode, HartreeFockTwoElectronMode::Exact),
        "{name} requires a conventional RHF reference. Choose RI-{name} to fit only correlation"
    );
    ensure!(
        hf.orbital_energies.len() == n,
        "incomplete {name} reference orbital energies"
    );
    for ((i, j), &v) in r.spins[0].fock.indexed_iter() {
        let target = if i == j { hf.orbital_energies[i] } else { 0. };
        ensure!((v-target).abs()<2e-6,"{name} requires a canonical unshifted RHF reference. MO Fock error {:.3e} Eh at {},{}. Tighten SCF convergence.",v-target,i+1,j+1);
    }
    let singles = (occ - f) * (n - occ);
    opt.validate(singles, name)?;
    let mut search = opt.clone();
    // At a window boundary a scalar Hessian can look well defined even
    // when the next state is degenerate. Compute that neighbour as a guard.
    if opt.state.is_some() && opt.roots < singles {
        search.roots += 1;
    }
    let budget = MemoryBudget::from_megabytes(opt.max_memory_mb.min(o.max_memory_mb))?;
    let aux = opt
        .auxiliary_basis
        .as_deref()
        .map(|name| RiAuxiliaryBasis::load_correlation(mol, name, o.basis_representation))
        .transpose()?;
    check_storage(r, &search, aux.as_ref(), budget, theory)?;
    let (a, b, fit) = if let Some(aux) = aux {
        let fit = Fit::new(mol, r, aux)?;
        let (a, b) = fit.legs(&pairs(f, n))?;
        (a, Some(b), Some(fit))
    } else {
        let a = exact(r, f, budget)?;
        // Only CC2 needs a second leg for its T1 transformation.
        // ADC uses the packed ERIs directly, without a dense identity.
        let b = (theory == Theory::Cc2).then(|| Array2::eye(a.ncols()));
        (a, b, None)
    };
    let mut model = Model::new(
        &hf.orbital_energies[f..],
        occ - f,
        &a,
        b.as_ref(),
        (opt.roots > 0).then_some(opt.spin),
        opt.pole_tolerance,
        theory,
    )?;
    drop((a, b));
    let (iterations, amplitude_residual) = amplitudes(&mut model, opt)?;
    let correlation_energy = model.plan.data[model.energy][0];
    let ground_state_energy = hf.total_energy + correlation_energy;
    let (mut roots, response_iterations) = spectrum(&mut model, &search)?;
    let state = if let (Some(index), Some(tracker)) = (opt.state, &opt.root_following) {
        // The doubles amplitudes depend on omega and the CC2 metric is
        // biorthogonal. This *character diagnostic* uses only the normalized
        // right singles. It is not a many-body wavefunction overlap.
        let c = r.spins[0].c;
        let amplitudes = roots
            .iter()
            .map(|root| {
                Array2::from_shape_vec((occ - f, n - occ), root.singles.clone()).map(|x| vec![x])
            })
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let frame = ResponseWavefunction::new(
            vec![c.slice(s![.., f..occ]).to_owned()],
            vec![c.slice(s![.., occ..]).to_owned()],
            amplitudes,
            mol,
            o.basis_representation == RhfBasisRepresentation::Spherical,
        );
        let selected = tracker
            .lock()
            .map_err(|_| anyhow::anyhow!("{name} tracking state poisoned"))?
            .select(frame, index)
            .with_context(|| format!("{name} right singles character tracking failed"))?;
        ensure!(
            selected < opt.roots,
            "the selected {name} state has moved outside the search window. Increase roots in {}",
            theory.block()
        );
        Some(selected)
    } else {
        opt.state
    };
    let state_gap = state.and_then(|i| {
        roots
            .iter()
            .enumerate()
            .filter(|(j, _)| i != *j)
            .map(|(_, other)| (roots[i].excitation_energy - other.excitation_energy).abs())
            .reduce(f64::min)
    });
    roots.truncate(opt.roots);
    let total_energy = ground_state_energy + state.map_or(0., |i| roots[i].excitation_energy);
    let result = Cc2Result {
        reference_energy: hf.total_energy,
        correlation_energy,
        ground_state_energy,
        total_energy,
        roots,
        state,
        state_gap,
        iterations,
        amplitude_residual,
        response_iterations,
        active_occupied: occ - f,
        virtual_orbitals: n - occ,
        fitting_rank: fit.as_ref().map(|fit| fit.metric.rank()),
    };
    Ok(Solution { result, model, fit })
}

/// Conventional CC2 or RI-CC2 on the supplied canonical RHF determinant.
/// The correlation energy, vertical excitation energies and total energies
/// are returned in hartree. The spectrum is obtained at a single geometry.
/// For a requested excited-state total, state is a zero-based root index.
pub fn closed_shell_cc2(
    mol: &Molecule,
    hf: &RhfResult,
    o: &RhfOptions,
    opt: &Cc2Options,
) -> Result<Cc2Result> {
    energy(mol, hf, o, opt, Theory::Cc2)
}

/// Common spin-resolved second-order energy entry point. The theory
/// selects a complete model, including its ground-state correction.
pub(in crate::correlation) fn energy(
    mol: &Molecule,
    hf: &RhfResult,
    o: &RhfOptions,
    opt: &Cc2Options,
    theory: Theory,
) -> Result<Cc2Result> {
    let r = Reference::restricted(mol, hf, o)?;
    Ok(solve(mol, hf, o, opt, &r, theory)?.result)
}
