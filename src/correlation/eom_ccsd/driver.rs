//! Native EOM-EE-CCSD, built on Behemoth's converged RCCSD amplitudes.
//!
//! The molecular Hamiltonian includes the frozen shells in the reference
//! Fock matrix. All two-body contractions in the cluster and neutral
//! response equations use only the active orbitals, in the same order.

use super::{
    equations::Model, integrals::pair, spin::Space, EomOptions, EomResult, EomRoot, EomSpin,
};
use crate::correlation::{
    cc2::{driver::exact, plan::dot},
    cc_davidson::{self, subspace, Search},
    ccsd::{closed_shell_ccsd, closed_shell_ccsd_factors, CcsdLadder, CcsdOptions},
};
use crate::hamiltonian::hartree_fock::{
    hessian::Reference, HartreeFockTwoElectronMode, RhfBasisRepresentation, RhfOptions, RhfResult,
};
use crate::hamiltonian::tddft::state_overlap::ResponseWavefunction;
use crate::integrals::ri_auxiliary_basis::RiAuxiliaryBasis;
use crate::molecule::Molecule;
use crate::numeric::{
    linalg::{Backend, LinAlg},
    memory::{packed_eri_bytes, MemoryBudget},
};
use anyhow::{ensure, Context, Result};
use ndarray::{s, Array2};

/// One geometry's data, reused by the response equations. Only the
/// selected full right vector survives the multiroot Davidson solve.
pub(super) struct Solution {
    pub result: EomResult,
    /// Unwhitened MO factors and metric retained for analytical derivatives.
    pub fit: Option<crate::correlation::cc2::driver::Fit>,
    pub model: Model,
    pub space: Space,
    pub derivative_bytes: usize,
    pub right: Option<Vec<f64>>,
    pub eps: Vec<f64>,
    pub triples: Option<super::star::Adjoint>,
}

/// Spin-adapted CIS guesses. A_{ia,jb} = δij δab Δia +
/// 2 δ(S,0) (ia|jb) − (ij|ab). The guess orbitals need not have
/// spatial symmetry labels. The actual iteration uses the entire
/// singles+doubles Jacobian, including de-excitation couplings.
fn guesses(
    s: Space,
    d: &[f64],
    g: &Array2<f64>,
    right: Option<&Array2<f64>>,
    roots: usize,
) -> Result<Vec<Vec<f64>>> {
    let ri = right.map(|y| super::ri::guess_blocks(g, y, s.o, s.v, s.spin == EomSpin::Singlet));
    let q = s.singles();
    let mut a = Array2::zeros((q, q));
    for ((ia, jb), x) in a.indexed_iter_mut() {
        let (i, a) = (ia / s.v, s.o + ia % s.v);
        let (j, b) = (jb / s.v, s.o + jb % s.v);
        if ia == jb {
            *x = d[ia]
        }
        if let Some((direct, exchange)) = &ri {
            if let Some(coulomb) = direct {
                *x += 2. * coulomb[(ia, jb)];
            }
            *x -= exchange[(i * s.o + j, (a - s.o) * s.v + b - s.o)];
        } else {
            if s.spin == EomSpin::Singlet {
                *x += 2. * g[(pair(i, a), pair(j, b))]
            }
            *x -= g[(pair(i, j), pair(a, b))]
        }
    }
    let (_, coeff) = LinAlg::new(Backend::Auto)?.eigh(&a)?;
    let mut basis = vec![];
    for j in 0..q.min(roots + 3) {
        let mut y = coeff.column(j).to_vec();
        y.resize(s.len(), 0.);
        basis.push(y)
    }
    Ok(basis)
}

/// In-core peak of the CCSD residual, one Jacobian product, Davidson
/// trial/image pairs, Ritz vectors and integral preparation. All terms
/// are in bytes after multiplying the number of real scalars by eight.
/// Exact AO integrals and other live data are counted separately.
fn storage(
    r: &Reference,
    s: Space,
    roots: usize,
    m: &Model,
    b: MemoryBudget,
    triples: Option<bool>,
) -> Result<(usize, u128)> {
    let n = r.nao() as u128;
    let ao = if r.packed.is_some() {
        packed_eri_bytes(r.nao()).context("EOM-CCSD AO dimension overflow")? as u128
    } else {
        0
    };
    let resident = r.retained_bytes as u128 + ao;
    let peak = workspace(s, roots, m, n, triples);
    let required = resident + 8 * peak;
    ensure!(
        required <= b.max_bytes() as u128,
        "EOM-CCSD in-core estimate {} MiB exceeds max_memory_mb={} \
         ({} active occupied, {} virtual). Reduce basis size or roots.",
        required.div_ceil(1048576),
        b.max_memory_mb(),
        s.o,
        s.v
    );
    // The independently budgeted CCSD solve shares the AO and MO
    // factors and the Coulomb metric with the response preparation.
    let retained_fit = m.inputs.fit.map_or(0, |fit| {
        let k = fit.k as u128;
        8 * (3 * n * n * k + 6 * k * k)
    });
    Ok((
        ((b.max_bytes() as u128 - resident - retained_fit) / 1_000_000) as usize,
        required,
    ))
}

/// Count additional f64 elements for an energy solve. The Davidson
/// root count includes the internal neighbour used for state isolation.
pub(super) fn workspace(s: Space, roots: usize, m: &Model, n: u128, triples: Option<bool>) -> u128 {
    let q = s.singles() as u128;
    let k = subspace(roots) as u128;
    let nd = s.len() as u128;
    let davidson = (2 * k + 3 * roots as u128 + 16) * nd + 10 * k * k;
    let work = if let Some(schedule) = &m.schedule {
        super::workspace::with_headroom(schedule.energy(m, s, n, davidson))
    } else {
        2 * m.elements as u128 + davidson + 6 * q * q + 5 * n.pow(4) + 32 * n * n
    };
    if let Some(gradient) = triples {
        let panels = m.elements as u128 * if gradient { 4 } else { 2 };
        work.max(panels + super::star::workspace(s, gradient) + nd * roots as u128)
    } else {
        work
    }
}

/// Construct the full Hamiltonian, verify the independently evaluated
/// CCSD residual, then obtain real right eigenpairs from the CIS start.
/// A neighbour above the selected root guards against accidental
/// degeneracy at the upper boundary of the requested spectrum.
pub(super) fn solve(
    mol: &Molecule,
    hf: &RhfResult,
    o: &RhfOptions,
    opt: &EomOptions,
    r: &Reference,
    gradient: bool,
) -> Result<Solution> {
    let f = opt.frozen_occupied_orbitals;
    let occ = hf.occupied_orbitals;
    let n = r.nao();
    ensure!(
        f < occ && occ < n,
        "EOM-CCSD requires at least one active occupied and one virtual orbital"
    );
    ensure!(
        matches!(hf.two_electron_mode, HartreeFockTwoElectronMode::Exact),
        "EOM-CCSD requires a conventional RHF reference"
    );
    ensure!(
        hf.orbital_energies.len() == n,
        "incomplete EOM-CCSD reference orbital energies"
    );
    for ((i, j), &v) in r.spins[0].fock.indexed_iter() {
        let target = if i == j { hf.orbital_energies[i] } else { 0. };
        ensure!(
            (v - target).abs() < 2e-6,
            "EOM-CCSD requires a canonical unshifted RHF reference. \
             MO Fock error {:.3e} Eh at {},{}. Tighten SCF convergence.",
            v - target,
            i + 1,
            j + 1
        );
    }

    let space = Space {
        o: occ - f,
        v: n - occ,
        spin: opt.spin,
    };
    opt.validate(space.singles())?;
    ensure!(
        opt.auxiliary_basis.is_some() || r.packed.is_some(),
        "conventional EOM-CCSD requires stored four-centre integrals. Use RI-EOM-CCSD for direct SCF"
    );
    let auxiliary = opt
        .auxiliary_basis
        .as_deref()
        .map(|name| RiAuxiliaryBasis::load_correlation(mol, name, o.basis_representation))
        .transpose()?;
    let auxiliary_size = auxiliary
        .as_ref()
        .map(RiAuxiliaryBasis::number_of_functions);
    let count = opt.roots
        + usize::from(
            (opt.state.is_some() || opt.perturbative_triples) && opt.roots < space.singles(),
        );
    let budget = MemoryBudget::from_megabytes(opt.max_memory_mb.min(o.max_memory_mb))?;
    let eps = hf.orbital_energies[f..].to_vec();
    ensure!(
        eps[space.o..]
            .iter()
            .all(|a| eps[..space.o].iter().all(|i| a - i > 1e-9)),
        "EOM-CCSD requires a gapped Aufbau RHF reference"
    );
    // The compact graph is complete (including the selected-state
    // polynomial, if required) before the memory check. The star
    // correction reads additional spin blocks from the legacy graph.
    let mut model = if opt.use_compact() {
        use super::compact::{Schedule, Task};
        let mut m = Model::record_source(space.o, space.v, Some(space.spin), auxiliary_size);
        let task = match (gradient, opt.state) {
            (false, _) => Task::Spectrum(space.spin),
            (true, None) => Task::GroundDerivative,
            (true, Some(_)) => Task::ExcitedDerivative,
        };
        m.schedule = Some(Schedule::new(&mut m, task));
        m
    } else {
        Model::record(space.o, space.v)
    };
    let (remaining, energy_bytes) = storage(
        r,
        space,
        count,
        &model,
        budget,
        opt.perturbative_triples.then_some(gradient),
    )?;
    // Factor only after the energy preflight. The metric rank decides
    // the storage and the choice of derivative formulas for V^+.
    let (fit, factors) = if let Some(aux) = auxiliary {
        let (fit, factors) = super::ri::prepare(mol, r, aux)?;
        if gradient {
            fit.metric.validate_derivative_domain()?;
        }
        (Some(fit), Some(factors))
    } else {
        (None, None)
    };
    let fitting_rank = factors.as_ref().map(|b| b.rank());
    // Estimate the adjoint storage before entering the CC iterations.
    let derivative_bytes = if gradient {
        super::derivatives::storage(mol, r, o, space, &model)?
    } else {
        0
    };
    if opt.verbosity > 0 {
        let algorithm = if let Some(rank) = fitting_rank {
            println!(
                "  RI-EOM-CCSD metric rank {rank}, dimension {}. Direct particle ladder.",
                auxiliary_size.unwrap()
            );
            "RI compact"
        } else if opt.use_compact() {
            "compact"
        } else {
            "legacy"
        };
        println!(
            "  EOM-CCSD {algorithm} in-core estimate for energy {:.1} MiB",
            energy_bytes as f64 / 1048576.
        );
        if gradient {
            println!(
                "  EOM-CCSD {algorithm} analytical derivative estimate {:.1} MiB",
                derivative_bytes as f64 / 1048576.
            );
        }
    }
    // The projected residual contains energy times amplitude. Solve
    // the ground equations more tightly than the requested spectrum.
    let cc_options = CcsdOptions {
        ladder: if factors.is_some() {
            CcsdLadder::Direct
        } else {
            CcsdLadder::Auto
        },
        max_memory_mb: remaining,
        frozen_occupied_orbitals: f,
        energy_threshold: (opt.tolerance * 0.001).clamp(1e-14, 1e-12),
        amplitude_threshold: (opt.tolerance * 0.01).clamp(1e-13, 1e-10),
        max_iterations: opt.max_iterations,
        verbosity: opt.verbosity.saturating_sub(1),
        ..Default::default()
    };
    let cc = if let Some(factors) = factors {
        closed_shell_ccsd_factors(hf, &factors, &cc_options)?
    } else {
        closed_shell_ccsd(hf, &cc_options)?
    };
    ensure!(
        cc.converged,
        "EOM-CCSD requires converged CCSD amplitudes (residual {:.3e})",
        cc.amplitude_residual_norm
    );
    let (g, right_leg) = if let Some(data) = &fit {
        let map = crate::correlation::cc2::driver::pairs(f, n);
        let (x, y) = data.legs(&map)?;
        (x, Some(y))
    } else {
        (exact(r, f, budget)?, None)
    };
    let amplitude_residual = if let Some(y) = &right_leg {
        model.evaluate_legs(&cc, &r.spins[0].fock, &g, Some(y))?
    } else {
        model.evaluate(&cc, &r.spins[0].fock, &g)?
    };
    ensure!(
        amplitude_residual < 1e-8,
        "EOM-CCSD projected ground residual {amplitude_residual:.3e} Eh \
         is inconsistent with the CCSD solution"
    );
    let (iterations, correlation_energy, ground_state_energy) =
        (cc.iterations, cc.correlation_energy, cc.total_energy);
    drop(cc);
    let mut integrals = Some((g, right_leg));
    let (mut ritz, response_iterations) = if count == 0 {
        (vec![], 0)
    } else {
        let d = space.diagonal(&eps);
        let (left, right) = integrals.as_ref().unwrap();
        let basis = guesses(space, &d, left, right.as_ref(), count)?;
        // The CIS start is the last consumer of the complete pair
        // square. All later EOM products use the selected subblocks.
        if model.schedule.is_some() {
            drop(integrals.take());
        }
        let search = Search {
            name: "EOM-CCSD",
            roots: count,
            tolerance: opt.tolerance,
            max_iterations: opt.max_iterations,
            verbosity: opt.verbosity,
            positive: 1e-9,
        };
        cc_davidson::spectrum(search, &d, basis, |x| model.apply(space, x, false))?
    };
    drop(integrals);
    let mut roots = Vec::with_capacity(ritz.len());
    for x in &ritz {
        let c = &x.vector[..space.singles()];
        let singles_weight = dot(c, c);
        ensure!(
            singles_weight.is_finite() && singles_weight > 1e-14,
            "EOM-CCSD state has no resolvable singles character"
        );
        roots.push(EomRoot {
            excitation_energy: x.excitation_energy,
            ccsd_excitation_energy: x.excitation_energy,
            triples_correction: None,
            residual_norm: x.residual_norm,
            singles_weight,
            singles: c.iter().map(|t| t / singles_weight.sqrt()).collect(),
        });
    }
    let state = if let (Some(index), Some(tracker)) = (opt.state, &opt.root_following) {
        // Track the right singles character in the AO metric. The full
        // biorthogonal left/right pair enters the derivative separately.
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
            .map_err(|_| anyhow::anyhow!("EOM-CCSD tracking state poisoned"))?
            .select(frame, index)
            .context("EOM-CCSD right singles character tracking failed")?;
        ensure!(
            selected < opt.roots,
            "the selected EOM-CCSD state has moved outside the search window. Increase roots in @eom"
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
    // Identify and order by parent eigenstates. A noniterative shift
    // can exchange the energetic order without changing a root index.
    let mut triples = None;
    if opt.perturbative_triples {
        let tol = (0.1 * opt.tolerance).clamp(1e-12, 1e-9);
        for i in 0..opt.roots {
            let w = ritz[i].excitation_energy;
            let gap = ritz
                .iter()
                .enumerate()
                .filter(|(j, _)| i != *j)
                .map(|(_, x)| (x.excitation_energy - w).abs())
                .reduce(f64::min);
            let take = gradient && state == Some(i);
            let (de, adjoint) = super::star::correction(
                &mut model,
                space,
                &eps,
                w,
                gap,
                &ritz[i].vector,
                tol,
                take,
            )?;
            if take {
                triples = adjoint
            }
            ensure!(
                w + de > 0.,
                "EOM-CCSD* gives a nonpositive excitation for root {}",
                i + 1
            );
            roots[i].triples_correction = Some(de);
            roots[i].excitation_energy = w + de;
        }
    }
    roots.truncate(opt.roots);
    let total_energy = ground_state_energy + state.map_or(0., |i| roots[i].excitation_energy);
    let result = EomResult {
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
        fitting_rank,
    };
    let right = state.map(|i| std::mem::take(&mut ritz[i].vector));
    Ok(Solution {
        result,
        fit,
        derivative_bytes,
        model,
        space,
        right,
        eps,
        triples,
    })
}

/// Compute a neutral spectrum and/or a state energy on a canonical RHF
/// determinant. The output ground and excited energies are total energies
/// in hartree. A derivative uses the same fixed frozen-core partition.
pub fn closed_shell_eom_ccsd(
    mol: &Molecule,
    hf: &RhfResult,
    o: &RhfOptions,
    opt: &EomOptions,
) -> Result<EomResult> {
    let r = Reference::restricted(mol, hf, o)?;
    Ok(solve(mol, hf, o, opt, &r, false)?.result)
}
