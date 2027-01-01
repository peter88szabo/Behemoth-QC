//! High-spin restricted open-shell Kohn-Sham.
//!
//! One determinant with common spatial orbitals: the closed orbitals hold both
//! spins, the open ones an alpha electron. The spin Kohn-Sham matrices come
//! from the UKS builder; the orbital conditions `F^beta_CO = 0`,
//! `F^alpha_OV = 0` and `(F^alpha + F^beta)_CV = 0` are those of ROHF.
//!
//! This is not the spin-purified [`super::lowspin_roks`], whose state combines
//! several determinants.

use std::time::Instant;

use anyhow::{bail, ensure, Result};
use ndarray::{s, Array2, Axis};

use super::direct_fock::uses_direct_fock;
use super::functionals::GgaFunctional;
use super::lowspin_roks::RoksContext;
use super::rks::{DftTwoElectronMode, RksOptions};
use super::uks::{open_shell_options, UksBuild};
use crate::hamiltonian::hartree_fock::{
    build_roothaan_effective_fock, canonicalize_within_rohf_spaces, occupy_rohf_orbitals,
    common_orbital_start, one_spin_density, rohf_level_shift,
    rohf_stationarity_error,
    RohfIteration, RohfResult,
};
use crate::correlation::rijk::RiJkOptions;
use crate::integrals::molecular_spherical_basis::MolecularSphericalBasis;
use crate::lowdin_gendiag::{diag_in_orthonormal_basis_with_linalg, lowdin_orthogonalizer};
use crate::molecule::Molecule;
use crate::numeric::linalg::{orthonormal_commutator_error_array2, Backend, LinAlg};
use crate::solver::direct_minimisation::{
    minimise_over_coupled_rotations, restricted_open_shell_blocks, DirectMinimisationOptions,
};
use crate::solver::restricted_scf::{
    vector_rms, RestrictedScfOptions, ScfConvergenceAccelerator,
};

/// Converged high-spin ROKS determinant.
#[derive(Clone, Debug)]
pub struct HighSpinRoksResult {
    /// The determinant, with the spin Kohn-Sham matrices in `alpha_fock` and
    /// `beta_fock`.
    pub determinant: RohfResult,
    /// Semilocal potentials `V_xc^alpha`, `V_xc^beta`, without exact exchange.
    pub xc_matrices: [Array2<f64>; 2],
    pub xc_energy: f64,
    pub exact_exchange_fraction: f64,
    pub functional: String,
    pub grid_points: usize,
}

impl HighSpinRoksResult {
    /// Full exact exchange and no semilocal functional.
    pub fn is_hartree_fock(&self) -> bool {
        self.exact_exchange_fraction == 1.0
            && self.xc_matrices.iter().all(|matrix| matrix.iter().all(|value| *value == 0.0))
    }
}

/// Electrons removed at most to build the ionic starts.
const REMOVED_ELECTRONS: usize = 2;
/// SCF cycles of an ion.
const ION_CYCLES: usize = 15;
/// SCF cycles of a start before its energy is compared with the best state.
const TRIAL_CYCLES: usize = 40;
/// Starts further above the best state (hartree) are not converged: when they
/// are made from an ion, by exchange, and after some cycles.
const ION_WINDOW: f64 = 0.6;
const EXCHANGE_WINDOW: f64 = 0.2;
const TRIAL_WINDOW: f64 = 0.05;
const TRIAL_CHECK: usize = 12;
/// Level shift (hartree) of the SCF from the atomic guess, and of any other once
/// its energy has jumped above the lowest one by `ENERGY_JUMP`. It stays until the orbital
/// gradient falls below `SHIFT_REMOVAL`.
const LEVEL_SHIFT: f64 = 0.5;
const ENERGY_JUMP: f64 = 0.05;
const SHIFT_REMOVAL: f64 = 1e-4;
/// Times the closed-open exchange is repeated from an improved state.
const EXCHANGE_ROUNDS: usize = 3;
/// Determinants of one ion that are evaluated, and starts that are converged.
const SCREENED_DETERMINANTS: usize = 40;
const CONVERGED_STARTS: usize = 3;
/// Starts closer than this in energy (hartree) are taken as the same state.
const SAME_STATE: f64 = 1e-5;

/// How an SCF cycle picks its occupied orbitals.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Occupation {
    /// By energy, as ROHF does.
    Energy,
    /// By overlap with the previous cycle, which stays on one determinant.
    Overlap,
}

#[derive(Clone, Copy)]
struct Thresholds {
    energy: f64,
    gradient: f64,
    /// Return the orbitals of this cycle if not converged by then: a start
    /// does not need more. `None` demands convergence.
    give_up_after: Option<usize>,
    /// Return early if the energy is above this after [`TRIAL_CHECK`] cycles.
    ceiling: f64,
    /// Level shift from the first cycle on.
    shift: f64,
}

struct Shells {
    closed: usize,
    open: usize,
}

struct Converged {
    orbitals: Array2<f64>,
    effective: Array2<f64>,
    densities: [Array2<f64>; 2],
    build: UksBuild,
    total: f64,
    history: Vec<RohfIteration>,
}

struct Solver<'a> {
    context: RoksContext<'a>,
    overlap: Array2<f64>,
    nuclear: f64,
    linalg: LinAlg,
    orthogonalizer: Array2<f64>,
    scf_options: RestrictedScfOptions,
    options: &'a RksOptions,
}

impl<'a> Solver<'a> {
    fn new(context: RoksContext<'a>, options: &'a RksOptions) -> Result<Self> {
        let overlap = context.overlap().clone();
        Ok(Self {
            nuclear: context.nuclear_repulsion(),
            linalg: LinAlg::new(Backend::Auto)?,
            orthogonalizer: lowdin_orthogonalizer(&overlap, options.overlap_eigenvalue_floor)?,
            scf_options: open_shell_options(options).restricted_scf_options(),
            context,
            overlap,
            options,
        })
    }

    fn evaluate(
        &self,
        orbitals: &Array2<f64>,
        shells: &Shells,
    ) -> Result<([Array2<f64>; 2], UksBuild)> {
        let densities = [
            one_spin_density(orbitals, shells.closed + shells.open)?,
            one_spin_density(orbitals, shells.closed)?,
        ];
        let build = self.context.build_determinant(
            &densities,
            [orbitals, orbitals],
            [shells.closed + shells.open, shells.closed],
        )?;
        Ok((densities, build))
    }

    /// Eigenvectors of the spin-averaged Kohn-Sham matrix of a guess density.
    fn first_orbitals(&self, densities: &[Array2<f64>; 2]) -> Result<Array2<f64>> {
        let mut factors = Vec::with_capacity(2);
        for density in densities {
            let metric = -self.overlap.dot(density).dot(&self.overlap);
            let (negative, mut orbitals) = diag_in_orthonormal_basis_with_linalg(
                &self.linalg,
                &metric,
                &self.orthogonalizer,
                1,
            )?;
            let occupied = negative.iter().take_while(|n| **n < -1e-10).count();
            for (mut column, n) in orbitals.columns_mut().into_iter().zip(&negative).take(occupied) {
                column *= (-n).sqrt();
            }
            factors.push((orbitals, occupied));
        }
        let build = self.context.build_determinant(
            densities,
            [&factors[0].0, &factors[1].0],
            [factors[0].1, factors[1].1],
        )?;
        let average = (&build.alpha_kohn_sham_matrix + &build.beta_kohn_sham_matrix) * 0.5;
        let (_, orbitals) = diag_in_orthonormal_basis_with_linalg(
            &self.linalg,
            &average,
            &self.orthogonalizer,
            1,
        )?;
        Ok(orbitals)
    }

    fn converge(
        &self,
        mut orbitals: Array2<f64>,
        shells: &Shells,
        occupation: Occupation,
        thresholds: Thresholds,
        print: bool,
    ) -> Result<Converged> {
        let (closed, open) = (shells.closed, shells.open);
        let mut accelerator =
            ScfConvergenceAccelerator::new(self.overlap.nrows(), &self.scf_options)?;
        let mut history: Vec<RohfIteration> = Vec::new();
        let mut previous = f64::INFINITY;
        let mut rescued = false;
        let mut shift = self.options.level_shift.max(thresholds.shift);
        let mut lowest: Option<(f64, Array2<f64>)> = None;
        if print {
            println!("  Iter     Total energy (Eh)      Delta E (Eh)    Orbital gradient RMS");
        }
        loop {
            let iteration = history.len() + 1;
            let (densities, build) = self.evaluate(&orbitals, shells)?;
            let total = build.electronic_energy + self.nuclear;
            let focks = [&build.alpha_kohn_sham_matrix, &build.beta_kohn_sham_matrix];
            let gradient =
                vector_rms(&rohf_stationarity_error(&orbitals, focks[0], focks[1], closed, open));
            let change = (total - previous).abs();
            history.push(RohfIteration {
                iteration,
                electronic_energy: build.electronic_energy,
                total_energy: total,
                energy_change: change,
                density_rms: f64::NAN,
                commutator_rms: gradient,
            });
            if print {
                println!("  {iteration:>4} {total:>21.10} {change:>17.3e} {gradient:>23.3e}");
            }
            let effective = build_roothaan_effective_fock(
                &orbitals,
                &self.overlap,
                focks[0],
                focks[1],
                closed,
                open,
            )?;
            // The first cycle after the direct minimisation only evaluates its
            // converged orbitals. DIIS can leave such a minimum again.
            let minimised = rescued && iteration == 1;
            let converged =
                minimised || (change < thresholds.energy && gradient < thresholds.gradient);
            let hopeless = iteration >= TRIAL_CHECK && total > thresholds.ceiling;
            if converged
                || hopeless
                || thresholds.give_up_after.is_some_and(|limit| iteration >= limit)
            {
                return Ok(Converged { orbitals, effective, densities, build, total, history });
            }
            if iteration >= self.options.max_iterations {
                ensure!(
                    !rescued && self.options.scf_direct_minimisation_fallback,
                    "high-spin ROKS did not converge in {iteration} iterations: energy change \
                     {change:.3e} hartree, orbital gradient {gradient:.3e}"
                );
                rescued = true;
                let mut energy_and_focks = |c: &[Array2<f64>]| -> Result<(f64, Vec<Array2<f64>>)> {
                    let (_, build) = self.evaluate(&c[0], shells)?;
                    Ok((
                        build.electronic_energy + self.nuclear,
                        vec![build.alpha_kohn_sham_matrix, build.beta_kohn_sham_matrix],
                    ))
                };
                let solution = minimise_over_coupled_rotations(
                    vec![orbitals.clone()],
                    &restricted_open_shell_blocks(orbitals.ncols(), closed, open),
                    &DirectMinimisationOptions {
                        verbosity: self.options.verbosity,
                        ..DirectMinimisationOptions::default()
                    },
                    &mut energy_and_focks,
                )?;
                if !solution.converged {
                    bail!("high-spin ROKS: DIIS and direct minimisation both failed to converge");
                }
                orbitals = solution.orbitals.into_iter().next().expect("one common rotation");
                history.clear();
                previous = solution.energy;
                continue;
            }
            match &lowest {
                Some((energy, best)) if total > energy + ENERGY_JUMP && shift < LEVEL_SHIFT => {
                    orbitals = best.clone();
                    shift = LEVEL_SHIFT;
                    accelerator =
                        ScfConvergenceAccelerator::new(self.overlap.nrows(), &self.scf_options)?;
                    previous = f64::INFINITY;
                    continue;
                }
                Some((energy, _)) if total >= *energy => {}
                _ => lowest = Some((total, orbitals.clone())),
            }
            let error = orthonormal_commutator_error_array2(
                &self.linalg,
                &effective,
                &(&densities[0] + &densities[1]),
                &self.overlap,
                &self.orthogonalizer,
            )?;
            let fock = accelerator.matrix_for_diagonalization(
                iteration,
                &effective,
                error,
                &self.scf_options,
            )?;
            let fock = if shift > 0.0 && gradient > SHIFT_REMOVAL {
                fock + rohf_level_shift(&orbitals, &self.overlap, closed, open, shift)
            } else {
                fock
            };
            let (energies, candidate) =
                diag_in_orthonormal_basis_with_linalg(&self.linalg, &fock, &self.orthogonalizer, 1)?;
            orbitals = match occupation {
                Occupation::Energy => occupy_rohf_orbitals(
                    &orbitals,
                    &candidate,
                    &energies.to_vec(),
                    focks[0],
                    &self.overlap,
                    closed,
                    open,
                )?,
                Occupation::Overlap => follow(&orbitals, &candidate, &self.overlap, shells),
            };
            previous = total;
        }
    }

    /// Starts from ions with one or two electrons fewer. The electrons leave
    /// doubly occupied orbitals, so the ion has the higher spin and fewer ways
    /// to occupy a partly filled shell: d6 becomes d5, one electron in each
    /// orbital. They return to the ion's open orbitals in every possible way.
    /// Yields the determinants in order of energy, one per energy.
    fn ionic_starts(
        &self,
        guess: &Array2<f64>,
        shells: &Shells,
    ) -> Result<Vec<(f64, usize, Array2<f64>)>> {
        let loose =
            Thresholds { energy: 1e-5, gradient: 1e-3, give_up_after: Some(ION_CYCLES), ceiling: f64::INFINITY, shift: 0.0 };
        let mut starts: Vec<(f64, usize, Array2<f64>)> = Vec::new();
        for removed in 1..=REMOVED_ELECTRONS.min(shells.closed) {
            let ion = Shells { closed: shells.closed - removed, open: shells.open + removed };
            if ion.closed + ion.open >= guess.ncols() {
                break;
            }
            let state = self.converge(guess.clone(), &ion, Occupation::Energy, loose, false)?;
            let orbitals = state.orbitals;
            for paired in combinations(ion.open, removed).into_iter().take(SCREENED_DETERMINANTS) {
                let start = pair_first(&orbitals, &ion, &paired);
                let energy = self.evaluate(&start, shells)?.1.electronic_energy + self.nuclear;
                starts.push((energy, removed, start));
            }
        }
        starts.sort_by(|a, b| a.0.total_cmp(&b.0));
        starts.dedup_by(|a, b| (a.0 - b.0).abs() < SAME_STATE);
        Ok(starts)
    }

    /// Determinants in which the paired electron of one of the highest closed
    /// orbitals and an open orbital change places, in order of energy. These
    /// indicate an unstable occupation within the chosen spin sector.
    fn exchanged_starts(
        &self,
        state: &Converged,
        shells: &Shells,
    ) -> Result<Vec<(f64, Array2<f64>)>> {
        let (closed, open) = (shells.closed, shells.open);
        let orbitals = canonicalize_within_rohf_spaces(
            &self.linalg,
            &state.orbitals,
            &state.effective,
            closed,
            open,
        )?;
        // The exchange moves one beta electron, so its beta orbital energies
        // select the determinants worth a Fock build.
        let beta = &state.build.beta_kohn_sham_matrix;
        let level = |p: usize| {
            let column = orbitals.column(p);
            column.dot(&beta.dot(&column))
        };
        let mut moves: Vec<(f64, usize, usize)> = Vec::new();
        for i in closed.saturating_sub(open)..closed {
            for t in closed..closed + open {
                moves.push((level(t) - level(i), i, t));
            }
        }
        moves.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut starts = Vec::new();
        for (_, i, t) in moves.into_iter().take(2 * open) {
            let mut order: Vec<usize> = (0..orbitals.ncols()).collect();
            order.swap(i, t);
            let start = orbitals.select(Axis(1), &order);
            let energy = self.evaluate(&start, shells)?.1.electronic_energy + self.nuclear;
            starts.push((energy, start));
        }
        starts.sort_by(|a, b| a.0.total_cmp(&b.0));
        Ok(starts)
    }
}

/// All ways to choose `count` of `0..size`, in lexical order.
fn combinations(size: usize, count: usize) -> Vec<Vec<usize>> {
    if count == 0 {
        return vec![Vec::new()];
    }
    (0..size)
        .flat_map(|last| {
            combinations(last, count - 1).into_iter().map(move |mut chosen| {
                chosen.push(last);
                chosen
            })
        })
        .collect()
}

/// Moves the open orbitals `paired` behind the closed ones.
fn pair_first(orbitals: &Array2<f64>, ion: &Shells, paired: &[usize]) -> Array2<f64> {
    let rest = (0..ion.open).filter(|t| !paired.contains(t));
    let open: Vec<usize> = paired.iter().copied().chain(rest).map(|t| ion.closed + t).collect();
    let order: Vec<usize> =
        (0..ion.closed).chain(open).chain(ion.closed + ion.open..orbitals.ncols()).collect();
    orbitals.select(Axis(1), &order)
}

/// Orbitals of `candidate` ordered closed, open, virtual by their overlap with
/// the same spaces of `previous`.
fn follow(
    previous: &Array2<f64>,
    candidate: &Array2<f64>,
    overlap: &Array2<f64>,
    shells: &Shells,
) -> Array2<f64> {
    let metric = previous.t().dot(overlap).dot(candidate);
    let mut left: Vec<usize> = (0..candidate.ncols()).collect();
    let mut order = Vec::with_capacity(left.len());
    let mut start = 0;
    for size in [shells.closed, shells.open] {
        let weight = |j: &usize| -> f64 {
            metric.slice(s![start..start + size, *j]).mapv(|x| x * x).sum()
        };
        left.sort_by(|a, b| weight(b).total_cmp(&weight(a)));
        let mut chosen: Vec<usize> = left.drain(..size).collect();
        chosen.sort_unstable();
        order.extend(chosen);
        start += size;
    }
    left.sort_unstable();
    order.extend(left);
    candidate.select(Axis(1), &order)
}

/// High-spin ROKS with a GGA or global-hybrid GGA.
///
/// A partly filled d shell has several stationary determinants, and one SCF
/// may stop at any of them. This converges the atomic guess and the best starts
/// from [`Solver::ionic_starts`], exchanges closed and open orbitals of the
/// winner, and returns the lowest state found.
pub fn restricted_open_shell_kohn_sham_gga<F: GgaFunctional + Clone + 'static>(
    molecule: &mut Molecule,
    options: &RksOptions,
    functional: F,
    functional_name: &str,
    exact_exchange_fraction: f64,
) -> Result<HighSpinRoksResult> {
    high_spin_roks_with_starts(
        molecule,
        options,
        functional,
        functional_name,
        exact_exchange_fraction,
        &[],
    )
}

/// Orbitals of another calculation in the same basis, used as an extra start.
pub struct StartOrbitals {
    pub label: String,
    pub orbitals: Array2<f64>,
}

/// [`restricted_open_shell_kohn_sham_gga`] with extra starts. Each is converged
/// on its own determinant, the closed and then the open orbitals first.
pub fn high_spin_roks_with_starts<F: GgaFunctional + Clone + 'static>(
    molecule: &mut Molecule,
    options: &RksOptions,
    functional: F,
    functional_name: &str,
    exact_exchange_fraction: f64,
    extra_starts: &[StartOrbitals],
) -> Result<HighSpinRoksResult> {
    let started = Instant::now();
    molecule.flatten_atom_orbital_info_for_hamiltonian();
    let functions = MolecularSphericalBasis::new(molecule).spherical_count();
    if uses_direct_fock(options, functions, false)? {
        return integral_direct(
            molecule,
            options,
            functional,
            functional_name,
            exact_exchange_fraction,
            extra_starts,
        );
    }
    let (guess, guess_densities, guess_name) =
        common_orbital_start(molecule, &open_shell_options(options))?;
    let shells = Shells { closed: guess.closed_orbitals, open: guess.open_orbitals };

    let context =
        RoksContext::new_gga_determinant(molecule, options, exact_exchange_fraction, functional)?;
    let solver = Solver::new(context, options)?;
    let print = options.verbosity > 0;
    let grid_points = solver.context.grid_point_count();
    if print {
        println!();
        println!("High-spin ROKS ({functional_name})");
        println!("  Closed / open orbitals    {} / {}", shells.closed, shells.open);
        println!("  Grid points               {grid_points}");
        println!();
        println!("  Search for the lowest determinant");
        println!("  {:<34} {:>20} {:>20}", "start", "first energy (Eh)", "converged (Eh)");
    }

    // The guess must converge; the others only have to get below it.
    let must = Thresholds { energy: 1e-6, gradient: 1e-4, give_up_after: None, ceiling: f64::INFINITY, shift: 0.0 };
    let may = Thresholds { give_up_after: Some(TRIAL_CYCLES), ..must };
    let report = |label: &str, first: f64, last: f64| {
        if print {
            println!("  {label:<34} {first:>20.8} {last:>20.8}");
        }
    };
    let guess_orbitals = match &guess_densities {
        Some(densities) => solver.first_orbitals(densities)?,
        None => guess.molecular_orbitals.clone(),
    };
    let first = solver.evaluate(&guess_orbitals, &shells)?.1.electronic_energy + solver.nuclear;
    let shifted = Thresholds { shift: LEVEL_SHIFT, ..must };
    let mut best = solver.converge(guess_orbitals, &shells, Occupation::Energy, shifted, false)?;
    report(&guess_name, first, best.total);
    for StartOrbitals { label, orbitals } in extra_starts {
        ensure!(orbitals.dim() == best.orbitals.dim(), "the start `{label}` has another basis");
        let first = solver.evaluate(orbitals, &shells)?.1.electronic_energy + solver.nuclear;
        let state = solver.converge(orbitals.clone(), &shells, Occupation::Overlap, must, false)?;
        report(label, first, state.total);
        if state.total < best.total - SAME_STATE {
            best = state;
        }
    }
    let starts = solver.ionic_starts(&best.orbitals, &shells)?;
    let first_best = best.total;
    let starts = starts.into_iter().filter(|start| start.0 < first_best + ION_WINDOW);
    for (energy, removed, orbitals) in starts.take(CONVERGED_STARTS) {
        let may = Thresholds { ceiling: best.total + TRIAL_WINDOW, ..may };
        let state = solver.converge(orbitals, &shells, Occupation::Overlap, may, false)?;
        report(&format!("ion with {removed} electron(s) removed"), energy, state.total);
        if state.total < best.total - SAME_STATE {
            best = state;
        }
    }
    for _ in 0..EXCHANGE_ROUNDS {
        let mut improved = false;
        let limit = best.total + EXCHANGE_WINDOW;
        let starts = solver.exchanged_starts(&best, &shells)?;
        let starts = starts.into_iter().filter(|start| start.0 < limit);
        for (energy, orbitals) in starts.take(CONVERGED_STARTS) {
            let may = Thresholds { ceiling: best.total + TRIAL_WINDOW, ..may };
            let state = solver.converge(orbitals, &shells, Occupation::Overlap, may, false)?;
            report("closed and open orbital exchanged", energy, state.total);
            if state.total < best.total - SAME_STATE {
                best = state;
                improved = true;
            }
        }
        if !improved {
            break;
        }
    }
    let orbitals = best.orbitals;
    if print {
        println!();
    }
    finish(solver, orbitals, guess, functional_name, exact_exchange_fraction, started)
        .map(|result| {
            molecule.energy = result.determinant.total_energy;
            result
        })
}

/// Integral-direct ROKS: RI-JK finds the state, and incremental builds from
/// exact integrals converge it. No four-centre integral is stored.
fn integral_direct<F: GgaFunctional + Clone + 'static>(
    molecule: &mut Molecule,
    options: &RksOptions,
    functional: F,
    functional_name: &str,
    exact_exchange_fraction: f64,
    extra_starts: &[StartOrbitals],
) -> Result<HighSpinRoksResult> {
    let started = Instant::now();
    let fitted = RksOptions {
        two_electron_mode: DftTwoElectronMode::Rijk(RiJkOptions::default()),
        use_integral_direct_fock: false,
        direct_fock_when_memory_is_short: false,
        ..options.clone()
    };
    let start = high_spin_roks_with_starts(
        molecule,
        &fitted,
        functional.clone(),
        functional_name,
        exact_exchange_fraction,
        extra_starts,
    )?;
    if options.verbosity > 0 {
        println!();
        println!("  Direct SCF from the RI-JK state: exact integrals, incremental Fock builds");
    }
    let context =
        RoksContext::new_gga_determinant(molecule, options, exact_exchange_fraction, functional)?;
    let solver = Solver::new(context, options)?;
    let orbitals = start.determinant.molecular_orbitals.clone();
    let result = finish(
        solver,
        orbitals,
        start.determinant,
        functional_name,
        exact_exchange_fraction,
        started,
    )?;
    molecule.energy = result.determinant.total_energy;
    Ok(result)
}

/// Converges the chosen state and assembles the result; `guess` supplies the
/// one-electron matrices.
fn finish(
    solver: Solver<'_>,
    orbitals: Array2<f64>,
    guess: RohfResult,
    functional_name: &str,
    exact_exchange_fraction: f64,
    started: Instant,
) -> Result<HighSpinRoksResult> {
    let options = solver.options;
    let shells = Shells { closed: guess.closed_orbitals, open: guess.open_orbitals };
    let grid_points = solver.context.grid_point_count();
    let tight = Thresholds {
        energy: options.energy_tolerance,
        gradient: options.orbital_gradient_tolerance,
        give_up_after: None,
        ceiling: f64::INFINITY,
        shift: 0.0,
    };
    let print = options.verbosity > 0;
    let mut state = solver.converge(orbitals, &shells, Occupation::Overlap, tight, print)?;
    if solver.context.is_direct() {
        // The final matrices must not contain accumulated increments.
        solver.context.force_complete_build();
        let (densities, build) = solver.evaluate(&state.orbitals, &shells)?;
        let total = build.electronic_energy + solver.nuclear;
        if print {
            println!("  Complete rebuild changes the energy by {:.1e} Eh", total - state.total);
        }
        state = Converged { densities, build, total, ..state };
    }
    let orbitals = canonicalize_within_rohf_spaces(
        &solver.linalg,
        &state.orbitals,
        &state.effective,
        shells.closed,
        shells.open,
    )?;
    let nuclear = solver.nuclear;
    let seconds = started.elapsed().as_secs_f64();
    let [alpha_density, beta_density] = state.densities;
    Ok(HighSpinRoksResult {
        determinant: RohfResult {
            converged: true,
            total_energy: state.total,
            electronic_energy: state.build.electronic_energy,
            nuclear_repulsion_energy: nuclear,
            molecular_orbitals: orbitals,
            density: &alpha_density + &beta_density,
            alpha_density,
            beta_density,
            alpha_fock: state.build.alpha_kohn_sham_matrix,
            beta_fock: state.build.beta_kohn_sham_matrix,
            effective_fock: state.effective,
            iterations: state.history.len(),
            scf_seconds: seconds,
            wall_time_seconds: seconds,
            history: state.history,
            ..guess
        },
        xc_matrices: [state.build.alpha_xc_matrix, state.build.beta_xc_matrix],
        xc_energy: state.build.xc_energy,
        exact_exchange_fraction,
        functional: functional_name.to_string(),
        grid_points,
    })
}

#[cfg(all(test, feature = "libxc"))]
mod tests {
    use super::*;
    use crate::correlation::dft::functionals::{LibxcAssembledGga, LibxcHybridGga};
    use crate::correlation::dft::unrestricted_kohn_sham_gga;

    fn molecule(xyz: &str, multiplicity: usize) -> Molecule {
        let mut molecule = Molecule::new(xyz).multi(multiplicity).basis("cc-pvdz");
        molecule.flatten_atom_orbital_info_for_hamiltonian();
        molecule
    }

    fn options() -> RksOptions {
        RksOptions {
            energy_tolerance: 1e-10,
            density_tolerance: 1e-8,
            orbital_gradient_tolerance: 1e-7,
            verbosity: 0,
            ..RksOptions::default()
        }
    }

    /// One electron has no closed shell to polarise, so ROKS equals UKS.
    #[test]
    fn one_electron_roks_is_uks() {
        let xyz = "1

H 0.0 0.0 0.0
";
        let pbe = LibxcAssembledGga::parse("GGA_X_PBE+GGA_C_PBE").unwrap();
        let uks =
            unrestricted_kohn_sham_gga(&mut molecule(xyz, 2), &options(), pbe.clone(), "PBE")
                .unwrap();
        let roks = restricted_open_shell_kohn_sham_gga(
            &mut molecule(xyz, 2), &options(), pbe, "PBE", 0.0,
        )
        .unwrap();
        let difference = roks.determinant.total_energy - uks.total_energy;
        assert!(difference.abs() < 1e-8, "ROKS - UKS = {difference:.2e}");
    }

    /// ROKS lies above UKS by the small spin-polarisation energy, and its
    /// Kohn-Sham matrices satisfy the open-shell stationarity conditions.
    #[test]
    fn methylene_roks_is_stationary_and_above_uks() {
        let xyz = "3

C 0.0 0.0 0.1027
H 0.0 0.9955 -0.3081
H 0.0 -0.9955 -0.3081
";
        let pbe = LibxcAssembledGga::parse("GGA_X_PBE+GGA_C_PBE").unwrap();
        let uks =
            unrestricted_kohn_sham_gga(&mut molecule(xyz, 3), &options(), pbe.clone(), "PBE")
                .unwrap();
        let roks = restricted_open_shell_kohn_sham_gga(
            &mut molecule(xyz, 3), &options(), pbe, "PBE", 0.0,
        )
        .unwrap();
        let d = &roks.determinant;
        println!("UKS {:.8}, ROKS {:.8}", uks.total_energy, d.total_energy);
        assert!((0.0..0.02).contains(&(d.total_energy - uks.total_energy)));
        let error = rohf_stationarity_error(
            &d.molecular_orbitals, &d.alpha_fock, &d.beta_fock, d.closed_orbitals, d.open_orbitals,
        );
        assert!(vector_rms(&error) < 1e-6);
        let hybrid = LibxcHybridGga::new("HYB_GGA_XC_PBEH").unwrap();
        let fraction = hybrid.exact_exchange_fraction();
        let pbe0 = restricted_open_shell_kohn_sham_gga(
            &mut molecule(xyz, 3), &options(), hybrid, "PBE0", fraction,
        )
        .unwrap();
        println!("ROKS-PBE0 {:.8}", pbe0.determinant.total_energy);
        assert_eq!(fraction, 0.25);
    }

    /// The direct minimisation takes over after too few cycles, and its
    /// converged orbitals are the result.
    #[test]
    fn direct_minimisation_rescues_a_starved_roks() {
        use crate::correlation::dft::functionals::NoSemilocal;
        let xyz = "3

C 0.0 0.0 0.1027
H 0.0 0.9955 -0.3081
H 0.0 -0.9955 -0.3081
";
        let energy = |options: RksOptions| {
            let result = restricted_open_shell_kohn_sham_gga(
                &mut molecule(xyz, 3), &options, NoSemilocal, "HF", 1.0,
            );
            result.unwrap().determinant.total_energy
        };
        let starved = energy(RksOptions { max_iterations: 4, ..options() });
        let difference = starved - energy(options());
        assert!(difference.abs() < 1e-8, "starved - converged = {difference:.2e}");
    }

    /// Without a semilocal functional ROKS is ROHF.
    #[test]
    fn full_exact_exchange_alone_is_rohf() {
        use crate::correlation::dft::functionals::NoSemilocal;
        use crate::hamiltonian::hartree_fock::{restricted_open_shell_hartree_fock, RhfOptions};
        let xyz = "3

C 0.0 0.0 0.1027
H 0.0 0.9955 -0.3081
H 0.0 -0.9955 -0.3081
";
        // The two defaults differ for d and higher shells. Match the AO
        // representation before comparing the two variational problems.
        let rhf = RhfOptions {
            basis_representation: options().basis_representation,
            ..RhfOptions::default()
        };
        let rohf = restricted_open_shell_hartree_fock(&mut molecule(xyz, 3), &rhf).unwrap();
        let pbe0 = restricted_open_shell_kohn_sham_gga(
            &mut molecule(xyz, 3),
            &options(),
            LibxcHybridGga::new("HYB_GGA_XC_PBEH").unwrap(),
            "PBE0",
            0.25,
        )
        .unwrap();
        let start = StartOrbitals {
            label: "PBE0 orbitals".to_string(),
            orbitals: pbe0.determinant.molecular_orbitals,
        };
        let roks = high_spin_roks_with_starts(
            &mut molecule(xyz, 3), &options(), NoSemilocal, "HF", 1.0, &[start],
        )
        .unwrap();
        assert!(roks.is_hartree_fock());
        let difference = roks.determinant.total_energy - rohf.total_energy;
        assert!(difference.abs() < 1e-8, "ROKS-HF - ROHF = {difference:.2e}");
    }

    /// Tetrahedral CoCl4(2-) from ROHF stops at an excited d7 determinant,
    /// 0.013 hartree above the 4A2 ground state (reference: PySCF 2.12.1).
    #[test]
    #[ignore = "one minute"]
    fn cobalt_tetrachloride_reaches_its_ground_state() {
        let c = 2.27 / 3.0_f64.sqrt();
        use std::fmt::Write as _;
        let mut xyz = crate::utils::xyzparser::xyz_header(5, "");
        writeln!(xyz, "Co 0.0 0.0 0.0").unwrap();
        for [x, y, z] in [[1.0, 1.0, 1.0], [1.0, -1.0, -1.0], [-1.0, 1.0, -1.0], [-1.0, -1.0, 1.0]] {
            writeln!(xyz, "Cl {:.8} {:.8} {:.8}", x * c, y * c, z * c).unwrap();
        }
        let mut molecule = Molecule::new(&xyz).charge(-2).multi(4).basis("def2-svp");
        molecule.flatten_atom_orbital_info_for_hamiltonian();
        let hybrid = LibxcHybridGga::new("HYB_GGA_XC_PBEH").unwrap();
        let options = RksOptions { verbosity: 1, ..RksOptions::default() };
        let result =
            restricted_open_shell_kohn_sham_gga(&mut molecule, &options, hybrid, "PBE0", 0.25)
                .unwrap();
        let energy = result.determinant.total_energy;
        assert!((energy + 3222.195777).abs() < 5e-4, "{energy:.8}");
    }

    #[test]
    fn every_way_to_pair_is_generated_once() {
        assert_eq!(combinations(5, 1).len(), 5);
        let pairs = combinations(5, 2);
        assert_eq!(pairs.len(), 10);
        assert!(pairs.iter().all(|p| p[0] < p[1]));
        let orbitals = Array2::from_shape_fn((1, 6), |(_, p)| p as f64);
        let moved = pair_first(&orbitals, &Shells { closed: 1, open: 4 }, &[2]);
        assert_eq!(moved.row(0).to_vec(), vec![0.0, 3.0, 1.0, 2.0, 4.0, 5.0]);
    }

    /// Direct builds reach the energy of stored integrals; RI-JK keeps the
    /// exact exchange of the hybrid and differs by the fitting error only.
    #[test]
    fn direct_and_fitted_roks_agree_with_stored_integrals() {
        let xyz = "3

C 0.0 0.0 0.1027
H 0.0 0.9955 -0.3081
H 0.0 -0.9955 -0.3081
";
        let energy = |direct: bool, two_electron_mode: DftTwoElectronMode| {
            let mut molecule = Molecule::new(xyz).multi(3).basis("cc-pvdz");
            let hybrid = LibxcHybridGga::new("HYB_GGA_XC_PBEH").unwrap();
            let options = RksOptions {
                verbosity: 0,
                use_integral_direct_fock: direct,
                two_electron_mode,
                ..RksOptions::default()
            };
            restricted_open_shell_kohn_sham_gga(&mut molecule, &options, hybrid, "PBE0", 0.25)
                .unwrap()
                .determinant
                .total_energy
        };
        let stored = energy(false, DftTwoElectronMode::Exact);
        let direct = energy(true, DftTwoElectronMode::Exact);
        let fitted = energy(false, DftTwoElectronMode::Rijk(RiJkOptions::default()));
        println!("stored {stored:.8}, direct {direct:.8}, fitted {fitted:.8}");
        assert!((stored - direct).abs() < 1e-7);
        assert!((stored - fitted).abs() < 2e-4);
    }
}
