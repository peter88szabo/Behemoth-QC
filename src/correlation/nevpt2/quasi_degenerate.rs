//! Quasi-degenerate SC-NEVPT2 over the lowest roots of a state average.
//!
//! Angeli, Borini, Cestari and Cimiraglia, JCP 121, 4043 (2004), eq. 18, with
//! the strongly contracted perturbers of each column's own root:
//!
//! ```text
//! H_nm = d_nm E_m + sum_l <V_l n | V_l m> / (E_m - E_l(m))
//! ```
//!
//! `<V_l m|V_l m>` is the norm `N_l(m)` and the diagonal is the
//! state-specific SC-NEVPT2 energy of root `m`; off the diagonal the
//! transition norm `<V_l n|V_l m>` comes from transition densities
//! ([`super::active_transition`]) or, for (-1)' and (+1)', from the overlap
//! of the two roots' (N+-1)-electron perturber vectors. Everything for column
//! `m` -- orbitals, orbital energies, integrals, denominators -- is root `m`'s
//! ([`super::root_orbitals`]), as in OpenMolcas (`qdnevpt.F`) and ORCA.
//!
//! `H` is not symmetric: the denominators belong to the column. It is made
//! Hermitian as `(H + H^T) / 2`, which Lang, Sivalingam and Neese (JCP 152,
//! 014109 (2020)) show is exactly second-order canonical Van Vleck
//! perturbation theory with this multipartitioning, and which ORCA uses
//! (`QDType QD_VanVleck`; its des Cloizeaux option is withdrawn). Diagonalising
//! the non-symmetric matrix instead can give complex eigenvalues near a
//! degeneracy. Roots of different total spin do not couple (spin-free `H`).

use std::time::Instant;

use anyhow::{ensure, Result};
use ndarray::Array2;

use super::driver::{decompose, evaluate_root, root_tensors, OrbitalSpaces};
use super::options::{NevptOptions, OrbitalEnergyReference};
use super::result::{NevptResult, NevptTimings};
use super::root_orbitals::RootCanonicaliser;
use crate::correlation::casscf::orbital_subspace::small_eigh;
use crate::correlation::casscf::CasscfResult;
use crate::hamiltonian::hartree_fock::RhfResult;
use crate::integrals::cholesky_eri::CholeskyFactors;
use crate::molecule_integrals::PackedAoEri;

#[path = "quasi_degenerate_report.rs"]
mod report;

const HARTREE_TO_EV: f64 = 27.211_386_245_988;
/// Roots whose `<S^2>` differ by more than this are different spin states.
const SPIN_TOLERANCE: f64 = 0.5;

#[derive(Debug, Clone)]
pub struct QdNevptResult {
    /// State-specific SC-NEVPT2 of each root: the diagonal, class by class.
    pub state_specific: Vec<NevptResult>,
    /// `H[n][m]`: `E_CAS(m) + E2(m)` on the diagonal, the coupling of bra `n`
    /// to ket `m` (column `m`'s denominators) off it. Not symmetric.
    pub effective_hamiltonian: Array2<f64>,
    /// `(H + H^T) / 2`.
    pub hermitian: Array2<f64>,
    /// QD-NEVPT2 energies, ascending.
    pub energies: Vec<f64>,
    /// Column `k`: QD state `k` in the basis of the CASSCF roots.
    pub vectors: Array2<f64>,
    pub wall_seconds: f64,
}

/// [`qd_nevpt2`] with the factors decomposed here, to `options.factors`.
pub fn qd_nevpt2_from_eris(
    reference: &RhfResult,
    casscf: &CasscfResult,
    ao_eris: &PackedAoEri,
    options: &NevptOptions,
) -> Result<QdNevptResult> {
    let start = Instant::now();
    let cholesky = decompose(ao_eris, options)?;
    let seconds = start.elapsed().as_secs_f64();
    let mut result = qd_nevpt2(reference, casscf, &cholesky, options)?;
    result.wall_seconds += seconds;
    Ok(result)
}

/// QD-NEVPT2 over the `options.roots` lowest roots of `casscf`.
pub fn qd_nevpt2(
    reference: &RhfResult,
    casscf: &CasscfResult,
    cholesky: &CholeskyFactors,
    options: &NevptOptions,
) -> Result<QdNevptResult> {
    let wall = Instant::now();
    ensure!(casscf.ci_blocks.is_empty(), "QD-NEVPT2 on multi-spin state averages is not implemented");
    let n_states = casscf.state_energies.len();
    let n_roots = options.roots;
    ensure!(
        n_roots >= 2 && n_roots <= n_states,
        "QD-NEVPT2 needs at least two roots: @nevpt2 roots = {n_roots}, the CASSCF has {n_states} state(s)"
    );
    ensure!(casscf.ci_vectors.ncols() >= n_roots, "the CASSCF kept {} CI vector(s)", casscf.ci_vectors.ncols());
    let spaces = OrbitalSpaces::of(casscf, options.frozen_core)?;
    let canonicaliser = RootCanonicaliser::new(
        reference,
        cholesky,
        &casscf.molecular_orbitals,
        &spaces.inactive,
        &spaces.active,
        &spaces.virtuals,
        options.casscf_frozen_core,
        options.fix_degenerate_orbitals,
    )?;
    let averaged = match options.orbital_energies {
        OrbitalEnergyReference::StateAveraged => Some(canonicaliser.canonicalise(&casscf.rdms.one_particle)?),
        OrbitalEnergyReference::StateSpecific => None,
    };
    let spin = |root: usize| casscf.state_spin_squared.get(root).copied().unwrap_or(0.0);

    if options.verbosity > 0 {
        println!();
        println!("QD-NEVPT2 (strongly contracted, Van Vleck) over the lowest {n_roots} of {n_states} root(s)");
    }
    let n_act = spaces.active.len();
    let mut hamiltonian = Array2::<f64>::zeros((n_roots, n_roots));
    let mut state_specific = Vec::with_capacity(n_roots);
    for column in 0..n_roots {
        let column_wall = Instant::now();
        let mut timings = NevptTimings::default();
        let tensors = root_tensors(casscf, column, &spaces, options, &mut timings)?;
        let start = Instant::now();
        let canonical = match &averaged {
            Some(orbitals) => orbitals.clone(),
            None => canonicaliser.canonicalise(&Array2::from_shape_vec((n_act, n_act), tensors.gamma.clone())?)?,
        };
        timings.canonicalisation_seconds = start.elapsed().as_secs_f64();
        let bras: Vec<usize> =
            (0..n_roots).filter(|&b| b != column && (spin(b) - spin(column)).abs() < SPIN_TOLERANCE).collect();
        let (result, couplings) = evaluate_root(
            casscf,
            &spaces,
            column,
            &bras,
            &canonical.orbitals,
            canonical.energies,
            canonical.inactive_fock,
            cholesky,
            tensors,
            options,
            timings,
            column_wall,
        )?;
        hamiltonian[(column, column)] = result.total_energy;
        for (&bra, coupling) in bras.iter().zip(couplings) {
            hamiltonian[(bra, column)] = coupling;
        }
        state_specific.push(result);
    }
    let hermitian = (&hamiltonian + &hamiltonian.t()) * 0.5;
    let (values, vectors) = small_eigh(&hermitian)?;
    let result = QdNevptResult {
        state_specific,
        effective_hamiltonian: hamiltonian,
        hermitian,
        energies: values.to_vec(),
        vectors,
        wall_seconds: wall.elapsed().as_secs_f64(),
    };
    if options.verbosity > 0 {
        print_result(&result);
    }
    Ok(result)
}

fn print_matrix(title: &str, matrix: &Array2<f64>) {
    println!("  {title}");
    print!("        ");
    for m in 0..matrix.ncols() {
        print!("  {m:>17}");
    }
    println!();
    for n in 0..matrix.nrows() {
        print!("  {n:>4}  ");
        for m in 0..matrix.ncols() {
            print!("  {:17.10}", matrix[(n, m)]);
        }
        println!();
    }
}

fn print_result(result: &QdNevptResult) {
    println!();
    println!("QD-NEVPT2 results");
    print_matrix("H_eff, unsymmetrised (row bra, column ket; diagonal = state-specific E(CAS) + E(2)), Eh:", &result.effective_hamiltonian);
    print_matrix("H_eff, Van Vleck (H + H^T)/2, Eh:", &result.hermitian);
    let roots: Vec<_> = result.state_specific.iter().map(|r| (r.root, r.total_energy)).collect();
    print!("{}", report::tables(&roots, &result.energies, &result.vectors));
    let canonicalisation: f64 = result.state_specific.iter().map(|r| r.timings.canonicalisation_seconds).sum();
    let transitions: f64 = result.state_specific.iter().map(|r| r.timings.transition_seconds).sum();
    let classes: f64 = result.state_specific.iter().map(|r| r.timings.class_seconds).sum();
    println!(
        "  timings/s: canonicalisation {canonicalisation:.3}  transition densities {transitions:.3}  classes and couplings {classes:.3}  wall {:.3}",
        result.wall_seconds
    );
}
