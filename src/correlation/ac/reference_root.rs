//! The AC reference of one root of a (state-averaged or state-specific) CASSCF.
//!
//! State-specific AC on an excited (or any) root needs the root's own
//! quantities, not the state average's (Pernal, JCP 149, 204101 (2018); JCTC
//! 2026, 22, 912, sec. 5.3):
//!
//! 1. its 1- and 2-RDMs, from its CI vector (`casscf::rdm`, weight 1);
//! 2. inactive and virtual orbitals canonical for its own Fock matrix
//!    `F^I + F^A[gamma_root]` -- NEVPT2's `RootCanonicaliser`, the same code
//!    and conventions SC-NEVPT2 uses per root (frozen CASSCF orbitals stay
//!    fixed, built from the three-index factors);
//! 3. active orbitals rotated to the root's **natural orbitals** (every AC
//!    kernel assumes a diagonal 1-RDM; NEVPT2 does not need this step), with
//!    both RDMs transformed along;
//! 4. `F^I`, `f` and the generalised Fock from `casscf::orbital_gradient`, as
//!    in [`AcReference::from_casscf`].
//!
//! For root 0 of a one-state CASSCF this reproduces `from_casscf` (tested).
//! For a root of a state average `f_ia` of the root's Fock does not vanish (no
//! Brillouin theorem for it); `f_ia` is part of the perturbation (the Dyall
//! `H0` is block diagonal by orbital subset) and is reported.

use anyhow::{ensure, Result};
use ndarray::{Array2, Array4};

use super::reference::{cumulant, AcReference, SINGLET_SPIN_TOLERANCE};
use crate::correlation::casscf::rdm::{reduced_density_matrices, WeightedState};
use crate::correlation::casscf::{orbital_gradient, CasscfResult, OrbitalGradientInput};
use crate::correlation::nevpt2::root_orbitals::RootCanonicaliser;
use crate::hamiltonian::hartree_fock::RhfResult;
use crate::integrals::cholesky_eri::CholeskyFactors;
use crate::numeric::linalg::{Backend, LinAlg};

impl AcReference {
    /// The AC reference of `root` (0 = lowest) of `casscf`.
    ///
    /// `factors` are the three-index factors of the AC (and canonicalisation);
    /// `fixed_inactive` is the number of leading inactive orbitals the CASSCF
    /// kept frozen (they are not re-canonicalised, as in the CASSCF's own
    /// canonicalisation and in SC-NEVPT2).
    pub fn from_casscf_root(
        rhf: &RhfResult,
        casscf: &CasscfResult,
        root: usize,
        factors: &CholeskyFactors,
        fixed_inactive: usize,
    ) -> Result<Self> {
        ensure!(casscf.ci_blocks.is_empty(), "AC on multi-spin state averages is not implemented");
        ensure!(
            root < casscf.state_energies.len() && root < casscf.ci_vectors.ncols(),
            "root {root} requested; the CASSCF has {} state(s), {} CI vector(s)",
            casscf.state_energies.len(),
            casscf.ci_vectors.ncols()
        );
        if let Some(&spin) = casscf.state_spin_squared.get(root) {
            ensure!(
                spin.abs() < SINGLET_SPIN_TOLERANCE,
                "AC is implemented for singlet references; root {root} has <S^2> = {spin:.6}"
            );
        }
        let n_mo = casscf.molecular_orbitals.ncols();
        let inactive = casscf.inactive_orbitals.clone();
        let active = casscf.active_orbitals.clone();
        let n_act = active.len();
        let mut is_occupied = vec![false; n_mo];
        for &p in inactive.iter().chain(&active) {
            is_occupied[p] = true;
        }
        let virtual_orbitals: Vec<usize> = (0..n_mo).filter(|&p| !is_occupied[p]).collect();

        // 1. the root's densities, in the record's active orbitals
        let psi = casscf.ci_vectors.column(root).to_vec();
        let rdms = reduced_density_matrices(&[WeightedState { ci_vector: &psi, weight: 1.0 }], &casscf.determinants, n_act)?;

        // 2. inactive/virtual canonical for the root's Fock
        let canonicaliser = RootCanonicaliser::new(
            rhf,
            factors,
            &casscf.molecular_orbitals,
            &inactive,
            &active,
            &virtual_orbitals,
            fixed_inactive,
            false,
        )?;
        let mut orbitals = canonicaliser.canonicalise(&rdms.one_particle)?.orbitals;

        // 3. the root's natural orbitals (descending occupation)
        let gamma = 0.5 * (&rdms.one_particle + &rdms.one_particle.t());
        let (values, vectors) = LinAlg::new(Backend::Auto)?.eigh(&gamma)?;
        let mut order: Vec<usize> = (0..n_act).collect();
        order.sort_by(|&a, &b| values[b].total_cmp(&values[a]));
        let w = Array2::from_shape_fn((n_act, n_act), |(r, c)| vectors[(r, order[c])]);
        let c_active = Array2::from_shape_fn((orbitals.nrows(), n_act), |(r, c)| orbitals[(r, active[c])]);
        let rotated = c_active.dot(&w);
        for (c, &t) in active.iter().enumerate() {
            orbitals.column_mut(t).assign(&rotated.column(c));
        }
        let gamma_natural = w.t().dot(&gamma).dot(&w);
        let gamma2_natural = rotate_four(&rdms.two_particle, &w);
        let natural_orbital_residual = (0..n_act)
            .flat_map(|x| (0..n_act).map(move |y| (x, y)))
            .filter(|(x, y)| x != y)
            .map(|(x, y)| gamma_natural[(x, y)].abs())
            .fold(0.0, f64::max);

        let mut occupations = vec![0.0; n_mo];
        for &i in &inactive {
            occupations[i] = 1.0;
        }
        for (x, &t) in active.iter().enumerate() {
            occupations[t] = 0.5 * gamma_natural[(x, x)];
        }
        let electrons_f: f64 = occupations.iter().map(|n| 2.0 * n).sum();
        let electrons = electrons_f.round() as usize;
        ensure!((electrons_f - electrons as f64).abs() < 1.0e-6, "root {root}: non-integer electron count {electrons_f:.8}");
        let gamma_diagonal = Array2::from_shape_fn((n_act, n_act), |(x, y)| if x == y { gamma_natural[(x, x)] } else { 0.0 });

        // 4. Fock pieces
        let fock_pieces = orbital_gradient(
            &OrbitalGradientInput {
                molecular_orbitals: &orbitals,
                core_hamiltonian: &rhf.core_hamiltonian,
                ao_eris: factors,
                inactive: &inactive,
                active: &active,
            },
            &gamma_diagonal,
            &gamma2_natural,
        )?;
        let inactive_fock = fock_pieces.inactive_fock;
        let fock = &inactive_fock + &fock_pieces.active_fock;
        let core_hamiltonian_mo = orbitals.t().dot(&rhf.core_hamiltonian).dot(&orbitals);
        let active_cumulant = cumulant(&gamma2_natural, &active, &occupations);
        Ok(Self::assemble(
            orbitals,
            inactive,
            active,
            virtual_orbitals,
            occupations,
            gamma2_natural,
            active_cumulant,
            fock,
            inactive_fock,
            fock_pieces.generalised_fock,
            core_hamiltonian_mo,
            casscf.state_energies[root],
            electrons,
            natural_orbital_residual,
        ))
    }
}

/// `G'_tuvw = sum_abcd W_at W_bu W_cv W_dw G_abcd` (four quarter transforms).
fn rotate_four(g: &Array4<f64>, w: &Array2<f64>) -> Array4<f64> {
    let n = w.nrows();
    let mut current = g.clone();
    for axis in 0..4 {
        let mut next = Array4::<f64>::zeros((n, n, n, n));
        for ((a, b, c, d), value) in next.indexed_iter_mut() {
            let mut sum = 0.0;
            for k in 0..n {
                let idx = match axis {
                    0 => (k, b, c, d),
                    1 => (a, k, c, d),
                    2 => (a, b, k, d),
                    _ => (a, b, c, k),
                };
                let new_index = match axis {
                    0 => a,
                    1 => b,
                    2 => c,
                    _ => d,
                };
                sum += w[(k, new_index)] * current[idx];
            }
            *value = sum;
        }
        current = next;
    }
    current
}
