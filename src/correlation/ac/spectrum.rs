//! Absorption spectra at the AC level: CASSCF transition dipoles, AC
//! excitation energies.
//!
//! State-specific AC corrects each root's energy, not its wavefunction, so its
//! spectrum pairs the CASSCF transition dipoles with the AC energies -- the
//! construction of the SC-NEVPT2 spectrum ([`crate::correlation::nevpt2::spectrum`],
//! ORCA's "CASSCF (NEVPT2 diagonal energies)" table), one table per AC variant:
//!
//! ```text
//! D_mn = - sum_pq <m| E_pq |n> <p| r |q>      (active p, q; CASSCF roots m, n)
//! f    = (2/3) (E^AC_n - E^AC_m) |D_mn|^2     atomic units, length gauge
//! ```
//!
//! Lines run from the lowest state of each multiplicity -- lowest at the AC
//! level, which need not be CASSCF root 0 -- to the others of that
//! multiplicity. For a multi-spin state average ([`super::multi_spin`]) the
//! dipoles are built within each block (they vanish between spins), so the
//! singlet and the triplet manifolds get their own lines from one run.
//!
//! A variant needs a validated total on every root. A missing, slow,
//! insufficient or unstable series suppresses only that variant. ACn and
//! AC1n can give different answers to the convergence test.

use anyhow::{ensure, Result};
use ndarray::Array2;

use super::multi_spin::locate;
use super::result::AcResult;
use crate::correlation::casscf::transition_properties::{transition_one_particle, Transition};
use crate::correlation::casscf::CasscfResult;
use crate::correlation::nevpt2::spectrum::{absorption_lines, multiplicity, state_dipole_matrices};

/// One AC variant's absorption lines, or why it has none.
#[derive(Debug, Clone)]
pub struct AcSpectrum {
    /// "AC0", "ffAC0", "ACn", "AC1n".
    pub variant: &'static str,
    /// Lines with CASSCF root numbers as `from`/`to`; empty when `missing` says why.
    pub lines: Vec<Transition>,
    /// Roots without a validated total for this variant.
    pub missing: Vec<usize>,
}

/// The spectra of every AC variant computed on all of `results`, which are
/// the state-specific AC results of CASSCF roots `0, 1, ..` in order.
pub fn ac_spectra(casscf: &CasscfResult, results: &[AcResult], ao_dipoles: &[Array2<f64>; 3]) -> Result<Vec<AcSpectrum>> {
    ensure!(results.len() >= 2, "an AC spectrum needs at least two roots");
    let roots: Vec<usize> = (0..results.len()).collect();
    let dipoles = if casscf.ci_blocks.is_empty() {
        state_dipole_matrices(casscf, &roots, ao_dipoles)?
    } else {
        block_dipole_matrices(casscf, results.len(), ao_dipoles)?
    };
    let multiplicities: Vec<usize> =
        roots.iter().map(|&r| multiplicity(casscf.state_spin_squared.get(r).copied().unwrap_or(0.0))).collect();
    let variants: [(&'static str, Box<dyn Fn(&AcResult) -> Option<f64>>, Box<dyn Fn(&AcResult) -> bool>); 4] = [
        ("AC0", Box::new(|r: &AcResult| r.total_ac0()), Box::new(|r: &AcResult| r.ac0.is_some())),
        ("ffAC0", Box::new(|r: &AcResult| r.total_ffac0()), Box::new(|r: &AcResult| r.ffac0.is_some())),
        (
            "ACn",
            Box::new(AcResult::total_acn),
            Box::new(|r: &AcResult| r.acn.is_some()),
        ),
        (
            "AC1n",
            Box::new(AcResult::total_ac1n),
            Box::new(|r: &AcResult| r.acn.is_some()),
        ),
    ];
    let mut spectra = Vec::new();
    for (variant, energy, computed) in &variants {
        if !results.iter().any(|r| computed(r)) {
            continue;
        }
        let energies: Vec<Option<f64>> = results.iter().map(|r| energy(r)).collect();
        let missing: Vec<usize> = energies.iter().enumerate().filter(|(_, e)| e.is_none()).map(|(k, _)| k).collect();
        let lines = if missing.is_empty() {
            let energies: Vec<f64> = energies.into_iter().map(|e| e.expect("checked")).collect();
            absorption_lines(&energies, &multiplicities, &dipoles)
        } else {
            Vec::new()
        };
        spectra.push(AcSpectrum { variant, lines, missing });
    }
    Ok(spectra)
}

/// `D[k][(a, b)]` for the first `n` states of a multi-spin record: within a
/// block from the block's CI vectors and determinants, zero between blocks
/// (the spin-free dipole does not connect different spins).
fn block_dipole_matrices(casscf: &CasscfResult, n: usize, ao_dipoles: &[Array2<f64>; 3]) -> Result<[Array2<f64>; 3]> {
    let n_ao = casscf.molecular_orbitals.nrows();
    let active = &casscf.active_orbitals;
    let mut c_active = Array2::<f64>::zeros((n_ao, active.len()));
    for (local, &p) in active.iter().enumerate() {
        c_active.column_mut(local).assign(&casscf.molecular_orbitals.column(p));
    }
    let integrals = [0, 1, 2].map(|k| c_active.t().dot(&ao_dipoles[k]).dot(&c_active));
    let located: Vec<(usize, usize)> = (0..n).map(|r| locate(casscf, r)).collect::<Result<_>>()?;
    let mut out = [0, 1, 2].map(|_| Array2::<f64>::zeros((n, n)));
    for a in 0..n {
        for b in a..n {
            let ((block_a, local_a), (block_b, local_b)) = (located[a], located[b]);
            if block_a != block_b {
                continue;
            }
            let block = &casscf.ci_blocks[block_a];
            let density = transition_one_particle(
                &block.vectors.column(local_a).to_vec(),
                &block.vectors.column(local_b).to_vec(),
                &block.determinants,
                active.len(),
            )?;
            for k in 0..3 {
                let d = -(&density * &integrals[k]).sum();
                out[k][(a, b)] = d;
                out[k][(b, a)] = d;
            }
        }
    }
    Ok(out)
}
