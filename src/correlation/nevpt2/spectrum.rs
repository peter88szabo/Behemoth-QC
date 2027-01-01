//! Absorption spectra at the NEVPT2 level: transition electric dipoles of the
//! zeroth-order states, excitation energies at second order.
//!
//! SC-NEVPT2 corrects energies, not wavefunctions, so its spectrum pairs the
//! CASSCF transition dipoles with the state-specific NEVPT2 energies (ORCA's
//! "CASSCF (NEVPT2 diagonal energies)" table). QD-NEVPT2 also mixes the roots:
//! QD state `k` is `Phi_k = sum_m U_mk Psi_m`, so its dipoles are
//!
//! ```text
//! D_mn  = - sum_pq <m| E_pq |n> <p| r |q>     active p, q; electrons carry -1
//! D'_kl =   sum_mn U_mk D_mn U_nl
//! f_kl  = (2/3) (E_l - E_k) |D'_kl|^2         atomic units, length gauge
//! ```
//!
//! `D_mn` needs its diagonal too: the permanent-dipole difference of two mixed
//! roots is itself transition intensity. The inactive and nuclear parts of the
//! permanent dipoles are one constant for every root and drop out of every
//! `k != l` element because `U` is orthogonal (the Van Vleck `H_eff` is
//! symmetric); so does the choice of origin.
//!
//! Lines run from the lowest state of each multiplicity -- lowest at second
//! order, which need not be CASSCF root 0 -- to the others of that
//! multiplicity, multiplicities ascending; the spin-free dipole between
//! different spins vanishes. A state's multiplicity comes from its CASSCF
//! `<S^2>`, which QD mixing keeps (`H_eff` couples only roots of equal spin).

use anyhow::{ensure, Result};
use ndarray::Array2;

use super::quasi_degenerate::QdNevptResult;
use super::result::NevptResult;
use crate::correlation::casscf::transition_properties::{transition_one_particle, Transition};
use crate::correlation::casscf::CasscfResult;

/// `D[k][(a, b)]` between CASSCF roots `roots[a]` and `roots[b]`, active part.
pub fn state_dipole_matrices(casscf: &CasscfResult, roots: &[usize], ao_dipoles: &[Array2<f64>; 3]) -> Result<[Array2<f64>; 3]> {
    ensure!(casscf.ci_blocks.is_empty(), "NEVPT2 spectra on multi-spin state averages are not implemented");
    ensure!(roots.iter().all(|&r| r < casscf.ci_vectors.ncols()), "a NEVPT2 root has no CASSCF CI vector");
    let n_ao = casscf.molecular_orbitals.nrows();
    let active = &casscf.active_orbitals;
    let mut c_active = Array2::<f64>::zeros((n_ao, active.len()));
    for (local, &p) in active.iter().enumerate() {
        c_active.column_mut(local).assign(&casscf.molecular_orbitals.column(p));
    }
    let integrals = [0, 1, 2].map(|k| c_active.t().dot(&ao_dipoles[k]).dot(&c_active));
    let vectors: Vec<Vec<f64>> = roots.iter().map(|&r| casscf.ci_vectors.column(r).to_vec()).collect();
    let n = roots.len();
    let mut out = [0, 1, 2].map(|_| Array2::<f64>::zeros((n, n)));
    for a in 0..n {
        for b in a..n {
            let density = transition_one_particle(&vectors[a], &vectors[b], &casscf.determinants, active.len())?;
            for k in 0..3 {
                let d = -(&density * &integrals[k]).sum();
                out[k][(a, b)] = d;
                out[k][(b, a)] = d;
            }
        }
    }
    Ok(out)
}

pub(crate) fn multiplicity(spin_squared: f64) -> usize {
    (1.0 + 4.0 * spin_squared.max(0.0)).sqrt().round() as usize
}

/// SC-NEVPT2: CASSCF transition dipoles, NEVPT2 energies. `from`/`to` are
/// CASSCF root numbers.
pub fn sc_nevpt2_spectrum(casscf: &CasscfResult, results: &[NevptResult], ao_dipoles: &[Array2<f64>; 3]) -> Result<Vec<Transition>> {
    let roots: Vec<usize> = results.iter().map(|r| r.root).collect();
    let dipoles = state_dipole_matrices(casscf, &roots, ao_dipoles)?;
    let energies: Vec<f64> = results.iter().map(|r| r.total_energy).collect();
    let multiplicities: Vec<usize> =
        roots.iter().map(|&r| multiplicity(casscf.state_spin_squared.get(r).copied().unwrap_or(0.0))).collect();
    let mut lines = absorption_lines(&energies, &multiplicities, &dipoles);
    for line in &mut lines {
        line.from = roots[line.from];
        line.to = roots[line.to];
    }
    Ok(lines)
}

/// QD-NEVPT2: the mixed states' dipoles and energies. `from`/`to` are QD
/// state numbers (ascending energy).
pub fn qd_nevpt2_spectrum(casscf: &CasscfResult, qd: &QdNevptResult, ao_dipoles: &[Array2<f64>; 3]) -> Result<Vec<Transition>> {
    let roots: Vec<usize> = qd.state_specific.iter().map(|r| r.root).collect();
    let u = &qd.vectors;
    ensure!(u.nrows() == roots.len() && qd.energies.len() == u.ncols(), "QD-NEVPT2 vectors do not match its roots");
    let dipoles = state_dipole_matrices(casscf, &roots, ao_dipoles)?;
    let mixed = [0, 1, 2].map(|k| u.t().dot(&dipoles[k]).dot(u));
    let multiplicities: Vec<usize> = (0..u.ncols())
        .map(|k| {
            let spin_squared = (0..u.nrows())
                .map(|m| u[(m, k)] * u[(m, k)] * casscf.state_spin_squared.get(roots[m]).copied().unwrap_or(0.0))
                .sum();
            multiplicity(spin_squared)
        })
        .collect();
    Ok(absorption_lines(&qd.energies, &multiplicities, &mixed))
}

/// From the lowest state of each multiplicity to the others of it.
pub(crate) fn absorption_lines(energies: &[f64], multiplicities: &[usize], dipoles: &[Array2<f64>; 3]) -> Vec<Transition> {
    let mut order: Vec<usize> = (0..energies.len()).collect();
    order.sort_by(|&a, &b| energies[a].total_cmp(&energies[b]));
    let mut spins = multiplicities.to_vec();
    spins.sort_unstable();
    spins.dedup();
    let mut lines = Vec::new();
    for spin in spins {
        let states: Vec<usize> = order.iter().copied().filter(|&s| multiplicities[s] == spin).collect();
        let Some((&ground, excited)) = states.split_first() else { continue };
        for &to in excited {
            let dipole = [0, 1, 2].map(|k| dipoles[k][(ground, to)]);
            let excitation_energy = energies[to] - energies[ground];
            let squared: f64 = dipole.iter().map(|d| d * d).sum();
            lines.push(Transition {
                from: ground,
                to,
                multiplicity: Some(spin),
                excitation_energy,
                dipole,
                oscillator_strength: 2.0 / 3.0 * excitation_energy * squared,
            });
        }
    }
    lines
}
