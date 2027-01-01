//! What the CAS consists of, printed after every CASSCF run: which molecular
//! orbitals are inactive, active and virtual -- one-based, the numbering of the
//! Molden files written next to it -- and, for every active orbital, its
//! occupation, energy and atomic composition.
//!
//! The composition is the Mulliken gross population of the orbital,
//! `q_mu = c_mu (S c)_mu` (summing to 1), gathered by atom and angular
//! momentum, e.g. `N1 p 0.71`. The canonical Molden file stores the CASSCF
//! orbitals in their own order; the natural-orbital file stores the natural
//! orbitals of the total density sorted by occupation, so each active orbital
//! is located there by its largest overlap rather than assumed to keep its
//! index (they differ when occupations tie at exactly 2 or 0).

use anyhow::{Context, Result};
use ndarray::Array2;

use behemoth::correlation::casscf::CasscfResult;
use behemoth::hamiltonian::hartree_fock::{RhfBasisRepresentation, RhfResult};
use behemoth::molecule::Molecule;

/// `(atom, angular momentum)` of every AO, in Behemoth's AO order.
fn ao_shells(molecule: &Molecule, representation: RhfBasisRepresentation) -> Result<Vec<(usize, usize)>> {
    let mut labels = Vec::new();
    for (atom_index, atom) in molecule.atom.iter().enumerate() {
        for shell in &atom.basis.shells {
            let l = shell.lshells.first().context("empty Gaussian basis shell")?.iter().sum::<isize>() as usize;
            let count = match representation {
                RhfBasisRepresentation::Spherical => 2 * l + 1,
                RhfBasisRepresentation::Cartesian => (l + 1) * (l + 2) / 2,
            };
            labels.extend(std::iter::repeat((atom_index, l)).take(count));
        }
    }
    Ok(labels)
}

/// `1-6, 9, 11-12`, one-based.
pub(crate) fn ranges(indices: &[usize]) -> String {
    let mut sorted: Vec<usize> = indices.iter().map(|p| p + 1).collect();
    sorted.sort_unstable();
    let mut parts = Vec::new();
    let mut k = 0;
    while k < sorted.len() {
        let start = sorted[k];
        while k + 1 < sorted.len() && sorted[k + 1] == sorted[k] + 1 {
            k += 1;
        }
        parts.push(if sorted[k] == start { format!("{start}") } else { format!("{start}-{}", sorted[k]) });
        k += 1;
    }
    if parts.is_empty() {
        "none".to_string()
    } else {
        parts.join(", ")
    }
}

/// The CAS table. `natural` holds the natural orbitals as written to the
/// natural-orbital Molden file (AO x MO, that file's order).
pub(crate) fn print_cas_orbitals(
    molecule: &Molecule,
    reference: &RhfResult,
    result: &CasscfResult,
    canonical_file: &str,
    natural_file: &str,
    natural: &Array2<f64>,
) -> Result<()> {
    let orbitals = &result.molecular_orbitals;
    let n_mo = orbitals.ncols();
    let mut is_occupied = vec![false; n_mo];
    for &p in result.inactive_orbitals.iter().chain(&result.active_orbitals) {
        is_occupied[p] = true;
    }
    let virtuals: Vec<usize> = (0..n_mo).filter(|p| !is_occupied[*p]).collect();
    let shells = ao_shells(molecule, reference.basis_representation)?;
    let overlap = &reference.overlap;
    let natural_overlap = natural.t().dot(overlap).dot(orbitals);
    const L: [char; 6] = ['s', 'p', 'd', 'f', 'g', 'h'];
    println!();
    println!(
        "  CAS orbitals: {} active of {} (inactive {} | active {} | virtual {}; one-based MO numbers as in {})",
        result.active_orbitals.len(),
        n_mo,
        ranges(&result.inactive_orbitals),
        ranges(&result.active_orbitals),
        ranges(&virtuals),
        canonical_file
    );
    println!("     MO  {:>9}  occupation   energy/Eh   composition (Mulliken, by atom and l)", "natural");
    for (local, &u) in result.active_orbitals.iter().enumerate() {
        let column = orbitals.column(u);
        let projected = overlap.dot(&column);
        let mut by_shell: std::collections::BTreeMap<(usize, usize), f64> = std::collections::BTreeMap::new();
        for (mu, &(atom, l)) in shells.iter().enumerate() {
            *by_shell.entry((atom, l)).or_insert(0.0) += column[mu] * projected[mu];
        }
        let mut parts: Vec<((usize, usize), f64)> = by_shell.into_iter().collect();
        parts.sort_by(|a, b| b.1.abs().partial_cmp(&a.1.abs()).unwrap_or(std::cmp::Ordering::Equal));
        let listed: Vec<String> = parts
            .iter()
            .take(4)
            .filter(|(_, q)| q.abs() >= 0.02)
            .map(|((atom, l), q)| format!("{}{} {} {:.2}", molecule.atom[*atom].element, atom + 1, L.get(*l).copied().unwrap_or('?'), q))
            .collect();
        let natural_index = (0..natural_overlap.nrows())
            .max_by(|&a, &b| natural_overlap[(a, u)].abs().partial_cmp(&natural_overlap[(b, u)].abs()).unwrap_or(std::cmp::Ordering::Equal))
            .map_or(0, |k| k + 1);
        let occupation = result.rdms.one_particle[(local, local)];
        let energy = result.orbital_energies.get(u).copied();
        println!(
            "  {:5}  {natural_index:>9}  {occupation:10.5}  {}   {}",
            u + 1,
            energy.map_or("      n/a".to_string(), |e| format!("{e:10.5}")),
            listed.join(", ")
        );
    }
    println!("  ('natural' = the orbital's number in {natural_file})");
    Ok(())
}
