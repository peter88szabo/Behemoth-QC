//! The intermolecular pair loop every solvent force field shares.
//!
//! SPC/Fw, OPLS-AA and TraPPE-UA each sum Lennard-Jones (and, in a droplet,
//! Coulomb) over pairs of sites on different molecules. The physics differs
//! per model; the loop does not, and the loop is where all the time goes. It
//! lives here once so that the cell list, the threading and the "different
//! molecules only" rule are written and tested in one place.
//!
//! Under periodicity the pairs come from a [`CellList`] at the Lennard-Jones
//! cutoff, so the walk is linear in the number of sites. In a droplet every
//! pair is visited: a droplet's Coulomb sum has no cutoff, and truncating it
//! would change the physics rather than the cost. Both cases are striped
//! across the thread pool through [`striped_reduce`].
//!
//! The site indices handed to the body are *atom* indices into the flat
//! geometry, together with each site's slot within its molecule's template,
//! which is what the force field needs to look up charges and Lennard-Jones
//! parameters. Sites within one molecule are never paired: those are the
//! bonded and 1-4 terms, which each model handles itself.

use anyhow::Result;

use super::parallel::striped_reduce;
use super::periodic::{CellList, Periodicity};

/// One site's place in the system: which molecule, which template slot.
#[derive(Clone, Copy, Debug)]
pub struct SitePlace {
    pub atom: usize,
    pub molecule: usize,
    pub slot: usize,
}

/// Flattens a molecule list into per-site places.
pub fn site_places(molecules: &[Vec<usize>]) -> Vec<SitePlace> {
    molecules
        .iter()
        .enumerate()
        .flat_map(|(molecule, atoms)| {
            atoms.iter().enumerate().map(move |(slot, &atom)| SitePlace { atom, molecule, slot })
        })
        .collect()
}

/// Sums `body` over every intermolecular site pair.
///
/// `body(a, b, d, r2, energy, gradient)` receives the two sites with
/// `a.atom < b.atom`, their separation `d = x_a - x_b` (minimum image under
/// periodicity) and its square. Under periodicity, pairs beyond the
/// Lennard-Jones cutoff are already filtered out; in a droplet, none are.
pub fn intermolecular_pairs<E, F>(
    x: &[f64],
    sites: &[SitePlace],
    periodicity: Option<Periodicity<'_>>,
    body: F,
) -> Result<(E, Vec<f64>)>
where
    E: Default + std::ops::AddAssign + Send,
    F: Fn(SitePlace, SitePlace, [f64; 3], f64, &mut E, &mut [f64]) -> Result<()> + Sync,
{
    let gradient_len = x.len();
    match periodicity {
        Some(p) => {
            let cutoff = p.lennard_jones_cutoff;
            let cutoff2 = cutoff * cutoff;
            // Bin the sites' own coordinates so pair indices are site indices.
            let xs: Vec<f64> = sites
                .iter()
                .flat_map(|s| [x[3 * s.atom], x[3 * s.atom + 1], x[3 * s.atom + 2]])
                .collect();
            let list = CellList::build(p.cell, &xs, cutoff);
            let cell_pairs = list.cell_pairs();
            striped_reduce::<E, _>(cell_pairs.len(), gradient_len, |index, energy, g| {
                let mut failure = None;
                list.for_each_pair_in_cell_pair(cell_pairs[index], |ia, ib| {
                    if failure.is_some() {
                        return;
                    }
                    let (a, b) = (sites[ia], sites[ib]);
                    if a.molecule == b.molecule {
                        return;
                    }
                    let (a, b) = if a.atom < b.atom { (a, b) } else { (b, a) };
                    let d = p.cell.separation(x, a.atom, b.atom);
                    let r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
                    if r2 > cutoff2 {
                        return;
                    }
                    if let Err(e) = body(a, b, d, r2, energy, g) {
                        failure = Some(e);
                    }
                });
                match failure {
                    Some(e) => Err(e),
                    None => Ok(()),
                }
            })
        }
        None => striped_reduce::<E, _>(sites.len(), gradient_len, |ia, energy, g| {
            let a = sites[ia];
            for &b in &sites[ia + 1..] {
                if a.molecule == b.molecule {
                    continue;
                }
                let (a, b) = if a.atom < b.atom { (a, b) } else { (b, a) };
                let d = [
                    x[3 * a.atom] - x[3 * b.atom],
                    x[3 * a.atom + 1] - x[3 * b.atom + 1],
                    x[3 * a.atom + 2] - x[3 * b.atom + 2],
                ];
                let r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
                body(a, b, d, r2, energy, g)?;
            }
            Ok(())
        }),
    }
}

/// Adds `[gx, gy, gz]` to atom `i` and subtracts it from atom `j`.
#[inline]
pub fn accumulate_pair(g: &mut [f64], i: usize, j: usize, force: [f64; 3]) {
    for k in 0..3 {
        g[3 * i + k] += force[k];
        g[3 * j + k] -= force[k];
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::forcefield::PeriodicCell;

    const ANGSTROM_TO_BOHR: f64 = 1.0 / 0.529_177_210_903;

    /// Sites of one molecule must never be paired, in either mode, and every
    /// intermolecular pair must appear exactly once.
    #[test]
    fn only_intermolecular_pairs_are_visited_and_each_once() {
        // Four diatomic "molecules" in a line.
        let molecules: Vec<Vec<usize>> = (0..4).map(|m| vec![2 * m, 2 * m + 1]).collect();
        let sites = site_places(&molecules);
        let mut x = Vec::new();
        for m in 0..4 {
            x.extend([3.0 * m as f64, 0.0, 0.0, 3.0 * m as f64 + 1.0, 0.0, 0.0]);
        }
        let x: Vec<f64> = x.iter().map(|v| v * ANGSTROM_TO_BOHR).collect();

        let count = |periodicity: Option<Periodicity<'_>>| -> usize {
            let (n, _) = intermolecular_pairs::<f64, _>(&x, &sites, periodicity, |a, b, _, _, e, _| {
                assert_ne!(a.molecule, b.molecule);
                assert!(a.atom < b.atom);
                *e += 1.0;
                Ok(())
            })
            .unwrap();
            n as usize
        };
        // 8 sites, 28 pairs, minus 4 intramolecular = 24.
        assert_eq!(count(None), 24);
        let cell = PeriodicCell::cubic(40.0 * ANGSTROM_TO_BOHR).unwrap();
        assert_eq!(count(Some(Periodicity::new(&cell))), 24, "a wide box sees every pair");
    }

    /// The periodic walk must give the same energy as the droplet walk when
    /// the box is far wider than the cluster, and the same energy on every
    /// call.
    #[test]
    fn a_wide_box_reproduces_the_droplet_sum_and_is_reproducible() {
        let molecules: Vec<Vec<usize>> = (0..30).map(|m| vec![3 * m, 3 * m + 1, 3 * m + 2]).collect();
        let sites = site_places(&molecules);
        let mut state = 5u64;
        let mut next = || {
            state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        let x: Vec<f64> = (0..270).map(|_| next() * 12.0 * ANGSTROM_TO_BOHR).collect();
        let body = |a: SitePlace, b: SitePlace, d: [f64; 3], r2: f64, e: &mut f64, g: &mut [f64]| {
            let r = r2.sqrt();
            *e += 1.0 / r;
            let s = -1.0 / (r2 * r);
            accumulate_pair(g, a.atom, b.atom, [s * d[0], s * d[1], s * d[2]]);
            Ok(())
        };
        let (e_drop, g_drop) = intermolecular_pairs::<f64, _>(&x, &sites, None, body).unwrap();
        let cell = PeriodicCell::cubic(200.0 * ANGSTROM_TO_BOHR).unwrap();
        let (e_box, g_box) = intermolecular_pairs::<f64, _>(&x, &sites, Some(Periodicity::new(&cell)), body).unwrap();
        assert!((e_drop - e_box).abs() < 1e-10 * e_drop.abs(), "{e_drop} vs {e_box}");
        for (a, b) in g_drop.iter().zip(&g_box) {
            assert!((a - b).abs() < 1e-10 * (1.0 + a.abs()));
        }
        let (e_again, g_again) = intermolecular_pairs::<f64, _>(&x, &sites, None, body).unwrap();
        assert_eq!(e_drop, e_again, "same call, same bits");
        assert_eq!(g_drop, g_again);
    }
}
