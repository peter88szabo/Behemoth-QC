//! Columns of the spherical AO ERI supermatrix computed on the fly, for a
//! pivoted Cholesky decomposition that never stores the four-index array.
//!
//! The two-step decomposition ([`crate::integrals::cholesky_eri::two_step`])
//! asks for the diagonal `(p|p)` and for whole columns `(.|q)` of the pivot
//! pairs. A column for one AO pair `q` in shell pair `(C, D)` is evaluated as
//! the shell quartets `(A B|C D)` for every shell pair `(A, B)`, which yields
//! the columns of *every* AO pair in `(C, D)` at once; those are cached per
//! shell pair (MOLCAS/eT and the CFOUR implementation work in shell-pair
//! batches for the same reason). The cost is one row of shell quartets per
//! pivot shell pair instead of all `N_shellpair^2 / 2` quartets, and the
//! memory is the cached columns -- of the order of the Cholesky vectors --
//! instead of `N_pair^2 / 2`. Quartets below the SCF screening tolerance by
//! the Schwarz bound are zero, as in the packed builder.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

use rayon::prelude::*;

use super::spherical_eri::{canonical_pairs, SphericalEnergyWorker};
use super::{shell_pair_index, PreparedMolecularOsIntegrals};
use crate::integrals::cartesian_to_spherical::n_spherical;
use crate::integrals::cholesky_eri::two_step::IntegralColumns;

/// All columns `(. | l s)` for the AO pairs `(l, s)` of one shell pair.
struct ShellPairColumns {
    /// AO pairs in the shell pair (local columns).
    width: usize,
    /// `values[p * width + local]`.
    values: Vec<f64>,
}

pub(crate) struct SphericalEriColumns<'a> {
    integrals: &'a PreparedMolecularOsIntegrals,
    offsets: Vec<usize>,
    dimensions: Vec<usize>,
    /// AO -> shell.
    ao_shell: Vec<usize>,
    n_ao: usize,
    shell_pairs: Vec<[usize; 2]>,
    cache: Mutex<HashMap<usize, Arc<OnceLock<ShellPairColumns>>>>,
}

impl<'a> SphericalEriColumns<'a> {
    pub(crate) fn new(integrals: &'a PreparedMolecularOsIntegrals) -> Self {
        let offsets = integrals.spherical_shell_offsets();
        let dimensions: Vec<usize> = integrals.shells.iter().map(|s| n_spherical(s.shell.l)).collect();
        let n_ao = integrals.spherical_number_of_aos();
        let mut ao_shell = vec![0; n_ao];
        for (shell, (&first, &count)) in offsets.iter().zip(&dimensions).enumerate() {
            for ao in first..first + count {
                ao_shell[ao] = shell;
            }
        }
        Self {
            integrals,
            offsets,
            dimensions,
            ao_shell,
            n_ao,
            shell_pairs: canonical_pairs(integrals.shells.len()),
            cache: Mutex::new(HashMap::new()),
        }
    }

    /// Local column of AO pair `(l, s)`, `l >= s`, within its shell pair.
    fn local(&self, lambda: usize, sigma: usize) -> usize {
        let (c, d) = (self.ao_shell[lambda], self.ao_shell[sigma]);
        let (il, is) = (lambda - self.offsets[c], sigma - self.offsets[d]);
        if c == d {
            il * (il + 1) / 2 + is
        } else {
            il * self.dimensions[d] + is
        }
    }

    fn width(&self, c: usize, d: usize) -> usize {
        if c == d {
            self.dimensions[c] * (self.dimensions[c] + 1) / 2
        } else {
            self.dimensions[c] * self.dimensions[d]
        }
    }

    /// `parallel` only from outside any Rayon region: a fill that runs a
    /// parallel loop while another task of the same thread waits on this
    /// cell would re-enter the cell's initialisation.
    fn build(&self, c: usize, d: usize, parallel: bool) -> ShellPairColumns {
        let n_pair = self.n_ao * (self.n_ao + 1) / 2;
        let width = self.width(c, d);
        let integrals = self.integrals;
        let quartets = |worker: &mut SphericalEnergyWorker, &[a, b]: &[usize; 2]| -> (Vec<usize>, Vec<f64>) {
                let quartet = [a, b, c, d];
                let (bound, _) = integrals.shell_quartet_bound(a, b, c, d);
                if integrals.integral_tolerance > 0.0 && bound <= integrals.integral_tolerance {
                    return (Vec::new(), Vec::new());
                }
                let tolerance = integrals.primitive_tolerance(quartet, 1.0);
                let order = integrals.evaluate_spherical_value_block(worker, quartet, tolerance);
                let strides = integrals.spherical_original_strides(quartet, order);
                let mut rows = Vec::new();
                let mut values = Vec::new();
                for ia in 0..self.dimensions[a] {
                    for ib in 0..self.dimensions[b] {
                        if a == b && ib > ia {
                            continue;
                        }
                        rows.push(shell_pair_index(self.offsets[a] + ia, self.offsets[b] + ib));
                        let start = values.len();
                        values.resize(start + width, 0.0);
                        for ic in 0..self.dimensions[c] {
                            for id in 0..self.dimensions[d] {
                                if c == d && id > ic {
                                    continue;
                                }
                                let local = if c == d { ic * (ic + 1) / 2 + id } else { ic * self.dimensions[d] + id };
                                values[start + local] =
                                    worker.block[ia * strides[0] + ib * strides[1] + ic * strides[2] + id * strides[3]];
                            }
                        }
                    }
                }
                (rows, values)
        };
        let blocks: Vec<(Vec<usize>, Vec<f64>)> = if parallel {
            self.shell_pairs.par_iter().map_init(SphericalEnergyWorker::new, quartets).collect()
        } else {
            let mut worker = SphericalEnergyWorker::new();
            self.shell_pairs.iter().map(|pair| quartets(&mut worker, pair)).collect()
        };
        let mut values = vec![0.0; n_pair * width];
        for (rows, block) in blocks {
            for (k, row) in rows.into_iter().enumerate() {
                values[row * width..(row + 1) * width].copy_from_slice(&block[k * width..(k + 1) * width]);
            }
        }
        ShellPairColumns { width, values }
    }

    fn shell_pair_columns(&self, c: usize, d: usize) -> Arc<OnceLock<ShellPairColumns>> {
        let key = shell_pair_index(c, d);
        let cell = {
            let mut cache = self.cache.lock().expect("column cache poisoned");
            cache.entry(key).or_insert_with(|| Arc::new(OnceLock::new())).clone()
        };
        // Inside a parallel region: serial fill (normally prefetched already).
        cell.get_or_init(|| self.build(c, d, false));
        cell
    }

    fn shell_pair_of(&self, q: usize) -> (usize, usize) {
        let (lambda, sigma) = Self::pair_aos(q);
        (self.ao_shell[lambda], self.ao_shell[sigma])
    }

    /// AO indices `(mu, nu)`, `mu >= nu`, of canonical pair `p`.
    fn pair_aos(p: usize) -> (usize, usize) {
        let mut mu = (((8 * p + 1) as f64).sqrt() as usize).saturating_sub(1) / 2;
        while mu * (mu + 1) / 2 > p {
            mu -= 1;
        }
        while (mu + 1) * (mu + 2) / 2 <= p {
            mu += 1;
        }
        (mu, p - mu * (mu + 1) / 2)
    }
}

impl IntegralColumns for SphericalEriColumns<'_> {
    fn number_of_aos(&self) -> usize {
        self.n_ao
    }

    fn release(&self) {
        self.cache.lock().expect("column cache poisoned").clear();
    }

    fn prefetch(&self, pairs: &[usize]) {
        let mut wanted: Vec<(usize, usize)> = pairs.iter().map(|&q| self.shell_pair_of(q)).collect();
        wanted.sort_unstable();
        wanted.dedup();
        for (c, d) in wanted {
            let cell = {
                let mut cache = self.cache.lock().expect("column cache poisoned");
                cache.entry(shell_pair_index(c, d)).or_insert_with(|| Arc::new(OnceLock::new())).clone()
            };
            // Outside any Rayon region here: fill in parallel.
            cell.get_or_init(|| self.build(c, d, true));
        }
    }

    fn diagonal(&self) -> Vec<f64> {
        let n_pair = self.n_ao * (self.n_ao + 1) / 2;
        let integrals = self.integrals;
        let parts: Vec<Vec<(usize, f64)>> = self
            .shell_pairs
            .par_iter()
            .map_init(SphericalEnergyWorker::new, |worker, &[a, b]| {
                let quartet = [a, b, a, b];
                let tolerance = integrals.primitive_tolerance(quartet, 1.0);
                let order = integrals.evaluate_spherical_value_block(worker, quartet, tolerance);
                let strides = integrals.spherical_original_strides(quartet, order);
                let mut out = Vec::new();
                for ia in 0..self.dimensions[a] {
                    for ib in 0..self.dimensions[b] {
                        if a == b && ib > ia {
                            continue;
                        }
                        let value = worker.block[ia * strides[0] + ib * strides[1] + ia * strides[2] + ib * strides[3]];
                        out.push((shell_pair_index(self.offsets[a] + ia, self.offsets[b] + ib), value));
                    }
                }
                out
            })
            .collect();
        let mut diagonal = vec![0.0; n_pair];
        for (pair, value) in parts.into_iter().flatten() {
            diagonal[pair] = value;
        }
        diagonal
    }

    fn element(&self, p: usize, q: usize) -> f64 {
        let (lambda, sigma) = Self::pair_aos(q);
        let (c, d) = (self.ao_shell[lambda], self.ao_shell[sigma]);
        let cell = self.shell_pair_columns(c, d);
        let columns = cell.get().expect("initialised above");
        columns.values[p * columns.width + self.local(lambda, sigma)]
    }

    fn column(&self, q: usize) -> Vec<f64> {
        let (lambda, sigma) = Self::pair_aos(q);
        let (c, d) = (self.ao_shell[lambda], self.ao_shell[sigma]);
        let cell = self.shell_pair_columns(c, d);
        let columns = cell.get().expect("initialised above");
        let local = self.local(lambda, sigma);
        let n_pair = self.n_ao * (self.n_ao + 1) / 2;
        (0..n_pair).map(|p| columns.values[p * columns.width + local]).collect()
    }
}
