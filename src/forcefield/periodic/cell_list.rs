//! A cell list: finding every pair within a cutoff in a periodic cube in
//! time proportional to the number of atoms, not to its square.
//!
//! The box is cut into a grid of cells at least one cutoff wide, each atom is
//! binned into one, and a pair can then only be within the cutoff if their
//! cells are the same or adjacent -- 27 cells to look in, never the whole box.
//! With the cutoff fixed by the physics, the number of atoms per cell is a
//! constant set by the density, and the search is linear in `N`.
//!
//! This is OpenMM's voxel neighbor list without the block structure: their
//! blocks exist to feed SIMD lanes, which nothing here uses yet. It is rebuilt
//! from scratch on every force evaluation rather than kept with a skin and
//! refreshed when something moves too far. The rebuild is O(N) and a small
//! fraction of a step, and a list that is always exactly right needs no
//! bookkeeping to say when it has gone stale -- which is the kind of
//! bookkeeping that quietly fails after a barostat rescales every coordinate.
//!
//! The cell width is the box length divided by the largest integer count that
//! keeps it at or above the cutoff, so with a cutoff of half the box there
//! are two cells a side and the list degenerates gracefully into "look at
//! everything" -- correct, just no faster than the plain loop. The saving
//! starts once the box is several cutoffs wide, which is exactly when the
//! plain loop starts to hurt.

use super::cell::PeriodicCell;

pub struct CellList {
    /// Cells per box side.
    n: usize,
    /// `bins[c]` lists the atoms in cell `c`.
    bins: Vec<Vec<usize>>,
}

impl CellList {
    /// Bins every atom of the flat geometry `x` (bohr) for a search radius of
    /// `cutoff`. Atoms may sit anywhere; they are wrapped for binning only.
    pub fn build(cell: &PeriodicCell, x: &[f64], cutoff: f64) -> Self {
        let l = cell.length();
        let natoms = x.len() / 3;
        // Cells must be at least a cutoff wide, so `L / cutoff` bounds the
        // count from above -- and so does the atom count: more cells than
        // atoms means mostly empty cells and a stencil walk that costs more
        // than it saves. Fewer, larger cells are always still correct. The
        // atom bound is also what keeps a degenerate cutoff (zero, NaN, or
        // absurdly small) from asking for a grid the machine cannot hold.
        let by_cutoff = if cutoff.is_finite() && cutoff > 0.0 { (l / cutoff).floor() } else { 1.0 };
        let by_count = (natoms as f64).cbrt().ceil().max(1.0);
        let n = by_cutoff.min(by_count).max(1.0) as usize;
        let width = l / n as f64;
        let mut bins = vec![Vec::new(); n * n * n];
        for atom in 0..natoms {
            let mut index = [0usize; 3];
            for k in 0..3 {
                let wrapped = x[3 * atom + k].rem_euclid(l);
                // Floating rounding can put a coordinate exactly at `l`.
                index[k] = ((wrapped / width) as usize).min(n - 1);
            }
            bins[Self::flat(n, index)].push(atom);
        }
        Self { n, bins }
    }

    fn flat(n: usize, [a, b, c]: [usize; 3]) -> usize {
        (a * n + b) * n + c
    }

    /// Calls `visit(i, j)` once for every pair `i < j` that can be within the
    /// cutoff, with `i` restricted to cell `home`. Pairs further apart than
    /// the cutoff can still be visited -- the caller checks the distance --
    /// but no pair within it is ever missed.
    ///
    /// Visiting by home cell rather than by atom is what lets the caller
    /// stripe the work: stripe `s` takes home cells `s, s + n_stripes, ...`,
    /// which spreads the box over the threads evenly.
    pub fn for_each_pair_from_cell<F: FnMut(usize, usize)>(&self, home: usize, mut visit: F) {
        let n = self.n as isize;
        let home_index = self.unflatten(home);
        let home_atoms = &self.bins[home];
        if home_atoms.is_empty() {
            return;
        }
        // Within the home cell, every ordered pair once.
        for (p, &i) in home_atoms.iter().enumerate() {
            for &j in &home_atoms[p + 1..] {
                visit(i.min(j), i.max(j));
            }
        }
        // Against each of the 26 neighbouring cells. With one or two cells a
        // side, a neighbour offset can wrap round to the home cell itself or
        // to the same cell twice; those are skipped so no pair is counted
        // twice, and the `i < j` rule below stops a pair from being visited
        // from both ends.
        let mut seen: Vec<usize> = Vec::with_capacity(27);
        seen.push(home);
        for da in -1..=1isize {
            for db in -1..=1isize {
                for dc in -1..=1isize {
                    if da == 0 && db == 0 && dc == 0 {
                        continue;
                    }
                    let other = [
                        (home_index[0] as isize + da).rem_euclid(n) as usize,
                        (home_index[1] as isize + db).rem_euclid(n) as usize,
                        (home_index[2] as isize + dc).rem_euclid(n) as usize,
                    ];
                    let other = Self::flat(self.n, other);
                    if seen.contains(&other) {
                        continue;
                    }
                    seen.push(other);
                    // Each unordered cell pair must be walked from exactly one
                    // side, or every cross-cell pair is counted twice. The
                    // cell with the smaller index owns the pair.
                    if other < home {
                        continue;
                    }
                    for &i in home_atoms {
                        for &j in &self.bins[other] {
                            visit(i.min(j), i.max(j));
                        }
                    }
                }
            }
        }
    }

    /// Every unordered pair of cells that can hold interacting sites -- each
    /// cell with itself, and each with its 26 neighbours, listed once.
    ///
    /// This is the unit of work for striping. Striping over *home cells*
    /// looked natural and balanced terribly: the cell with the lowest index
    /// owns its pairs with every neighbour, the highest owns only itself, and
    /// with two cells a side that is eight stripes of wildly unequal cost --
    /// which is exactly why adding threads past eight did nothing. Cell pairs
    /// cost about the same as each other, and there are many more of them.
    pub fn cell_pairs(&self) -> Vec<(usize, usize)> {
        let n = self.n as isize;
        let mut pairs = Vec::with_capacity(self.bins.len() * 14);
        for home in 0..self.bins.len() {
            if self.bins[home].is_empty() {
                continue;
            }
            pairs.push((home, home));
            let home_index = self.unflatten(home);
            let mut seen: Vec<usize> = Vec::with_capacity(27);
            seen.push(home);
            for da in -1..=1isize {
                for db in -1..=1isize {
                    for dc in -1..=1isize {
                        if da == 0 && db == 0 && dc == 0 {
                            continue;
                        }
                        let other = Self::flat(
                            self.n,
                            [
                                (home_index[0] as isize + da).rem_euclid(n) as usize,
                                (home_index[1] as isize + db).rem_euclid(n) as usize,
                                (home_index[2] as isize + dc).rem_euclid(n) as usize,
                            ],
                        );
                        if seen.contains(&other) {
                            continue;
                        }
                        seen.push(other);
                        // The lower-indexed cell owns the pair, so each is listed once.
                        if other > home && !self.bins[other].is_empty() {
                            pairs.push((home, other));
                        }
                    }
                }
            }
        }
        pairs
    }

    /// Calls `visit(i, j)`, `i < j`, for every site pair across the cell pair
    /// `(a, b)` from [`Self::cell_pairs`]; within one cell when `a == b`.
    pub fn for_each_pair_in_cell_pair<F: FnMut(usize, usize)>(&self, (a, b): (usize, usize), mut visit: F) {
        if a == b {
            let atoms = &self.bins[a];
            for (p, &i) in atoms.iter().enumerate() {
                for &j in &atoms[p + 1..] {
                    visit(i.min(j), i.max(j));
                }
            }
        } else {
            for &i in &self.bins[a] {
                for &j in &self.bins[b] {
                    visit(i.min(j), i.max(j));
                }
            }
        }
    }

    fn unflatten(&self, flat: usize) -> [usize; 3] {
        let n = self.n;
        [flat / (n * n), (flat / n) % n, flat % n]
    }

    pub fn cell_count(&self) -> usize {
        self.bins.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ANGSTROM_TO_BOHR: f64 = 1.0 / 0.529_177_210_903;

    fn random_box(natoms: usize, length: f64, seed: u64) -> Vec<f64> {
        // A small LCG: no dependency, reproducible.
        let mut state = seed;
        let mut next = || {
            state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        (0..3 * natoms).map(|_| next() * length).collect()
    }

    /// The whole point: every pair within the cutoff is visited, exactly
    /// once, and the answer agrees with the plain double loop.
    #[test]
    fn every_pair_within_the_cutoff_is_found_exactly_once() {
        let length = 30.0 * ANGSTROM_TO_BOHR;
        let cell = PeriodicCell::cubic(length).unwrap();
        let cutoff = 6.0 * ANGSTROM_TO_BOHR;
        let x = random_box(600, length, 7);
        let list = CellList::build(&cell, &x, cutoff);
        assert_eq!(list.cell_count(), 125, "30 A / 6 A = 5 cells a side");

        let mut found = std::collections::HashMap::new();
        for home in 0..list.cell_count() {
            list.for_each_pair_from_cell(home, |i, j| {
                assert!(i < j);
                *found.entry((i, j)).or_insert(0) += 1;
            });
        }
        for (&pair, &count) in &found {
            assert_eq!(count, 1, "pair {pair:?} was visited {count} times");
        }

        let cutoff2 = cutoff * cutoff;
        let n = x.len() / 3;
        let mut expected = 0;
        for i in 0..n {
            for j in (i + 1)..n {
                let d = cell.separation(&x, i, j);
                if d[0] * d[0] + d[1] * d[1] + d[2] * d[2] <= cutoff2 {
                    expected += 1;
                    assert!(found.contains_key(&(i, j)), "pair ({i}, {j}) within the cutoff was missed");
                }
            }
        }
        assert!(expected > 0);
    }

    /// The degenerate cases -- a cutoff of half the box, or larger than the
    /// box -- must still be correct, just not fast.
    #[test]
    fn a_cutoff_of_half_the_box_still_finds_every_pair_once() {
        for cells_per_side in [1usize, 2] {
            let length = 12.0 * ANGSTROM_TO_BOHR;
            let cell = PeriodicCell::cubic(length).unwrap();
            let cutoff = length / cells_per_side as f64 + 1.0e-9;
            let x = random_box(80, length, 11);
            let list = CellList::build(&cell, &x, cutoff.min(length));
            let mut count = std::collections::HashMap::new();
            for home in 0..list.cell_count() {
                list.for_each_pair_from_cell(home, |i, j| *count.entry((i, j)).or_insert(0) += 1);
            }
            assert!(count.values().all(|&c| c == 1), "{cells_per_side} cells a side: a pair was double counted");
            let n = x.len() / 3;
            assert_eq!(count.len(), n * (n - 1) / 2, "{cells_per_side} cells a side: every pair must appear");
        }
    }

    /// The cell-pair walk must cover exactly the pairs the home-cell walk
    /// covers -- it is the same search, cut for balance rather than locality.
    #[test]
    fn the_cell_pair_walk_matches_the_home_cell_walk() {
        for (length_a, cutoff_a, natoms) in [(30.0, 6.0, 600), (12.0, 6.0, 80), (12.0, 12.0, 40)] {
            let length = length_a * ANGSTROM_TO_BOHR;
            let cell = PeriodicCell::cubic(length).unwrap();
            let x = random_box(natoms, length, 3);
            let list = CellList::build(&cell, &x, cutoff_a * ANGSTROM_TO_BOHR);
            let mut by_home = std::collections::BTreeSet::new();
            for home in 0..list.cell_count() {
                list.for_each_pair_from_cell(home, |i, j| {
                    by_home.insert((i, j));
                });
            }
            let mut by_pair = Vec::new();
            for cp in list.cell_pairs() {
                list.for_each_pair_in_cell_pair(cp, |i, j| by_pair.push((i, j)));
            }
            let unique: std::collections::BTreeSet<_> = by_pair.iter().cloned().collect();
            assert_eq!(unique.len(), by_pair.len(), "a pair was visited twice ({length_a} A, {cutoff_a} A)");
            assert_eq!(unique, by_home, "the two walks disagree ({length_a} A, {cutoff_a} A)");
        }
    }

    /// Atoms outside the box -- unwrapped coordinates from a long trajectory
    /// -- must be binned where their image lies.
    #[test]
    fn atoms_outside_the_box_are_binned_by_their_image() {
        let length = 20.0 * ANGSTROM_TO_BOHR;
        let cell = PeriodicCell::cubic(length).unwrap();
        let x = vec![
            1.0, 1.0, 1.0,
            1.0 + 3.0 * length, 1.0 - 2.0 * length, 1.0,
        ];
        let list = CellList::build(&cell, &x, 5.0 * ANGSTROM_TO_BOHR);
        let mut pairs = Vec::new();
        for home in 0..list.cell_count() {
            list.for_each_pair_from_cell(home, |i, j| pairs.push((i, j)));
        }
        assert_eq!(pairs, vec![(0, 1)], "the far image is the same cell");
    }
}
