//! Shell classification, microstate enumeration, and Schulte--Frank weights.
//!
//! This module is deliberately free of any SCF, grid, or integral machinery: it
//! encodes only the *combinatorics* of which single determinants ("microstates")
//! enter a low-spin restricted open-shell energy and with what weights. That
//! separation is what makes the weights testable directly against the published
//! coefficient tables without running a calculation.
//!
//! # The Schulte--Frank construction
//!
//! With `N` singly occupied spatial orbitals, a determinant carrying `j` beta
//! spins (and `N - j` alpha spins) has `M_S = N/2 - j` and belongs to a block
//! `B_j` of `A_j = C(N, j)` determinants. For a target total spin `S`, set
//! `j = N/2 - S`; the spin-purified energy is then (Schulte & Frank, Chem. Phys.
//! 373, 283 (2010), Eq. 8)
//!
//! ```text
//!   E(N,S) = [ A_j * Ebar_j - A_{j-1} * Ebar_{j-1} ] / (A_j - A_{j-1})
//! ```
//!
//! where `Ebar_j` is the common-orbital average over block `j`. Expanding the
//! block averages turns this into a plain weighted sum over individual
//! determinants,
//!
//! ```text
//!   E(N,S) = sum_L w_L E_L,
//!   w_L = +1/(A_j - A_{j-1})  for L in B_j,
//!         -1/(A_j - A_{j-1})  for L in B_{j-1},
//! ```
//!
//! which is the form this module produces and the evaluator consumes. Note
//! `sum_L w_L = (A_j - A_{j-1})/(A_j - A_{j-1}) = 1` exactly, which is why
//! nuclear repulsion and every spin-independent one-electron term appear once
//! in the final energy rather than being multiple-counted.
//!
//! Deliberately *not* hard-coding the published coefficient tables: they are
//! generated from this combinatorial rule and checked against the paper's own
//! tabulated cases in the tests below. The frequently quoted Noodleman
//! expression agrees only through three unpaired electrons and violates the
//! determinant/configuration sum rule beyond that, so it is not used.

use anyhow::{bail, Result};

/// Which occupation class a spatial orbital belongs to.
///
/// `Open(k)` is the `k`-th singly occupied orbital, indexing into a
/// microstate's spin-assignment vector.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShellClass {
    /// Doubly occupied in every microstate.
    Closed,
    /// Singly occupied in every microstate; the spin varies by microstate.
    Open(usize),
    /// Unoccupied in every microstate.
    Virtual,
}

/// One single determinant entering the weighted sum.
#[derive(Clone, Debug)]
pub struct Microstate {
    /// Spin carried by each open orbital: `true` = alpha, `false` = beta.
    /// Length equals the number of open orbitals.
    pub open_alpha: Vec<bool>,
    /// Total weight of this determinant in the energy expression, with any
    /// spin-inversion multiplicity already folded in (see
    /// [`RoksStateSpec::microstates`]).
    pub weight: f64,
}

impl Microstate {
    /// Number of beta spins, i.e. which Schulte--Frank block this belongs to.
    pub fn beta_count(&self) -> usize {
        self.open_alpha.iter().filter(|alpha| !**alpha).count()
    }

    /// `2 * M_S`, kept doubled to stay integral for odd electron counts.
    pub fn twice_ms(&self) -> isize {
        let alpha = self.open_alpha.iter().filter(|a| **a).count() as isize;
        let beta = self.open_alpha.len() as isize - alpha;
        alpha - beta
    }

    /// Occupation of open orbital `index` in the requested spin channel.
    ///
    /// This is the `n_{p sigma}^{L}` factor of the shell-derivative formula;
    /// returning it from the microstate itself (rather than reconstructing it
    /// at the use site) is what removes the `a`/`b` naming ambiguity between
    /// different papers' conventions.
    pub fn open_occupation(&self, index: usize, alpha_channel: bool) -> f64 {
        if self.open_alpha[index] == alpha_channel {
            1.0
        } else {
            0.0
        }
    }

    /// The determinant with every spin inverted.
    fn spin_flipped(&self) -> Vec<bool> {
        self.open_alpha.iter().map(|alpha| !alpha).collect()
    }
}

/// A complete specification of one low-spin restricted open-shell target state.
#[derive(Clone, Debug)]
pub struct RoksStateSpec {
    /// Number of doubly occupied (closed) spatial orbitals.
    pub closed: usize,
    /// Number of singly occupied (open) spatial orbitals, `N`.
    pub open: usize,
    /// `2S` for the target state, kept doubled to stay integral.
    pub twice_spin: usize,
    /// The weighted determinant sum realizing this state.
    pub microstates: Vec<Microstate>,
}

/// Binomial coefficient `C(n, k)`, with `C(n, k) = 0` outside `0 <= k <= n`.
fn binomial(n: usize, k: isize) -> u128 {
    if k < 0 || k as usize > n {
        return 0;
    }
    let k = (k as usize).min(n - k as usize);
    let mut value: u128 = 1;
    for step in 0..k {
        value = value * (n - step) as u128 / (step as u128 + 1);
    }
    value
}

/// Enumerates every spin assignment of `open` orbitals having exactly
/// `beta_count` beta spins, in a deterministic order.
fn block_members(open: usize, beta_count: usize) -> Vec<Vec<bool>> {
    let mut members = Vec::new();
    for mask in 0u32..(1u32 << open) {
        if (mask.count_ones() as usize) == beta_count {
            // Bit set == beta, so `open_alpha` is the complement.
            members.push((0..open).map(|bit| mask & (1 << bit) == 0).collect());
        }
    }
    members
}

impl RoksStateSpec {
    /// Builds the microstate expansion for `open` unpaired electrons coupled to
    /// total spin `twice_spin / 2`, on top of `closed` doubly occupied orbitals.
    ///
    /// `deduplicate_spin_inversions` folds each determinant together with its
    /// global spin flip when both land in the *same* Schulte--Frank block, which
    /// halves the number of Fock builds for the important two-open-orbital
    /// singlet (recovering the classic `E_S = 2 E_M - E_T`). This is exact for
    /// ordinary collinear, spin-symmetric functionals, for which a determinant
    /// and its spin flip have identical energies and interchanged spin Fock
    /// matrices. Passing `false` enumerates every determinant separately; the
    /// two settings must agree, which is asserted by a test below and is the
    /// cleanest available check on the multiplicity bookkeeping.
    pub fn new(
        closed: usize,
        open: usize,
        twice_spin: usize,
        deduplicate_spin_inversions: bool,
    ) -> Result<Self> {
        if open > 16 {
            bail!(
                "low-spin ROKS microstate enumeration is limited to 16 open orbitals, got {open}"
            );
        }
        // 2S and N must have the same parity, and S cannot exceed N/2.
        if twice_spin > open {
            bail!("a target spin of 2S={twice_spin} is unreachable with {open} unpaired electrons");
        }
        if (open - twice_spin) % 2 != 0 {
            bail!(
                "2S={twice_spin} has the wrong parity for {open} unpaired electrons; \
                 N - 2S must be even"
            );
        }

        // j = N/2 - S, computed doubled-then-halved to stay in integers.
        let j = (open - twice_spin) / 2;
        let a_j = binomial(open, j as isize);
        let a_j_minus = binomial(open, j as isize - 1);
        if a_j <= a_j_minus {
            bail!(
                "degenerate Schulte-Frank normalization for N={open}, 2S={twice_spin} \
                 (A_j={a_j}, A_(j-1)={a_j_minus}); this (N,S) pair is not representable \
                 by the single-configuration multiplet-sum construction"
            );
        }
        let normalization = (a_j - a_j_minus) as f64;

        let mut microstates = Vec::new();
        for (block, sign) in [(j as isize, 1.0f64), (j as isize - 1, -1.0f64)] {
            if block < 0 {
                // The high-spin limit (S = N/2, so j = 0) has no lower block:
                // the state is a single determinant and needs no subtraction.
                continue;
            }
            let weight = sign / normalization;
            let members = block_members(open, block as usize);
            if !deduplicate_spin_inversions {
                microstates.extend(
                    members
                        .into_iter()
                        .map(|open_alpha| Microstate { open_alpha, weight }),
                );
                continue;
            }
            // A determinant's spin flip carries `N - block` beta spins, so it
            // stays inside this same block only when `block == N - block`.
            // Merging across blocks would be wrong, since the two blocks carry
            // opposite-sign weights.
            let flip_stays_in_block = 2 * (block as usize) == open;
            let mut taken: Vec<Vec<bool>> = Vec::new();
            for open_alpha in members {
                if flip_stays_in_block {
                    let candidate = Microstate {
                        open_alpha: open_alpha.clone(),
                        weight,
                    };
                    let flipped = candidate.spin_flipped();
                    if taken.iter().any(|seen| *seen == flipped) {
                        // Already represented; fold this determinant's weight
                        // into the representative that stands for both.
                        let position = taken.iter().position(|seen| *seen == flipped).unwrap();
                        // `taken` and `microstates` are appended in lockstep
                        // within this block, so the offset is the block start.
                        let block_start = microstates.len() - taken.len();
                        microstates[block_start + position].weight += weight;
                        continue;
                    }
                }
                taken.push(open_alpha.clone());
                microstates.push(Microstate { open_alpha, weight });
            }
        }

        Ok(Self {
            closed,
            open,
            twice_spin,
            microstates,
        })
    }

    /// The two-open-orbital singlet, `E_S = 2 E_M - E_T`.
    ///
    /// This is the case the whole low-spin ROKS literature is built around and
    /// the one to validate first; it is spelled out separately only for
    /// readability, and is exactly what [`Self::new`] produces for
    /// `(open = 2, twice_spin = 0)`.
    pub fn two_orbital_singlet(closed: usize) -> Result<Self> {
        Self::new(closed, 2, 0, true)
    }

    /// Total number of electrons described by this specification.
    pub fn electron_count(&self) -> usize {
        2 * self.closed + self.open
    }

    /// Shell class of each spatial orbital, for the first
    /// `closed + open + virtuals` orbitals.
    pub fn shell_classes(&self, orbital_count: usize) -> Vec<ShellClass> {
        (0..orbital_count)
            .map(|orbital| {
                if orbital < self.closed {
                    ShellClass::Closed
                } else if orbital < self.closed + self.open {
                    ShellClass::Open(orbital - self.closed)
                } else {
                    ShellClass::Virtual
                }
            })
            .collect()
    }

    /// Sum of all microstate weights, which the construction forces to one.
    pub fn weight_sum(&self) -> f64 {
        self.microstates.iter().map(|state| state.weight).sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn weights_by_twice_ms(spec: &RoksStateSpec) -> Vec<(isize, f64)> {
        let mut grouped: Vec<(isize, f64)> = Vec::new();
        for state in &spec.microstates {
            let key = state.twice_ms();
            match grouped.iter_mut().find(|(existing, _)| *existing == key) {
                Some((_, total)) => *total += state.weight,
                None => grouped.push((key, state.weight)),
            }
        }
        grouped.sort_by_key(|(key, _)| -*key);
        grouped
    }

    #[test]
    fn weights_always_sum_to_one_so_nuclear_repulsion_is_counted_once() {
        for (open, twice_spin) in [
            (1usize, 1usize),
            (2, 0),
            (2, 2),
            (3, 1),
            (3, 3),
            (4, 0),
            (4, 2),
            (4, 4),
            (5, 1),
            (5, 3),
            (5, 5),
        ] {
            for dedup in [false, true] {
                let spec = RoksStateSpec::new(0, open, twice_spin, dedup).unwrap();
                assert!(
                    (spec.weight_sum() - 1.0).abs() < 1.0e-12,
                    "N={open} 2S={twice_spin} dedup={dedup} summed to {}",
                    spec.weight_sum()
                );
            }
        }
    }

    #[test]
    fn two_open_orbital_singlet_reproduces_two_em_minus_et() {
        // The canonical case: E_S = 2 E_M - E_T, where M is the mixed
        // determinant and T the M_S = 1 triplet.
        let spec = RoksStateSpec::two_orbital_singlet(4).unwrap();
        assert_eq!(spec.microstates.len(), 2, "expected one M and one T build");
        let grouped = weights_by_twice_ms(&spec);
        assert_eq!(grouped, vec![(2, -1.0), (0, 2.0)]);
        assert_eq!(spec.electron_count(), 2 * 4 + 2);
    }

    #[test]
    fn three_open_orbital_doublet_matches_the_published_three_halves_minus_one_half() {
        // Schulte & Frank: 3/2 * Ebar(M_S=1/2) - 1/2 * E(M_S=3/2).
        let spec = RoksStateSpec::new(0, 3, 1, false).unwrap();
        let grouped = weights_by_twice_ms(&spec);
        // Block j=1 has three determinants at +1/2 each (summing to 3/2),
        // block j=0 has one determinant at -1/2.
        assert_eq!(grouped, vec![(3, -0.5), (1, 1.5)]);
    }

    #[test]
    fn four_open_orbital_singlet_matches_the_published_three_minus_two() {
        // Schulte & Frank: 3 * Ebar(M_S=0) - 2 * Ebar(M_S=1).
        let spec = RoksStateSpec::new(0, 4, 0, false).unwrap();
        let grouped = weights_by_twice_ms(&spec);
        assert_eq!(grouped, vec![(2, -2.0), (0, 3.0)]);
    }

    #[test]
    fn the_high_spin_limit_is_a_single_determinant_with_unit_weight() {
        for open in 1..=5 {
            let spec = RoksStateSpec::new(0, open, open, false).unwrap();
            assert_eq!(
                spec.microstates.len(),
                1,
                "the maximal-spin state must be a single determinant"
            );
            assert!((spec.microstates[0].weight - 1.0).abs() < 1.0e-12);
            assert!(spec.microstates[0].open_alpha.iter().all(|alpha| *alpha));
        }
    }

    #[test]
    fn deduplicated_and_fully_enumerated_specs_carry_the_same_block_weights() {
        // Folding a determinant together with its global spin flip must not
        // change any block's total weight -- this is the check that the
        // multiplicity bookkeeping in `new` is right, and it is why the
        // production path can afford to skip half the Fock builds.
        for (open, twice_spin) in [(2usize, 0usize), (4, 0), (4, 2), (3, 1), (5, 1)] {
            let full = RoksStateSpec::new(0, open, twice_spin, false).unwrap();
            let deduped = RoksStateSpec::new(0, open, twice_spin, true).unwrap();
            assert_eq!(
                weights_by_twice_ms(&full),
                weights_by_twice_ms(&deduped),
                "N={open} 2S={twice_spin}"
            );
            assert!(deduped.microstates.len() <= full.microstates.len());
        }
    }

    #[test]
    fn deduplication_halves_the_singlet_blocks_it_can_fold() {
        // N=2 singlet: the two mixed determinants are spin flips of each other
        // and both sit in block j=1, so one build stands for both.
        let full = RoksStateSpec::new(0, 2, 0, false).unwrap();
        let deduped = RoksStateSpec::new(0, 2, 0, true).unwrap();
        assert_eq!(full.microstates.len(), 3);
        assert_eq!(deduped.microstates.len(), 2);
    }

    #[test]
    fn every_microstate_keeps_the_requested_number_of_beta_spins() {
        let spec = RoksStateSpec::new(0, 4, 0, false).unwrap();
        for state in &spec.microstates {
            let beta = state.beta_count();
            assert!(
                beta == 2 || beta == 1,
                "N=4 singlet should only touch blocks j=2 and j=1, saw j={beta}"
            );
        }
    }

    #[test]
    fn open_occupation_is_one_in_exactly_one_spin_channel() {
        let spec = RoksStateSpec::new(0, 3, 1, false).unwrap();
        for state in &spec.microstates {
            for index in 0..3 {
                let alpha = state.open_occupation(index, true);
                let beta = state.open_occupation(index, false);
                assert!((alpha + beta - 1.0).abs() < 1.0e-12);
                assert!(alpha == 0.0 || alpha == 1.0);
            }
        }
    }

    #[test]
    fn shell_classes_partition_the_orbital_range() {
        let spec = RoksStateSpec::new(3, 2, 0, true).unwrap();
        let classes = spec.shell_classes(8);
        assert_eq!(
            classes,
            vec![
                ShellClass::Closed,
                ShellClass::Closed,
                ShellClass::Closed,
                ShellClass::Open(0),
                ShellClass::Open(1),
                ShellClass::Virtual,
                ShellClass::Virtual,
                ShellClass::Virtual,
            ]
        );
    }

    #[test]
    fn inconsistent_spin_and_electron_parity_is_rejected() {
        // 2S must have the same parity as N.
        assert!(RoksStateSpec::new(0, 2, 1, true).is_err());
        assert!(RoksStateSpec::new(0, 3, 0, true).is_err());
        // S cannot exceed N/2.
        assert!(RoksStateSpec::new(0, 2, 4, true).is_err());
    }

    #[test]
    fn binomial_matches_pascals_triangle_and_clamps_out_of_range() {
        assert_eq!(binomial(4, -1), 0);
        assert_eq!(binomial(4, 5), 0);
        assert_eq!(binomial(4, 0), 1);
        assert_eq!(binomial(4, 2), 6);
        assert_eq!(binomial(5, 2), 10);
        assert_eq!(binomial(10, 5), 252);
    }
}
