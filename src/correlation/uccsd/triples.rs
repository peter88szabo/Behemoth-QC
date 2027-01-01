//! The perturbative triples correction of the unrestricted CCSD, (T).
//!
//! In semicanonical orbitals (`semicanonical.rs`) and with the bare
//! integrals, `E(T) = sum_(i<j<k, a<b<c) W (W + V) / D` over spin orbitals
//! (Raghavachari, Trucks, Pople, Head-Gordon, CPL 157, 479 (1989); for
//! non-HF references Watts, Gauss, Bartlett, JCP 98, 8718 (1993)):
//!
//! ```text
//! W = P(i/jk) P(a/bc) [ sum_e t_jk^ae <ei||bc> - sum_m t_im^bc <ma||jk> ]
//! V = P(i/jk) P(a/bc) [ t_i^a <jk||bc> + f_ia t_jk^bc ]
//! D = f_ii + f_jj + f_kk - f_aa - f_bb - f_cc
//! ```
//!
//! The `f_ia t_jk^bc` term is zero for UHF and part of the ROHF (T). Spin
//! cases: alpha-alpha-alpha and beta-beta-beta (`triples_same_spin.rs`),
//! alpha-alpha-beta and beta-beta-alpha (`triples_mixed_spin.rs`, the
//! second with the spins swapped), the split of MRCC's `uccsd.f`. Unlike
//! MRCC, the particle and hole terms of each layout run as one GEMM over
//! `e|m` (`triples_operands.rs`), same-spin virtual pairs are packed, and
//! the occupied triples run in parallel with single-threaded GEMMs.
//!
//! **Memory.** The operands of size `o v^3` (`S`, `P`, `O`) are built per
//! batch of occupied orbitals; the batch size is the largest that fits the
//! memory left after the CCSD's fixed arrays. The same-spin case holds three
//! batches, the mixed case two pair-spin batches and one odd-spin batch. The
//! loops keep the outer batches, so when everything fits (one batch) every
//! operand is built once, and otherwise the inner batches are rebuilt.

use std::collections::BTreeMap;
use std::ops::Range;
use std::time::Instant;

use anyhow::{bail, ensure, Result};
use ndarray::{s, Array2};

use super::amplitudes::Amplitudes;
use super::factors::block;
use super::residual::{mm, Constants};
use super::stored_blocks::StoredBlocks;
use super::triples_mixed_spin::mixed_spin_triples;
use super::triples_operands::{Dims, MixedPairs, OccupiedBatch, OddBatch, SameSpinPairs, SlabSource};
use super::triples_same_spin::{same_spin_triples, SpinData};

/// Output block, in doubles, that the GEMMs accumulating into one `W`
/// intermediate share (0: whole outputs). Measured on phenyl/cc-pVDZ in one
/// process, alternating: whole outputs 16.49 s, 1 MB blocks 15.93 s, 256 kB
/// blocks 15.80 s (`phenyl_triples_ab_probe`). 1 MB is the size the
/// closed-shell (T) validated at cc-pVTZ (`triples_occupied_fused.rs`).
pub(super) const OUTPUT_CHUNK_DOUBLES: usize = 128 * 1024;

/// How the (T) runs.
#[derive(Clone, Copy, Debug)]
pub(super) struct TriplesSettings {
    pub workers: usize,
    /// Occupied orbitals per batch; 0 chooses the largest that fits memory.
    pub batch: usize,
    /// See `OUTPUT_CHUNK_DOUBLES`.
    pub chunk: usize,
    /// Above 0: one progress line per spin case.
    pub verbosity: usize,
}

/// `E(T)`, its spin cases and its cost.
#[derive(Clone, Copy, Debug, Default)]
pub struct TriplesCorrection {
    pub energy: f64,
    /// Active spin gaps and smallest allowed absolute denominator, in Eh.
    pub diagnostics: crate::correlation::TriplesDiagnostics,
    /// alpha-alpha-alpha, beta-beta-beta, alpha-alpha-beta, beta-beta-alpha.
    pub by_spin_case: [f64; 4],
    /// Occupied triples of each spin case.
    pub triples: [usize; 4],
    /// Building integral slabs and GEMM operands, wall seconds.
    pub setup: f64,
    /// Same-spin and mixed-spin GEMMs and energy steps, wall seconds.
    pub same_spin: f64,
    pub mixed_spin: f64,
    /// Seconds in GEMMs and in the energy step, summed over workers.
    pub gemm: f64,
    pub energy_step: f64,
    /// Occupied orbitals per batch and batches per spin.
    pub batch_orbitals: usize,
    pub batches: [usize; 2],
    /// Peak memory planned for the (T) beyond the CCSD's fixed arrays, MB.
    pub memory_mb: usize,
}

fn ranges(n: usize, size: usize) -> Vec<Range<usize>> {
    (0..n).step_by(size.max(1)).map(|start| start..(start + size).min(n)).collect()
}

/// Doubles the CCSD keeps while the (T) runs.
fn held_by_ccsd(constants: &Constants, t: &Amplitudes, d: &Dims) -> usize {
    let mut held = constants.factors.full[0].len() + constants.factors.full[1].len() + constants.b_sc.len();
    held += (0..2).map(|s| constants.b_ov[s].len() + constants.b_ov_mqe[s].len()).sum::<usize>();
    held += constants.coulomb.len() + constants.q_sc.len() + constants.q_f2f1.len() + constants.q_f1f2.len();
    if constants.stored_blocks.is_some() {
        held += StoredBlocks::doubles(d.o, d.v);
    }
    held + 3 * (t.t2aa.len() + t.t2bb.len() + t.t2ab.len())
}

/// (T) from converged amplitudes `t` in the semicanonical orbitals of
/// `constants`. The active spin Fock diagonals must resolve all allowed
/// denominators before division. Reject non-finite spin contributions or
/// their sum, and return the checked increment and gap diagnostics in Eh.
pub(super) fn unrestricted_triples(constants: &Constants, t: &Amplitudes, settings: TriplesSettings) -> Result<TriplesCorrection> {
    let mut out = TriplesCorrection::default();
    let clock = Instant::now();
    let (o, v) = (constants.o(), constants.v());
    let d = Dims { o, v, off: [0, o[0] * v[0]] };
    let sc = d.off[1] + o[1] * v[1];
    let nmo = constants.spaces[0].nmo;
    let spaces = &constants.spaces;

    // Memory plan: fixed arrays, then the largest batch that fits.
    let rank = constants.b_sc.nrows();
    let rebuilt_blocks = if constants.stored_blocks.is_some() { 0 } else { (0..2).map(|s| sc * o[s] * o[s] + rank * v[s] * v[s]).sum() };
    let pair_operands = (0..2).map(|s| SameSpinPairs::doubles(&d, s)).sum::<usize>() + MixedPairs::doubles(&d, 0).max(MixedPairs::doubles(&d, 1));
    let scratch = settings.workers
        * (0..2).map(|s| (v[s] * v[s] * v[1 - s] + d.npair(s) * v[1 - s] + v[s] * v[s] + 2 * v[s] * v[1 - s]).max(v[s] * d.npair(s) + 3 * v[s] * v[s])).max().unwrap_or(0);
    let fixed = held_by_ccsd(constants, t, &d) + rebuilt_blocks + pair_operands + scratch + 2 * t.t2ab.len();
    let temporary = |n: usize| if constants.stored_blocks.is_some() { 0 } else { n * v[0].max(v[1]).pow(3) };
    let per_batch = |n: usize| {
        (0..2)
            .map(|s| {
                let [s_len, p_len] = OccupiedBatch::doubles_per_orbital(&d, s);
                let mixed = 2 * n * (s_len + p_len) + n * OddBatch::doubles_per_orbital(&d, s);
                (3 * n * s_len).max(mixed)
            })
            .max()
            .unwrap_or(0)
            + temporary(n)
    };
    let budget = (constants.max_memory_mb * 1_000_000 / 8).saturating_sub(fixed);
    let largest = o[0].max(o[1]).max(1);
    let batch = if settings.batch > 0 {
        settings.batch.min(largest)
    } else {
        match (1..=largest).rev().find(|&n| per_batch(n) <= budget) {
            Some(n) => n,
            None => bail!(
                "(T) needs at least {} MB (the CCSD's arrays plus one occupied orbital per batch), more than the {} MB allowed; raise memory",
                (fixed + per_batch(1)) * 8 / 1_000_000,
                constants.max_memory_mb
            ),
        }
    };
    out.batch_orbitals = batch;
    out.batches = [0, 1].map(|s| ranges(o[s], batch).len());
    out.memory_mb = (rebuilt_blocks + pair_operands + scratch + 2 * t.t2ab.len() + per_batch(batch)) * 8 / 1_000_000;

    // (me|kj) and the slab source: the rank-free CCSD's blocks, or the factors.
    let rebuilt_ovoo;
    let ovoo: &[Array2<f64>; 2] = match &constants.stored_blocks {
        Some(blocks) => &blocks.ovoo,
        None => {
            rebuilt_ovoo = [0, 1].map(|s| mm(true, &constants.b_sc, false, &block(&constants.factors.full[s], nmo, spaces[s].occ(), spaces[s].occ())));
            &rebuilt_ovoo
        }
    };
    let source = match &constants.stored_blocks {
        Some(blocks) => SlabSource::Stored(&blocks.ovvv),
        None => SlabSource::Factors {
            b_ov: &constants.b_ov,
            b_vv: [0, 1].map(|s| block(&constants.factors.full[s], nmo, spaces[s].vir(), spaces[s].vir())),
        },
    };

    let t2_same = [&t.t2aa, &t.t2bb];
    let data = [0, 1].map(|s| {
        let f = &constants.fock_active[s];
        SpinData {
            o: o[s],
            v: v[s],
            off: d.off[s],
            e_occ: (0..o[s]).map(|i| f[[i, i]]).collect(),
            e_vir: (0..v[s]).map(|a| f[[o[s] + a, o[s] + a]]).collect(),
            fov: f.slice(s![..o[s], o[s]..]).to_owned(),
            t1: &t.t1[s],
            t2: t2_same[s],
        }
    });
    // Inspect exactly the diagonals read by both spin kernels. Check the
    // complete spin space once, independently of batching and worker count.
    out.diagnostics = crate::correlation::TriplesDiagnostics::check(
        [&data[0].e_occ, &data[1].e_occ],
        [&data[0].e_vir, &data[1].e_vir],
    )?;
    // tm[i, M, b, C] for pair spin alpha (t2ab) and pair spin beta.
    let mixed_t2 = [t.t2ab.as_standard_layout().into_owned(), t.t2ab.view().permuted_axes([1, 0, 3, 2]).as_standard_layout().into_owned()];
    out.setup += clock.elapsed().as_secs_f64();

    let names = ["alpha-alpha-alpha", "beta-beta-beta", "alpha-alpha-beta", "beta-beta-alpha"];
    let report = |case: usize, out: &TriplesCorrection, seconds: f64| -> Result<()> {
        ensure!(
            out.by_spin_case[case].is_finite(),
            "non-finite UCCSD(T) correction for {}",
            names[case]
        );
        if settings.verbosity > 0 {
            println!("    {:<20} {:>16}   {:>16.12}   {seconds:>8.1} s", names[case], out.triples[case], out.by_spin_case[case]);
        }
        Ok(())
    };
    for s in 0..2 {
        let u = 1 - s;
        let pass = Instant::now();
        let clock = Instant::now();
        let pairs = SameSpinPairs::new(&d, s, &ovoo[s], t2_same[s]);
        out.setup += clock.elapsed().as_secs_f64();
        let own = ranges(o[s], batch);
        let other = ranges(o[u], batch);

        // Same spin: i < j < k from batches I <= J <= K.
        let mut held: BTreeMap<usize, OccupiedBatch> = BTreeMap::new();
        for bi in 0..own.len() {
            for bj in bi..own.len() {
                for bk in bj..own.len() {
                    let needed = [bi, bj, bk];
                    held.retain(|key, _| needed.contains(key));
                    for &b in &needed {
                        if !held.contains_key(&b) {
                            let clock = Instant::now();
                            held.insert(b, OccupiedBatch::new(&d, s, own[b].clone(), &source, t2_same[s], None));
                            out.setup += clock.elapsed().as_secs_f64();
                        }
                    }
                    let batches: Vec<&OccupiedBatch> = held.values().collect();
                    let triples: Vec<(usize, usize, usize)> = own[bi]
                        .clone()
                        .flat_map(|i| own[bj].clone().filter(move |&j| j > i).map(move |j| (i, j)))
                        .flat_map(|(i, j)| own[bk].clone().filter(move |&k| k > j).map(move |k| (i, j, k)))
                        .collect();
                    let clock = Instant::now();
                    let (energy, [gemm, step]) = same_spin_triples(&pairs, &batches, &triples, &data[s], &constants.coulomb, settings.chunk);
                    out.same_spin += clock.elapsed().as_secs_f64();
                    out.by_spin_case[s] += energy;
                    out.triples[s] += triples.len();
                    out.gemm += gemm;
                    out.energy_step += step;
                }
            }
        }
        drop(held);
        report(s, &out, pass.elapsed().as_secs_f64())?;

        // Mixed: i > j of spin s from batches I >= J, K of spin u.
        let pass = Instant::now();
        let clock = Instant::now();
        let mixed = MixedPairs::new(&d, s, ovoo, &mixed_t2[s]);
        out.setup += clock.elapsed().as_secs_f64();
        let mut held: BTreeMap<usize, OccupiedBatch> = BTreeMap::new();
        let mut odd: Option<(usize, OddBatch)> = None;
        for bi in 0..own.len() {
            for bj in 0..=bi {
                for bk in 0..other.len() {
                    let needed = [bi, bj];
                    held.retain(|key, _| needed.contains(key));
                    for &b in &needed {
                        if !held.contains_key(&b) {
                            let clock = Instant::now();
                            held.insert(b, OccupiedBatch::new(&d, s, own[b].clone(), &source, t2_same[s], Some(&mixed_t2[s])));
                            out.setup += clock.elapsed().as_secs_f64();
                        }
                    }
                    if odd.as_ref().map(|(b, _)| *b) != Some(bk) {
                        odd = None;
                        let clock = Instant::now();
                        odd = Some((bk, OddBatch::new(&d, s, other[bk].clone(), &source, &mixed_t2[s])));
                        out.setup += clock.elapsed().as_secs_f64();
                    }
                    let batches: Vec<&OccupiedBatch> = held.values().collect();
                    let triples: Vec<(usize, usize, usize)> = own[bi]
                        .clone()
                        .flat_map(|i| own[bj].clone().filter(move |&j| j < i).map(move |j| (i, j)))
                        .flat_map(|(i, j)| other[bk].clone().map(move |k| (i, j, k)))
                        .collect();
                    let odd_batch = &odd.as_ref().expect("odd batch built").1;
                    let clock = Instant::now();
                    let (energy, [gemm, step]) = mixed_spin_triples(
                        &pairs,
                        &mixed,
                        &batches,
                        odd_batch,
                        &triples,
                        &data[s],
                        &data[u],
                        &mixed_t2[s],
                        &constants.coulomb,
                        settings.chunk,
                    );
                    out.mixed_spin += clock.elapsed().as_secs_f64();
                    out.by_spin_case[2 + s] += energy;
                    out.triples[2 + s] += triples.len();
                    out.gemm += gemm;
                    out.energy_step += step;
                }
            }
        }
        report(2 + s, &out, pass.elapsed().as_secs_f64())?;
    }
    out.energy = out.by_spin_case.iter().sum();
    ensure!(out.energy.is_finite(), "non-finite sum of UCCSD(T) spin contributions");
    Ok(out)
}
