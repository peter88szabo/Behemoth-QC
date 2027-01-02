//! Frozen-core closed-shell RI-MP2 occupied-pair energy sweep.

use anyhow::{bail, Result};
use ndarray::{s, Array2};
use rayon::prelude::*;

use crate::correlation::mp2::frozen_core::FrozenCoreOrbitalSpaces;
use crate::numeric::linalg::{Backend, LinAlg};

/// Spin-resolved correlation energy and denominator diagnostics.
pub(crate) struct RiEnergyComponents {
    pub(crate) opposite_spin: f64,
    pub(crate) same_spin: f64,
    pub(crate) smallest_denominator: f64,
    pub(crate) excitation_terms: usize,
}

/// Forms each virtual-pair matrix K(i,j) = B(i) B(j) transpose by GEMM.
///
/// The energy is Eq. 1 of Hattig, Hellweg, and Kohn, Phys. Chem. Chem. Phys.
/// 8, 1159 (2006), DOI 10.1039/B515355G, expressed with Behemoth's negative
/// canonical denominator. The fitted integrals are their Eqs. 2 through 4.
pub(crate) fn evaluate_ri_mp2_energy(
    whitened_active_ov: &Array2<f64>,
    orbital_energies: &[f64],
    spaces: &FrozenCoreOrbitalSpaces,
    denominator_tolerance: f64,
) -> Result<RiEnergyComponents> {
    evaluate_pairs(
        whitened_active_ov,
        orbital_energies,
        spaces,
        denominator_tolerance,
        None,
    )
}

/// Ordered t(ij,ab) and 2t(ij,ab)−t(ij,ba) output slices. Every worker
/// owns both ij and ji, so no other thread writes their virtual rows.
type PairBlocks<'a> = (&'a mut [f64], &'a mut [f64]);

/// Evaluate both spin components of the closed-shell RI pair energy
/// (hartree), optionally leaving the dimensionless amplitudes in the
/// existing derivative arrays. For real orbitals K(ji) = K(ij)^T, so
/// one GEMM gives both occupied orders. The transpose also maps the
/// exchanged term and the denominator. This holds for a noncontiguous
/// frozen window because the indices are local to the active space.
///
/// Collect in triangular order before the scalar reduction. This keeps
/// the result independent of Rayon scheduling and preserves the reported
/// count of *ordered* terms. Each worker needs one v-by-v integral block.
pub(super) fn evaluate_pairs(
    factors: &Array2<f64>,
    eps: &[f64],
    spaces: &FrozenCoreOrbitalSpaces,
    tolerance: f64,
    outputs: Option<PairBlocks<'_>>,
) -> Result<RiEnergyComponents> {
    let occ = spaces.active_occupied();
    let vir = spaces.active_virtual();
    let (o, v) = (occ.len(), vir.len());
    if factors.nrows() != o * v || eps.len() != spaces.total_orbitals() {
        bail!("RI factors or orbital energies do not match the MP2 partition");
    }
    let mut total = RiEnergyComponents {
        opposite_spin: 0.,
        same_spin: 0.,
        smallest_denominator: f64::INFINITY,
        excitation_terms: 0,
    };
    if v == 0 || o == 0 {
        return Ok(total);
    }
    let mut blocks = if let Some((t, h)) = outputs {
        if t.len() != (o * v).pow(2) || h.len() != t.len() {
            bail!("RI-MP2 derivative amplitude lengths do not match the orbital partition");
        }
        t.chunks_exact_mut(v * v)
            .zip(h.chunks_exact_mut(v * v))
            .map(Some)
            .collect::<Vec<_>>()
    } else {
        Vec::new()
    };
    let mut take = |index: usize| blocks.get_mut(index).and_then(Option::take);
    let mut jobs = Vec::with_capacity(o * (o + 1) / 2);
    for i in 0..o {
        for j in 0..=i {
            let ij = take(i * o + j);
            let ji = if j == i { None } else { take(j * o + i) };
            jobs.push((i, j, ij, ji));
        }
    }
    let l = LinAlg::new(Backend::Auto)?;
    let _guard = (jobs.len() > 1).then(crate::numeric::blas_threads::SingleThreadedBlas::acquire);
    let partials = jobs
        .into_par_iter()
        .map(|(i, j, mut ij, mut ji)| -> Result<_> {
            let pair = l.matmul_transpose_right_views(
                factors.slice(s![i * v..(i + 1) * v, ..]),
                factors.slice(s![j * v..(j + 1) * v, ..]),
            );
            let mut os = 0.;
            let mut ss = 0.;
            let mut smallest = f64::INFINITY;
            for (a, &aa) in vir.iter().enumerate() {
                for (b, &bb) in vir.iter().enumerate() {
                    let d = eps[occ[i]] + eps[occ[j]] - eps[aa] - eps[bb];
                    validate_denominator(d.abs(), d, tolerance, occ[i], occ[j], aa, bb)?;
                    smallest = smallest.min(d.abs());
                    let g = pair[(a, b)];
                    let t = g / d;
                    let ex = pair[(b, a)] / d;
                    os += g * t;
                    ss += g * (t - ex);
                    if let Some((amp, bar)) = ij.as_mut() {
                        amp[a * v + b] = t;
                        bar[a * v + b] = 2. * t - ex;
                    }
                    if let Some((amp, bar)) = ji.as_mut() {
                        amp[b * v + a] = t;
                        bar[b * v + a] = 2. * t - ex;
                    }
                }
            }
            let count = if i == j { 1usize } else { 2 };
            Ok((count, os, ss, smallest))
        })
        .collect::<Vec<_>>();
    for block in partials {
        let (count, os, ss, smallest) = block?;
        total.opposite_spin += count as f64 * os;
        total.same_spin += count as f64 * ss;
        total.smallest_denominator = total.smallest_denominator.min(smallest);
        total.excitation_terms += count * v * v;
    }
    Ok(total)
}

#[allow(clippy::too_many_arguments)]
fn validate_denominator(
    magnitude: f64,
    denominator: f64,
    tolerance: f64,
    i: usize,
    j: usize,
    a: usize,
    b: usize,
) -> Result<()> {
    if !magnitude.is_finite() || magnitude < tolerance {
        bail!(
            "RI-MP2 denominator below tolerance for orbitals i={}, j={}, a={}, b={}: {:.6e} Hartree",
            i + 1,
            j + 1,
            a + 1,
            b + 1,
            denominator
        );
    }
    Ok(())
}

/// Check the triangular sweep against every ordered quartet, with
/// a deliberately non-contiguous occupied space. A transpose error
/// in the stored adjoint can be invisible in the scalar energy.
#[test]
fn triangular_pairs_reproduce_ordered_amplitudes() -> Result<()> {
    use crate::correlation::mp2::frozen_core::FrozenCoreSelection;
    let spaces = FrozenCoreOrbitalSpaces::from_selection(
        &FrozenCoreSelection::OccupiedMoIndices(vec![1]),
        4,
        9,
    )?;
    let eps = [-1.6, -1.2, -0.8, -0.4, 0.2, 0.3, 0.6, 0.9, 1.3];
    let b = Array2::from_shape_fn((15, 7), |(i, j)| {
        ((17 * i + 3 * j + i * j + 4) as f64).sin() / 5.
    });
    let mut t = vec![f64::NAN; 225];
    let mut h = t.clone();
    let calc = evaluate_pairs(&b, &eps, &spaces, 1e-10, Some((&mut t, &mut h)))?;
    let energy = evaluate_ri_mp2_energy(&b, &eps, &spaces, 1e-10)?;
    let (mut os, mut ss) = (0., 0.);
    for (i, &oi) in spaces.active_occupied().iter().enumerate() {
        for (j, &oj) in spaces.active_occupied().iter().enumerate() {
            for a in 0..5 {
                for v in 0..5 {
                    let k = |a, v| b.row(5 * i + a).dot(&b.row(5 * j + v));
                    let d = eps[oi] + eps[oj] - eps[4 + a] - eps[4 + v];
                    let index = ((i * 3 + j) * 5 + a) * 5 + v;
                    let g = k(a, v);
                    let ex = k(v, a);
                    assert!((t[index] - g / d).abs() < 2e-15);
                    assert!((h[index] - (2. * g - ex) / d).abs() < 2e-15);
                    os += g * g / d;
                    ss += g * (g - ex) / d;
                }
            }
        }
    }
    for result in [calc, energy] {
        assert_eq!(result.excitation_terms, 225);
        assert!((result.opposite_spin - os).abs() < 2e-14);
        assert!((result.same_spin - ss).abs() < 2e-14);
        assert!((result.smallest_denominator - 1.2).abs() < 1e-14);
    }
    Ok(())
}
