//! The CCSD amplitude iterations: Jacobi updates accelerated by DIIS.
//!
//! As in QuAcK's `CCSD.f90` driver loop: start from MP2, update, test. The
//! DIIS vector holds `t1` and the symmetric half of `t2` (pairs `ia >= jb`,
//! PyBEST's packing), with off-diagonal elements scaled by `sqrt 2` so its
//! inner products equal those of the full amplitude vector at half the
//! memory. The error vector is the Jacobi step, as in PySCF.

use std::time::Instant;

use anyhow::{ensure, Result};
use ndarray::{Array2, Array4};
use rayon::prelude::*;

use super::energy::{correlation_energy, mp2_amplitudes};
use super::integrals::CcsdIntegrals;
use super::options::CcsdOptions;
use super::residual::update_amplitudes;
use super::tensor_ops::View4;
use super::timings::CcsdTimings;
use crate::solver::diis::Diis;

pub(super) struct AmplitudeSolution {
    pub t1: Array2<f64>,
    pub t2: Array4<f64>,
    pub mp2_energy: f64,
    pub energy: f64,
    pub converged: bool,
    pub amplitude_residual_norm: f64,
    pub iterations: usize,
}

const SQRT_2: f64 = std::f64::consts::SQRT_2;

/// Offset of the packed row `p = (i,a)`: rows hold `q = 0..=p`.
#[inline]
fn row_offset(nov: usize, p: usize) -> usize {
    nov + p * (p + 1) / 2
}

/// `t1` then `t2[i,j,a,b]` for `(i,a) >= (j,b)`, off-diagonals times `sqrt 2`.
fn pack(t1: &Array2<f64>, t2: &Array4<f64>) -> Vec<f64> {
    let (o, v) = t1.dim();
    let nov = o * v;
    let t2 = View4::new(t2);
    let mut packed = vec![0.0; nov + nov * (nov + 1) / 2];
    let (singles, doubles) = packed.split_at_mut(nov);
    singles.copy_from_slice(t1.as_slice().expect("standard layout"));
    // Rows grow linearly; split the triangle into row slices for rayon.
    let mut rows: Vec<&mut [f64]> = Vec::with_capacity(nov);
    let mut rest = doubles;
    for p in 0..nov {
        let (row, tail) = rest.split_at_mut(p + 1);
        rows.push(row);
        rest = tail;
    }
    rows.into_par_iter().enumerate().for_each(|(p, row)| {
        let (i, a) = (p / v, p % v);
        for (q, slot) in row.iter_mut().enumerate() {
            let value = t2.at(i, q / v, a, q % v);
            *slot = if q == p { value } else { SQRT_2 * value };
        }
    });
    packed
}

fn unpack(packed: &[f64], o: usize, v: usize) -> (Array2<f64>, Array4<f64>) {
    let nov = o * v;
    let t1 = Array2::from_shape_vec((o, v), packed[..nov].to_vec()).expect("t1 shape");
    let mut t2 = Array4::<f64>::zeros((o, o, v, v));
    // Line (i, j, a) of t2 reads packed row p = (i,a) for q <= p, else row q.
    t2.as_slice_mut()
        .expect("standard layout")
        .par_chunks_mut(v)
        .enumerate()
        .for_each(|(line_index, line)| {
            let (i, j, a) = (line_index / (o * v), (line_index / v) % o, line_index % v);
            let p = i * v + a;
            for (b, slot) in line.iter_mut().enumerate() {
                let q = j * v + b;
                let value = if q <= p {
                    packed[row_offset(nov, p) + q]
                } else {
                    packed[row_offset(nov, q) + p]
                };
                *slot = if q == p { value } else { value / SQRT_2 };
            }
        });
    (t1, t2)
}

/// Solve the active CCSD amplitudes and return energies in Eh. For a state
/// T, the Jacobi map J(T) gives the preconditioned equation residual
/// J(T) − T = Ω(T)/D. Its dimensionless 2-norm includes both members of
/// every (ia,jb) pair. A small input step and small energy change only
/// nominate a candidate. Rebuild Ω at the actual outgoing amplitudes before
/// reporting convergence, including the last allowed iteration. On failure
/// reuse that same Jacobi update in the next iteration.
pub(super) fn solve_amplitudes(
    ints: &CcsdIntegrals,
    options: &CcsdOptions,
    timings: &mut CcsdTimings,
) -> Result<AmplitudeSolution> {
    let (o, v) = (ints.nocc, ints.nvir);
    let mp2_clock = Instant::now();
    super::check_amplitude_denominators([&ints.e_occ; 2], [&ints.e_vir; 2])?;
    let (mut t1, mut t2) = mp2_amplitudes(ints);
    let mp2_energy = correlation_energy(ints, &t1, &t2);
    ensure!(mp2_energy.is_finite(), "non-finite CCSD MP2 starting energy");
    timings.mp2 = mp2_clock.elapsed().as_secs_f64();
    let mut energy = mp2_energy;
    let mut diis = (options.diis_depth > 0).then(|| Diis::new(options.diis_depth));
    if options.verbosity > 0 {
        println!();
        println!("  {:>4}  {:>18}  {:>12}  {:>12}  {:>9}", "iter", "E_corr / Eh", "dE", "||Ω/D||₂", "time/s");
    }
    let mut iterations = 0;
    let mut change = 0.0;
    let mut candidate = false;
    let mut start = Instant::now();
    let (converged, amplitude_residual_norm) = loop {
        let (t1_new, t2_new) = update_amplitudes(ints, &t1, &t2, timings);
        let clock = Instant::now();
        let packed_new = pack(&t1_new, &t2_new);
        // Repack the tensors used in the equations. DIIS unpacking divides
        // off-diagonals by √2 and may round the last bit.
        let packed = pack(&t1, &t2);
        let error: Vec<f64> = packed_new.par_iter().zip(&packed).map(|(new, old)| new - old).collect();
        drop(packed);
        let norm = error.par_iter().map(|e| e * e).sum::<f64>().sqrt();
        ensure!(norm.is_finite(), "non-finite CCSD residual at iteration {iterations}");
        timings.diis += clock.elapsed().as_secs_f64();
        if options.verbosity > 0 {
            let de = if iterations == 0 { "(MP2)".to_owned() } else { format!("{change:.3e}") };
            println!(
                "  {iterations:>4}  {energy:>18.12}  {de:>12}  {norm:>12.3e}  {:>9.3}",
                start.elapsed().as_secs_f64()
            );
        }
        let verified = candidate && norm < options.amplitude_threshold;
        if verified || iterations == options.max_iterations {
            break (verified, norm);
        }

        iterations += 1;
        start = Instant::now();
        if let Some(diis) = &mut diis {
            diis.push(packed_new.clone(), error);
            let mixed = (diis.len() >= 2).then(|| diis.extrapolate()).flatten().unwrap_or(packed_new);
            ensure!(mixed.iter().all(|x| x.is_finite()), "non-finite CCSD amplitudes in iteration {iterations}");
            (t1, t2) = unpack(&mixed, o, v);
        } else {
            (t1, t2) = (t1_new, t2_new);
        }
        let new_energy = correlation_energy(ints, &t1, &t2);
        change = new_energy - energy;
        ensure!(
            new_energy.is_finite() && change.is_finite(),
            "non-finite CCSD energy or change in iteration {iterations}"
        );
        energy = new_energy;
        timings.diis += start.elapsed().as_secs_f64();
        candidate = change.abs() < options.energy_threshold && norm < options.amplitude_threshold;
    };
    timings.iterations += iterations;
    Ok(AmplitudeSolution { t1, t2, mp2_energy, energy, converged, amplitude_residual_norm, iterations })
}
