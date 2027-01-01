//! The screened interaction from an open-shell reference.
//!
//! The particle-hole space is the union of the two spin channels rather than
//! one channel counted twice:
//!
//! ```text
//! A[(ia)s, (jb)t] = (eps_a^s - eps_i^s) d_st d_ij d_ab + (i^s a^s | j^t b^t)
//! B[(ia)s, (jb)t] =                                      (i^s a^s | j^t b^t)
//! ```
//!
//! Compare the restricted form, which carries `2 (ia|jb)` over one channel.
//! The factor of two *was* the spin sum; here it is written out, so the two
//! expressions are the same physics and the unrestricted one reduces to the
//! restricted one exactly when the channels coincide.
//!
//! # What the closed-shell limit actually gives
//!
//! Not the restricted spectrum -- a spectrum twice its size. With identical
//! channels the problem block-diagonalises in the combinations
//! `(aa +/- bb)/sqrt(2)`:
//!
//! * the `+` combination has `A = gap + 2 (ia|jb)`, which *is* the restricted
//!   problem, and returns the restricted excitations;
//! * the `-` combination has the coupling cancelling exactly, leaving
//!   `A = gap` and `B = 0`, whose excitations are the bare orbital-energy
//!   differences.
//!
//! So the closed-shell unrestricted spectrum is the restricted one together
//! with the bare gaps. The correlation energy is nevertheless *identical*,
//! because the extra excitations contribute `sum(gap)` to `sum(Om)` and the
//! same `sum(gap)` to `tr A`. That identity is what the tests turn on: it is
//! sensitive to the factor on the coupling, to the spin offsets, and to the
//! diagonal, and it cannot be satisfied by accident.

use anyhow::{bail, ensure, Result};
use ndarray::parallel::prelude::*;
use ndarray::{s, Array2, Axis};

use super::integrals::GwIntegrals;
use super::orbital_window::OrbitalWindow;
use super::screening::{pair_index, solve_direct_rpa, ResponseKernel, Screening, ScreeningOptions};

/// The direct-RPA spectrum of an open-shell reference.
#[derive(Clone, Debug)]
pub struct UnrestrictedScreening {
    /// `Om(m)` ascending, one per particle-hole pair of *either* spin.
    pub excitations: Vec<f64>,
    /// `(X+Y)`, row `m` is a state, column is the composite pair index.
    ///
    /// Columns `0..alpha_pairs` are alpha pairs and the rest are beta, which
    /// is what the excitation density needs in order to know which integral
    /// block each column belongs to.
    pub x_plus_y: Array2<f64>,
    pub correlation_energy: f64,
    /// QuAcK's `nSa`: where the alpha block ends in the column index.
    pub alpha_pairs: usize,
}

impl UnrestrictedScreening {
    /// QuAcK's `nSt`.
    pub fn total_pairs(&self) -> usize {
        self.excitations.len()
    }

    /// QuAcK's `nSb`.
    pub fn beta_pairs(&self) -> usize {
        self.total_pairs() - self.alpha_pairs
    }
}

/// `eps_a - eps_i` for both channels, alpha pairs first.
pub fn unrestricted_particle_hole_energies(
    orbital_energies: &[Vec<f64>; 2],
    windows: &[OrbitalWindow; 2],
) -> Result<Vec<f64>> {
    let mut gaps = Vec::new();
    for spin in 0..2 {
        let energies = &orbital_energies[spin];
        let window = &windows[spin];
        ensure!(
            energies.len() == window.total_orbitals(),
            "spin channel {spin} has {} orbital energies for {} orbitals",
            energies.len(),
            window.total_orbitals()
        );
        for i in window.active_occupied() {
            for a in window.active_virtual() {
                let gap = energies[a] - energies[i];
                if gap <= 0.0 {
                    bail!(
                        "in spin channel {spin}, orbital {a} lies at or below occupied orbital \
                         {i} ({:.6} vs {:.6} Eh), so the particle-hole gap is not positive and \
                         the reference is unstable or unconverged",
                        energies[a],
                        energies[i]
                    );
                }
                gaps.push(gap);
            }
        }
    }
    Ok(gaps)
}

/// Builds the spin-blocked direct-RPA `A` and `B`.
pub fn unrestricted_direct_rpa_matrices(
    integrals: &dyn GwIntegrals,
    orbital_energies: &[Vec<f64>; 2],
    windows: &[OrbitalWindow; 2],
) -> Result<(Array2<f64>, Array2<f64>)> {
    unrestricted_response_matrices(integrals, orbital_energies, windows, ResponseKernel::Direct)
}

/// The open-shell `A` and `B` for either kernel.
///
/// Exchange is same-spin only: `(ij|ab)` and `(ib|ja)` both need all four
/// indices in one channel, so the alpha-beta corners keep the bare ring
/// coupling.
pub fn unrestricted_response_matrices(
    integrals: &dyn GwIntegrals,
    orbital_energies: &[Vec<f64>; 2],
    windows: &[OrbitalWindow; 2],
    kernel: ResponseKernel,
) -> Result<(Array2<f64>, Array2<f64>)> {
    let gaps = unrestricted_particle_hole_energies(orbital_energies, windows)?;
    let alpha_pairs = windows[0].particle_hole_dimension();
    let total = gaps.len();

    let mut a = Array2::<f64>::zeros((total, total));
    let mut b = Array2::<f64>::zeros((total, total));

    // Four spin classes: aaaa, aabb, bbaa, bbbb. The coupling is the same
    // expression in all four; only which orbitals it is expanded in changes,
    // and the integral trait already carries that.
    for bra in 0..2 {
        let bra_offset = bra * alpha_pairs;
        for ket in 0..2 {
            let ket_offset = ket * alpha_pairs;
            let block = integrals.occupied_virtual_pairs(bra, ket)?;
            let exchange = if kernel == ResponseKernel::Exchange && bra == ket {
                Some(integrals.occupied_occupied_virtual_virtual(bra, bra)?)
            } else {
                None
            };
            let (bo, bv) = (
                windows[bra].active_occupied_count(),
                windows[bra].active_virtual_count(),
            );
            let (ko, kv) = (
                windows[ket].active_occupied_count(),
                windows[ket].active_virtual_count(),
            );
            ensure!(
                block.dim() == (bo, bv, ko, kv),
                "the ({bra},{ket}) occupied-virtual block is {:?}, expected {:?}",
                block.dim(),
                (bo, bv, ko, kv)
            );
            // `pair_index` is `i * bv + va`, so this block occupies a
            // contiguous band of rows and columns. Splitting on rows therefore
            // gives thread a disjoint slice and needs no synchronisation.
            let rows = bo * bv;
            let columns = ko * kv;
            let with_exchange = kernel == ResponseKernel::Exchange && bra == ket;
            let exchange = exchange.as_ref();
            let mut a_block =
                a.slice_mut(s![bra_offset..bra_offset + rows, ket_offset..ket_offset + columns]);
            let mut b_block =
                b.slice_mut(s![bra_offset..bra_offset + rows, ket_offset..ket_offset + columns]);
            a_block
                .axis_iter_mut(Axis(0))
                .into_par_iter()
                .zip(b_block.axis_iter_mut(Axis(0)).into_par_iter())
                .enumerate()
                .for_each(|(row, (mut a_row, mut b_row))| {
                    let i = row / bv;
                    let va = row % bv;
                    for j in 0..ko {
                        for vb in 0..kv {
                            let column = j * kv + vb;
                            // One times the integral, not two: the spin sum
                            // is the loop above rather than a prefactor.
                            let coupling = block[(i, va, j, vb)];
                            a_row[column] = coupling;
                            b_row[column] = coupling;
                            if with_exchange {
                                a_row[column] -= exchange
                                    .expect("built when the kernel asks for it")
                                    [(i, j, va, vb)];
                                b_row[column] -= block[(i, vb, j, va)];
                            }
                        }
                    }
                });
        }
    }
    for (pair, gap) in gaps.iter().enumerate() {
        a[(pair, pair)] += gap;
    }
    Ok((a, b))
}

/// Solves the open-shell direct-RPA problem.
pub fn unrestricted_direct_rpa_screening(
    integrals: &dyn GwIntegrals,
    orbital_energies: &[Vec<f64>; 2],
    windows: &[OrbitalWindow; 2],
    options: &ScreeningOptions,
) -> Result<UnrestrictedScreening> {
    let gaps = unrestricted_particle_hole_energies(orbital_energies, windows)?;
    let (a, b) =
        unrestricted_response_matrices(integrals, orbital_energies, windows, options.kernel)?;
    // `A - B` is diagonal only without exchange, which is the whole reason the
    // direct path is cheaper. Ignoring `options.kernel` here silently returned
    // a direct-RPA screening to callers that had asked for RPAx and then
    // labelled the answer as RPAx.
    let Screening {
        excitations,
        x_plus_y,
        correlation_energy,
    } = match options.kernel {
        ResponseKernel::Direct | ResponseKernel::DirectTriplet => {
            solve_direct_rpa(&a, &b, &gaps, options.tamm_dancoff)?
        }
        ResponseKernel::Exchange | ResponseKernel::ExchangeTriplet => {
            let trace: f64 = (0..gaps.len()).map(|ia| a[(ia, ia)]).sum();
            let solution = crate::correlation::gw::response_solver::solve_response(
                &a,
                &b,
                options.tamm_dancoff,
            )?;
            Screening {
                correlation_energy: 0.5
                    * (solution.excitations.iter().sum::<f64>() - trace),
                excitations: solution.excitations,
                x_plus_y: solution.x_plus_y,
            }
        }
    };
    Ok(UnrestrictedScreening {
        excitations,
        x_plus_y,
        correlation_energy,
        alpha_pairs: windows[0].particle_hole_dimension(),
    })
}
