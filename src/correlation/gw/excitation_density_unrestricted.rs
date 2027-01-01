//! Excitation densities for an open-shell reference.
//!
//! ```text
//! rho^s(p,q,m) = sum_t sum_{(jb) in t} (p^s q^s | j^t b^t) (X+Y)_{m,(jb)t}
//! ```
//!
//! One density per spin, each spanning *all* `nSt` excitations. The spin of
//! the orbital pair `(p,q)` and the spin of the particle-hole pair `(j,b)` are
//! independent: an alpha orbital couples to a beta excitation through the
//! Coulomb interaction just as it does to an alpha one, which is exactly the
//! `aabb` integral class.
//!
//! # The contraction
//!
//! For each `(s,t)` the sum is one matrix product, as in the restricted case,
//! but only over the columns of `(X+Y)` belonging to spin `t`. The results
//! accumulate: `rho^s` receives a contribution from every `t`, so nothing can
//! be skipped when one channel happens to be empty of active pairs.

use anyhow::{ensure, Result};
use ndarray::linalg::general_mat_mul;
use ndarray::parallel::prelude::*;
use ndarray::{s, Array2, Array3, Axis};

use super::integrals::GwIntegrals;
use super::excitation_density::CHUNK_TARGET_BYTES;
use super::orbital_window::OrbitalWindow;
use super::orbital_windows::GwOrbitalWindows;
use crate::numeric::memory::array_bytes;

/// Builds `rho^alpha` and `rho^beta`.
///
/// `alpha_pairs` is where the alpha block ends in the column index of
/// `x_plus_y`, as reported by
/// [`super::screening_unrestricted::UnrestrictedScreening`].
pub fn unrestricted_excitation_density(
    integrals: &dyn GwIntegrals,
    windows: &[OrbitalWindow; 2],
    x_plus_y: &Array2<f64>,
    alpha_pairs: usize,
) -> Result<[Array3<f64>; 2]> {
    let split = [
        GwOrbitalWindows::shared(windows[0]),
        GwOrbitalWindows::shared(windows[1]),
    ];
    unrestricted_excitation_density_split(integrals, &split, x_plus_y, alpha_pairs)
}

/// `rho^s(p,q,m)` with `p, q` from each spin's `G` window and the transition
/// index from the `W` windows.
///
/// # Two accumulations, not four arrays
///
/// Each spin's density takes a contribution from *both* spin blocks of the
/// transition vectors, and the straightforward spelling --
/// `densities[spin] = &densities[spin] + &shaped` -- holds the running total,
/// the freshly contracted block, its reshape and the sum simultaneously. The
/// `beta` argument of a `gemm` does the same accumulation in place: zero for
/// the first spin block, one for the second.
pub fn unrestricted_excitation_density_split(
    integrals: &dyn GwIntegrals,
    windows: &[GwOrbitalWindows; 2],
    x_plus_y: &Array2<f64>,
    alpha_pairs: usize,
) -> Result<[Array3<f64>; 2]> {
    let total_pairs = windows[0].screening().particle_hole_dimension()
        + windows[1].screening().particle_hole_dimension();
    ensure!(
        x_plus_y.ncols() == total_pairs,
        "the transition vectors span {} pairs but the two W windows have {total_pairs}",
        x_plus_y.ncols()
    );
    ensure!(
        alpha_pairs == windows[0].screening().particle_hole_dimension(),
        "the alpha block is said to end at {alpha_pairs} but the alpha W window has {} pairs",
        windows[0].screening().particle_hole_dimension()
    );
    let states = x_plus_y.nrows();

    let mut densities = [
        Array3::<f64>::zeros((
            windows[0].green().active_orbital_count(),
            windows[0].green().active_orbital_count(),
            states,
        )),
        Array3::<f64>::zeros((
            windows[1].green().active_orbital_count(),
            windows[1].green().active_orbital_count(),
            states,
        )),
    ];

    for spin in 0..2 {
        let orbitals = windows[spin].green().active_orbital_count();
        let rows_per_chunk = unrestricted_rows_per_chunk(integrals, windows, spin);

        for other in 0..2 {
            let offset = other * alpha_pairs;
            let pairs = windows[other].screening().particle_hole_dimension();
            let transitions = x_plus_y.slice(s![.., offset..offset + pairs]);
            let transposed = transitions.t();
            // The alpha block initialises the total, the beta block adds to it.
            let beta = if other == 0 { 0.0 } else { 1.0 };

            // Each chunk owns a disjoint band of `p` rows, so they run in
            // parallel with no synchronisation. Both halves of a chunk's work
            // -- the orbital-pair transform and the matrix product it feeds --
            // then happen on the same thread, which is the point: the
            // transform was the serial region, not the product.
            let chunk = rows_per_chunk.max(1);
            densities[spin]
                .axis_chunks_iter_mut(Axis(0), chunk)
                .into_par_iter()
                .enumerate()
                .try_for_each(|(index, mut target)| -> Result<()> {
                    let start = index * chunk;
                    let end = (start + chunk).min(orbitals);
                    let rows = end - start;
                    let block =
                        integrals.orbital_pair_occupied_virtual_rows(spin, other, start..end)?;
                    ensure!(
                        block.dim()
                            == (
                                rows,
                                orbitals,
                                windows[other].screening().active_occupied_count(),
                                windows[other].screening().active_virtual_count()
                            ),
                        "the ({spin},{other}) orbital-pair block for rows {start}..{end} is {:?}",
                        block.dim()
                    );
                    // `(p,q)` flattened into rows, `(j,b)` of this spin into columns.
                    let flattened = block.into_shape((rows * orbitals, pairs))?;
                    let mut target = target.view_mut().into_shape((rows * orbitals, states))?;
                    general_mat_mul(1.0, &flattened, &transposed, beta, &mut target);
                    Ok(())
                })?;
        }
    }
    Ok(densities)
}

/// The `p` chunk for one spin, on the same baked-in working set as the
/// restricted path.
fn unrestricted_rows_per_chunk(
    integrals: &dyn GwIntegrals,
    windows: &[GwOrbitalWindows; 2],
    spin: usize,
) -> usize {
    let orbitals = windows[spin].green().active_orbital_count();
    let widest = windows[0]
        .screening()
        .particle_hole_dimension()
        .max(windows[1].screening().particle_hole_dimension());
    let per_row = integrals
        .intermediate_bytes_per_orbital_row(spin)
        .saturating_add(
            array_bytes::<f64>(orbitals.saturating_mul(widest)).unwrap_or(usize::MAX),
        );
    if per_row == 0 {
        return orbitals.max(1);
    }
    (CHUNK_TARGET_BYTES / per_row).clamp(1, orbitals.max(1))
}

/// `rho^s(i,a,m)` over occupied-virtual pairs only, per spin.
///
/// The open-shell counterpart of
/// [`super::excitation_density::occupied_virtual_excitation_density`], and it
/// exists for the same reason: the Galitskii--Migdal energy reads only this
/// block, while the full `rho^s(p,q,m)` is quadratic in the orbital count.
///
/// The transition vectors still span both spin channels, so each spin's
/// density receives a contribution from every `nSt` column even though its
/// own index range is `n_occ^s n_virt^s`.
pub fn unrestricted_occupied_virtual_excitation_density(
    integrals: &dyn GwIntegrals,
    windows: &[OrbitalWindow; 2],
    x_plus_y: &Array2<f64>,
    alpha_pairs: usize,
) -> Result<[Array3<f64>; 2]> {
    let total_pairs = windows[0].particle_hole_dimension() + windows[1].particle_hole_dimension();
    ensure!(
        x_plus_y.ncols() == total_pairs,
        "the transition vectors span {} pairs but the two windows have {total_pairs}",
        x_plus_y.ncols()
    );
    let states = x_plus_y.nrows();

    let mut densities = [
        Array3::<f64>::zeros((
            windows[0].active_occupied_count(),
            windows[0].active_virtual_count(),
            states,
        )),
        Array3::<f64>::zeros((
            windows[1].active_occupied_count(),
            windows[1].active_virtual_count(),
            states,
        )),
    ];

    for spin in 0..2 {
        let occupied = windows[spin].active_occupied_count();
        let virtuals = windows[spin].active_virtual_count();
        let own_pairs = windows[spin].particle_hole_dimension();
        for other in 0..2 {
            let offset = other * alpha_pairs;
            let pairs = windows[other].particle_hole_dimension();
            let block = integrals.occupied_virtual_pairs(spin, other)?;
            ensure!(
                block.dim()
                    == (
                        occupied,
                        virtuals,
                        windows[other].active_occupied_count(),
                        windows[other].active_virtual_count()
                    ),
                "the ({spin},{other}) occupied-virtual block is {:?}",
                block.dim()
            );
            let flattened = block.into_shape((own_pairs, pairs))?;
            let transitions = x_plus_y.slice(s![.., offset..offset + pairs]);
            let contribution = flattened.dot(&transitions.t());
            let shaped = contribution.into_shape((occupied, virtuals, states))?;
            densities[spin] = &densities[spin] + &shaped;
        }
    }
    Ok(densities)
}
