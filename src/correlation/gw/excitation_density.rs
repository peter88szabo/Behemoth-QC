//! Excitation densities: the link between the screening and the self-energy.
//!
//! ```text
//! rho(p,q,m) = sum_jb (pq|jb) (X+Y)_{m,jb}
//! ```
//!
//! Each `rho(p,q,m)` is the amplitude with which the neutral excitation `m` of
//! the RPA problem couples the orbital pair `(p,q)`. The self-energy is then a
//! sum of `rho^2` over poles, so this object -- not the integrals and not the
//! spectrum -- is what GW actually consumes.
//!
//! # Shape, and why GW is expensive
//!
//! `(n_active, n_active, nS)`. The RPA itself needed only `nS = nO nV` pairs;
//! `rho` needs a full orbital pair on top of them. For a molecule with ten
//! times as many orbitals as occupied ones that is two orders of magnitude
//! more memory than the response calculation it came from, which is the whole
//! reason Stage 2's contour deformation exists.
//!
//! # One matrix multiplication
//!
//! Flattening `(p,q)` into a single row index turns the contraction into a
//! single `(n^2, nS) x (nS, nS)` product, which QuAcK also does. Written as
//! nested loops it is the same arithmetic at a fraction of the speed: this is
//! the one place in Stage 1 where the naive form is genuinely unaffordable.

use anyhow::{anyhow, ensure, Result};
use ndarray::linalg::general_mat_mul;
use ndarray::parallel::prelude::*;
use ndarray::{s, Array2, Array3, Axis};

use super::integrals::GwIntegrals;
use crate::numeric::memory::array_bytes;
use super::orbital_window::OrbitalWindow;
use super::orbital_windows::GwOrbitalWindows;

/// Builds `rho(p,q,m)` for one spin channel.
///
/// `x_plus_y` is row-major in the state, matching [`super::screening::Screening`].
pub fn excitation_density(
    integrals: &dyn GwIntegrals,
    window: &OrbitalWindow,
    x_plus_y: &Array2<f64>,
    spin: usize,
) -> Result<Array3<f64>> {
    excitation_density_split(
        integrals,
        &GwOrbitalWindows::shared(*window),
        x_plus_y,
        spin,
    )
}

/// `rho(p,q,m)` with `p, q` from the `G` window and `m` from the `W` window.
///
/// `p` and `q` index the Green's function's orbitals -- the ones that receive
/// a quasiparticle energy -- while `m` counts the excitations of the screening.
/// Truncating them separately is what [`GwOrbitalWindows`] exists for, and
/// `rho` is where the difference shows: it is quadratic in `G` and linear in
/// `W`.
pub fn excitation_density_split(
    integrals: &dyn GwIntegrals,
    windows: &GwOrbitalWindows,
    x_plus_y: &Array2<f64>,
    spin: usize,
) -> Result<Array3<f64>> {
    let pairs = windows.screening().particle_hole_dimension();
    ensure!(
        x_plus_y.ncols() == pairs,
        "the transition vectors span {} particle-hole pairs but the W window has {pairs}",
        x_plus_y.ncols()
    );
    if let Some(density) = integrals.projected_density(windows, x_plus_y, spin)? {
        return Ok(density);
    }
    excitation_density_in_chunks(
        integrals,
        windows,
        x_plus_y,
        spin,
        rows_per_chunk(integrals, windows, spin),
    )
}

/// [`excitation_density`] with the `p` chunk size named explicitly.
///
/// The whole point of the chunk is that it never changes the answer, only the
/// high-water mark, so the tests drive this entry point across every chunk
/// size and compare against the unblocked result.
pub fn excitation_density_in_chunks(
    integrals: &dyn GwIntegrals,
    windows: &GwOrbitalWindows,
    x_plus_y: &Array2<f64>,
    spin: usize,
    rows_per_chunk: usize,
) -> Result<Array3<f64>> {
    let orbitals = windows.green().active_orbital_count();
    let occupied = windows.screening().active_occupied_count();
    let virtuals = windows.screening().active_virtual_count();
    let pairs = windows.screening().particle_hole_dimension();

    ensure!(
        x_plus_y.ncols() == pairs,
        "the transition vectors span {} particle-hole pairs but the W window has {pairs}",
        x_plus_y.ncols()
    );
    ensure!(
        rows_per_chunk > 0,
        "the excitation-density chunk must cover at least one orbital row"
    );
    let states = x_plus_y.nrows();

    let mut density = Array3::<f64>::zeros((orbitals, orbitals, states));
    let transposed = x_plus_y.t();

    // Each chunk owns a disjoint band of `p` rows, so they run in parallel
    // with no synchronisation -- and the orbital-pair transform, which is the
    // expensive half, goes with them.
    density
        .axis_chunks_iter_mut(Axis(0), rows_per_chunk)
        .into_par_iter()
        .enumerate()
        .try_for_each(|(index, mut target)| -> Result<()> {
        let start = index * rows_per_chunk;
        let end = (start + rows_per_chunk).min(orbitals);
        let rows = end - start;
        let block = integrals.orbital_pair_occupied_virtual_rows(spin, spin, start..end)?;
        ensure!(
            block.dim() == (rows, orbitals, occupied, virtuals),
            "the (pq|jb) rows {start}..{end} came back as {:?}, expected {:?}",
            block.dim(),
            (rows, orbitals, occupied, virtuals)
        );

        // Flattening `(p,q)` into one row index and `(j,b)` into one column
        // index turns the contraction into a single product. The column
        // flattening is free: the block is already stored with `b` fastest,
        // which is exactly the composite order `pair_index` defines, so no
        // permutation is needed between the screening's transition vectors
        // and this block.
        let flattened = block.into_shape((rows * orbitals, pairs))?;
        // Writing the product straight into `rho` rather than taking
        // `flattened.dot(..)` and assigning: `dot` allocates the whole result
        // first, which at one chunk is a third copy of an array already twice
        // present, and was worth 40 MB on propanal/cc-pVDZ.
        let mut target = target.view_mut().into_shape((rows * orbitals, states))?;
        general_mat_mul(1.0, &flattened, &transposed, 0.0, &mut target);
        Ok(())
    })?;

    Ok(density)
}

/// Working set one chunk of `p` aims for.
///
/// Baked in deliberately: this is an arithmetic-efficiency constant, not a
/// user setting. Each chunk's contraction is `(rows * n_orb) x nS x n_states`,
/// so once the leading dimension is a few hundred the call is firmly BLAS-3
/// and a larger chunk buys nothing but resident memory. Thirty-two megabytes
/// clears that threshold for any system large enough to care.
pub(super) const CHUNK_TARGET_BYTES: usize = 32 * 1024 * 1024;

/// How many rows of `p` to transform at once.
///
/// # Why this takes no memory budget
///
/// The chunk holds a fixed working set whatever the molecule: a larger system
/// gets more chunks, not bigger ones, so the transform's scratch is O(1) in
/// memory at any size and there is nothing for a user to tune. An earlier
/// version sized the chunk from `max_memory`, which meant a generous ceiling
/// made the calculation hold more memory for no gain -- 268 MB at the 1024 MB
/// default against 130 MB at 64 MB, at identical speed. A ceiling must not
/// change what a calculation does.
///
/// What this does *not* bound is `rho` itself, which is retained in full
/// because the self-energy reads every orbital `p`, and which grows as
/// `n_orb^2 * nS`. That array, not the transform, is what limits a large
/// calculation.
fn rows_per_chunk(integrals: &dyn GwIntegrals, windows: &GwOrbitalWindows, spin: usize) -> usize {
    let orbitals = windows.green().active_orbital_count();
    let per_row = integrals
        .intermediate_bytes_per_orbital_row(spin)
        .saturating_add(
            array_bytes::<f64>(
                orbitals.saturating_mul(windows.screening().particle_hole_dimension()),
            )
            .unwrap_or(usize::MAX),
        );
    if per_row == 0 {
        return orbitals.max(1);
    }
    (CHUNK_TARGET_BYTES / per_row).clamp(1, orbitals.max(1))
}


/// `rho(i,a,m)` over occupied-virtual pairs only.
///
/// ```text
/// rho(i,a,m) = sum_jb (ia|jb) (X+Y)_{m,jb}
/// ```
///
/// # Why this exists alongside the full version
///
/// The Galitskii--Migdal correlation energy sums `rho(a,i,m)^2` over one
/// occupied and one virtual index and nothing else. Building the full
/// `rho(p,q,m)` for it wastes a factor of `(n/n_occ)(n/n_virt)` in both the
/// integral transform and the stored result -- on propanal/cc-pVDZ that is
/// 42 MB against 6.7 MB, twice over, because the `(pq|jb)` block is the same
/// size as the density it produces.
///
/// The block needed here is `(ia|jb)`, which the direct-RPA screening has
/// already been given, so this shares an integral transform with it rather
/// than adding one.
///
/// The self-energy still needs the full version: `Sig_c(p, w)` runs `p` over
/// every orbital, not just the occupied-virtual block.
pub fn occupied_virtual_excitation_density(
    integrals: &dyn GwIntegrals,
    window: &OrbitalWindow,
    x_plus_y: &Array2<f64>,
    spin: usize,
) -> Result<Array3<f64>> {
    let occupied = window.active_occupied_count();
    let virtuals = window.active_virtual_count();
    let pairs = window.particle_hole_dimension();
    ensure!(
        x_plus_y.ncols() == pairs,
        "the transition vectors span {} particle-hole pairs but this window has {pairs}",
        x_plus_y.ncols()
    );
    let states = x_plus_y.nrows();

    let block = integrals.occupied_virtual_pairs(spin, spin)?;
    ensure!(
        block.dim() == (occupied, virtuals, occupied, virtuals),
        "the (ia|jb) block came back as {:?}, expected {:?}",
        block.dim(),
        (occupied, virtuals, occupied, virtuals)
    );

    let flattened = block.into_shape((pairs, pairs))?;
    let density = flattened.dot(&x_plus_y.t());
    Ok(density.into_shape((occupied, virtuals, states))?)
}
