//! The two-electron integral blocks GW consumes.
//!
//! # Why a trait, and why now
//!
//! GW needs exactly two shapes of Coulomb integral, and the plan calls for two
//! backends producing them: exact four-centre first, so the algorithm can be
//! validated against QuAcK digit-for-digit, then RI for production.
//!
//! Written without this abstraction, `screening.rs` and
//! `excitation_density.rs` would each name a concrete integral type, and
//! adding the RI backend later would mean editing every consumer instead of
//! adding one file. The trait exists before its consumers for that reason
//! alone.
//!
//! # The two shapes
//!
//! Both are chemists' notation, `(pq|rs)`.
//!
//! | block | indices | used by |
//! |---|---|---|
//! | `occupied_virtual_pairs` | `(ia\|jb)` | the direct-RPA `A` and `B` matrices |
//! | `orbital_pair_occupied_virtual` | `(pq\|jb)` | the excitation densities `rho(p,q,m)` |
//!
//! The second is the one that makes GW an MO-integral method rather than a
//! matrix-free one: `p` and `q` range over *every* active orbital, not just
//! the occupied-virtual block a response calculation would need.
//!
//! # A notation trap worth stating once
//!
//! QuAcK stores its `ERI` array in **physicists'** notation, `ERI(p,q,r,s) =
//! <pq|rs> = (pr|qs)`. Its source therefore reads `ERI(p,j,q,b)` for the
//! excitation-density block, which is `(pq|jb)` here, and `ERI(i,b,a,j)` for
//! the RPA coupling, which is `(ia|jb)` here. Transcribing either index order
//! directly into a chemists'-notation call selects a different, perfectly
//! finite integral: no crash, no NaN, just quasiparticle energies wrong by
//! electronvolts. Behemoth is chemists' throughout, so the conversion is done
//! once, here, and the tests check it against an independent transform.
//!
//! # Spin
//!
//! The spin arguments select which channel supplies each index *pair*, giving
//! the `aaaa`, `aabb` and `bbbb` classes an unrestricted calculation needs. A
//! restricted calculation passes zero for both.

use anyhow::Result;
use ndarray::Array4;
use std::ops::Range;

/// Supplies the Coulomb integral blocks a GW calculation consumes.
pub trait GwIntegrals: Send + Sync {
    /// Optional direct contraction of the dimensionless response modes
    /// with the interaction, returning rho(p,q,m) in Hartree. The default
    /// delegates to the general, blocked four-index contraction. Providers
    /// may reassociate products, but must keep every transition and pole.
    fn projected_density(
        &self,
        _windows: &super::orbital_windows::GwOrbitalWindows,
        _x_plus_y: &ndarray::Array2<f64>,
        _spin: usize,
    ) -> Result<Option<ndarray::Array3<f64>>> {
        Ok(None)
    }

    /// `(ia|jb)`, both index pairs occupied-virtual, over the active window.
    ///
    /// `bra_spin` supplies `ia`, `ket_spin` supplies `jb`.
    fn occupied_virtual_pairs(&self, bra_spin: usize, ket_spin: usize) -> Result<Array4<f64>>;

    /// `(pq|jb)`: an active orbital pair against an occupied-virtual pair.
    ///
    /// This is QuAcK's `ERI(p,j,q,b)` written in chemists' notation.
    /// `bra_spin` supplies `pq`, `ket_spin` supplies `jb`.
    fn orbital_pair_occupied_virtual(
        &self,
        bra_spin: usize,
        ket_spin: usize,
    ) -> Result<Array4<f64>>;

    /// `(pq|jb)` for a contiguous run of `p` only.
    ///
    /// `rows` indexes the *active* orbital list, so `0` is the first
    /// correlated orbital rather than the first orbital of the reference.
    /// The result has `rows.len()` in its leading dimension; the caller
    /// offsets by `rows.start` when writing it back.
    ///
    /// # Why this is not merely a convenience
    ///
    /// The whole-block call is the largest allocation in a GW calculation,
    /// but not because of the block itself. The four-centre transform holds a
    /// half-transformed intermediate of `n_p * n_q * n_ao_pairs`, which on
    /// propanal/cc-pVDZ is 135 MB against the 42 MB block it produces.
    /// Restricting `p` cuts that intermediate in proportion while leaving each
    /// chunk large enough to stay a single BLAS-3 call, which is exactly what
    /// tiling over AO pairs cannot do.
    fn orbital_pair_occupied_virtual_rows(
        &self,
        bra_spin: usize,
        ket_spin: usize,
        rows: Range<usize>,
    ) -> Result<Array4<f64>>;

    /// `(ij|ab)`: an occupied pair against a virtual pair.
    ///
    /// The exchange integral of a Bethe-Salpeter calculation, and the bare
    /// part of the statically screened interaction `W_ij,ab(0)`. GW itself
    /// never needs this block -- its self-energy contracts `(pq|jb)` instead
    /// -- so it exists for BSE alone.
    ///
    /// Both index pairs come from the *screening* window, because the
    /// particle-hole space of a BSE calculation is the one `W` was built in.
    fn occupied_occupied_virtual_virtual(
        &self,
        bra_spin: usize,
        ket_spin: usize,
    ) -> Result<Array4<f64>>;

    /// Intermediate bytes this backend holds per row of `p`.
    ///
    /// Used to choose a chunk size from the memory budget. It covers the
    /// backend's own scratch, not the returned block, which the caller sizes
    /// itself.
    fn intermediate_bytes_per_orbital_row(&self, bra_spin: usize) -> usize;

    /// A short name for output and diagnostics.
    fn backend_name(&self) -> &'static str;
}
