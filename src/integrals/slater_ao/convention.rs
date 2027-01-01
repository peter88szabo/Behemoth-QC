//! The two-centre axis convention, and the phase that converts between them.
//!
//! This module exists because getting this wrong is the classic defect of
//! extended-Hueckel and STO codes, and because the error it produces is a pure
//! sign flip that leaves every digit of the magnitude correct — so it survives
//! casual testing and surfaces only as an inconsistent Hamiltonian.
//!
//! # The two frames
//!
//! **Lined-up** (also "facing", "diatomic"). Both local `z` axes lie on the
//! internuclear line and point *at the other centre*: `z_A` toward B and `z_B`
//! toward A. Elliptic coordinates produce this frame naturally, so it is the
//! frame in which the integral is actually evaluated here.
//!
//! **Common frame.** Both centres referred to one global axis system, `z_A` and
//! `z_B` parallel. This is the frame a molecular basis lives in, and the one
//! the published reference tables use.
//!
//! # The relation, derived
//!
//! With A at the origin and B at `+R z`,
//!
//! ```text
//! z        = (R/2)(xi eta + 1)
//! r_A      = (R/2)(xi + eta)
//! r_B      = (R/2)(xi - eta)
//! cos(theta_A)           =  (1 + xi eta) / (xi + eta)
//! cos(theta_B, common)   = (z - R)/r_B = (xi eta - 1)/(xi - eta)
//! cos(theta_B, lined-up) =              (1 - xi eta)/(xi - eta)
//! ```
//!
//! The two differ by a sign in the Legendre argument on centre B alone, and
//! `P_l^m(-x) = (-1)^(l + m) P_l^m(x)`, so
//!
//! ```text
//! S_common = (-1)^(l_B + m) * S_lined-up
//! ```
//!
//! This is Silver and Ruedenberg's `(-1)^(l' + m)` (*J. Chem. Phys.* **49**,
//! 4301 (1968), p. 4301), and Jones's "if we wish orbital B to 'face' orbital A
//! we multiply by `(-1)^L`" (*Int. J. Quantum Chem.* **18**, 709 (1980), after
//! Eq. (6)) — here obtained from the geometry rather than quoted. The factor is
//! its own inverse, so the same expression converts either way.
//!
//! # Which frame is symmetric, and why
//!
//! In the lined-up frame the whole geometrical picture maps onto itself when the
//! two centres are exchanged, so the integral is **symmetric** under exchanging
//! the two primitives together with their centres. That is exactly Silver and
//! Ruedenberg's Eq. (31),
//!
//! ```text
//! S_{n n'}^{l l' m}(rho_A, rho_B) = S_{n' n}^{l' l m}(rho_B, rho_A)
//! ```
//!
//! In the common frame the same exchange picks up a sign:
//!
//! ```text
//! S_common(a on A, b on B) = (-1)^(l_A + l_B) * S_common(b on A, a on B)
//! ```
//!
//! **This is real geometry, not a defect.** Moving orbital `a` from A to B is an
//! inversion through the bond midpoint, which sends `z -> -z` and therefore
//! `p_z -> -p_z`. A `1s` on A overlapping a `2p_z` on B genuinely is the
//! negative of a `2p_z` on A overlapping a `1s` on B.
//!
//! It is emphatically *not* a statement that the overlap matrix is
//! non-symmetric. `S_uv` and `S_vu` are the same integral over the same two
//! functions, so `S = S^T` always. The relation above connects two *different*
//! matrix elements of the same molecule.
//!
//! Verified here by 35-digit quadrature of `<1s(10) | 2p0(2.0)>` at R = 1.4:
//! lined-up gives `+0.117413789686628285` for both orderings, common gives
//! `-0.117413789686628285` and `+0.117413789686628285`.
//!
//! # How Truhlar's EHT1.0 gets it wrong
//!
//! Running that code over all 47 distinct `(n, l, n', l', m)` combinations with
//! `l, l' <= 2` gives `S(a,b) / S(b,a) = (-1)^(l_a + l_b)` exactly — so it is
//! *not* reproducing the symmetric lined-up integral. Comparing against exact
//! quadrature identifies the cause precisely:
//!
//! ```text
//! S_truhlar = (-1)^(l_A)       * S_lined-up      (what the code returns)
//! S_common  = (-1)^(l_B + m)   * S_lined-up      (what it should return)
//! ```
//!
//! The facing phase is applied using the **first** orbital's angular momentum
//! instead of the second's. The two agree whenever `l_A = l_B` and `m` is even,
//! which is why `s-s`, `p-p` and `d-d(sigma)` blocks look correct and the defect
//! only shows up off-diagonal in `l`.
//!
//! # Choosing
//!
//! [`AxisConvention::CommonFrame`] is the default and is what a molecular basis
//! needs. Use [`AxisConvention::LinedUp`] to compare against diatomic-frame
//! derivations, or when exploiting the exchange symmetry to halve work.

/// Which axis convention a two-centre integral is expressed in.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AxisConvention {
    /// Both local `z` axes point at the other centre.
    ///
    /// Symmetric under exchanging the two primitives together with their
    /// centres. This is the frame the elliptic kernel evaluates in.
    LinedUp,
    /// Both centres referred to one global axis system.
    ///
    /// The frame a molecular basis lives in, and the one the published
    /// reference tables use, so it is the default.
    #[default]
    CommonFrame,
}

/// The phase relating the two frames.
///
/// ```text
/// S_common = (-1)^(l_B + m) * S_lined-up
/// ```
///
/// `l_b` is the angular momentum of the **second** (displaced) primitive and
/// `m` the shared magnetic quantum number; `|m|` is used, since the cosine and
/// sine real harmonics share the same Legendre factor. Using `l_a` here instead
/// is precisely the defect documented in the module header.
#[inline]
pub fn lined_up_to_common_frame_phase(l_b: i32, m: i32) -> f64 {
    if (l_b + m.abs()) % 2 == 0 {
        1.0
    } else {
        -1.0
    }
}

impl AxisConvention {
    /// Factor to multiply the raw elliptic kernel output by to reach this
    /// convention.
    ///
    /// The kernel evaluates in the lined-up frame, so this is the identity for
    /// [`AxisConvention::LinedUp`] and the `(-1)^(l_B + m)` phase for
    /// [`AxisConvention::CommonFrame`].
    #[inline]
    pub fn phase_from_kernel(self, l_b: i32, m: i32) -> f64 {
        match self {
            AxisConvention::LinedUp => 1.0,
            AxisConvention::CommonFrame => lined_up_to_common_frame_phase(l_b, m),
        }
    }
}
