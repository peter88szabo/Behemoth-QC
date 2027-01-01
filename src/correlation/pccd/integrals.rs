//! The two-electron integrals a pCCD amplitude calculation consumes.
//!
//! # Why this is a trait, and why it is so small
//!
//! The pair ansatz excites a doubly occupied spatial orbital to a doubly
//! occupied spatial orbital, so every two-electron integral reaching the
//! amplitude equations is **diagonal in both pair indices**. Five arrays,
//! `O(N^2)` numbers in total, replace the `O(N^4)` MO tensor a conventional
//! coupled-cluster method needs. That is what makes pCCD cheaper than MP2.
//!
//! Writing the trait before the consumers is what keeps the later RI backend a
//! single new file rather than an edit to every caller -- the same argument
//! that made `GwIntegrals` pay for itself. Under density fitting the diagonal
//! slices need only the diagonal three-index vectors `B^P_pp`, so the RI
//! implementation is cheaper still.
//!
//! The slices are named and indexed in **physicist notation**, `<pq|rs>`,
//! matching QuAcK, whose `ERI` is physicist -- settled by its Fock build,
//! `H(mu,nu) += P(la,si) ERI(mu,la,nu,si)`. Behemoth's block transforms return
//! **chemists'** integrals, and `slice_assembly` does the `<pq|rs> = (pr|qs)`
//! remapping in one place.

use anyhow::Result;
use ndarray::Array2;

/// The five diagonal-pair integral slices, over the active orbital window.
///
/// Occupied indices `i, j` and virtual indices `a, b` are **active** indices,
/// counted from the first correlated orbital, not absolute MO indices.
#[derive(Clone, Debug)]
pub struct PccdSlices {
    /// `<ii|jj> = (ij|ij)`, shape `(O, O)`. The occupied pair-hopping integral.
    pub oooo: Array2<f64>,
    /// `<ii|aa> = (ia|ia)`, shape `(O, V)`.
    ///
    /// The pair-excitation coupling `<Phi_0|H|Phi_ii^aa>`, and the array the
    /// correlation energy contracts with the amplitudes.
    pub oovv: Array2<f64>,
    /// `<ia|ia> = (ii|aa)`, shape `(O, V)`. The Coulomb integral `J_ia`.
    pub ovov: Array2<f64>,
    /// `<ia|ai> = (ia|ai)`, shape `(O, V)`. The exchange integral `K_ia`.
    ///
    /// For real orbitals this equals [`Self::oovv`], since `(ia|ai)` and
    /// `(ia|ia)` differ only by swapping the two factors of the second charge
    /// distribution. It is kept as a separate array anyway: the residual is
    /// transcribed literally from QuAcK so that the cross-code comparison tests
    /// the transcription rather than a simplification made on the way in. See
    /// [`PccdSlices::pair_symmetry_error`].
    ///
    /// `2 * ovov - ovvo` is therefore `2 J_ia - K_ia`, the standard
    /// closed-shell combination.
    pub ovvo: Array2<f64>,
    /// `<aa|bb> = (ab|ab)`, shape `(V, V)`. The virtual pair-hopping integral.
    pub vvvv: Array2<f64>,
}

impl PccdSlices {
    /// Active occupied count.
    pub fn occupied(&self) -> usize {
        self.oovv.nrows()
    }

    /// Active virtual count.
    pub fn virtual_orbitals(&self) -> usize {
        self.oovv.ncols()
    }

    /// Largest absolute difference between `<ii|aa>` and `<ia|ai>`.
    ///
    /// In chemists' terms `(ia|ia)` against `(ia|ai)`, which are the same
    /// integral for real orbitals. A nonzero value means the integral source is
    /// not delivering the convention this module assumes, which would silently
    /// corrupt every amplitude. Checked by the driver rather than assumed.
    pub fn pair_symmetry_error(&self) -> f64 {
        self.oovv
            .iter()
            .zip(self.ovvo.iter())
            .map(|(direct, exchange)| (direct - exchange).abs())
            .fold(0.0f64, f64::max)
    }
}

/// A source of the integrals pCCD needs over the active window.
pub trait PccdIntegrals {
    /// The one- and two-electron objects the amplitude equations consume.
    fn integral_set(&self) -> Result<super::integral_set::PccdIntegralSet>;

    /// The two three-index tensors the orbital gradient contracts. Stage 3
    /// only, and `O(N^3)` where everything else is `O(N^2)`, so it is a
    /// separate call rather than part of the set.
    fn gradient_integrals(&self) -> Result<super::integral_assembly::PccdGradientIntegrals>;
}
