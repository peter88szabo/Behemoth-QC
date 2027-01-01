// integrals/obara_saika.rs
//! Two-electron repulsion integrals by the **Obara–Saika** scheme, in the
//! Head-Gordon–Pople arrangement: vertical recurrences → contraction →
//! horizontal recurrence.
//!
//! This is an alternative to the McMurchie-Davidson kernel in
//! `eri_mcmurchie`. The general OS layer provides differential tests against
//! that independent implementation.
//!
//! Why Obara–Saika here
//! --------------------
//! MD expands the overlap distributions in Hermite Gaussians and recurses on the
//! Hermite indices (t,u,v), which have fixed array strides. OS recurses directly
//! on the **Cartesian** indices of the four functions, so "raise one Cartesian
//! index" is the fundamental operation — and that is what makes bit-packing pay
//! here in a way it does not in `eri`.
//!
//! The decisive structural advantage is different though: the horizontal
//! recurrence (9.10.28)/(9.10.29) does not involve the primitive exponents at all,
//! only A−B and C−D. So it can be applied **after** contraction, once per shell
//! quartet, instead of inside the primitive loop. Only the vertical recurrences
//! run per primitive quartet.
//!
//! Route (Section 9.10.3, avoiding the eight-term (9.10.24))
//! --------------------------------------------------------
//! ```text
//! 1. source          Θ^N_{0000} = 2π^{5/2}/(pq√(p+q)) K_ab K_cd F_N(αR²_PQ)   (9.10.12)
//! 2. VRR on the bra  Θ^N_{a,0,0,0}   for |a| ≤ La+Lb                          (9.10.26)
//! 3. VRR on the ket  Θ^N_{a,0,c,0}   for |c| ≤ Lc+Ld                          (9.10.25)
//! 4. contract over primitive quartets           <- exponent-dependent work ends here
//! 5. HRR             (a,b|c,d) from (a+k,0|c+k',0)                    (9.10.28)/(9.10.29)
//! ```
//!
//! Where the bit operations actually are
//! -------------------------------------
//! * A Cartesian triple is packed into 15 bits, 5 per direction, so raising
//!   direction `i` is `key + RAISE[i]` with `RAISE = [1<<10, 1<<5, 1]` and
//!   lowering is the same constant subtracted. See [`pack`], [`unpack`].
//! * That packing is used to *build* [`CartTable`], which stores, for every dense
//!   component index, the dense index of its raised and lowered neighbours. The
//!   hot VRR loops then chase those precomputed indices rather than re-deriving
//!   keys — measured in `eri`, precomputing to avoid arithmetic in an inner loop
//!   is a loss when it costs memory, and a win when it removes a dependent chain,
//!   which is the case here.
//! * A shell quartet is packed into one `u64` (16 bits per shell) so that
//!   canonicalisation under the eight-fold permutational symmetry, and dedup of a
//!   quartet list, are single integer compares. See [`QuartetKey`].
//!
//! Equation numbers refer to Helgaker/Jørgensen/Olsen, Chapter 9.

use crate::numeric::boys::BoysEvaluator;

/// 2 π^{5/2}, prefactor of the source integral (9.10.12).
const TWO_PI_POW_5_2: f64 = 34.986_836_655_249_725_f64;

/// Separable primitive-quartet screening prefactor.
///
/// The arithmetic-geometric mean inequality gives
/// sqrt(p + q) greater than or equal to sqrt(2) times (p q) to the one-quarter
/// power. Consequently the exact source bound is no larger than this constant
/// times rank(ab) times rank(cd), where rank is absolute coefficient divided by
/// p to the five-quarters power.
const SEPARABLE_SOURCE_BOUND_FACTOR: f64 = 24.739_429_451_193_146_f64;

/// Bits per Cartesian direction in a packed component key.
const BITS: u32 = 5;
const MASK: u16 = (1 << BITS) - 1;
/// Adding `RAISE[i]` to a packed key raises direction `i` by one.
const RAISE: [u16; 3] = [1 << (2 * BITS), 1 << BITS, 1];
/// Sentinel for "no such component".
const NONE: u32 = u32::MAX;

/// Pack a Cartesian triple into 15 bits, 5 per direction.
#[inline(always)]
pub const fn pack(lx: usize, ly: usize, lz: usize) -> u16 {
    ((lx as u16) << (2 * BITS)) | ((ly as u16) << BITS) | lz as u16
}

/// Inverse of [`pack`].
#[inline(always)]
pub const fn unpack(key: u16) -> [usize; 3] {
    [
        ((key >> (2 * BITS)) & MASK) as usize,
        ((key >> BITS) & MASK) as usize,
        (key & MASK) as usize,
    ]
}

/// Number of Cartesian components in a shell of angular momentum `l`.
#[inline]
pub const fn n_cart(l: usize) -> usize {
    (l + 1) * (l + 2) / 2
}

/// Number of Cartesian components with |a| ≤ `l` (the tetrahedral number).
#[inline]
pub const fn n_cart_cum(l: usize) -> usize {
    (l + 1) * (l + 2) * (l + 3) / 6
}

/// Dense index of a Cartesian triple in the "all components with |a| ≤ L" array:
/// shells in ascending |a|, and within a shell `lx` descending then `ly`
/// descending — the same order as `eri::shell_components`.
#[inline]
pub const fn dense(lx: usize, ly: usize, lz: usize) -> usize {
    let l = lx + ly + lz;
    let d = l - lx;
    l * (l + 1) * (l + 2) / 6 + d * (d + 1) / 2 + lz
}

// ---------------------------------------------------------------------------
// Cartesian index tables
// ---------------------------------------------------------------------------

/// Precomputed neighbour maps over all Cartesian components with |a| ≤ `lmax`.
///
/// Built with the packed-key arithmetic above; consumed by the recurrences as
/// plain index lookups.
#[derive(Clone, Debug)]
pub struct CartTable {
    pub lmax: usize,
    /// total angular momentum |a| of each dense index
    pub lsum: Vec<u8>,
    /// the three exponents (a_x, a_y, a_z) of each dense index
    pub comp: Vec<[u8; 3]>,
    /// dense index of a + 1_i, or `NONE` if that leaves the table
    pub up: Vec<[u32; 3]>,
    /// dense index of a − 1_i, or `NONE` if a_i == 0
    pub down: Vec<[u32; 3]>,
    /// first dense index of each shell, `shell_start[l]`
    pub shell_start: Vec<u32>,
}

impl CartTable {
    pub fn new(lmax: usize) -> Self {
        assert!(lmax < (1 << BITS), "lmax {lmax} exceeds the 5-bit packing");
        let n = n_cart_cum(lmax);
        let mut lsum = vec![0u8; n];
        let mut comp = vec![[0u8; 3]; n];
        let mut keys = vec![0u16; n];
        let mut shell_start = vec![0u32; lmax + 2];

        for l in 0..=lmax {
            shell_start[l] = if l == 0 { 0 } else { n_cart_cum(l - 1) as u32 };
            for lx in (0..=l).rev() {
                for ly in (0..=l - lx).rev() {
                    let lz = l - lx - ly;
                    let d = dense(lx, ly, lz);
                    debug_assert!(d < n);
                    lsum[d] = l as u8;
                    comp[d] = [lx as u8, ly as u8, lz as u8];
                    keys[d] = pack(lx, ly, lz);
                }
            }
        }
        shell_start[0] = 0;
        shell_start[lmax + 1] = n as u32;

        let mut up = vec![[NONE; 3]; n];
        let mut down = vec![[NONE; 3]; n];
        for d in 0..n {
            let key = keys[d];
            let l = lsum[d] as usize;
            for i in 0..3 {
                // raise: one constant addition on the packed key
                if l + 1 <= lmax {
                    let k = key + RAISE[i];
                    let [x, y, z] = unpack(k);
                    up[d][i] = dense(x, y, z) as u32;
                }
                // lower: the same constant subtracted
                if comp[d][i] > 0 {
                    let k = key - RAISE[i];
                    let [x, y, z] = unpack(k);
                    down[d][i] = dense(x, y, z) as u32;
                }
            }
        }

        Self {
            lmax,
            lsum,
            comp,
            up,
            down,
            shell_start,
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.lsum.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.lsum.is_empty()
    }

    /// Dense indices of one shell, in the OS shell-component ordering.
    #[inline]
    pub fn shell(&self, l: usize) -> std::ops::Range<usize> {
        self.shell_start[l] as usize..self.shell_start[l + 1] as usize
    }
}

// ---------------------------------------------------------------------------
// Packed shell quartets
// ---------------------------------------------------------------------------

/// A shell quartet packed into one `u64`, 16 bits per shell index.
///
/// Canonicalised on construction so that the eight-fold permutational symmetry
/// (9.12.16) collapses to a single integer: `a ≥ b`, `c ≥ d`, and the bra pair
/// (as a packed `u32`) ≥ the ket pair. Two quartets are then equivalent exactly
/// when their keys are equal, so dedup is a `HashSet<u64>` or a sort, and
/// ordering comparisons are one instruction.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct QuartetKey(pub u64);

impl QuartetKey {
    #[inline]
    pub fn new(a: usize, b: usize, c: usize, d: usize) -> Self {
        debug_assert!(a.max(b).max(c).max(d) < 1 << 16);
        let (a, b) = if a >= b { (a, b) } else { (b, a) };
        let (c, d) = if c >= d { (c, d) } else { (d, c) };
        let bra = ((a as u32) << 16) | b as u32;
        let ket = ((c as u32) << 16) | d as u32;
        let (hi, lo) = if bra >= ket { (bra, ket) } else { (ket, bra) };
        Self(((hi as u64) << 32) | lo as u64)
    }

    #[inline]
    pub fn unpack(self) -> [usize; 4] {
        let v = self.0;
        [
            ((v >> 48) & 0xffff) as usize,
            ((v >> 32) & 0xffff) as usize,
            ((v >> 16) & 0xffff) as usize,
            (v & 0xffff) as usize,
        ]
    }
}

/// Every distinct shell quartet of `n_shells` shells under the eight-fold
/// symmetry, as packed keys. Generated in canonical form, so no dedup pass is
/// needed — the loop bounds already enumerate each class once.
pub fn canonical_quartets(n_shells: usize) -> Vec<QuartetKey> {
    let mut pairs = Vec::with_capacity(n_shells * (n_shells + 1) / 2);
    for a in 0..n_shells {
        for b in 0..=a {
            pairs.push((a, b));
        }
    }
    let mut out = Vec::with_capacity(pairs.len() * (pairs.len() + 1) / 2);
    for (i, &(a, b)) in pairs.iter().enumerate() {
        for &(c, d) in pairs.iter().take(i + 1) {
            out.push(QuartetKey::new(a, b, c, d));
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Shell data
// ---------------------------------------------------------------------------

/// One contracted shell, in the form Obara–Saika needs: a single radial
/// contraction shared by every Cartesian component, plus the per-component
/// scale factors that recover the individually normalised functions.
///
/// Individual Cartesian components differ only by a component scale factor.
/// The optimized OS engine works on a complete Cartesian shell. The general
/// layer supplies normalized radial contraction coefficients and the
/// per-component factors that recover individually normalized Cartesian AOs.
#[derive(Clone, Debug)]
pub struct OsShell {
    pub cent: [f64; 3],
    pub l: usize,
    pub expos: Vec<f64>,
    /// Radial contraction coefficients for the reference x^l component.
    pub coefs: Vec<f64>,
    /// Per-component scale in descending x then descending y shell order.
    pub scale: Vec<f64>,
}

impl OsShell {
    /// Creates one normalized Cartesian shell from factorized radial data.
    ///
    /// The general contraction layer validates the coefficient normalization
    /// before it calls this constructor.
    pub fn from_factorized(
        cent: [f64; 3],
        l: usize,
        expos: Vec<f64>,
        coefs: Vec<f64>,
        scale: Vec<f64>,
    ) -> Self {
        assert!(
            !expos.is_empty(),
            "OS shell cannot have an empty contraction"
        );
        assert_eq!(
            expos.len(),
            coefs.len(),
            "OS shell needs one radial coefficient per exponent"
        );
        assert_eq!(
            scale.len(),
            n_cart(l),
            "OS shell needs one scale factor per Cartesian component"
        );
        assert!(expos.iter().all(|&exponent| exponent > 0.0));
        Self {
            cent,
            l,
            expos,
            coefs,
            scale,
        }
    }
}

/// One exponent-dependent primitive pair prepared for repeated shell quartets.
///
/// The values here depend only on the two shells, not on their partner pair.
/// Preparing them once removes repeated exponent sums, Gaussian products, and
/// product-center arithmetic from the molecular ERI quartet loop.
#[derive(Clone, Debug)]
pub struct OsPrimitivePair {
    pub(crate) exponent_sum: f64,
    pub(crate) inverse_exponent_sum: f64,
    /// Pair coefficient divided by the pair exponent sum.
    ///
    /// Every primitive ERI source uses this product. Preparing it here removes
    /// two coefficient and reciprocal multiplications from the quartet loop.
    pub(crate) coefficient_times_inverse_exponent_sum: f64,
    /// Factor used to sort primitive pairs and terminate screened inner loops.
    pub(crate) screening_rank: f64,
    pub(crate) second_exponent: f64,
    pub(crate) product_center: [f64; 3],
    pub(crate) product_minus_first_center: [f64; 3],
}

/// Row-compressed horizontal-recurrence transformation for one ordered shell
/// pair.
///
/// A Cartesian HRR row contains only the terms generated by distributing the
/// angular momentum of the second shell between the two centers. For the s, p,
/// and d shells that dominate ordinary basis sets this is a very small subset
/// of the dense combined-angular-momentum space. Retaining only those terms
/// avoids both dense matrix storage and millions of tiny general matrix
/// multiplications in a molecular ERI build.
#[derive(Clone, Debug)]
struct SparseHrrTransform {
    rows: usize,
    columns: usize,
    row_offsets: Vec<usize>,
    column_indices: Vec<u32>,
    weights: Vec<f64>,
}

impl SparseHrrTransform {
    /// Applies the transform from the left to a row-major matrix.
    ///
    /// The source has dimensions columns by source_columns and the destination
    /// has dimensions rows by source_columns. The destination storage is reused
    /// by the OS engine and is completely overwritten.
    fn apply_left(&self, source: &[f64], source_columns: usize, destination: &mut [f64]) {
        debug_assert_eq!(source.len(), self.columns * source_columns);
        debug_assert_eq!(destination.len(), self.rows * source_columns);

        for row in 0..self.rows {
            let destination_row =
                &mut destination[row * source_columns..(row + 1) * source_columns];
            destination_row.fill(0.0);

            for term in self.row_offsets[row]..self.row_offsets[row + 1] {
                let source_row = self.column_indices[term] as usize;
                let weight = self.weights[term];
                let source_values =
                    &source[source_row * source_columns..(source_row + 1) * source_columns];
                for column in 0..source_columns {
                    destination_row[column] += weight * source_values[column];
                }
            }
        }
    }

    /// Applies the transpose of this transform from the right.
    ///
    /// The source has dimensions source_rows by columns. The result therefore
    /// has dimensions source_rows by rows and is written directly to the public
    /// shell-quartet output buffer.
    fn apply_transpose_right(&self, source: &[f64], source_rows: usize, destination: &mut [f64]) {
        debug_assert_eq!(source.len(), source_rows * self.columns);
        debug_assert_eq!(destination.len(), source_rows * self.rows);

        for source_row in 0..source_rows {
            let source_values = &source[source_row * self.columns..(source_row + 1) * self.columns];
            let destination_row =
                &mut destination[source_row * self.rows..(source_row + 1) * self.rows];

            for row in 0..self.rows {
                let mut value = 0.0;
                for term in self.row_offsets[row]..self.row_offsets[row + 1] {
                    value += self.weights[term] * source_values[self.column_indices[term] as usize];
                }
                destination_row[row] = value;
            }
        }
    }
}

/// Prepared primitive-pair expansion for two contracted OS shells.
#[derive(Clone, Debug)]
pub struct PreparedOsShellPair {
    pub(crate) primitive_pairs: Vec<OsPrimitivePair>,
    /// Energy moments for this directed shell-pair cache. All pairs in a
    /// molecular build have the same kernel. Only the dedicated, unscreened
    /// range-separated energy builder replaces the ordinary Coulomb value.
    pub(crate) energy_kernel: super::range_separated::CoulombKernel,
    /// Cached sparse HRR transform for this ordered shell pair.
    hrr_transform: SparseHrrTransform,
}

impl PreparedOsShellPair {
    /// Prepares the exponent-dependent quantities shared by all quartets that
    /// contain this ordered shell pair.
    pub fn from_shells(first: &OsShell, second: &OsShell) -> Self {
        let center_difference = [
            first.cent[0] - second.cent[0],
            first.cent[1] - second.cent[1],
            first.cent[2] - second.cent[2],
        ];
        let center_distance_squared = center_difference[0] * center_difference[0]
            + center_difference[1] * center_difference[1]
            + center_difference[2] * center_difference[2];
        let mut primitive_pairs = Vec::with_capacity(first.expos.len() * second.expos.len());

        for (first_index, &first_exponent) in first.expos.iter().enumerate() {
            for (second_index, &second_exponent) in second.expos.iter().enumerate() {
                let exponent_sum = first_exponent + second_exponent;
                let inverse_exponent_sum = exponent_sum.recip();
                let product_center = [
                    (first_exponent * first.cent[0] + second_exponent * second.cent[0])
                        * inverse_exponent_sum,
                    (first_exponent * first.cent[1] + second_exponent * second.cent[1])
                        * inverse_exponent_sum,
                    (first_exponent * first.cent[2] + second_exponent * second.cent[2])
                        * inverse_exponent_sum,
                ];
                let coefficient = first.coefs[first_index]
                    * second.coefs[second_index]
                    * (-first_exponent
                        * second_exponent
                        * inverse_exponent_sum
                        * center_distance_squared)
                        .exp();
                let exponent_to_five_quarters = exponent_sum * exponent_sum.sqrt().sqrt();
                primitive_pairs.push(OsPrimitivePair {
                    second_exponent,
                    exponent_sum,
                    inverse_exponent_sum,
                    coefficient_times_inverse_exponent_sum: coefficient * inverse_exponent_sum,
                    screening_rank: coefficient.abs() / exponent_to_five_quarters,
                    product_minus_first_center: [
                        product_center[0] - first.cent[0],
                        product_center[1] - first.cent[1],
                        product_center[2] - first.cent[2],
                    ],
                    product_center,
                });
            }
        }

        // A decreasing order turns the separable primitive bound into a safe
        // early-exit condition. The exact pair-dependent bound remains below as
        // the final screening decision.
        primitive_pairs
            .sort_unstable_by(|left, right| right.screening_rank.total_cmp(&left.screening_rank));

        let hrr_transform = build_hrr_transform(first, second);
        Self {
            primitive_pairs,
            energy_kernel: super::range_separated::CoulombKernel::Full,
            hrr_transform,
        }
    }

    /// Number of primitive products represented by this shell pair.
    #[inline]
    pub fn primitive_pair_count(&self) -> usize {
        self.primitive_pairs.len()
    }

    /// Applies this pair's normalized sparse HRR transform to one contracted
    /// vertical-recurrence vector.
    ///
    /// The source contains all Cartesian components with total angular
    /// momentum through `first.l + second.l`, in [`dense`] order. The result is
    /// ordered as `first_component * n_cart(second.l) + second_component`.
    /// Keeping this small adapter here lets one-electron ESP kernels reuse the
    /// exact normalization and shell ordering of the four-centre HGP engine
    /// without exposing the internal sparse-transform representation.
    pub(crate) fn apply_hrr_vector(&self, source: &[f64], destination: &mut [f64]) {
        assert_eq!(source.len(), self.hrr_transform.columns);
        assert_eq!(destination.len(), self.hrr_transform.rows);
        self.hrr_transform.apply_left(source, 1, destination);
    }

    /// Applies the existing normalized pair translations to an alternative
    /// energy engine's contracted (a,0|c,0) matrix, in cumulative dense order.
    pub(crate) fn apply_hrr_pair_block(
        &self,
        ket: &Self,
        source: &[f64],
        scratch: &mut Vec<f64>,
        output: &mut [f64],
    ) {
        assert_eq!(source.len(), self.hrr_transform.columns * ket.hrr_transform.columns);
        assert_eq!(output.len(), self.hrr_transform.rows * ket.hrr_transform.rows);
        let length = self.hrr_transform.rows * ket.hrr_transform.columns;
        scratch.resize(length, 0.0);
        self.hrr_transform.apply_left(source, ket.hrr_transform.columns, scratch);
        ket.hrr_transform.apply_transpose_right(scratch, self.hrr_transform.rows, output);
    }
}

// ---------------------------------------------------------------------------
// Engine
// ---------------------------------------------------------------------------

/// Reusable buffers and index tables for the Obara–Saika path.
/// Which path is taken from the bra vertical recurrence to Θ^0_{a,0,c,0}.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum KetRoute {
    /// Per primitive quartet, use electron transfer when `p <= q` and the ket
    /// vertical recurrence otherwise. This is the default and the only setting
    /// that is both fast and unconditionally accurate — see the discussion below.
    #[default]
    Auto,
    /// Always use electron transfer (9.10.27). Every term sits at the same
    /// auxiliary order, so the step runs at N = 0 only, at the price of pushing
    /// the bra recurrence to |a| ≤ L_tot instead of L_ab. This is the OS1 scheme
    /// of Table 9.5 and costs 1.5×/2.0×/2.5× fewer operations than `Vertical` at
    /// (dd|dd)/(ff|ff)/(gg|gg).
    ///
    /// **Numerically unsafe on its own.** The leading term carries a factor
    /// `-p/q`, which amplifies whenever the bra pair is tighter than the ket
    /// pair. Measured against `Vertical` for single-primitive shells:
    ///
    /// | L_tot | p/q = 1 | 10 | 100 | 1000 |
    /// |-------|---------|----|-----|------|
    /// | 4     | 1e-12   | 2e-12 | 2e-11 | 5e-10 |
    /// | 8     | 9e-12   | 5e-9  | 6e-5  | 7e-3  |
    /// | 12    | 2e-10   | 6e-5  | 1e0   | 6e3   |
    ///
    /// (worst relative deviation). At (ff|ff) with p/q = 100 every digit is gone.
    /// Real basis sets reach p/q ~ 1e5 when a tight core function pairs with a
    /// diffuse one, so this must never be forced blindly. For `p <= q` the same
    /// measurement gives absolute errors below 1.5e-14 throughout, which is why
    /// `Auto` is safe.
    ElectronTransfer,
    /// Always use the ket vertical recurrence (9.10.25). Carries the auxiliary
    /// index through the c build, so it costs an extra factor of the N range, but
    /// it never raises |a| above L_ab and has no p/q amplification.
    Vertical,
}

#[derive(Clone, Debug, Default)]
pub struct OsEngine {
    pub route: KetRoute,
    boys_evaluator: BoysEvaluator,
    table: Option<CartTable>,
    /// Θ^N_{a,0,0,0}, layout `d_a · nn + N`
    va: Vec<f64>,
    /// Θ^N_{a,0,c,0}, layout `(d_a · n_c + d_c) · nn + N`
    vc: Vec<f64>,
    /// contracted Θ^0_{a,0,c,0}, layout `d_a · n_c + d_c`
    cc: Vec<f64>,
    /// Result after applying the bra HRR transform. The ket transform consumes
    /// this buffer and writes directly into the caller's shell-block storage.
    hrr_scratch: Vec<f64>,
}

impl OsEngine {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_max_l(l: usize) -> Self {
        let mut e = Self::default();
        e.ensure_table(4 * l);
        e
    }

    fn ensure_table(&mut self, lmax: usize) {
        let need = match &self.table {
            Some(t) => t.lmax < lmax,
            None => true,
        };
        if need {
            self.table = Some(CartTable::new(lmax));
        }
    }

    /// All Cartesian integrals of one shell quartet, written to
    /// `out[(ia·n_b + ib)·n_c·n_d + ic·n_d + id]`.
    ///
    /// This convenience form prepares its primitive pairs locally. Molecular
    /// tensor builders should prepare pairs once and call
    /// eri_shell_block_prepared instead.
    pub fn eri_shell_block(
        &mut self,
        a: &OsShell,
        b: &OsShell,
        c: &OsShell,
        d: &OsShell,
        out: &mut [f64],
    ) {
        let bra_pairs = PreparedOsShellPair::from_shells(a, b);
        let ket_pairs = PreparedOsShellPair::from_shells(c, d);
        self.eri_shell_block_prepared(a, b, c, d, &bra_pairs, &ket_pairs, out);
    }

    /// Evaluates one prepared quartet without primitive screening.
    #[allow(clippy::too_many_arguments)]
    pub fn eri_shell_block_prepared(
        &mut self,
        a: &OsShell,
        b: &OsShell,
        c: &OsShell,
        d: &OsShell,
        bra_pairs: &PreparedOsShellPair,
        ket_pairs: &PreparedOsShellPair,
        out: &mut [f64],
    ) {
        self.eri_shell_block_prepared_screened(a, b, c, d, bra_pairs, ket_pairs, 0.0, out);
    }

    /// All Cartesian integrals of one shell quartet, written to
    /// `out[(ia·n_b + ib)·n_c·n_d + ic·n_d + id]` — the same layout as
    /// `eri::EriEngine::eri_shell_block`.
    pub fn eri_shell_block_prepared_screened(
        &mut self,
        a: &OsShell,
        b: &OsShell,
        c: &OsShell,
        d: &OsShell,
        bra_pairs: &PreparedOsShellPair,
        ket_pairs: &PreparedOsShellPair,
        primitive_tolerance: f64,
        out: &mut [f64],
    ) {
        // Fix common ket dimensions at compile time without duplicating any
        // recurrence formulas. Higher angular momenta retain the general path.
        macro_rules! evaluate {
            ($ket:expr) => {
                self.eri_shell_block_prepared_screened_impl::<true, $ket>(
                    a, b, c, d, bra_pairs, ket_pairs, primitive_tolerance, out,
                )
            };
        }
        match c.l + d.l {
            0 => evaluate!(0),
            1 => evaluate!(1),
            2 => evaluate!(2),
            3 => evaluate!(3),
            4 => evaluate!(4),
            5 => evaluate!(5),
            6 => evaluate!(6),
            _ => evaluate!({ usize::MAX }),
        }
    }

    // The false instantiation is used only by tests as the unpruned reference.
    // Production calls specialize away the reference bounds and branches.
    #[allow(clippy::too_many_arguments)]
    fn eri_shell_block_prepared_screened_impl<const PRUNE: bool, const KET_L: usize>(
        &mut self,
        a: &OsShell,
        b: &OsShell,
        c: &OsShell,
        d: &OsShell,
        bra_pairs: &PreparedOsShellPair,
        ket_pairs: &PreparedOsShellPair,
        primitive_tolerance: f64,
        out: &mut [f64],
    ) {
        let (la, lb, lc, ld) = (a.l, b.l, c.l, d.l);
        let lab = la + lb;
        let lcd = if KET_L == usize::MAX { lc + ld } else { KET_L };
        debug_assert_eq!(lcd, lc + ld);
        let ltot = lab + lcd;
        self.ensure_table(ltot);
        let tab = self.table.as_ref().unwrap();

        let (n_a, n_c) = (n_cart_cum(lab), n_cart_cum(lcd));
        // HRR only consumes bra degrees la..lab and ket degrees lc..lcd.
        // At ket degree m, each remaining step can lower the bra degree by
        // at most one. Retain that dependency cone, not the unused prefix.
        let first_a = tab.shell(if PRUNE { la } else { 0 }).start;
        let first_c = tab.shell(if PRUNE { lc } else { 0 }).start;
        let ket_bra_start = |m| {
            tab.shell(if PRUNE { la.saturating_sub(lcd - m) } else { 0 })
                .start
        };
        // Electron transfer raises |a| as it lowers |c|, so whenever it may be
        // used the bra recurrence has to be able to reach L_tot, not just L_ab.
        let etr_possible = self.route != KetRoute::Vertical && lcd > 0;
        let n_a_v = if etr_possible { n_cart_cum(ltot) } else { n_a };
        let nn = ltot + 1;
        // The ket VRR never consumes orders above lcd; keep that smaller
        // stride instead of carrying the bra's unused auxiliary padding.
        let ket_nn = if PRUNE { lcd + 1 } else { nn };

        let (na_s, nb_s, nc_s, nd_s) = (n_cart(la), n_cart(lb), n_cart(lc), n_cart(ld));
        assert_eq!(out.len(), na_s * nb_s * nc_s * nd_s);

        if self.va.len() < n_a_v * nn {
            self.va.resize(n_a_v * nn, 0.0);
        }
        let vc_need = if etr_possible {
            (n_a_v * n_c).max(n_a * n_c * ket_nn)
        } else {
            n_a * n_c * ket_nn
        };
        if self.vc.len() < vc_need {
            self.vc.resize(vc_need, 0.0);
        }
        if self.cc.len() < n_a * n_c {
            self.cc.resize(n_a * n_c, 0.0);
        }
        self.cc[..n_a * n_c].fill(0.0);

        let xab = [
            a.cent[0] - b.cent[0],
            a.cent[1] - b.cent[1],
            a.cent[2] - b.cent[2],
        ];
        let xcd = [
            c.cent[0] - d.cent[0],
            c.cent[1] - d.cent[1],
            c.cent[2] - d.cent[2],
        ];

        let mut fm = [0.0_f64; 4 * 8 + 1];
        assert!(ltot < fm.len());
        let largest_ket_rank = ket_pairs
            .primitive_pairs
            .first()
            .map(|pair| pair.screening_rank)
            .unwrap_or(0.0);

        // ---- per-primitive-quartet: vertical recurrences ------------------
        for bra_pair in &bra_pairs.primitive_pairs {
            let bra_screening_factor = SEPARABLE_SOURCE_BOUND_FACTOR * bra_pair.screening_rank;
            if primitive_tolerance > 0.0 {
                let remaining_upper_bound = bra_screening_factor * largest_ket_rank;
                if remaining_upper_bound <= primitive_tolerance {
                    break;
                }
            }

            let p = bra_pair.exponent_sum;
            let inv_p = bra_pair.inverse_exponent_sum;
            let pc = bra_pair.product_center;
            let xpa = bra_pair.product_minus_first_center;
            let bra_source_factor =
                TWO_PI_POW_5_2 * bra_pair.coefficient_times_inverse_exponent_sum;

            for ket_pair in &ket_pairs.primitive_pairs {
                if primitive_tolerance > 0.0 {
                    let remaining_upper_bound = bra_screening_factor * ket_pair.screening_rank;
                    if remaining_upper_bound <= primitive_tolerance {
                        break;
                    }
                }

                let q = ket_pair.exponent_sum;
                let inv_q = ket_pair.inverse_exponent_sum;
                let qc = ket_pair.product_center;
                let xqc = ket_pair.product_minus_first_center;
                let xpq = [pc[0] - qc[0], pc[1] - qc[1], pc[2] - qc[2]];
                let pq_sum = p + q;
                let inverse_pq_sum = pq_sum.recip();
                // The zeroth Boys value never exceeds one. This gives a strict
                // coefficient-weighted upper bound before evaluating any Boys
                // function, followed by the sharper actual fundamental check.
                let pref = bra_source_factor
                    * ket_pair.coefficient_times_inverse_exponent_sum
                    * inverse_pq_sum.sqrt();
                let source_upper_bound = pref.abs();
                if primitive_tolerance > 0.0 && source_upper_bound <= primitive_tolerance {
                    continue;
                }

                let alpha = p * q * inverse_pq_sum;
                let t_arg = alpha * (xpq[0] * xpq[0] + xpq[1] * xpq[1] + xpq[2] * xpq[2]);
                // Every angular relation is linear in the radial moments.
                // Preserve the usual full-range evaluator on the common path.
                match bra_pairs.energy_kernel {
                    super::range_separated::CoulombKernel::Full => {
                        self.boys_evaluator.sequence_eri(ltot, t_arg, &mut fm[..nn]);
                    }
                    radial => radial.shell_moments(self.boys_evaluator, alpha, t_arg, &mut fm[..nn]),
                }
                if primitive_tolerance > 0.0
                    && source_upper_bound * fm[0].abs() <= primitive_tolerance
                {
                    continue;
                }

                // Electron transfer is used only in the numerically safe
                let use_etr = match self.route {
                    KetRoute::Vertical => false,
                    KetRoute::ElectronTransfer => etr_possible,
                    KetRoute::Auto => etr_possible && p <= q,
                };
                let lab_v = if use_etr { ltot } else { lab };

                // source (9.10.12)
                // Folding the contraction coefficient into the source keeps
                // every recurrence linear while removing one multiplication
                // from each contracted intermediate.
                for n in 0..nn {
                    self.va[n] = pref * fm[n];
                }

                // ---- VRR on the bra (9.10.26) --------------------
                let rho_p = q * inverse_pq_sum;
                let half_p = 0.5 * inv_p;
                for m in 1..=lab_v {
                    for da in tab.shell(m) {
                        let i = first_nonzero(&tab.comp[da]);
                        let dp = tab.down[da][i] as usize;
                        let dpp = tab.down[dp][i];
                        let cm = (tab.comp[da][i] - 1) as f64 * half_p;
                        let nmax = ltot - m;
                        for n in 0..=nmax {
                            let mut value = xpa[i] * self.va[dp * nn + n]
                                - rho_p * xpq[i] * self.va[dp * nn + n + 1];
                            if dpp != NONE {
                                let lower = dpp as usize * nn;
                                value += cm * (self.va[lower + n] - rho_p * self.va[lower + n + 1]);
                            }
                            self.va[da * nn + n] = value;
                        }
                    }
                }

                if use_etr {
                    // ---- electron transfer (9.10.27) --------------
                    // This stage operates at auxiliary order zero only.
                    let half_q = 0.5 * inv_q;
                    let p_over_q = p * inv_q;
                    let kf = [
                        (bra_pair.second_exponent * xab[0] + ket_pair.second_exponent * xcd[0])
                            * inv_q,
                        (bra_pair.second_exponent * xab[1] + ket_pair.second_exponent * xcd[1])
                            * inv_q,
                        (bra_pair.second_exponent * xab[2] + ket_pair.second_exponent * xcd[2])
                            * inv_q,
                    ];
                    for da in ket_bra_start(0)..n_a_v {
                        self.vc[da * n_c] = self.va[da * nn];
                    }
                    for m in 1..=lcd {
                        let na_m = n_cart_cum(ltot - m);
                        for dc in tab.shell(m) {
                            let i = first_nonzero(&tab.comp[dc]);
                            let cp = tab.down[dc][i] as usize;
                            let cpp = tab.down[cp][i];
                            let cm = (tab.comp[dc][i] - 1) as f64 * half_q;
                            for da in ket_bra_start(m)..na_m {
                                let dup = tab.up[da][i] as usize;
                                let mut value = -p_over_q * self.vc[dup * n_c + cp]
                                    - kf[i] * self.vc[da * n_c + cp];
                                let ddn = tab.down[da][i];
                                if ddn != NONE {
                                    value += tab.comp[da][i] as f64
                                        * half_q
                                        * self.vc[ddn as usize * n_c + cp];
                                }
                                if cpp != NONE {
                                    value += cm * self.vc[da * n_c + cpp as usize];
                                }
                                self.vc[da * n_c + dc] = value;
                            }
                        }
                    }
                } else {
                    // ---- VRR on the ket (9.10.25 with j = l = 0) -----
                    for da in ket_bra_start(0)..n_a {
                        // No bra raising occurs after this copy. Only lcd
                        // further ket steps can consume auxiliary orders.
                        let nmax = if PRUNE {
                            lcd
                        } else {
                            ltot - tab.lsum[da] as usize
                        };
                        let source = da * nn;
                        let destination = (da * n_c) * ket_nn;
                        self.vc[destination..destination + nmax + 1]
                            .copy_from_slice(&self.va[source..source + nmax + 1]);
                    }

                    let rho_q = p * inverse_pq_sum;
                    let half_q = 0.5 * inv_q;
                    let half_pq = 0.5 * inverse_pq_sum;
                    for m in 1..=lcd {
                        for dc in tab.shell(m) {
                            let i = first_nonzero(&tab.comp[dc]);
                            let cp = tab.down[dc][i] as usize;
                            let cpp = tab.down[cp][i];
                            let cm = (tab.comp[dc][i] - 1) as f64 * half_q;
                            for da in ket_bra_start(m)..n_a {
                                let lsa = tab.lsum[da] as usize;
                                let nmax = if PRUNE { lcd - m } else { ltot - lsa - m };
                                let destination = (da * n_c + dc) * ket_nn;
                                let first_source = (da * n_c + cp) * ket_nn;
                                let second_source =
                                    (cpp != NONE).then(|| (da * n_c + cpp as usize) * ket_nn);
                                let lowered_a = tab.down[da][i];
                                let third_source = (lowered_a != NONE)
                                    .then(|| (lowered_a as usize * n_c + cp) * ket_nn);
                                let ai = tab.comp[da][i] as f64 * half_pq;

                                for n in 0..=nmax {
                                    let mut value = xqc[i] * self.vc[first_source + n]
                                        + rho_q * xpq[i] * self.vc[first_source + n + 1];
                                    if let Some(source) = second_source {
                                        value += cm
                                            * (self.vc[source + n]
                                                - rho_q * self.vc[source + n + 1]);
                                    }
                                    if let Some(source) = third_source {
                                        value += ai * self.vc[source + n + 1];
                                    }
                                    self.vc[destination + n] = value;
                                }
                            }
                        }
                    }
                }

                // ---- contract (exponent-dependent work ends here) -
                // Contract only degrees that occur in the two HRR transforms.
                if use_etr {
                    for da in first_a..n_a {
                        let start = da * n_c + first_c;
                        let end = (da + 1) * n_c;
                        for (output, &value) in
                            self.cc[start..end].iter_mut().zip(&self.vc[start..end])
                        {
                            *output += value;
                        }
                    }
                } else {
                    for da in first_a..n_a {
                        for dc in first_c..n_c {
                            let k = da * n_c + dc;
                            self.cc[k] += self.vc[k * ket_nn];
                        }
                    }
                }
            }
        }

        // ---- HRR (9.10.28)/(9.10.29), once per shell quartet -------------
        // The transforms are row-compressed because ordinary shell-pair HRR
        // rows contain very few nonzero weights. This path performs no heap
        // allocation and avoids dispatching tiny matrices through general BLAS.
        let bra_rows = bra_pairs.hrr_transform.rows;
        let scratch_length = bra_rows * n_c;
        if self.hrr_scratch.len() < scratch_length {
            self.hrr_scratch.resize(scratch_length, 0.0);
        }
        bra_pairs.hrr_transform.apply_left(
            &self.cc[..n_a * n_c],
            n_c,
            &mut self.hrr_scratch[..scratch_length],
        );
        ket_pairs.hrr_transform.apply_transpose_right(
            &self.hrr_scratch[..scratch_length],
            bra_rows,
            out,
        );
    }
}

/// Index of the first direction with a nonzero exponent.
#[inline(always)]
fn first_nonzero(comp: &[u8; 3]) -> usize {
    if comp[0] > 0 {
        0
    } else if comp[1] > 0 {
        1
    } else {
        2
    }
}

/// Fills `out` with `(weight, dense(a+k))` for every `k ≤ b`, where
/// `weight = Π_i C(b_i, k_i) X_i^{b_i − k_i}`.
fn hrr_weights(a: &[u8; 3], b: &[u8; 3], x: &[f64; 3], out: &mut Vec<(f64, u32)>) {
    out.clear();
    let mut wx = [[0.0_f64; 8]; 3];
    for i in 0..3 {
        let bi = b[i] as usize;
        for k in 0..=bi {
            wx[i][k] = binom(bi, k) * x[i].powi((bi - k) as i32);
        }
    }
    for kx in 0..=b[0] as usize {
        for ky in 0..=b[1] as usize {
            for kz in 0..=b[2] as usize {
                let w = wx[0][kx] * wx[1][ky] * wx[2][kz];
                if w == 0.0 {
                    continue;
                }
                let t = dense(a[0] as usize + kx, a[1] as usize + ky, a[2] as usize + kz);
                out.push((w, t as u32));
            }
        }
    }
}

/// Small binomial coefficient.
#[inline]
fn binom(n: usize, k: usize) -> f64 {
    let mut r = 1.0;
    for i in 0..k {
        r = r * (n - i) as f64 / (i + 1) as f64;
    }
    r
}

// ---------------------------------------------------------------------------
// Tests

/// Builds the fixed HRR matrix for one ordered shell pair.
///
/// Component normalization factors are folded into the matrix rows, so the two
/// transformations at the end of a quartet directly produce normalized AO
/// integrals.
fn build_hrr_transform(first: &OsShell, second: &OsShell) -> SparseHrrTransform {
    let combined_l = first.l + second.l;
    let columns = n_cart_cum(combined_l);
    let first_components = n_cart(first.l);
    let second_components = n_cart(second.l);
    let displacement = [
        first.cent[0] - second.cent[0],
        first.cent[1] - second.cent[1],
        first.cent[2] - second.cent[2],
    ];
    let table = CartTable::new(combined_l);
    let rows = first_components * second_components;
    let mut row_offsets = Vec::with_capacity(rows + 1);
    let mut column_indices = Vec::new();
    let mut transform_weights = Vec::new();
    let mut weights = Vec::new();
    row_offsets.push(0);

    for (first_index, first_dense) in table.shell(first.l).enumerate() {
        let first_component = table.comp[first_dense];
        for (second_index, second_dense) in table.shell(second.l).enumerate() {
            let second_component = table.comp[second_dense];
            hrr_weights(
                &first_component,
                &second_component,
                &displacement,
                &mut weights,
            );
            let scale = first.scale[first_index] * second.scale[second_index];
            for &(weight, target) in &weights {
                column_indices.push(target);
                transform_weights.push(scale * weight);
            }
            row_offsets.push(column_indices.len());
        }
    }

    debug_assert_eq!(row_offsets.len(), rows + 1);
    SparseHrrTransform {
        rows,
        columns,
        row_offsets,
        column_indices,
        weights: transform_weights,
    }
}
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn check_pruned_block(
        angular: [usize; 4],
        route: KetRoute,
        ratio: f64,
        coincident: bool,
        tolerance: f64,
        pruned: &mut OsEngine,
        reference: &mut OsEngine,
    ) {
        let centers = [
            [0.1, -0.3, 0.2],
            [-0.2, 0.4, -0.1],
            [0.5, 0.2, -0.4],
            [-0.6, -0.1, 0.3],
        ];
        let shells: [OsShell; 4] = std::array::from_fn(|i| {
            let exponent = [0.9 * ratio, 0.7 * ratio, 1.2, 0.6][i];
            OsShell::from_factorized(
                if coincident { [0.0; 3] } else { centers[i] },
                angular[i],
                vec![0.4 * exponent, exponent],
                vec![0.7, -0.2],
                (0..n_cart(angular[i]))
                    .map(|k| 0.8 + 0.11 * k as f64)
                    .collect(),
            )
        });
        let [a, b, c, d] = &shells;
        let bra = PreparedOsShellPair::from_shells(a, b);
        let ket = PreparedOsShellPair::from_shells(c, d);
        let length = angular.map(n_cart).iter().product();
        let mut actual = vec![f64::NAN; length];
        let mut expected = vec![f64::NAN; length];
        pruned.route = route;
        reference.route = route;
        // Poison reused scratch: a missing recurrence dependency must not
        // silently obtain a plausible value left by the previous quartet.
        pruned.va.fill(f64::NAN);
        pruned.vc.fill(f64::NAN);
        pruned.eri_shell_block_prepared_screened(
            a,
            b,
            c,
            d,
            &bra,
            &ket,
            tolerance,
            &mut actual,
        );
        reference.eri_shell_block_prepared_screened_impl::<false, { usize::MAX }>(
            a,
            b,
            c,
            d,
            &bra,
            &ket,
            tolerance,
            &mut expected,
        );
        for (component, (&value, &old)) in actual.iter().zip(&expected).enumerate() {
            assert!((value - old).abs() <= 2e-13 * old.abs().max(1.0),
                "{angular:?} {route:?} ratio={ratio} coincident={coincident} tol={tolerance} component={component}: {value} != {old}");
        }
    }

    #[test]
    fn pruned_recurrences_match_unpruned_for_all_spdf_quartets() {
        let mut pruned = OsEngine::new();
        let mut reference = OsEngine::new();
        for a in 0..=3 {
            for b in 0..=3 {
                for c in 0..=3 {
                    for d in 0..=3 {
                        for route in [KetRoute::Vertical, KetRoute::Auto] {
                            check_pruned_block(
                                [a, b, c, d],
                                route,
                                1.0,
                                false,
                                0.0,
                                &mut pruned,
                                &mut reference,
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn pruned_recurrences_preserve_high_l_screening_and_exponent_limits() {
        let mut pruned = OsEngine::new();
        let mut reference = OsEngine::new();
        for angular in [
            [3, 0, 1, 0],
            [3, 1, 2, 1],
            [3, 3, 3, 3],
            [4, 0, 2, 1],
            [6, 0, 1, 0],
            [1, 0, 4, 3],
            [1, 3, 0, 2],
        ] {
            for ratio in [1e-4, 0.1, 1.0, 10.0, 1e4] {
                for coincident in [false, true] {
                    for tolerance in [0.0, 1e-12, 1e-6, 1e100] {
                        for route in [KetRoute::Vertical, KetRoute::Auto] {
                            check_pruned_block(
                                angular,
                                route,
                                ratio,
                                coincident,
                                tolerance,
                                &mut pruned,
                                &mut reference,
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn packing_roundtrip_and_neighbours() {
        for lx in 0..6usize {
            for ly in 0..6usize {
                for lz in 0..6usize {
                    let k = pack(lx, ly, lz);
                    assert_eq!(unpack(k), [lx, ly, lz]);
                    // raising is one constant addition
                    assert_eq!(unpack(k + RAISE[0]), [lx + 1, ly, lz]);
                    assert_eq!(unpack(k + RAISE[1]), [lx, ly + 1, lz]);
                    assert_eq!(unpack(k + RAISE[2]), [lx, ly, lz + 1]);
                }
            }
        }
    }

    #[test]
    fn cart_table_is_consistent() {
        let t = CartTable::new(6);
        assert_eq!(t.len(), n_cart_cum(6));
        for d in 0..t.len() {
            let c = t.comp[d];
            assert_eq!(t.lsum[d] as usize, (c[0] + c[1] + c[2]) as usize);
            assert_eq!(dense(c[0] as usize, c[1] as usize, c[2] as usize), d);
            for i in 0..3 {
                if t.up[d][i] != NONE {
                    let u = t.up[d][i] as usize;
                    assert_eq!(t.down[u][i], d as u32);
                    assert_eq!(t.comp[u][i], c[i] + 1);
                }
                if t.down[d][i] != NONE {
                    let w = t.down[d][i] as usize;
                    assert_eq!(t.up[w][i], d as u32);
                }
            }
        }
        // shell ranges must match eri::shell_components ordering
        for l in 0..=6 {
            let r = t.shell(l);
            assert_eq!(r.len(), n_cart(l));
            for d in r {
                assert_eq!(t.lsum[d] as usize, l);
            }
        }
    }

    #[test]
    fn quartet_key_canonicalises_eight_fold_symmetry() {
        let k = QuartetKey::new(3, 7, 2, 5);
        for &(a, b, c, d) in &[
            (3, 7, 2, 5),
            (7, 3, 2, 5),
            (3, 7, 5, 2),
            (7, 3, 5, 2),
            (2, 5, 3, 7),
            (5, 2, 3, 7),
            (2, 5, 7, 3),
            (5, 2, 7, 3),
        ] {
            assert_eq!(QuartetKey::new(a, b, c, d), k);
        }
        assert_ne!(QuartetKey::new(3, 7, 2, 4), k);
        let [a, b, c, d] = k.unpack();
        assert!(a >= b && c >= d);
    }

    #[test]
    fn canonical_quartets_has_no_duplicates() {
        let q = canonical_quartets(7);
        let mut s: Vec<u64> = q.iter().map(|k| k.0).collect();
        s.sort_unstable();
        let n = s.len();
        s.dedup();
        assert_eq!(s.len(), n, "canonical_quartets emitted duplicates");
        let np = 7 * 8 / 2;
        assert_eq!(n, np * (np + 1) / 2);
    }
}
