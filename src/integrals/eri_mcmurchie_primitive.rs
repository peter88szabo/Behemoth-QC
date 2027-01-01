//! Primitive McMurchie–Davidson electron-repulsion integrals over Cartesian Gaussians.
//!
//! Scheme: **McMurchie–Davidson** (Hermite-Gaussian expansion), organised in the
//! same "hybrid" spirit as the Obara–Saika overlap module: fast closed forms for
//! the low-angular-momentum cases, DP recurrences for the general case.
//!
//! Public API
//! ----------
//! - [`EriScratch`]        : reusable work buffers; allocate once, reuse forever
//! - [`HermitePair`]       : per-primitive-pair data (p, P, Hermite coefficients)
//! - [`eri_prim_hermite`]  : (ab|cd) from two `HermitePair`s
//! - [`eri_prim_gau_mcmurchie_davidson`] : (ab|cd) over four unnormalised primitives
//! The contracted AO and molecular APIs live in [`super::eri_mcmurchie`].
//!
//! Conventions
//! -----------
//! - Chemists' notation: (ab|cd) = ∫∫ a(1) b(1) r₁₂⁻¹ c(2) d(2) dr₁ dr₂.
//! - Primitive Cartesian GTO: x_A^i y_A^j z_A^k exp(-α r_A²), **unnormalised**,
//!   exactly like `overlap_prim_gau_obara_saika_hybride`.
//! - Equation numbers refer to Helgaker/Jørgensen/Olsen, Chapter 9.
//!
//! What is optimised relative to a straightforward transcription of (9.9.33)
//! ------------------------------------------------------------------------
//! 1. **No heap traffic per quartet.** All work arrays live in a caller-owned
//!    [`EriScratch`] that only ever grows; the per-pair Hermite coefficients live
//!    in fixed stack arrays. A tight loop over shell quartets allocates nothing.
//! 2. **Two-term E recurrences.** (9.5.14)–(9.5.17) instead of the three-term
//!    (9.5.6)/(9.5.7): fewer flops per coefficient, and only two "shells" of the
//!    (i,j) table are alive at a time, so the DP table is O(L·L) rather than
//!    O(L²·L) and fits in a stack array.
//! 3. **Staged ket contraction.** The six-fold sum of (9.9.33) is evaluated as
//!    three successive one-dimensional contractions (z, then y, then x), turning
//!    an O(L³·L³) inner product into O(L⁴) axpy operations, each unit-stride
//!    along the fastest Cartesian index.
//! 4. **Sign folded into the ket coefficients.** (-1)^{τ+ν+φ} is absorbed once,
//!    at `HermitePair` construction, into a sign-alternated copy of E^cd.
//! 5. **Minimal Hermite–Coulomb table.** R is built only on the box
//!    t ≤ Lx, u ≤ Ly, v ≤ Lz that is actually referenced, with the auxiliary
//!    index N restricted to N ≤ Ltot − (t+u+v), and with branch-free unit-stride
//!    inner loops over N.
//! 6. **Pair data hoisted out of the contraction loops**, so the E-coefficient
//!    work for a contracted quartet is O(p²) rather than O(p⁴).
//!
//! Still on the list (later phases): explicit closed-form (ss|ss), (ps|ss), …
//! kernels; whole-shell-block evaluation so the partial summations (9.9.47)/(9.9.48)
//! pay off; electron-transfer + horizontal recurrences (OS1/MD1, Tables 9.5/9.6)
//! for high L; threading over shell quartets.


const PI: f64 = std::f64::consts::PI;
/// 2 π^{5/2}, the prefactor of (9.9.33).
const TWO_PI_POW_5_2: f64 = 34.986_836_655_249_725_f64;

/// Largest total angular momentum of one Cartesian function supported by the
/// stack buffers (l = 6 → i functions). Grow if needed.
pub const MAX_L: usize = 6;
/// t_max for one electron pair: i + j.
const MAX_T: usize = 2 * MAX_L;
/// Highest Boys order needed: the total angular momentum of the four functions.
const MAX_N: usize = 4 * MAX_L;

// ---------------------------------------------------------------------------
// Reusable work buffers
// ---------------------------------------------------------------------------

/// Scratch space for the Hermite–Coulomb table and the staged contraction.
///
/// Create one per thread and pass it to every call: the buffers only grow, so
/// after the first few quartets no allocation happens at all.
///
/// ```ignore
/// let mut scr = EriScratch::with_max_l(2);      // up to d functions
/// for (a, b, c, d) in quartets {
///     let v = eri_prim_gau_mcmurchie_davidson(&mut scr, ..);
/// }
/// ```
#[derive(Clone, Debug, Default)]
pub struct EriScratch {
    /// Auxiliary R^N_{tuv}, layout ((t·ny + u)·nz + v)·nn + N: N is the fastest
    /// index, so every recurrence step is a unit-stride sweep over N.
    aux: Vec<f64>,
    /// The N = 0 slice, compacted to (t·ny + u)·nz + v so the contraction sees a
    /// contiguous v axis.
    rbox: Vec<f64>,
    /// Staged-contraction intermediates.
    t1: Vec<f64>,
    t2: Vec<f64>,
}

impl EriScratch {
    pub fn new() -> Self {
        Self::default()
    }

    /// Preallocate for every quartet with angular momentum ≤ `l` per function.
    pub fn with_max_l(l: usize) -> Self {
        let mut s = Self::default();
        // The R box is largest when it is most cubic: Lx = Ly = Lz ≈ 4l/3.
        let ltot = 4 * l;
        let side = ltot / 3 + 2;
        s.reserve(side * side * side, ltot + 1, (2 * l + 1).pow(3));
        s
    }

    #[inline]
    fn reserve(&mut self, nbox: usize, nn: usize, nstage: usize) {
        if self.aux.len() < nbox * nn {
            self.aux.resize(nbox * nn, 0.0);
        }
        if self.rbox.len() < nbox {
            self.rbox.resize(nbox, 0.0);
        }
        let need = nbox.max(nstage);
        if self.t1.len() < need {
            self.t1.resize(need, 0.0);
        }
        if self.t2.len() < need {
            self.t2.resize(need, 0.0);
        }
    }
}

// ---------------------------------------------------------------------------
// Hermite data for one primitive pair (the "bra" or the "ket")
// ---------------------------------------------------------------------------

/// Everything the MD scheme needs about one primitive *pair* (ab): the total
/// exponent p, the centre of charge P, and the three 1D Hermite-to-Cartesian
/// coefficient vectors E_t^{i_k j_k}.
///
/// This is the natural unit of reuse — it depends only on (a,b) — so it is built
/// once per primitive pair and consumed by every quartet containing it.
#[derive(Clone, Debug)]
pub struct HermitePair {
    /// p = α + β  (9.2.11)
    pub p: f64,
    /// P = (αA + βB)/p  (9.2.13)
    pub cent: [f64; 3],
    /// `tmax[k]` = i_k + j_k
    pub tmax: [usize; 3],
    /// `e[k][t]` = E_t^{i_k j_k}, valid for 0 ≤ t ≤ `tmax[k]`. The pre-exponential
    /// factor K_ab of (9.2.15) is folded into the k = 0 axis, so the whole pair
    /// costs a single `exp` rather than one per axis.
    pub e: [[f64; MAX_T + 1]; 3],
}

impl HermitePair {
    #[inline]
    pub fn new(
        l1: &[isize; 3],
        l2: &[isize; 3],
        expo1: f64,
        expo2: f64,
        cent1: &[f64; 3],
        cent2: &[f64; 3],
    ) -> Self {
        debug_assert!(l1[0] >= 0 && l1[1] >= 0 && l1[2] >= 0);
        debug_assert!(l2[0] >= 0 && l2[1] >= 0 && l2[2] >= 0);

        let i = [l1[0] as usize, l1[1] as usize, l1[2] as usize];
        let j = [l2[0] as usize, l2[1] as usize, l2[2] as usize];
        debug_assert!(i.iter().sum::<usize>() <= MAX_L);
        debug_assert!(j.iter().sum::<usize>() <= MAX_L);

        let p = expo1 + expo2;
        let inv_p = 1.0 / p;
        let cent = [
            (expo1 * cent1[0] + expo2 * cent2[0]) * inv_p,
            (expo1 * cent1[1] + expo2 * cent2[1]) * inv_p,
            (expo1 * cent1[2] + expo2 * cent2[2]) * inv_p,
        ];

        // K_ab = exp(-μ R_AB²): one exponential for all three axes.
        let d = [
            cent1[0] - cent2[0],
            cent1[1] - cent2[1],
            cent1[2] - cent2[2],
        ];
        let r2 = d[0].mul_add(d[0], d[1].mul_add(d[1], d[2] * d[2]));
        let k_ab = (-expo1 * expo2 * inv_p * r2).exp();

        let tmax = [i[0] + j[0], i[1] + j[1], i[2] + j[2]];
        let mut e = [[0.0_f64; MAX_T + 1]; 3];
        for k in 0..3 {
            let nt = tmax[k] + 1;
            let pref = if k == 0 { k_ab } else { 1.0 };
            mcd_e_1d(i[k], j[k], d[k], expo1, expo2, pref, &mut e[k][..nt]);
        }

        Self { p, cent, tmax, e }
    }
}

// ---------------------------------------------------------------------------
// 1D Hermite expansion coefficients
// ---------------------------------------------------------------------------

/// Fills `out[0..=i_max+j_max]` with E_t^{i_max, j_max} for one Cartesian axis.
///
/// `xab` = A_k − B_k for this axis; `pref` is folded into every coefficient (the
/// caller puts the pair's K_ab there for one axis and 1 for the other two).
#[inline]
fn mcd_e_1d(
    i_max: usize,
    j_max: usize,
    xab: f64,
    alpha: f64,
    beta: f64,
    pref: f64,
    out: &mut [f64],
) {
    debug_assert_eq!(out.len(), i_max + j_max + 1);
    if !mcd_e_1d_sp_fast(i_max, j_max, xab, alpha, beta, pref, out) {
        mcd_e_1d_dp(i_max, j_max, xab, alpha, beta, pref, out);
    }
}

/// Pair constants for one axis: (X_PA, X_PB, 1/2p).
#[inline(always)]
fn pair_constants(xab: f64, alpha: f64, beta: f64) -> (f64, f64, f64) {
    let inv_p = 1.0 / (alpha + beta);
    (
        -beta * xab * inv_p, // X_PA  (9.2.22)
        alpha * xab * inv_p, // X_PB  (9.2.23)
        0.5 * inv_p,
    )
}

/// Closed forms for i,j ∈ {0,1} — every s and p function. Returns `true` if the
/// case was handled.
#[inline(always)]
fn mcd_e_1d_sp_fast(
    i: usize,
    j: usize,
    xab: f64,
    alpha: f64,
    beta: f64,
    pref: f64,
    out: &mut [f64],
) -> bool {
    if i > 1 || j > 1 {
        return false;
    }
    let (xpa, xpb, inv_2p) = pair_constants(xab, alpha, beta);
    match (i, j) {
        // E_0^{00} = K_ab                                              (9.5.8)
        (0, 0) => out[0] = pref,
        // E_0^{10} = X_PA K,   E_1^{10} = K/2p
        (1, 0) => {
            out[0] = xpa * pref;
            out[1] = inv_2p * pref;
        }
        // E_0^{01} = X_PB K,   E_1^{01} = K/2p
        (0, 1) => {
            out[0] = xpb * pref;
            out[1] = inv_2p * pref;
        }
        // E^{11} = (X_PA X_PB + 1/2p) K,  (X_PA + X_PB) K/2p,  K/4p²
        (1, 1) => {
            out[0] = (xpa * xpb + inv_2p) * pref;
            out[1] = (xpa + xpb) * inv_2p * pref;
            out[2] = inv_2p * inv_2p * pref;
        }
        _ => return false,
    }
    true
}

/// DP fallback for general (i_max, j_max) via the **two-term** McMurchie–Davidson
/// recurrences:
///
/// ```text
/// E_t^{ij}    = ( i E_{t-1}^{i-1,j} + j E_{t-1}^{i,j-1} ) / (2 p t) ,  t > 0   (9.5.14)
/// E_0^{i+1,j} = X_PA E_0^{ij} + E_1^{ij}                                       (9.5.15)
/// E_0^{i,j+1} = X_PB E_0^{ij} + E_1^{ij}                                       (9.5.16)
/// ```
///
/// Every element of the shell i+j = n depends only on shell n−1, so exactly two
/// shells are kept alive. A shell is stored as `(MAX_L+1) × (MAX_T+1)`, indexed by
/// `i` with `j = n − i`, which fits comfortably on the stack.
#[inline]
fn mcd_e_1d_dp(
    i_max: usize,
    j_max: usize,
    xab: f64,
    alpha: f64,
    beta: f64,
    pref: f64,
    out: &mut [f64],
) {
    let (xpa, xpb, inv_2p) = pair_constants(xab, alpha, beta);
    let ntot = i_max + j_max;

    const W: usize = MAX_T + 1;
    let mut buf_a = [0.0_f64; (MAX_L + 1) * W];
    let mut buf_b = [0.0_f64; (MAX_L + 1) * W];
    // Swap the *references*, not the arrays: swapping the arrays themselves would
    // memcpy a full shell every step.
    let (mut prev, mut curr) = (&mut buf_a[..], &mut buf_b[..]);

    // 1/(2 p t), t = 1..=ntot
    let mut inv_2pt = [0.0_f64; MAX_T + 1];
    for t in 1..=ntot {
        inv_2pt[t] = inv_2p / t as f64;
    }

    prev[0] = pref; // E_0^{00}

    for n in 1..=ntot {
        let i_lo = n.saturating_sub(j_max);
        let i_hi = i_max.min(n);
        for i in i_lo..=i_hi {
            let j = n - i;
            let dst = i * W;
            // Shell n−1 rows: (i−1, j) is stored at row i−1, (i, j−1) at row i.
            let row_a = i.saturating_sub(1) * W;
            let row_b = i * W;

            for t in 1..=n {
                let mut v = 0.0;
                if i > 0 {
                    v += i as f64 * prev[row_a + t - 1];
                }
                if j > 0 {
                    v += j as f64 * prev[row_b + t - 1];
                }
                curr[dst + t] = v * inv_2pt[t];
            }
            curr[dst] = if i > 0 {
                xpa * prev[row_a] + prev[row_a + 1]
            } else {
                xpb * prev[row_b] + prev[row_b + 1]
            };
        }
        core::mem::swap(&mut prev, &mut curr);
    }

    out.copy_from_slice(&prev[i_max * W..i_max * W + ntot + 1]);
}

// ---------------------------------------------------------------------------
// Hermite–Coulomb table R_tuv
// ---------------------------------------------------------------------------

/// Builds R_{tuv}(α, R_PQ) (9.9.9) on the box t ≤ lx, u ≤ ly, v ≤ lz into
/// `scr.rbox`, from the Boys functions via the auxiliary index N
/// (9.9.13)–(9.9.14) and the recurrences (9.9.18)–(9.9.20).
///
/// N is the fastest index of the auxiliary array, so each recurrence step is a
/// unit-stride run over N whose length is exactly the number of orders still
/// needed, Ltot − (t+u+v) + 1 — nothing is computed that is never read. The
/// shells of constant s = t+u+v are swept in three blocks, each lowering one
/// *fixed* index, so the inner loop carries no branches. Finally the N = 0 plane
/// is compacted so the contraction sees a contiguous v axis.
///
/// (A variant sweeping whole N-planes with (t,u,v) contiguous was tried: the runs
/// are longer, but it must compute the t+u+v+N > Ltot corner it never reads, and
/// measured ~1.3–1.5× slower across s…g.)
fn build_r(scr: &mut EriScratch, lx: usize, ly: usize, lz: usize, alpha: f64, pq: &[f64; 3], kernel: super::range_separated::CoulombKernel) {
    let (ny, nz) = (ly + 1, lz + 1);
    let nbox = (lx + 1) * ny * nz;
    let ltot = lx + ly + lz;
    let nn = ltot + 1;

    let t_arg = alpha * pq[0].mul_add(pq[0], pq[1].mul_add(pq[1], pq[2] * pq[2]));

    let mut fm = [0.0_f64; MAX_N + 1];
    debug_assert!(ltot < fm.len());
    kernel.boys_moments(alpha, t_arg, &mut fm[..nn]);

    let aux = &mut scr.aux[..nbox * nn];

    // R^N_{000} = (-2α)^N F_N(α R_PQ²)                                (9.9.14)
    let mut w = 1.0;
    for n in 0..nn {
        aux[n] = w * fm[n];
        w *= -2.0 * alpha;
    }

    /// Flat offset of (t,u,v) in units of `nn`.
    #[inline(always)]
    fn off(t: usize, u: usize, v: usize, ny: usize, nz: usize) -> usize {
        (t * ny + u) * nz + v
    }

    // The destination offset always exceeds both source offsets, which is what
    // makes the `split_at_mut` below legal.
    let t_plane = ny * nz * nn;
    let u_row = nz * nn;
    for s in 1..=ltot {
        let nmax = ltot - s;

        // block A: t ≥ 1, lower t  (9.9.18)
        for t in 1..=lx.min(s) {
            let rest = s - t;
            for u in rest.saturating_sub(lz)..=ly.min(rest) {
                let v = rest - u;
                let d = off(t, u, v, ny, nz) * nn;
                let s1 = d - t_plane;
                let (lo, hi) = aux.split_at_mut(d);
                rec_step(
                    &mut hi[..=nmax],
                    lo,
                    s1,
                    s1.wrapping_sub(t_plane),
                    pq[0],
                    t - 1,
                );
            }
        }

        // block B: t = 0, u ≥ 1, lower u  (9.9.19)
        for u in 1..=ly.min(s) {
            let v = s - u;
            if v > lz {
                continue;
            }
            let d = off(0, u, v, ny, nz) * nn;
            let s1 = d - u_row;
            let (lo, hi) = aux.split_at_mut(d);
            rec_step(
                &mut hi[..=nmax],
                lo,
                s1,
                s1.wrapping_sub(u_row),
                pq[1],
                u - 1,
            );
        }

        // block C: t = u = 0, lower v  (9.9.20)
        if s <= lz {
            let d = off(0, 0, s, ny, nz) * nn;
            let s1 = d - nn;
            let (lo, hi) = aux.split_at_mut(d);
            rec_step(&mut hi[..=nmax], lo, s1, s1.wrapping_sub(nn), pq[2], s - 1);
        }
    }

    // Compact the N = 0 plane.
    for b in 0..nbox {
        scr.rbox[b] = scr.aux[b * nn];
    }
}

/// One recurrence step: `dst[N] = x·src[base1 + N+1] + m·src[base2 + N+1]`.
/// `base2` is only touched when `m > 0`, so the leading term of each Cartesian
/// direction runs as a plain unit-stride scale.
#[inline(always)]
fn rec_step(dst: &mut [f64], src: &[f64], base1: usize, base2: usize, x: f64, m: usize) {
    let a = &src[base1 + 1..base1 + 1 + dst.len()];
    if m == 0 {
        for (d, s) in dst.iter_mut().zip(a) {
            *d = x * s;
        }
    } else {
        let mf = m as f64;
        let b = &src[base2 + 1..base2 + 1 + dst.len()];
        for ((d, s1), s2) in dst.iter_mut().zip(a).zip(b) {
            *d = x.mul_add(*s1, mf * s2);
        }
    }
}

// ---------------------------------------------------------------------------
// Primitive ERI
// ---------------------------------------------------------------------------

/// (ab|cd) over four unnormalised primitive Cartesian Gaussians, from precomputed
/// pair data. This evaluates (9.9.33)
///
/// ```text
/// g_abcd = 2π^{5/2}/(p q √(p+q)) Σ_tuv E^ab_tuv Σ_τνφ (-1)^{τ+ν+φ} E^cd_τνφ R_{t+τ,u+ν,v+φ}
/// ```
///
/// with the ket sum performed as three successive one-dimensional contractions.
pub fn eri_prim_hermite(scr: &mut EriScratch, ab: &HermitePair, cd: &HermitePair) -> f64 {
    eri_prim_hermite_with_kernel(scr, ab, cd, super::range_separated::CoulombKernel::Full)
}

/// Hermite ERI for a specified radial Coulomb kernel. The Gaussian pair
/// expansions and angular recurrences are unchanged: only the fundamental
/// Boys moments carry the erf/erfc separation. Distances are bohr and omega
/// is inverse bohr. Primitive coefficients and normalization remain owned by
/// the contracted caller, exactly as for the full-Coulomb entry point.
pub fn eri_prim_hermite_with_kernel(scr: &mut EriScratch, ab: &HermitePair, cd: &HermitePair, kernel: super::range_separated::CoulombKernel) -> f64 {
    let (p, q) = (ab.p, cd.p);
    let pq_sum = p + q;
    let alpha = p * q / pq_sum; // reduced exponent  (9.7.22)

    let pq = [
        ab.cent[0] - cd.cent[0],
        ab.cent[1] - cd.cent[1],
        ab.cent[2] - cd.cent[2],
    ];

    let [ax, ay, az] = ab.tmax;
    let [cx, cy, cz] = cd.tmax;
    let (lx, ly, lz) = (ax + cx, ay + cy, az + cz);

    let (nyr, nzr) = (ly + 1, lz + 1);
    let nbox = (lx + 1) * nyr * nzr;
    let nz1 = az + 1;
    let ny2 = ay + 1;
    let nstage = ((lx + 1) * nyr * nz1).max((ax + 1) * ny2 * nz1);
    scr.reserve(nbox, lx + ly + lz + 1, nstage);

    build_r(scr, lx, ly, lz, alpha, &pq, kernel);

    // Two kernels for the double sum of (9.9.33), picked by operation count:
    //
    //   direct : Nab · Ncd multiply-adds, nothing materialised
    //   staged : three 1D contractions, O(L⁴) flops but with buffer traffic
    //
    // Staged wins from about f functions upwards; below that the bookkeeping
    // costs more than the saved flops, so the crossover is decided here.
    let n_ab = (ax + 1) * ny2 * nz1;
    let n_cd = (cx + 1) * (cy + 1) * (cz + 1);
    let cost_direct = n_ab * n_cd;
    let cost_staged =
        (lx + 1) * nyr * nz1 * (cz + 1) + (lx + 1) * ny2 * nz1 * (cy + 1) + n_ab * (cx + 1) + n_ab;

    let sum = if cost_direct <= cost_staged {
        contract_direct(&scr.rbox[..nbox], ab, cd, nyr, nzr)
    } else {
        let EriScratch { rbox, t1, t2, .. } = scr;
        contract_staged(&rbox[..nbox], t1, t2, ab, cd, lx, nyr, nzr, ny2, nz1)
    };

    TWO_PI_POW_5_2 / (p * q * pq_sum.sqrt()) * sum
}

/// Direct evaluation of the double sum of (9.9.33). The innermost loop is a
/// unit-stride dot product over the ket's z index, so nothing is materialised.
/// The (-1)^{τ+ν+φ} of (9.9.33) is applied to scalars hoisted out of the inner
/// loops, never inside them.
fn contract_direct(r: &[f64], ab: &HermitePair, cd: &HermitePair, nyr: usize, nzr: usize) -> f64 {
    let [ax, ay, az] = ab.tmax;
    let [cx, cy, cz] = cd.tmax;
    let ez = &ab.e[2][..=az];
    let gz = &cd.e[2][..=cz];

    let mut sum = 0.0;
    for t in 0..=ax {
        let e_t = ab.e[0][t];
        if e_t == 0.0 {
            continue;
        }
        for tau in 0..=cx {
            let c_t = e_t * signed(cd.e[0][tau], tau);
            if c_t == 0.0 {
                continue;
            }
            let row_t = (t + tau) * nyr;
            let mut acc_x = 0.0;
            for u in 0..=ay {
                let e_u = ab.e[1][u];
                if e_u == 0.0 {
                    continue;
                }
                for nu in 0..=cy {
                    let c_u = e_u * signed(cd.e[1][nu], nu);
                    if c_u == 0.0 {
                        continue;
                    }
                    let base = (row_t + u + nu) * nzr;
                    let mut acc_z = 0.0;
                    for (v, &e_v) in ez.iter().enumerate() {
                        let seg = &r[base + v..base + v + cz + 1];
                        let mut d = 0.0;
                        for (phi, (g, sv)) in gz.iter().zip(seg).enumerate() {
                            d += signed(*g, phi) * sv;
                        }
                        acc_z += e_v * d;
                    }
                    acc_x += c_u * acc_z;
                }
            }
            sum += c_t * acc_x;
        }
    }
    sum
}

/// (-1)^k x, used to absorb the ket sign of (9.9.33).
#[inline(always)]
fn signed(x: f64, k: usize) -> f64 {
    if k & 1 == 0 {
        x
    } else {
        -x
    }
}

/// Staged evaluation of the same double sum: fold the ket's z, then y, then x
/// index, each as a unit-stride axpy. O(L⁴) instead of O(L⁶); used for high L.
#[allow(clippy::too_many_arguments)]
fn contract_staged(
    r: &[f64],
    t1: &mut [f64],
    t2: &mut [f64],
    ab: &HermitePair,
    cd: &HermitePair,
    lx: usize,
    nyr: usize,
    nzr: usize,
    ny2: usize,
    nz1: usize,
) -> f64 {
    let ax = ab.tmax[0];
    let [cx, cy, cz] = cd.tmax;

    // stage 1: t1[(t·nyr + u)·nz1 + v'] = Σ_φ (-1)^φ E^cd_z[φ] R[t, u, v'+φ]
    for tu in 0..(lx + 1) * nyr {
        let (d0, s0) = (tu * nz1, tu * nzr);
        t1[d0..d0 + nz1].fill(0.0);
        for phi in 0..=cz {
            let c = signed(cd.e[2][phi], phi);
            if c == 0.0 {
                continue;
            }
            for (d, x) in t1[d0..d0 + nz1]
                .iter_mut()
                .zip(&r[s0 + phi..s0 + phi + nz1])
            {
                *d += c * x;
            }
        }
    }

    // stage 2: t2[(t·ny2 + u')·nz1 + v'] = Σ_ν (-1)^ν E^cd_y[ν] t1[t, u'+ν, v']
    for t in 0..=lx {
        for up in 0..ny2 {
            let d0 = (t * ny2 + up) * nz1;
            t2[d0..d0 + nz1].fill(0.0);
            for nu in 0..=cy {
                let c = signed(cd.e[1][nu], nu);
                if c == 0.0 {
                    continue;
                }
                let s0 = (t * nyr + up + nu) * nz1;
                for (d, x) in t2[d0..d0 + nz1].iter_mut().zip(&t1[s0..s0 + nz1]) {
                    *d += c * x;
                }
            }
        }
    }

    // stage 3: t1[(t'·ny2 + u')·nz1 + v'] = Σ_τ (-1)^τ E^cd_x[τ] t2[t'+τ, u', v']
    let plane = ny2 * nz1;
    for tp in 0..=ax {
        let d0 = tp * plane;
        t1[d0..d0 + plane].fill(0.0);
        for tau in 0..=cx {
            let c = signed(cd.e[0][tau], tau);
            if c == 0.0 {
                continue;
            }
            let s0 = (tp + tau) * plane;
            for (d, x) in t1[d0..d0 + plane].iter_mut().zip(&t2[s0..s0 + plane]) {
                *d += c * x;
            }
        }
    }

    // final bra contraction
    let mut sum = 0.0;
    for t in 0..=ax {
        let e_t = ab.e[0][t];
        if e_t == 0.0 {
            continue;
        }
        for u in 0..ny2 {
            let c = e_t * ab.e[1][u];
            if c == 0.0 {
                continue;
            }
            let base = (t * ny2 + u) * nz1;
            let mut dot = 0.0;
            for (e_v, g_v) in ab.e[2][..nz1].iter().zip(&t1[base..base + nz1]) {
                dot += e_v * g_v;
            }
            sum += c * dot;
        }
    }
    sum
}

/// (ab|cd) over four unnormalised primitive Cartesian Gaussians.
///
/// Convenience wrapper that builds both `HermitePair`s; in production loops
/// prefer building the pairs once through the contracted ERI engine.
#[allow(clippy::too_many_arguments)]
pub fn eri_prim_gau_mcmurchie_davidson(
    scr: &mut EriScratch,
    l1: &[isize; 3],
    l2: &[isize; 3],
    l3: &[isize; 3],
    l4: &[isize; 3],
    expo1: f64,
    expo2: f64,
    expo3: f64,
    expo4: f64,
    cent1: &[f64; 3],
    cent2: &[f64; 3],
    cent3: &[f64; 3],
    cent4: &[f64; 3],
) -> f64 {
    let ab = HermitePair::new(l1, l2, expo1, expo2, cent1, cent2);
    let cd = HermitePair::new(l3, l4, expo3, expo4, cent3, cent4);
    eri_prim_hermite(scr, &ab, &cd)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn primitive(angular: [[isize; 3]; 4], exponents: [f64; 4], centers: [[f64; 3]; 4]) -> f64 {
        eri_prim_gau_mcmurchie_davidson(
            &mut EriScratch::new(),
            &angular[0],
            &angular[1],
            &angular[2],
            &angular[3],
            exponents[0],
            exponents[1],
            exponents[2],
            exponents[3],
            &centers[0],
            &centers[1],
            &centers[2],
            &centers[3],
        )
    }

    #[test]
    fn matches_independent_cartesian_reference_values() {
        let exponents = [0.8, 1.1, 0.6, 1.7];
        let centers = [
            [0.1, -0.2, 0.3],
            [0.9, 0.4, -0.1],
            [-0.5, 0.8, 0.2],
            [0.3, -0.6, 0.7],
        ];
        let cases = [
            (
                [[0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0]],
                5.295_141_560_809_157e-1,
            ),
            (
                [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 0, 0]],
                1.579_621_386_557_156e-3,
            ),
            (
                [[2, 0, 0], [1, 1, 0], [0, 1, 1], [0, 0, 2]],
                1.887_606_966_404_352e-4,
            ),
            (
                [[3, 0, 0], [1, 1, 1], [2, 0, 1], [0, 3, 0]],
                -2.674_765_395_299_225e-4,
            ),
        ];

        for (angular, reference) in cases {
            let value = primitive(angular, exponents, centers);
            let relative_error = (value - reference).abs() / reference.abs();
            assert!(
                relative_error < 1.0e-11,
                "{angular:?}: {value} vs {reference}"
            );
        }
    }

    #[test]
    fn reused_scratch_matches_fresh_scratch() {
        let exponents = [0.8, 1.1, 0.6, 1.7];
        let centers = [
            [0.1, -0.2, 0.3],
            [0.9, 0.4, -0.1],
            [-0.5, 0.8, 0.2],
            [0.3, -0.6, 0.7],
        ];
        let angular_sets = [
            [[3, 0, 0], [1, 1, 1], [2, 0, 1], [0, 3, 0]],
            [[0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0]],
            [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 0, 0]],
        ];
        let mut scratch = EriScratch::new();

        for angular in angular_sets {
            let reused = eri_prim_gau_mcmurchie_davidson(
                &mut scratch,
                &angular[0],
                &angular[1],
                &angular[2],
                &angular[3],
                exponents[0],
                exponents[1],
                exponents[2],
                exponents[3],
                &centers[0],
                &centers[1],
                &centers[2],
                &centers[3],
            );
            let fresh = primitive(angular, exponents, centers);
            assert!((reused - fresh).abs() <= 1.0e-15 * fresh.abs());
        }
    }
}
