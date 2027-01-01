//! Analytic Obara–Saika vertical recurrences with two rolling Boys planes.
//!
//! Only the scalar (ss|ss)^m seed has a nonlinear dependence on geometry.
//! All other coefficients multiplying an integral are affine displacements
//! or constants at fixed exponents. We carry those sparse derivatives
//! explicitly instead of multiplying two full Hessians at every raise.
//! See Obara and Saika, JCP 84, 3963 (1986), DOI 10.1063/1.450106.

use super::centers::{packed, IntegralDerivatives as Jet};
use crate::integrals::eri_mcmurchie::MAX_L;
use crate::integrals::eri_obara_saika::{n_cart_cum, CartTable, OsShell};
use crate::integrals::eri_obara_saika_primitive::OsPrimitivePair;
use crate::integrals::range_separated::CoulombKernel;
use crate::numeric::boys::boys_sequence_eri;

// 2 pi^(5/2) for unnormalized primitive (ss|ss). Shell pair coefficients
// already contain both radial normalizations, attenuation, and a 1/p.
const TWO_PI_POW_5_2: f64 = 34.986_836_655_249_725;

/// Cartesian vector in bohr with the *same* coefficients on all three
/// axes. slope[k] = d value[i]/d R_{k,i}, off-axis derivatives vanish.
/// The dependent slot may be present but only the first N/3 are read.
#[derive(Clone, Copy)]
pub(super) struct Affine {
    pub(super) value: [f64; 3],
    pub(super) slope: [f64; 3],
}

impl Affine {
    /// Displacements are formed before multiplication by exponents. Equal
    /// positions and equal displacement owners are different conditions.
    pub(super) fn difference(a: &OsShell, b: &OsShell, ia: usize, ib: usize) -> Self {
        Self {
            value: std::array::from_fn(|i| a.cent[i] - b.cent[i]),
            slope: std::array::from_fn(|i| f64::from(i == ia) - f64::from(i == ib)),
        }
    }

    /// Take a linear combination without differentiating exponent ratios.
    fn axpy(&mut self, scale: f64, other: &Self) {
        for i in 0..3 {
            self.value[i] += scale * other.value[i];
            self.slope[i] += scale * other.slope[i];
        }
    }

    /// Rescale a displacement, including its response to nuclear motion.
    pub(super) fn scaled(self, scale: f64) -> Self {
        Self {
            value: self.value.map(|x| scale * x),
            slope: self.slope.map(|x| scale * x),
        }
    }

    /// Accumulate w |X|² with its two derivatives, using the diagonal
    /// Cartesian form of the second derivative 2 w X'_a X'_b.
    fn add_norm2<const N: usize, const H: usize>(&self, w: f64, out: &mut Jet<N, H>) {
        for axis in 0..3 {
            out.value += w * self.value[axis] * self.value[axis];
            for a in 0..N / 3 {
                let x = 2. * w * self.slope[a];
                out.gradient[3 * a + axis] += x * self.value[axis];
                if H == 0 {
                    continue;
                }
                for b in 0..=a {
                    out.curvature[packed(3 * a + axis, 3 * b + axis)] += x * self.slope[b];
                }
            }
        }
    }

    /// Add coefficient[i] times an integral and both cross terms of the
    /// second product rule. Each gradient contributes to one row/column.
    /// On a diagonal both contributions belong to the same packed entry.
    #[inline]
    pub(super) fn add_product<const N: usize, const H: usize>(
        &self,
        axis: usize,
        x: &Jet<N, H>,
        out: &mut Jet<N, H>,
    ) {
        // A zero displacement removes only the value-scaled term. In
        // particular the two derivative cross terms can remain nonzero.
        if self.value[axis] != 0. {
            out.axpy(self.value[axis], x);
        }
        for a in 0..N / 3 {
            let slope = self.slope[a];
            if slope == 0. {
                continue;
            }
            let i = 3 * a + axis;
            out.gradient[i] += slope * x.value;
            if H == 0 {
                continue;
            }
            for j in 0..N {
                out.curvature[packed(i, j)] += slope * x.gradient[j];
            }
            out.curvature[packed(i, i)] += slope * x.gradient[i];
        }
    }
}

/// K exp(s) F_m(T) with the Gaussian attenuation exp(s) already included in
/// prefactor. s is the logarithm of the attenuation **only**, so a negative
/// contraction coefficient is allowed. At fixed range separation and rho,
/// dF_m/dT=-F_(m+1) and d²F_m/dT²=F_(m+2) hold on either radial interval.
#[inline]
fn fundamental<const N: usize, const H: usize>(
    prefactor: f64,
    s: &Jet<N, H>,
    t: &Jet<N, H>,
    f: &[f64],
) -> Jet<N, H> {
    let v = prefactor * f[0];
    let d = -prefactor * f[1];
    let h = prefactor * f[2];
    let mut out = Jet::ZERO;
    out.value = v;
    for i in 0..N {
        out.gradient[i] = v * s.gradient[i] + d * t.gradient[i];
        if H == 0 {
            continue;
        }
        for j in 0..=i {
            let k = i * (i + 1) / 2 + j;
            out.curvature[k] = v * (s.curvature[k] + s.gradient[i] * s.gradient[j])
                + d * (t.curvature[k]
                    + s.gradient[i] * t.gradient[j]
                    + s.gradient[j] * t.gradient[i])
                + h * t.gradient[i] * t.gradient[j];
        }
    }
    out
}

/// Reusable (a0|c0)^m planes with bra index contiguous. An m-plane
/// depends only on m+1 and lower angular indices of itself. Memory is
/// independent of the number of primitive quartets and Boys orders.
#[derive(Default)]
pub(super) struct Vertical<const N: usize, const H: usize> {
    current: Vec<Jet<N, H>>,
    higher: Vec<Jet<N, H>>,
    contracted: Vec<Jet<N, H>>,
}

impl<const N: usize, const H: usize> Vertical<N, H> {
    /// Contract all radial products for (a0|c0), 0<=|a|<=lab and
    /// 0<=|c|<=lcd. A value-only ERI or angular zero is not a bound on
    /// its derivatives. This implementation deliberately does no screening.
    pub(super) fn contract(
        &mut self,
        table: &CartTable,
        angular: [usize; 2],
        pairs: [&[OsPrimitivePair]; 2],
        vectors: [Affine; 3],
        kernel: CoulombKernel,
    ) -> &[Jet<N, H>] {
        let n = n_cart_cum(angular[0]) * n_cart_cum(angular[1]);
        self.current.resize(n, Jet::ZERO);
        self.higher.resize(n, Jet::ZERO);
        self.contracted.resize(n, Jet::ZERO);
        self.contracted.fill(Jet::ZERO);
        for bra in pairs[0] {
            for ket in pairs[1] {
                self.primitive(table, angular, bra, ket, vectors, kernel);
            }
        }
        &self.contracted
    }

    /// Add one primitive quartet to the m=0 plane. P and Q denote product
    /// centres, W=(pP+qQ)/(p+q). A raise on A couples to P-A and W-P,
    /// while one on C couples to Q-C and W-Q. The last term of the latter
    /// couples both sides and therefore reads m+1, never m.
    fn primitive(
        &mut self,
        table: &CartTable,
        [lab, lcd]: [usize; 2],
        bra: &OsPrimitivePair,
        ket: &OsPrimitivePair,
        [ab, cd, ac]: [Affine; 3],
        kernel: CoulombKernel,
    ) {
        let p = bra.exponent_sum;
        let q = ket.exponent_sum;
        let inv = (p + q).recip();
        let rho = p * (q * inv);
        let bp = bra.second_exponent * bra.inverse_exponent_sum;
        let dq = ket.second_exponent * ket.inverse_exponent_sum;
        let pa = ab.scaled(-bp);
        let qc = cd.scaled(-dq);
        let mut pq = ac;
        pq.axpy(1., &pa);
        pq.axpy(-1., &qc);
        let wp = pq.scaled(-q * inv);
        let wq = pq.scaled(p * inv);
        let mut s = Jet::<N, H>::ZERO;
        ab.add_norm2(-(p - bra.second_exponent) * bp, &mut s);
        cd.add_norm2(-(q - ket.second_exponent) * dq, &mut s);
        let mut t = Jet::<N, H>::ZERO;
        pq.add_norm2(rho, &mut t);
        let prefactor = TWO_PI_POW_5_2
            * bra.coefficient_times_inverse_exponent_sum
            * ket.coefficient_times_inverse_exponent_sum
            * inv.sqrt();
        let l = lab + lcd;
        let mut boys = [0.; 4 * MAX_L + 3];
        if kernel == CoulombKernel::Full {
            boys_sequence_eri(l + 2, t.value, &mut boys[..=l + 2]);
        } else {
            kernel.boys_moments(rho, t.value, &mut boys[..=l + 2]);
        }
        let na = n_cart_cum(lab);
        let cur = &mut self.current;
        let hi = &mut self.higher;
        for m in (0..=l).rev() {
            cur[0] = fundamental(prefactor, &s, &t, &boys[m..]);
            let available = l - m;
            for a in 1..n_cart_cum(lab.min(available)) {
                let i = raise_axis(table.comp[a]);
                let u = table.down[a][i] as usize;
                let mut x = Jet::ZERO;
                pa.add_product(i, &cur[u], &mut x);
                wp.add_product(i, &hi[u], &mut x);
                if table.comp[u][i] != 0 {
                    let v = table.down[u][i] as usize;
                    let k = 0.5 * bra.inverse_exponent_sum * f64::from(table.comp[u][i]);
                    x.axpy(k, &cur[v]);
                    x.axpy(-k * q * inv, &hi[v]);
                }
                cur[a] = x;
            }
            for c in 1..n_cart_cum(lcd.min(available)) {
                let i = raise_axis(table.comp[c]);
                let u = table.down[c][i] as usize;
                let width = n_cart_cum(lab.min(available - table.lsum[c] as usize));
                for a in 0..width {
                    let mut x = Jet::ZERO;
                    qc.add_product(i, &cur[u * na + a], &mut x);
                    wq.add_product(i, &hi[u * na + a], &mut x);
                    if table.comp[u][i] != 0 {
                        let v = table.down[u][i] as usize;
                        let k = 0.5 * ket.inverse_exponent_sum * f64::from(table.comp[u][i]);
                        x.axpy(k, &cur[v * na + a]);
                        x.axpy(-k * p * inv, &hi[v * na + a]);
                    }
                    if table.comp[a][i] != 0 {
                        let v = table.down[a][i] as usize;
                        x.axpy(0.5 * inv * f64::from(table.comp[a][i]), &hi[u * na + v]);
                    }
                    cur[c * na + a] = x;
                }
            }
            std::mem::swap(cur, hi);
        }
        for (sum, term) in self.contracted.iter_mut().zip(hi.iter()) {
            sum.axpy(1., term);
        }
    }
}

/// Pick a nonzero exponent. Dense Cartesian ordering puts each lowered
/// state in a strictly earlier shell, including when two axes tie.
#[inline]
fn raise_axis(l: [u8; 3]) -> usize {
    if l[0] != 0 {
        0
    } else if l[1] != 0 {
        1
    } else {
        2
    }
}
