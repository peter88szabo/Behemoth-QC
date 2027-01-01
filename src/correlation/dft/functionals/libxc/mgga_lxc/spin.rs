//! Polarized partials missing in the bundled LibXC (r²SCAN third and
//! fourth, TPSS and revTPSS fourth). Derivatives are for n epsilon_xc
//! in atomic units. Respect the same spin thresholds and piecewise branches
//! as work_mgga_inc.c and the corresponding Maple definitions. A spin
//! derivative cannot be recovered by scaling a charge-only derivative
//! except for the exact spin decomposition of the exchange term.
//!
//! The correlation depends on both densities. Only the *total* tau
//! appears, and in r²SCAN only the total gradient squared is needed.
//! Differentiate in these reduced coordinates, then expand the linear
//! map back to the seven spin invariants. No finite differences enter.
mod correlation;
use super::super::{
    spin_lxc::{spin_index, tuples, SpinHigher},
    MggaThirdDerivativeOutput,
};
use super::{scan, taylor::Series, LibxcMgga};
use anyhow::{ensure, Result};
use std::sync::OnceLock;

/// Map each spin partial (colex rank) to its monomial and chain factor.
/// All products through degree four are shared by all grid points.
pub(super) struct Layout {
    pub products: Vec<[u8; 3]>,
    k: Vec<(usize, usize, f64)>,
    l: Vec<(usize, usize, f64)>,
}
/// Base-sixteen encoding of a multi-index. Multiplication adds multi-indices
/// without carries at the retained orders. The first n coefficients after
/// the constant are the independent variables in their physical order.
fn build(n: usize, size: usize) -> Layout {
    let code = |t: &[usize]| t.iter().map(|&i| 1_u32 << (4 * i)).sum::<u32>();
    let mut list = vec![0];
    list.extend(tuples::<1>(n).iter().map(|v| code(v)));
    list.extend(tuples::<2>(n).iter().map(|v| code(v)));
    list.extend(tuples::<3>(n).iter().map(|v| code(v)));
    list.extend(tuples::<4>(n).iter().map(|v| code(v)));
    assert_eq!(list.len(), size);
    let lookup = list
        .iter()
        .enumerate()
        .map(|(i, &t)| (t, i))
        .collect::<std::collections::BTreeMap<_, _>>();
    let mut products = vec![];
    for (i, &a) in list.iter().enumerate() {
        for (j, &b) in list.iter().enumerate() {
            if let Some(&k) = lookup.get(&(a + b)) {
                products.push([i as u8, j as u8, k as u8]);
            }
        }
    }
    // Each product splits a monomial of degree at most four between
    // two n-variable factors. A carry from t^4*t^4 would violate this.
    assert_eq!(products.len(), if n == 4 { 495 } else { 1820 });
    // sigma = sigma_aa + 2 sigma_ab + sigma_bb. The spin-tau
    // coefficients are one. Restore the *reduced* variable factorial.
    let map = if n == 4 {
        [0, 1, 2, 2, 2, 3, 3]
    } else {
        [0, 1, 2, 3, 4, 5, 5]
    };
    let pull = |t: &[usize], idx: usize| {
        let mut factor = 1.;
        let mut counts = [0; 6];
        let mut key = 0_u32;
        for &a in t {
            let b = map[a];
            key += 1_u32 << (4 * b);
            counts[b] += 1;
            factor *= counts[b] as f64;
            if n == 4 && a == 3 {
                factor *= 2.;
            }
        }
        (idx, lookup[&key], factor)
    };
    Layout {
        products,
        k: tuples::<3>(7)
            .into_iter()
            .map(|t| pull(&t, spin_index(t)))
            .collect(),
        l: tuples::<4>(7)
            .into_iter()
            .map(|t| pull(&t, spin_index(t)))
            .collect(),
    }
}
/// C(8,4)=70 for r²SCAN and C(10,4)=210 for TPSS. The same constant
/// dimensions are used at compile time in the Taylor algebra.
pub(super) fn layout(size: usize) -> &'static Layout {
    static FOUR: OnceLock<Layout> = OnceLock::new();
    static SIX: OnceLock<Layout> = OnceLock::new();
    match size {
        70 => FOUR.get_or_init(|| build(4, size)),
        210 => SIX.get_or_init(|| build(6, size)),
        _ => unreachable!("unknown spin Taylor space"),
    }
}
/// Restore the mixed partials of a correlation energy density.
fn accumulate<const N: usize>(e: Series<N>, out: &mut SpinHigher, fourth: bool) {
    let map = layout(N);
    for &(i, j, a) in &map.k {
        out.k[i] += a * e.0[j];
    }
    if fourth {
        for &(i, j, a) in &map.l {
            out.l[i] += a * e.0[j];
        }
    }
}

/// Spin scaling gives E_x[n_a,n_b] = (E_x[2 n_a]+E_x[2 n_b])/2.
/// Invariant factors for (n,sigma,tau) are (2,4,2) on every leg.
fn exchange(y: [f64; 7], w: f64, out: &mut SpinHigher, fourth: bool) -> Result<()> {
    for s in 0..2 {
        let map = [s, 2 + 2 * s, 5 + s];
        let (n, g, t) = (2. * y[s], 4. * y[2 + 2 * s], 2. * y[5 + s]);
        if n <= 2e-11 {
            continue;
        }
        ensure!(
            !fourth || !scan::at_join(n, g, t),
            "r²SCAN has no unique fourth derivative at the exchange switch"
        );
        let p = scan::energy(n, g, t, true, false, w, 0.);
        // The restricted series enumerates monomials in lexicographic
        // order. Restore the ordinary partial before applying spin scaling.
        let mut ik = 0;
        let mut il = 0;
        let k = p.derivatives::<10>(3);
        let l = p.derivatives::<15>(4);
        for a in 0..3 {
            for b in a..3 {
                for c in b..3 {
                    let scale = |i: usize| if i == 1 { 4. } else { 2. };
                    let w = 0.5 * scale(a) * scale(b) * scale(c);
                    out.k[spin_index([map[a], map[b], map[c]])] += w * k[ik];
                    ik += 1;
                    if fourth {
                        for d in c..3 {
                            out.l[spin_index([map[a], map[b], map[c], map[d]])] +=
                                w * scale(d) * l[il];
                            il += 1;
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

impl LibxcMgga {
    /// Accumulate spin r²SCAN, r²SCANh/0/50, or (rev)TPSS correlation.
    /// Semilocal exchange in a global hybrid carries its own (1-ax).
    /// The nonlocal Fock terms are differentiated by the integral code.
    pub(in crate::correlation::dft::functionals::libxc) fn spin_series(
        &self,
        y: [f64; 7],
        d: &mut SpinHigher,
        fourth: bool,
    ) -> Result<()> {
        match self.number {
            497 => exchange(y, 1., d, fourth)?,
            498 | 659..=661 => {
                if self.number != 498 {
                    exchange(y, 1. - self.handle.exact_exchange_fraction(), d, fourth)?;
                }
                accumulate(correlation::r2scan(y, fourth)?, d, fourth);
            }
            231 | 241 | 396 | 457 | 458 => accumulate(
                correlation::tpss(y, matches!(self.number, 241 | 458)),
                d,
                fourth,
            ),
            _ => unreachable!("checked spin meta-GGA model"),
        }
        ensure!(
            d.k.iter().chain(d.l.iter()).all(|v| v.is_finite()),
            "non-finite polarized high derivative of {}",
            self.name
        );
        Ok(())
    }

    /// Convert symmetric colex order to the packed LibXC interface used
    /// by the spin-polarized ground and excited gradient drivers.
    pub(in crate::correlation::dft::functionals::libxc) fn r2scan_spin_kxc(
        &self,
        y: [f64; 7],
    ) -> Result<MggaThirdDerivativeOutput> {
        let mut d = SpinHigher::zero();
        self.spin_series(y, &mut d, false)?;
        let get = |i, j, k| d.k[spin_index([i, j, k])];
        let rr = [[0, 0], [0, 1], [1, 1]];
        let ss = [[2, 2], [2, 3], [2, 4], [3, 3], [3, 4], [4, 4]];
        let cube = |i| {
            [
                get(i, i, i),
                get(i, i, i + 1),
                get(i, i + 1, i + 1),
                get(i + 1, i + 1, i + 1),
            ]
        };
        Ok(MggaThirdDerivativeOutput {
            v3rho3: cube(0),
            v3rho2sigma: std::array::from_fn(|i| get(rr[i / 3][0], rr[i / 3][1], 2 + i % 3)),
            v3rho2tau: std::array::from_fn(|i| get(rr[i / 2][0], rr[i / 2][1], 5 + i % 2)),
            v3rhosigma2: std::array::from_fn(|i| get(i / 6, ss[i % 6][0], ss[i % 6][1])),
            v3rhosigmatau: std::array::from_fn(|i| get(i / 6, 2 + i / 2 % 3, 5 + i % 2)),
            v3rhotau2: std::array::from_fn(|i| get(i / 3, 5 + rr[i % 3][0], 5 + rr[i % 3][1])),
            v3sigma3: [
                get(2, 2, 2),
                get(2, 2, 3),
                get(2, 2, 4),
                get(2, 3, 3),
                get(2, 3, 4),
                get(2, 4, 4),
                get(3, 3, 3),
                get(3, 3, 4),
                get(3, 4, 4),
                get(4, 4, 4),
            ],
            v3sigma2tau: std::array::from_fn(|i| get(ss[i / 2][0], ss[i / 2][1], 5 + i % 2)),
            v3sigmatau2: std::array::from_fn(|i| {
                get(2 + i / 3, 5 + rr[i % 3][0], 5 + rr[i % 3][1])
            }),
            v3tau3: cube(5),
        })
    }
}
