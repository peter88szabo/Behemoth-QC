//! Polarized LibXC derivatives of n*epsilon_xc for spin-conserving TDDFT.
//!
//! The physical invariants, in order, are the two densities, three gradient
//! dot products and optionally two positive kinetic densities. The C ABI
//! also includes the two Laplacians. Allocate those blocks even though
//! Laplacian-dependent models are refused by the SCF adapter.
//! See the bundled xc.h and xc_dimensions assignments in the generated
//! LibXC functionals. Every output buffer is a separate contiguous block.
use super::{ffi, FunctionalHandle, LibxcAssembledMgga, LibxcGga, LibxcMgga};
use anyhow::{ensure, Result};
use std::sync::OnceLock;

/// Symmetric derivatives in packed invariant indices, no permutation
/// factors. The number of independent kxc/lxc components for seven
/// invariants is C(9,3) = 84 and C(10,4) = 210.
#[derive(Clone)]
pub(crate) struct SpinHigher {
    pub k: [f64; 84],
    pub l: [f64; 210],
}

impl SpinHigher {
    /// Add partials of individual functional components before projecting
    /// into Cartesian densities. All inputs are in Hartree atomic units.
    pub(crate) fn zero() -> Self {
        Self {
            k: [0.; 84],
            l: [0.; 210],
        }
    }
}

/// Enumerate nondecreasing tuples of length D in lexicographic order.
/// LibXC stores the last index fastest within each type of partial.
pub(super) fn tuples<const D: usize>(n: usize) -> Vec<[usize; D]> {
    let mut t = [0; D];
    let mut out = Vec::new();
    loop {
        out.push(t);
        let Some(i) = (0..D).rev().find(|&j| t[j] + 1 < n) else {
            break;
        };
        let next = t[i] + 1;
        t[i..].fill(next);
    }
    out
}

/// Rank a symmetric tuple in colex order by the combinatorial number
/// system. This order makes the GGA block a prefix of the meta-GGA one.
#[inline]
pub(crate) fn spin_index<const D: usize>(mut t: [usize; D]) -> usize {
    t.sort_unstable();
    let mut value = t[0] + t[1] * (t[1] + 1) / 2 + t[2] * (t[2] + 1) * (t[2] + 2) / 6;
    if D == 4 {
        let i = t[3];
        value += i * (i + 1) * (i + 2) * (i + 3) / 24;
    }
    value
}

/// First group by rho/sigma/lapl/tau derivative types, then preserve the
/// lexicographic component ordering within each block. None represents
/// a Laplacian partial. Including those slots is essential for ABI safety.
fn layout<const D: usize>(tau: bool) -> Vec<Vec<Option<usize>>> {
    let kinds = if tau { 4 } else { 2 };
    let tags = [0, 0, 1, 1, 1, 2, 2, 3, 3];
    let keys = tuples::<D>(kinds);
    let mut out = vec![Vec::new(); keys.len()];
    for t in tuples::<D>(if tau { 9 } else { 5 }) {
        let tag = t.map(|i| tags[i]);
        let block = keys.binary_search(&tag).expect("sorted invariant types");
        out[block].push(
            (!tag.contains(&2)).then(|| spin_index(t.map(|i| if i > 6 { i - 2 } else { i }))),
        );
    }
    out
}

type Maps = (Vec<Vec<Option<usize>>>, Vec<Vec<Option<usize>>>);

/// Per-handle capability. A restricted Taylor implementation cannot
/// supply derivatives with respect to the spin magnetization.
fn supported(h: &FunctionalHandle) -> bool {
    let need = ffi::XC_FLAGS_HAVE_KXC | ffi::XC_FLAGS_HAVE_LXC | ffi::XC_FLAGS_HAVE_FXC;
    h.flags() & need == need
}

/// Compute the polarized third and fourth partials once per molecular
/// batch. The sigma_ab argument is a single dot product, without a 2.
fn add(
    h: &FunctionalHandle,
    tau: bool,
    y: &[Vec<f64>; 7],
    w: f64,
    out: &mut [SpinHigher],
) -> Result<()> {
    static GGA: OnceLock<Maps> = OnceLock::new();
    static MGGA: OnceLock<Maps> = OnceLock::new();
    let n = out.len();
    ensure!(
        supported(h) && y[..if tau { 7 } else { 5 }].iter().all(|a| a.len() == n),
        "invalid spin XC derivative input or missing analytical partials"
    );
    if n == 0 || w == 0. {
        return Ok(());
    }
    let pack = |i: usize, d: usize| {
        (0..n)
            .flat_map(|p| y[i..i + d].iter().map(move |a| a[p]))
            .collect::<Vec<_>>()
    };
    let (rho, sigma) = (pack(0, 2), pack(2, 3));
    let maps = if tau { &MGGA } else { &GGA };
    let (km, lm) = maps.get_or_init(|| (layout::<3>(tau), layout::<4>(tau)));
    let alloc = |m: &[Vec<Option<usize>>]| {
        m.iter()
            .map(|b| vec![0.; n * b.len()])
            .collect::<Vec<Vec<f64>>>()
    };
    let (mut kb, mut lb) = (alloc(km), alloc(lm));
    let ptr = |v: &mut [Vec<f64>]| v.iter_mut().map(Vec::as_mut_ptr).collect::<Vec<_>>();
    let (k, l) = (ptr(&mut kb), ptr(&mut lb));
    // SAFETY: polarized handles read 2,3[,2,2] components per point.
    // The block layouts enumerate all symmetric derivatives of these
    // arguments (including every Laplacian slot). No output buffers
    // overlap and both tables outlive the calls.
    unsafe {
        if tau {
            let lapl = vec![0.; 2 * n];
            let kinetic = pack(5, 2);
            ffi::xc_mgga_kxc(
                h.pointer,
                n,
                rho.as_ptr(),
                sigma.as_ptr(),
                lapl.as_ptr(),
                kinetic.as_ptr(),
                k[0],
                k[1],
                k[2],
                k[3],
                k[4],
                k[5],
                k[6],
                k[7],
                k[8],
                k[9],
                k[10],
                k[11],
                k[12],
                k[13],
                k[14],
                k[15],
                k[16],
                k[17],
                k[18],
                k[19],
            );
            ffi::xc_mgga_lxc(
                h.pointer,
                n,
                rho.as_ptr(),
                sigma.as_ptr(),
                lapl.as_ptr(),
                kinetic.as_ptr(),
                l[0],
                l[1],
                l[2],
                l[3],
                l[4],
                l[5],
                l[6],
                l[7],
                l[8],
                l[9],
                l[10],
                l[11],
                l[12],
                l[13],
                l[14],
                l[15],
                l[16],
                l[17],
                l[18],
                l[19],
                l[20],
                l[21],
                l[22],
                l[23],
                l[24],
                l[25],
                l[26],
                l[27],
                l[28],
                l[29],
                l[30],
                l[31],
                l[32],
                l[33],
                l[34],
            );
        } else {
            ffi::xc_gga_kxc(
                h.pointer,
                n,
                rho.as_ptr(),
                sigma.as_ptr(),
                k[0],
                k[1],
                k[2],
                k[3],
            );
            ffi::xc_gga_lxc(
                h.pointer,
                n,
                rho.as_ptr(),
                sigma.as_ptr(),
                l[0],
                l[1],
                l[2],
                l[3],
                l[4],
            );
        }
    }
    for (p, d) in out.iter_mut().enumerate() {
        for (m, blocks, values) in [(km, &kb, &mut d.k[..]), (lm, &lb, &mut d.l[..])] {
            for (inds, b) in m.iter().zip(blocks) {
                for (i, key) in inds.iter().enumerate() {
                    if let Some(j) = key {
                        let v = b[p * inds.len() + i];
                        ensure!(
                            v.is_finite(),
                            "non-finite polarized XC partial at batch point {p}"
                        );
                        values[*j] += w * v;
                    }
                }
            }
        }
    }
    Ok(())
}

impl LibxcGga {
    /// Check the polarized handle independently of its closed-shell one.
    pub(crate) fn supports_spin_lxc(&self) -> bool {
        supported(&self.handle)
    }
    /// Accumulate the weighted semilocal GGA energy density derivatives.
    pub(crate) fn add_spin_high(
        &self,
        y: &[Vec<f64>; 7],
        w: f64,
        out: &mut [SpinHigher],
    ) -> Result<()> {
        add(&self.handle, false, y, w, out)
    }
}
impl LibxcMgga {
    /// Only the standard parametrizations identified here have independent
    /// analytical higher partials. Do not silently substitute these for
    /// other variants (e.g. r²SCAN01).
    fn can_spin_fourth(&self) -> bool {
        supported(&self.handle)
            || self.has_restricted_r2scan()
            || matches!(self.number, 231 | 241 | 396 | 457 | 458)
    }
    /// For mixed global hybrids the semilocal exchange part is weighted
    /// once, while the TPSS correlation part retains unit weight.
    fn spin_fourth(&self, y: &[Vec<f64>; 7], out: &mut [SpinHigher]) -> Result<()> {
        if supported(&self.handle) {
            return add(&self.handle, true, y, 1., out);
        }
        ensure!(
            self.can_spin_fourth() && y.iter().all(|a| a.len() == out.len()),
            "invalid spin meta-GGA high derivative request"
        );
        if matches!(self.number, 396 | 457 | 458) {
            let x = LibxcMgga::new(if self.number == 458 {
                "mgga_x_revtpss"
            } else {
                "mgga_x_tpss"
            })?;
            add(
                &x.handle,
                true,
                y,
                1. - self.handle.exact_exchange_fraction(),
                out,
            )?;
        }
        for (i, d) in out.iter_mut().enumerate() {
            self.spin_series(std::array::from_fn(|j| y[j][i]), d, true)?;
        }
        Ok(())
    }
}
impl LibxcAssembledMgga {
    /// SCAN and SCAN0 contain the original (tau - tau_W)/tau_unif
    /// variable. In a one-orbital tail its fourth partials in raw spin
    /// coordinates can be huge even when each point is finite. Until
    /// the polarized Pauli-coordinate transform is available, use
    /// gradient differences for these molecular spin Hessians. The
    /// regularized r²SCAN family has a different denominator.
    pub(crate) fn requires_polarized_pauli_coordinates(&self) -> bool {
        let unstable = |f: &LibxcMgga| matches!(f.number, 263 | 264 | 267);
        match self {
            Self::Single(f) => unstable(f),
            Self::Pair(f) => unstable(&f.exchange) || unstable(&f.correlation),
        }
    }

    /// Require genuine spin partials on every local component of the model.
    pub(crate) fn supports_spin_lxc(&self) -> bool {
        match self {
            Self::Single(f) => f.can_spin_fourth(),
            Self::Pair(f) => f.exchange.can_spin_fourth() && f.correlation.can_spin_fourth(),
        }
    }
    /// The hybrid scale is already contained in the semilocal component.
    pub(crate) fn add_spin_high(&self, y: &[Vec<f64>; 7], out: &mut [SpinHigher]) -> Result<()> {
        match self {
            Self::Single(f) => f.spin_fourth(y, out),
            Self::Pair(f) => {
                f.exchange.spin_fourth(y, out)?;
                f.correlation.spin_fourth(y, out)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    /// Compare the C buffer widths to the polarized LibXC ABI. Mixed
    /// derivatives sigma^2 lapl tau need 6*2*2 entries per point.
    #[test]
    fn polarized_abi_widths() {
        let sizes = |v: Vec<Vec<Option<usize>>>| v.iter().map(Vec::len).collect::<Vec<_>>();
        assert_eq!(sizes(layout::<3>(false)), [4, 9, 12, 10]);
        assert_eq!(sizes(layout::<4>(false)), [5, 12, 18, 20, 15]);
        assert_eq!(
            sizes(layout::<3>(true)),
            [4, 9, 6, 6, 12, 12, 12, 6, 8, 6, 10, 12, 12, 9, 12, 9, 4, 6, 6, 4]
        );
        assert_eq!(
            sizes(layout::<4>(true)),
            [
                5, 12, 8, 8, 18, 18, 18, 9, 12, 9, 20, 24, 24, 18, 24, 18, 8, 12, 12, 8, 15, 20,
                20, 18, 24, 18, 12, 18, 18, 12, 5, 8, 9, 8, 5
            ]
        );
    }
}
