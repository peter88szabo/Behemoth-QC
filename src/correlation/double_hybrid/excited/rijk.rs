//! RI-JK in the TD double-hybrid parent. Only the OV/OV and OO/VV
//! blocks enter the hybrid response matrices and each is accumulated
//! directly from the same fitted integrals used for the determinant.
//! The independent full-Coulomb MP2 and CIS(D) fits are handled elsewhere.

use super::{parent::Space, Mat};
use crate::correlation::{
    cc2::equations::pair,
    mp2::derivatives::{canonical::ri::transform, rijk::ReferenceFit},
};
use crate::hamiltonian::hartree_fock::hessian::Reference;
use anyhow::Result;
use ndarray::{s, Axis};

/// Packed MO indices for one copy of each required pair. OV is
/// occupied-major and the triangular OO and VV indices are local.
struct Layout {
    ov: Vec<usize>,
    oo: Vec<usize>,
    vv: Vec<usize>,
}
impl Layout {
    /// Map the full occupied and virtual ranges to global triangular MO
    /// pair rows. The frozen-hole projection lives in the root solver.
    fn new(s: Space) -> Self {
        let triangle = |start: usize, len: usize| {
            (0..len)
                .flat_map(move |i| (0..=i).map(move |j| pair(i + start, j + start)))
                .collect()
        };
        Self {
            ov: (0..s.len()).map(|p| pair(p / s.v, s.o + p % s.v)).collect(),
            oo: triangle(0, s.o),
            vv: triangle(s.o, s.v),
        }
    }
}

/// Add the occupied and virtual Fock blocks and, at the central
/// geometry, the semilocal transition kernel. All values are in Eh.
fn one_body(s: Space, f: &Mat, local: Option<&Mat>) -> (Mat, Mat) {
    let n = s.len();
    let b = local.cloned().unwrap_or_else(|| Mat::zeros((n, n)));
    let mut a = b.clone();
    for i in 0..s.o {
        a.slice_mut(s![i * s.v..(i + 1) * s.v, i * s.v..(i + 1) * s.v])
            .scaled_add(1., &f.slice(s![s.o.., s.o..]));
        for j in 0..s.o {
            for v in 0..s.v {
                a[(i * s.v + v, j * s.v + v)] -= f[(j, i)];
            }
        }
    }
    (a, b)
}

/// Visit each lower-triangular A,B entry of the radial product L R^t.
/// Only full-range rows carry the singlet Hartree term. Each K has a
/// signed weight. All virtuals of one occupied row stay together so
/// the exchange permutation (ib|ja) remains available in each tile.
fn accumulate(
    r: &Reference,
    s: Space,
    left: &Mat,
    right: &Mat,
    j: bool,
    k: f64,
    add: impl FnMut(usize, usize, f64, f64),
) {
    // At most about 8 MiB per rectangular product, or one occupied
    // row for large systems. Skip the unused upper-right rectangle.
    let block = (1024 * 1024 / s.len() / s.v).max(1);
    tiles(&r.l, s, left, right, j, k, block, add)
}

/// Evaluate radial integral tiles for a prescribed number of occupied
/// rows. A lower-triangular callback either assembles the reference
/// matrices for the requested spin sector.
fn tiles(
    l: &crate::numeric::linalg::LinAlg,
    s: Space,
    left: &Mat,
    right: &Mat,
    j: bool,
    k: f64,
    block: usize,
    mut add: impl FnMut(usize, usize, f64, f64),
) {
    let idx = Layout::new(s);
    let rov = right.select(Axis(0), &idx.ov);
    let rvv = right.select(Axis(0), &idx.vv);
    let fac = if j { 1. + s.spin.sign() } else { 0. };
    for lo in (0..s.o).step_by(block) {
        let hi = (lo + block).min(s.o);
        let (first, last) = (lo * s.v, hi * s.v);
        let first_oo = pair(lo, 0);
        let ov = l.matmul_views(
            left.select(Axis(0), &idx.ov[first..last]).view(),
            rov.slice(s![..last, ..]).t(),
        );
        let cross = l.matmul_views(
            left.select(Axis(0), &idx.oo[first_oo..pair(hi, 0)]).view(),
            rvv.t(),
        );
        for u in first..last {
            let (i, a) = (u / s.v, u % s.v);
            for v in 0..=u {
                let (h, b) = (v / s.v, v % s.v);
                let dir = fac * ov[(u - first, v)];
                let x = dir - k * cross[(pair(i, h) - first_oo, pair(a, b))];
                let y = dir - k * ov[(i * s.v + b - first, h * s.v + a)];
                add(u, v, x, y);
            }
        }
    }
}

/// Fitted pencil for the full, unprojected occupied/virtual space.
/// Whitened factors make the central product symmetric at reduced rank.
pub(super) fn matrices(
    r: &Reference,
    s: Space,
    jk: &ReferenceFit,
    f: &Mat,
    local: &Mat,
) -> Result<(Mat, Mat)> {
    let mut ab = one_body(s, f, Some(local));
    for (domain, k, j) in jk.domains() {
        let t = transform(r, domain.rows, false);
        let b = domain.metric.whiten_rows(&t)?;
        accumulate(r, s, &b, &b, j, k, |u, v, x, y| {
            ab.0[(u, v)] += x;
            ab.1[(u, v)] += y;
            if u != v {
                ab.0[(v, u)] += x;
                ab.1[(v, u)] += y;
            }
        });
    }
    Ok(ab)
}
