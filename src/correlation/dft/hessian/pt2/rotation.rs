//! Matrix-free GGA orbital response for an RKS double-hybrid gradient.
//!
//! The derivative of rho in a trial rotation X_ai contains the value
//! Z_ai=phi_a phi_i and its three derivatives. Never tabulate Z for the
//! entire grid. At each point let U_i=sum_a X_ai phi_a, V_a=sum_i X_ai phi_i.
//! Then Z^t X=sum_i U_i phi_i and its gradient is
//! sum_i U_i grad(phi_i) + sum_a V_a grad(phi_a). Applying this map,
//! f_xc, and the transpose map costs four rectangular products. There
//! are no AO square products or nrot by nrot matrices in this action.
//!
//! Spin factors are the ones in the dense orbital Hessian in pt2.rs.
//! Both signs of the trial density are allowed. No grid points, orbitals
//! or density terms are dropped. Ground-state GGA only.

use super::{
    row_major_gemm, Batch, Descriptor, Mat, Pt2Grid, Reference, SingleThreadedBlas, BLOCK,
};
use rayon::prelude::*;

/// Cache only the restricted MO values and first Cartesian derivatives
/// instead of the four AO planes. A separate set for each spin would
/// double the memory, so unrestricted jobs retain the general AO route.
/// This reorders the MO work that was already used to calculate rho.
pub(super) fn pack(mo: &[[f64; 4]], n: usize, points: usize) -> [Mat; 4] {
    assert_eq!(mo.len(), n * points);
    std::array::from_fn(|k| Mat::from_shape_fn((n, points), |(i, p)| mo[p * n + i][k]))
}

/// Apply a block of the reference response to the occupied-virtual
/// amplitudes (dimensionless), adding to the (virtual,occupied) result
/// in hartree. Scratch has at least n times BLOCK doubles. Rows of the
/// input planes are all occupied MOs followed by all virtual MOs.
fn add_block(
    planes: &[Mat; 4],
    trial: &Mat,
    scratch: &mut [f64],
    out: &mut Mat,
    mut kernel: impl FnMut(usize, &Descriptor) -> Descriptor,
) {
    let (nv, no) = trial.dim();
    let g = planes[0].ncols();
    let occ = no * g;
    let size = (no + nv) * g;
    if size == 0 || nv == 0 || no == 0 {
        return;
    }
    let ph = planes.each_ref().map(|p| p.as_slice().unwrap());
    // U and V share one allocation. The independent index of both
    // columns is the observation point, so these rows can be vectorized.
    let x = trial.as_slice().unwrap();
    row_major_gemm(
        true,
        false,
        no,
        g,
        nv,
        1.,
        x,
        no,
        &ph[0][occ..],
        g,
        0.,
        &mut scratch[..occ],
        g,
    );
    row_major_gemm(
        false,
        false,
        nv,
        g,
        no,
        1.,
        x,
        no,
        ph[0],
        g,
        0.,
        &mut scratch[occ..size],
        g,
    );
    let mut z = [[0.; BLOCK]; 4];
    for start in (0..size).step_by(g) {
        let first = usize::from(start >= occ);
        for k in first..4 {
            let v = &ph[k][start..start + g];
            let u = &scratch[start..start + g];
            for p in 0..g {
                z[k][p] += u[p] * v[p];
            }
        }
    }
    for p in 0..g {
        let mut d = [0.; 10];
        for k in 0..4 {
            d[k] = z[k][p];
        }
        let v = kernel(p, &d);
        for k in 0..4 {
            z[k][p] = v[k];
        }
    }
    // Adjoint descriptor. Put the scalar potential on the occupied
    // side once. The two gradient contributions go on opposite sides.
    for start in (0..size).step_by(g) {
        let first = usize::from(start >= occ);
        let dest = &mut scratch[start..start + g];
        dest.fill(0.);
        for k in first..4 {
            let a = &ph[k][start..start + g];
            for p in 0..g {
                dest[p] += z[k][p] * a[p];
            }
        }
    }
    let y = out.as_slice_mut().unwrap();
    row_major_gemm(
        false,
        true,
        nv,
        no,
        g,
        1.,
        &ph[0][occ..],
        g,
        &scratch[..occ],
        g,
        1.,
        y,
        no,
    );
    row_major_gemm(
        false,
        true,
        nv,
        no,
        g,
        1.,
        &scratch[occ..size],
        g,
        ph[0],
        g,
        1.,
        y,
        no,
    );
}

impl Pt2Grid {
    /// Apply 2*w*sum_p weight_p Z_p f_xc(p) Z_p^t to one trial. Here
    /// w=2 for RKS. Accumulate in the solver's rotation order, adding to
    /// its existing Fock terms. Return false to request the general AO
    /// action if this grid serves arbitrary density perturbations.
    pub(super) fn projected_rks(&self, r: &Reference, x: &[f64], out: &mut [f64]) -> bool {
        if self.orbital_planes.is_empty() {
            return false;
        }
        assert_eq!(self.spins, 1);
        let space = &r.spins[0];
        let mut trial = space.amplitudes(x);
        if !trial.is_standard_layout() {
            trial = trial.as_standard_layout().into_owned();
        }
        let scale = 2. * r.weight();
        let n = r.nao();
        let _guard = SingleThreadedBlas::acquire();
        let parts: Vec<_> = (0..self.workers)
            .into_par_iter()
            .map(|w| {
                let mut active = Mat::zeros(trial.dim());
                let mut scratch = vec![0.; n * BLOCK];
                for i in self.range(w) {
                    let b: &Batch = &self.batches[i];
                    let weights = &self.grid.weights()[b.range()];
                    add_block(
                        &self.orbital_planes[i],
                        &trial,
                        &mut scratch,
                        &mut active,
                        |p, d| {
                            let mut y = b.local.apply(p, d, 4);
                            let a = scale * weights[p];
                            for j in &mut y[..4] {
                                *j *= a;
                            }
                            y
                        },
                    );
                }
                active
            })
            .collect();
        for part in parts {
            space.accumulate(part.view(), out);
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Independent explicit Z_ai and Z^t f Z contraction. An indefinite
    /// symmetric local kernel includes all scalar-gradient cross terms.
    /// Exercise a short last block, one-point grids and nonzero prior terms.
    #[test]
    fn projected_action_matches_explicit_transition_products() {
        for (nv, no, g) in [(7, 2, 1), (3, 4, 13), (17, 5, BLOCK)] {
            let n = no + nv;
            let mo: Vec<_> = (0..g * n)
                .map(|i| std::array::from_fn(|k| (((7 * i + 11 * k + 3) % 43) as f64 - 21.) / 50.))
                .collect();
            let x = Mat::from_shape_fn((nv, no), |(a, i)| ((a * 3 + 13 * i + 1) as f64).cos());
            let mut out = Mat::from_elem((nv, no), 0.225);
            let mut expected = out.clone();
            let apply = |p: usize, d: &Descriptor| {
                std::array::from_fn(|i| {
                    (0..4)
                        .map(|j| d[j] * (1. + p as f64 + 7. * (i + j) as f64).sin())
                        .sum::<f64>()
                })
            };
            for p in 0..g {
                let z = |a: usize, i: usize| {
                    let u = mo[p * n + i];
                    let v = mo[p * n + no + a];
                    [
                        u[0] * v[0],
                        u[1] * v[0] + u[0] * v[1],
                        u[2] * v[0] + u[0] * v[2],
                        u[3] * v[0] + u[0] * v[3],
                    ]
                };
                let mut d = [0.; 10];
                for ((a, i), &value) in x.indexed_iter() {
                    for (dst, t) in d.iter_mut().zip(z(a, i)) {
                        *dst += t * value;
                    }
                }
                let potential: Descriptor = apply(p, &d);
                for ((a, i), v) in expected.indexed_iter_mut() {
                    for (s, t) in potential.iter().zip(z(a, i)) {
                        *v += s * t;
                    }
                }
            }
            add_block(
                &pack(&mo, n, g),
                &x,
                &mut vec![0.; n * BLOCK],
                &mut out,
                apply,
            );
            assert!((&expected - &out).iter().all(|e| e.abs() < 2e-12));
        }
    }
}
