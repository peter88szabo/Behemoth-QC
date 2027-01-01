//! Worker-local storage for screened GGA batches. The basis functions are
//! real, sorted by global AO index and contiguous along the grid-point axis.
//! All active rows are retained exactly as selected by the AO evaluator.
use super::ScreenedAoBatch;
use crate::numeric::tensor_contractions::{
    row_major_gemm, row_major_matrix_product, row_major_matrix_product_left_transposed,
};
use ndarray::Array2;

/// Scratch is private to one contiguous group of grid batches. Each product
/// overwrites its output, so shorter batches can borrow a prefix rather than
/// deallocating and zeroing a new AO-by-point matrix. No SCF data persist.
#[derive(Default)]
pub(super) struct GridWork {
    gathered: Vec<f64>,
    occupied: Vec<f64>,
    buffer: Vec<f64>,
    tile: Vec<f64>,
}

/// Return a prefix that the caller will overwrite. Growing with zeros is
/// needed only when a batch exceeds all previous sizes in its group.
fn work(v: &mut Vec<f64>, n: usize) -> &mut [f64] {
    if v.len() < n {
        v.resize(n, 0.);
    }
    &mut v[..n]
}

impl GridWork {
    /// Form P Phi, where P can be a general AO density direction or a
    /// ground-state projector. The latter is eligible for the shorter
    /// route only if the caller has the matching orbitals. Use occupation
    /// 2 for the restricted spin sum and 1 for an individual spin density.
    /// The GEMM scale absorbs that occupation in the second product.
    pub(super) fn project(
        &mut self,
        density: &Array2<f64>,
        ao: &ScreenedAoBatch,
        orbitals: Option<(&Array2<f64>, usize)>,
        occupation: f64,
    ) -> &[f64] {
        let n = ao.active.len();
        let k = ao.point_count();
        let out = work(&mut self.buffer, n * k);
        if n == 0 || k == 0 {
            return out;
        }
        let phi = ao.values.as_slice().expect("contiguous screened AO rows");
        // Two GEMMs need at least a third less arithmetic to outweigh packing.
        if let Some((c, occ)) = orbitals.filter(|&(_, occ)| occ != 0 && occ <= n / 3) {
            let coeff = work(&mut self.gathered, n * occ);
            if let Some(flat) = c.as_slice() {
                for (target, &i) in coeff.chunks_exact_mut(occ).zip(&ao.active) {
                    let start = i as usize * c.ncols();
                    target.copy_from_slice(&flat[start..start + occ]);
                }
            } else {
                for (target, &i) in coeff.chunks_exact_mut(occ).zip(&ao.active) {
                    for (j, x) in target.iter_mut().enumerate() {
                        *x = c[(i as usize, j)];
                    }
                }
            }
            let psi = work(&mut self.occupied, occ * k);
            row_major_matrix_product_left_transposed(n, occ, k, coeff, phi, psi);
            row_major_gemm(
                false, false, n, k, occ, occupation, coeff, occ, psi, k, 0., out, k,
            );
        } else {
            // A complete, canonically ordered batch needs no gather. The
            // indexed path also works with a column-major or strided input.
            let p = if n == density.nrows() && density.is_standard_layout() {
                density.as_slice().unwrap()
            } else {
                let p = work(&mut self.gathered, n * n);
                for (row, &i) in p.chunks_exact_mut(n).zip(&ao.active) {
                    let source = density.row(i as usize);
                    for (x, &j) in row.iter_mut().zip(&ao.active) {
                        *x = source[j as usize];
                    }
                }
                p
            };
            row_major_matrix_product(n, n, k, p, phi, out);
        }
        out
    }

    /// Overwrite the now-consumed P Phi with V Phi + G dot grad Phi.
    /// Weights include quadrature and the half diagonal convention for
    /// the symmetric XC potential. For response they include kernel terms.
    pub(super) fn weight(&mut self, ao: &ScreenedAoBatch, v: &[f64], [x, y, z]: [&[f64]; 3]) {
        let k = ao.point_count();
        let n = ao.active.len();
        let out = work(&mut self.buffer, n * k);
        let phi = ao.values.as_slice().unwrap();
        let [gx, gy, gz] = ao.gradient.each_ref().map(|m| m.as_slice().unwrap());
        for i in 0..n {
            let range = i * k..(i + 1) * k;
            let [p, a, b, c] = [phi, gx, gy, gz].map(|r| &r[range.clone()]);
            let row = &mut out[range];
            for j in 0..k {
                row[j] = v[j] * p[j] + x[j] * a[j] + y[j] * b[j] + z[j] * c[j];
            }
        }
    }

    /// Accumulate the symmetrized matrix, preserving the half-weighted
    /// diagonal until final completion. Only a tile of the product is live.
    pub(super) fn scatter(&mut self, ao: &ScreenedAoBatch, nao: usize, matrix: &mut [f64]) {
        crate::numeric::tensor_contractions::accumulate_screened_symmetric_product_with_scratch(
            nao,
            &ao.active,
            ao.point_count(),
            ao.values.as_slice().unwrap(),
            &self.buffer[..ao.values.len()],
            matrix,
            &mut self.tile,
        );
    }
}

/// Reuse scratch across changes of rank, layout and batch shape. Compare
/// to the AO sum, including the factor of two for a closed shell.
#[test]
fn projector_and_density_match_the_literal_sum() {
    let c = Array2::from_shape_fn((2, 11), |(j, i)| ((2 * i + j) as f64).sin()).reversed_axes();
    let mut work = GridWork::default();
    for (n, k) in [(11, 150), (3, 5), (7, 91), (0, 3), (9, 100)] {
        let ao = ScreenedAoBatch {
            active: (0..n).map(|i| (11 - n + i) as u32).collect(),
            values: Array2::from_shape_fn((n, k), |(i, j)| ((7 * i + j) as f64).cos()),
            gradient: std::array::from_fn(|_| Array2::zeros((n, k))),
        };
        for occupation in [1., 2.] {
            let p = (c.dot(&c.t()) * occupation).reversed_axes();
            for occ in [None, Some((&c, 2))] {
                let result = work.project(&p, &ao, occ, occupation);
                for (i, &mu) in ao.active.iter().enumerate() {
                    for j in 0..k {
                        let desired = ao
                            .active
                            .iter()
                            .enumerate()
                            .map(|(l, &nu)| p[(mu as usize, nu as usize)] * ao.values[(l, j)])
                            .sum::<f64>();
                        assert!((desired - result[i * k + j]).abs() < 1e-12);
                    }
                }
            }
        }
    }
}
