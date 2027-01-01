//! Stream the RI integral Hessian against its adjoint. First derivatives
//! are retained in centre coordinates, requiring six values per unique
//! AO pair/auxiliary triple and three per metric pair regardless of natom.

use super::pair;
use crate::integrals::{hessian::RiDerivativeEngine, ri_three_center::RiOrbitalPairMask};
use anyhow::Result;
use ndarray::Array2;

/// AO and fitting-centre labels are independent. Distinct basis functions
/// on the same atom always move together, including the eliminated centre.
pub(crate) struct Local {
    ao: Vec<usize>,
    aux: Vec<usize>,
    a: Vec<[f64; 6]>,
    v: Vec<[f64; 3]>,
}

impl Local {
    /// Add bar(A):A_XY + bar(V):V_XY directly to the molecular Hessian
    /// in Eh/bohr². bar(A) is already packed with AO multiplicities.
    /// The full symmetric bar(V) still needs its off-diagonal factor of
    /// two. The fixed reference Schwarz mask applies to both derivatives.
    /// The first-order specialization (HV=HA=0) sends just the contracted
    /// gradient to g, skipping the large nuclear response panels.
    pub(crate) fn contract<const HV: usize, const HA: usize>(
        engine: &mut RiDerivativeEngine<'_, HV, HA>,
        n: usize,
        mask: Option<&RiOrbitalPairMask>,
        abar: &Array2<f64>,
        vbar: &Array2<f64>,
        g: &mut [[f64; 3]],
        h: &mut Array2<f64>,
    ) -> Result<Self> {
        let m = vbar.nrows();
        let mut data = Self {
            ao: vec![0; n],
            aux: vec![0; m],
            a: vec![[0.; 6]; if HA == 0 { 0 } else { abar.len() }],
            v: vec![[0.; 3]; if HV == 0 { 0 } else { pair(m, 0) }],
        };
        let mut w = Vec::new();
        for p in 0..engine.auxiliary_shell_count() {
            for q in 0..=p {
                let b = engine.metric_block(p, q)?;
                let [r, c] = b.first_function;
                let [nr, nc] = b.dimensions;
                data.aux[r..r + nr].fill(b.atoms[0]);
                if b.atoms[0] == b.atoms[1] {
                    continue;
                }
                w.clear();
                for i in r..r + nr {
                    for j in c..c + nc {
                        if HV != 0 {
                            data.v[pair(i, j)] =
                                std::array::from_fn(|axis| b.values[w.len()].derivative(0, axis));
                        }
                        w.push(vbar[(i, j)] + vbar[(j, i)]);
                    }
                }
                b.contract_into(&w, g, h)?;
            }
        }
        for a in 0..engine.orbital_shell_count() {
            for b in 0..=a {
                for p in 0..engine.auxiliary_shell_count() {
                    let block = engine.three_center_block(a, b, p)?;
                    let [r, c, t] = block.first_function;
                    let [nr, nc, nt] = block.dimensions;
                    data.ao[r..r + nr].fill(block.atoms[0]);
                    if block.atoms.iter().all(|&x| x == block.atoms[2]) {
                        continue;
                    }
                    w.clear();
                    for i in r..r + nr {
                        for j in c..c + nc {
                            let ij = pair(i, j);
                            if j > i || mask.is_some_and(|x| !x.pair_active[ij]) {
                                w.resize(w.len() + nt, 0.);
                                continue;
                            }
                            for k in t..t + nt {
                                if HA != 0 {
                                    data.a[ij * m + k] = std::array::from_fn(|d| {
                                        block.values[w.len()].derivative(d / 3, d % 3)
                                    });
                                }
                                w.push(abar[(ij, k)]);
                            }
                        }
                    }
                    block.contract_into(&w, g, h)?;
                }
            }
        }
        Ok(data)
    }

    /// Add C_X:V_Y and its transpose for every nuclear Y, in atomic
    /// units. V has centre-local first derivatives, with opposite signs
    /// on the two centres of a pair. This avoids retaining either dense
    /// k-by-k matrix per coordinate. C_X need not be symmetric. For X
    /// equal to Y there are two terms, and V_field is identically zero.
    pub(crate) fn add_metric_response(&self, x: usize, coeff: &Array2<f64>, h: &mut Array2<f64>) {
        let m = self.aux.len();
        debug_assert_eq!(coeff.dim(), (m, m));
        debug_assert_eq!(self.v.len(), pair(m, 0));
        let mut col = vec![0.; h.nrows()];
        for i in 0..m {
            for j in 0..i {
                let (a, b) = (self.aux[i], self.aux[j]);
                if a == b {
                    continue;
                }
                let w = coeff[(i, j)] + coeff[(j, i)];
                for (axis, &v) in self.v[pair(i, j)].iter().enumerate() {
                    col[3 * a + axis] += w * v;
                    col[3 * b + axis] -= w * v;
                }
            }
        }
        for (y, &value) in col.iter().enumerate() {
            h[(x, y)] += value;
            h[(y, x)] += value;
        }
    }

    /// Reconstruct one packed A_X and symmetric V_X. A derivative on the
    /// auxiliary centre equals minus the sum of the orbital derivatives.
    /// For V this identity makes the metric diagonal exactly constant.
    pub(crate) fn direction(&self, x: usize) -> (Array2<f64>, Array2<f64>) {
        let n = self.ao.len();
        let m = self.aux.len();
        let axis = x % 3;
        let owner = x / 3;
        let sign = |p: usize| if p == owner { 1.0 } else { 0.0 };
        let mut a = Array2::zeros((pair(n, 0), m));
        for i in 0..n {
            for j in 0..=i {
                let ij = pair(i, j);
                let u = sign(self.ao[i]);
                let v = sign(self.ao[j]);
                for k in 0..m {
                    let t = sign(self.aux[k]);
                    let z = &self.a[ij * m + k];
                    a[(ij, k)] = (u - t) * z[axis] + (v - t) * z[3 + axis];
                }
            }
        }
        let mut v = Array2::zeros((m, m));
        for i in 0..m {
            for j in 0..i {
                let d = (sign(self.aux[i]) - sign(self.aux[j])) * self.v[pair(i, j)][axis];
                v[(i, j)] = d;
                v[(j, i)] = d;
            }
        }
        (a, v)
    }
}

/// Check the contracted metric term against explicit symmetric V_Y
/// matrices, including fields, repeated centres and non-symmetric C_X.
#[cfg(test)]
#[test]
fn streamed_metric_matches_coordinate_contractions() {
    let m = 5;
    let local = Local {
        ao: Vec::new(),
        aux: vec![0, 0, 2, 1, 0],
        a: Vec::new(),
        v: (0..pair(m, 0))
            .map(|k| std::array::from_fn(|axis| ((k * 11 + axis * 7) as f64).cos()))
            .collect(),
    };
    let mut streamed = Array2::zeros((12, 12));
    let mut dense = Array2::<f64>::zeros((12, 12));
    for x in 0..12 {
        let c = Array2::from_shape_fn((m, m), |(i, j)| ((i * 3 + j * 5 + x) as f64).sin());
        local.add_metric_response(x, &c, &mut streamed);
        for y in 0..9 {
            let value = (&c * &local.direction(y).1).sum();
            dense[(x, y)] += value;
            dense[(y, x)] += value;
        }
    }
    assert!((&dense - &streamed).iter().all(|v| v.abs() < 3e-14));
}
