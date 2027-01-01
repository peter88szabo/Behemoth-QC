//! The closed-shell CCSD energy and the MP2 starting amplitudes.

use ndarray::{Array2, Array4, Axis};
use rayon::prelude::*;

use super::integrals::CcsdIntegrals;
use super::tensor_ops::{build4, View2, View4};

/// `E = 2 sum_ia f_ia t_i^a + sum_ijab [2 (ia|jb) - (ib|ja)] (t_ij^ab + t_i^a t_j^b)`.
pub(super) fn correlation_energy(ints: &CcsdIntegrals, t1: &Array2<f64>, t2: &Array4<f64>) -> f64 {
    let (o, v) = (ints.nocc, ints.nvir);
    let singles = 2.0 * (&ints.fov * t1).sum();
    let t1v = View2::new(t1);
    let t2v = View4::new(t2);
    let kv = View4::new(&ints.exchange);
    let doubles: f64 = (0..o * o)
        .into_par_iter()
        .map(|ij| {
            let (i, j) = (ij / o, ij % o);
            let mut sum = 0.0;
            for a in 0..v {
                let t1_ia = t1v.at(i, a);
                for b in 0..v {
                    let tau = t2v.at(i, j, a, b) + t1_ia * t1v.at(j, b);
                    sum += tau * (2.0 * kv.at(i, j, a, b) - kv.at(i, j, b, a));
                }
            }
            sum
        })
        .sum();
    singles + doubles
}

/// MP2 amplitudes `t_ij^ab = (ia|jb) / D_ijab`, `t_i^a = f_ia / D_ia`.
///
/// With canonical orbitals `t1 = 0` and the energy of these amplitudes is
/// the (frozen-core) MP2 correlation energy.
pub(super) fn mp2_amplitudes(ints: &CcsdIntegrals) -> (Array2<f64>, Array4<f64>) {
    let (o, v) = (ints.nocc, ints.nvir);
    let (e_o, e_v) = (&ints.e_occ, &ints.e_vir);
    let mut t1 = ints.fov.clone();
    for (i, mut row) in t1.axis_iter_mut(Axis(0)).enumerate() {
        for a in 0..v {
            row[a] /= e_o[i] - e_v[a];
        }
    }
    let kv = View4::new(&ints.exchange);
    let t2 = build4((o, o, v, v), |i, j, a, b| {
        kv.at(i, j, a, b) / (e_o[i] + e_o[j] - e_v[a] - e_v[b])
    });
    (t1, t2)
}
