// Based on PySCF ccsd_t_slow.py.
// Copyright 2014-2020 The PySCF Developers. All Rights Reserved.
// Behemoth-QC translated and adapted this code to Rust.
// For the upstream Apache License, Version 2.0, see LICENSES/Apache-2.0.txt.

//! A literal port of PySCF's reference (T), `cc/ccsd_t_slow.py`.
//!
//! Virtual triples `a >= b >= c` with `o^3` arrays and the explicit 36-term
//! contraction, exactly as PySCF writes it; the production code loops over
//! occupied triples instead and evaluates `r3` from even/odd sums, so
//! agreement checks that reorganisation. Test-only.

use ndarray::{Array2, Array3, Array4};

use super::integrals::CcsdIntegrals;

pub(super) fn reference_triples(ints: &CcsdIntegrals, t1: &Array2<f64>, t2: &Array4<f64>) -> f64 {
    let (o, v) = (ints.nocc, ints.nvir);
    // (ia|fb) = vovv[a,i,f,b]; (ia|jm) = ovoo[i,a,j,m]; (ia|jb) = ovov[i,a,j,b].
    let get_w = |a: usize, b: usize, c: usize| {
        Array3::from_shape_fn((o, o, o), |(i, j, k)| {
            let mut w = 0.0;
            for f in 0..v {
                w += ints.vovv[[a, i, f, b]] * t2[[k, j, c, f]];
            }
            for m in 0..o {
                w -= ints.ovoo[[i, a, j, m]] * t2[[m, k, b, c]];
            }
            w
        })
    };
    let get_v = |a: usize, b: usize, c: usize| {
        Array3::from_shape_fn((o, o, o), |(i, j, k)| {
            ints.ovov[[i, a, j, b]] * t1[[k, c]] + t2[[i, j, a, b]] * ints.fov[[k, c]]
        })
    };
    let r3 = |w: &Array3<f64>| {
        Array3::from_shape_fn((o, o, o), |(i, j, k)| {
            4.0 * w[[i, j, k]] + w[[j, k, i]] + w[[k, i, j]]
                - 2.0 * w[[k, j, i]]
                - 2.0 * w[[i, k, j]]
                - 2.0 * w[[j, i, k]]
        })
    };
    // PySCF's six-term sum paired with z_xyz.
    let symmetrised = |x: usize, y: usize, z: usize| {
        let (wxyz, wxzy, wyxz) = (get_w(x, y, z), get_w(x, z, y), get_w(y, x, z));
        let (wyzx, wzxy, wzyx) = (get_w(y, z, x), get_w(z, x, y), get_w(z, y, x));
        Array3::from_shape_fn((o, o, o), |(i, j, k)| {
            wxyz[[i, j, k]] + wxzy[[i, k, j]] + wyxz[[j, i, k]] + wyzx[[j, k, i]] + wzxy[[k, i, j]]
                + wzyx[[k, j, i]]
        })
    };
    let (e_o, e_v) = (&ints.e_occ, &ints.e_vir);
    let mut et = 0.0;
    for a in 0..v {
        for b in 0..=a {
            for c in 0..=b {
                let weight = if a == c {
                    6.0
                } else if a == b || b == c {
                    2.0
                } else {
                    1.0
                };
                for (x, y, z) in [(a, b, c), (a, c, b), (b, a, c), (b, c, a), (c, a, b), (c, b, a)] {
                    let w = get_w(x, y, z);
                    let half_v = get_v(x, y, z).mapv(|value| 0.5 * value);
                    let zed = r3(&(&w + &half_v));
                    let big_w = symmetrised(x, y, z);
                    for i in 0..o {
                        for j in 0..o {
                            for k in 0..o {
                                let d3 = weight * (e_o[i] + e_o[j] + e_o[k] - e_v[a] - e_v[b] - e_v[c]);
                                et += big_w[[i, j, k]] * zed[[i, j, k]] / d3;
                            }
                        }
                    }
                }
            }
        }
    }
    2.0 * et
}
