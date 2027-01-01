// Based on PySCF rccsd.py and rintermediates.py.
// Copyright 2014-2021 The PySCF Developers. All Rights Reserved.
// Behemoth-QC translated and adapted this code to Rust.
// For the upstream Apache License, Version 2.0, see LICENSES/Apache-2.0.txt.

//! A literal, loop-by-loop port of PySCF's *other* closed-shell CCSD.
//!
//! `pyscf/cc/rccsd.py` + `rintermediates.py` (Hirata et al., JCP 120, 2581
//! (2004), Eqs. 35-45) organise the same equations around the `Foo/Fvv/Fov`,
//! `Loo/Lvv` and `Woooo/Wvvvv/Wvoov/Wvovo` intermediates instead of the two
//! ring intermediates of `ccsd.py` that the production code follows. Agreement
//! of the two amplitude updates on arbitrary amplitudes, canonical or not, is
//! therefore an independent check of every term. Test-only: `O(o^2 v^4)`
//! loops with no attempt at speed.

use ndarray::{Array2, Array4};

/// One rccsd Jacobi update, `t_new = r / (e_occ - e_vir)`, from the full
/// chemists' MO integrals `eri[p,q,r,s] = (pq|rs)` over the active window
/// (occupied first) and the active Fock matrix.
pub(super) fn reference_update(
    fock: &Array2<f64>,
    eri: &Array4<f64>,
    o: usize,
    t1: &Array2<f64>,
    t2: &Array4<f64>,
) -> (Array2<f64>, Array4<f64>) {
    let n = fock.nrows();
    let v = n - o;
    let g = |p: usize, q: usize, r: usize, s: usize| eri[[p, q, r, s]];
    let ovov = |k: usize, c: usize, l: usize, d: usize| g(k, o + c, l, o + d);
    let ovoo = |l: usize, c: usize, k: usize, i: usize| g(l, o + c, k, i);
    let oovv = |k: usize, i: usize, a: usize, c: usize| g(k, i, o + a, o + c);
    let ovvo = |k: usize, c: usize, a: usize, i: usize| g(k, o + c, o + a, i);
    let ovvv = |k: usize, d: usize, a: usize, c: usize| g(k, o + d, o + a, o + c);
    let vvvv = |a: usize, c: usize, b: usize, d: usize| g(o + a, o + c, o + b, o + d);
    let oooo = |k: usize, i: usize, l: usize, j: usize| g(k, i, l, j);
    let fov = |k: usize, c: usize| fock[[k, o + c]];
    let lmat = |k: usize, c: usize, l: usize, d: usize| 2.0 * ovov(k, c, l, d) - ovov(k, d, l, c);
    let e_o: Vec<f64> = (0..o).map(|i| fock[[i, i]]).collect();
    let e_v: Vec<f64> = (0..v).map(|a| fock[[o + a, o + a]]).collect();

    // Eqs. (37)-(39)
    let mut cfoo = Array2::<f64>::zeros((o, o));
    for k in 0..o {
        for i in 0..o {
            let mut s = fock[[k, i]];
            for l in 0..o {
                for c in 0..v {
                    for d in 0..v {
                        s += lmat(k, c, l, d) * (t2[[i, l, c, d]] + t1[[i, c]] * t1[[l, d]]);
                    }
                }
            }
            cfoo[[k, i]] = s;
        }
    }
    let mut cfvv = Array2::<f64>::zeros((v, v));
    for a in 0..v {
        for c in 0..v {
            let mut s = fock[[o + a, o + c]];
            for k in 0..o {
                for l in 0..o {
                    for d in 0..v {
                        s -= lmat(k, c, l, d) * (t2[[k, l, a, d]] + t1[[k, a]] * t1[[l, d]]);
                    }
                }
            }
            cfvv[[a, c]] = s;
        }
    }
    let mut cfov = Array2::<f64>::zeros((o, v));
    for k in 0..o {
        for c in 0..v {
            let mut s = fov(k, c);
            for l in 0..o {
                for d in 0..v {
                    s += lmat(k, c, l, d) * t1[[l, d]];
                }
            }
            cfov[[k, c]] = s;
        }
    }
    let mut foo_s = cfoo.clone();
    let mut fvv_s = cfvv.clone();
    for i in 0..o {
        foo_s[[i, i]] -= e_o[i];
    }
    for a in 0..v {
        fvv_s[[a, a]] -= e_v[a];
    }

    // T1 equation
    let mut t1new = Array2::<f64>::zeros((o, v));
    for i in 0..o {
        for a in 0..v {
            let mut s = fov(i, a);
            for k in 0..o {
                for c in 0..v {
                    s -= 2.0 * fov(k, c) * t1[[k, a]] * t1[[i, c]];
                    s += 2.0 * cfov[[k, c]] * t2[[k, i, c, a]];
                    s -= cfov[[k, c]] * t2[[i, k, c, a]];
                    s += cfov[[k, c]] * t1[[i, c]] * t1[[k, a]];
                    s += 2.0 * ovvo(k, c, a, i) * t1[[k, c]];
                    s -= oovv(k, i, a, c) * t1[[k, c]];
                    for d in 0..v {
                        s += 2.0 * ovvv(k, d, a, c) * t2[[i, k, c, d]];
                        s -= ovvv(k, c, a, d) * t2[[i, k, c, d]];
                        s += 2.0 * ovvv(k, d, a, c) * t1[[k, d]] * t1[[i, c]];
                        s -= ovvv(k, c, a, d) * t1[[k, d]] * t1[[i, c]];
                    }
                    for l in 0..o {
                        s -= 2.0 * ovoo(l, c, k, i) * t2[[k, l, a, c]];
                        s += ovoo(k, c, l, i) * t2[[k, l, a, c]];
                        s -= 2.0 * ovoo(l, c, k, i) * t1[[l, c]] * t1[[k, a]];
                        s += ovoo(k, c, l, i) * t1[[l, c]] * t1[[k, a]];
                    }
                }
            }
            for c in 0..v {
                s += fvv_s[[a, c]] * t1[[i, c]];
            }
            for k in 0..o {
                s -= foo_s[[k, i]] * t1[[k, a]];
            }
            t1new[[i, a]] = s;
        }
    }

    // T2 equation
    let mut t2new = Array4::<f64>::zeros((o, o, v, v));
    let symmetrise_add = |target: &mut Array4<f64>, tmp: &Array4<f64>, sign: f64| {
        for i in 0..o {
            for j in 0..o {
                for a in 0..v {
                    for b in 0..v {
                        target[[i, j, a, b]] += sign * (tmp[[i, j, a, b]] + tmp[[j, i, b, a]]);
                    }
                }
            }
        }
    };
    let mut tmp = Array4::<f64>::zeros((o, o, v, v));
    for i in 0..o {
        for j in 0..o {
            for a in 0..v {
                for b in 0..v {
                    let mut s = 0.0;
                    for c in 0..v {
                        let mut tmp2 = ovvv(i, a, c, b);
                        for k in 0..o {
                            tmp2 -= oovv(k, i, b, c) * t1[[k, a]];
                        }
                        s += tmp2 * t1[[j, c]];
                    }
                    tmp[[i, j, a, b]] = s;
                }
            }
        }
    }
    symmetrise_add(&mut t2new, &tmp, 1.0);
    for i in 0..o {
        for j in 0..o {
            for a in 0..v {
                for b in 0..v {
                    let mut s = 0.0;
                    for k in 0..o {
                        let mut tmp2 = ovoo(i, a, j, k);
                        for c in 0..v {
                            tmp2 += ovvo(k, c, a, i) * t1[[j, c]];
                        }
                        s += tmp2 * t1[[k, b]];
                    }
                    tmp[[i, j, a, b]] = s;
                }
            }
        }
    }
    symmetrise_add(&mut t2new, &tmp, -1.0);
    for i in 0..o {
        for j in 0..o {
            for a in 0..v {
                for b in 0..v {
                    t2new[[i, j, a, b]] += ovov(i, a, j, b);
                }
            }
        }
    }

    // Eqs. (40)-(41)
    let mut loo = cfoo.clone();
    for k in 0..o {
        for i in 0..o {
            let mut s = 0.0;
            for c in 0..v {
                s += fov(k, c) * t1[[i, c]];
                for l in 0..o {
                    s += 2.0 * ovoo(l, c, k, i) * t1[[l, c]] - ovoo(k, c, l, i) * t1[[l, c]];
                }
            }
            loo[[k, i]] += s;
        }
        loo[[k, k]] -= e_o[k];
    }
    let mut lvv = cfvv.clone();
    for a in 0..v {
        for c in 0..v {
            let mut s = 0.0;
            for k in 0..o {
                s -= fov(k, c) * t1[[k, a]];
                for d in 0..v {
                    s += 2.0 * ovvv(k, d, a, c) * t1[[k, d]] - ovvv(k, c, a, d) * t1[[k, d]];
                }
            }
            lvv[[a, c]] += s;
        }
        lvv[[a, a]] -= e_v[a];
    }

    // Eqs. (42)-(45)
    let mut woooo = Array4::<f64>::zeros((o, o, o, o));
    for k in 0..o {
        for l in 0..o {
            for i in 0..o {
                for j in 0..o {
                    let mut s = oooo(k, i, l, j);
                    for c in 0..v {
                        s += ovoo(l, c, k, i) * t1[[j, c]] + ovoo(k, c, l, j) * t1[[i, c]];
                        for d in 0..v {
                            s += ovov(k, c, l, d) * (t2[[i, j, c, d]] + t1[[i, c]] * t1[[j, d]]);
                        }
                    }
                    woooo[[k, l, i, j]] = s;
                }
            }
        }
    }
    let mut wvvvv = Array4::<f64>::zeros((v, v, v, v));
    for a in 0..v {
        for b in 0..v {
            for c in 0..v {
                for d in 0..v {
                    let mut s = vvvv(a, c, b, d);
                    for k in 0..o {
                        s -= ovvv(k, d, a, c) * t1[[k, b]] + ovvv(k, c, b, d) * t1[[k, a]];
                    }
                    wvvvv[[a, b, c, d]] = s;
                }
            }
        }
    }
    let mut wvoov = Array4::<f64>::zeros((v, o, o, v));
    let mut wvovo = Array4::<f64>::zeros((v, o, v, o));
    for a in 0..v {
        for k in 0..o {
            for i in 0..o {
                for c in 0..v {
                    let mut s = ovvo(k, c, a, i);
                    let mut x = oovv(k, i, a, c);
                    for d in 0..v {
                        s += ovvv(k, c, a, d) * t1[[i, d]];
                        x += ovvv(k, d, a, c) * t1[[i, d]];
                    }
                    for l in 0..o {
                        s -= ovoo(k, c, l, i) * t1[[l, a]];
                        x -= ovoo(l, c, k, i) * t1[[l, a]];
                        for d in 0..v {
                            s -= 0.5 * ovov(l, d, k, c) * t2[[i, l, d, a]];
                            s -= 0.5 * ovov(l, c, k, d) * t2[[i, l, a, d]];
                            s -= ovov(l, d, k, c) * t1[[i, d]] * t1[[l, a]];
                            s += ovov(l, d, k, c) * t2[[i, l, a, d]];
                            x -= 0.5 * ovov(l, c, k, d) * t2[[i, l, d, a]];
                            x -= ovov(l, c, k, d) * t1[[i, d]] * t1[[l, a]];
                        }
                    }
                    wvoov[[a, k, i, c]] = s;
                    wvovo[[a, k, c, i]] = x;
                }
            }
        }
    }

    let tau = |i: usize, j: usize, a: usize, b: usize| t2[[i, j, a, b]] + t1[[i, a]] * t1[[j, b]];
    for i in 0..o {
        for j in 0..o {
            for a in 0..v {
                for b in 0..v {
                    let mut s = 0.0;
                    for k in 0..o {
                        for l in 0..o {
                            s += woooo[[k, l, i, j]] * tau(k, l, a, b);
                        }
                    }
                    for c in 0..v {
                        for d in 0..v {
                            s += wvvvv[[a, b, c, d]] * tau(i, j, c, d);
                        }
                    }
                    t2new[[i, j, a, b]] += s;
                }
            }
        }
    }
    let mut add_symmetrised = |sign: f64, term: &dyn Fn(usize, usize, usize, usize) -> f64| {
        let mut tmp = Array4::<f64>::zeros((o, o, v, v));
        for i in 0..o {
            for j in 0..o {
                for a in 0..v {
                    for b in 0..v {
                        tmp[[i, j, a, b]] = term(i, j, a, b);
                    }
                }
            }
        }
        symmetrise_add(&mut t2new, &tmp, sign);
    };
    add_symmetrised(1.0, &|i, j, a, b| (0..v).map(|c| lvv[[a, c]] * t2[[i, j, c, b]]).sum());
    add_symmetrised(-1.0, &|i, j, a, b| (0..o).map(|k| loo[[k, i]] * t2[[k, j, a, b]]).sum());
    add_symmetrised(1.0, &|i, j, a, b| {
        let mut s = 0.0;
        for k in 0..o {
            for c in 0..v {
                s += (2.0 * wvoov[[a, k, i, c]] - wvovo[[a, k, c, i]]) * t2[[k, j, c, b]];
            }
        }
        s
    });
    add_symmetrised(-1.0, &|i, j, a, b| {
        let mut s = 0.0;
        for k in 0..o {
            for c in 0..v {
                s += wvoov[[a, k, i, c]] * t2[[k, j, b, c]];
            }
        }
        s
    });
    add_symmetrised(-1.0, &|i, j, a, b| {
        let mut s = 0.0;
        for k in 0..o {
            for c in 0..v {
                s += wvovo[[b, k, c, i]] * t2[[k, j, a, c]];
            }
        }
        s
    });

    for i in 0..o {
        for a in 0..v {
            t1new[[i, a]] /= e_o[i] - e_v[a];
        }
    }
    for i in 0..o {
        for j in 0..o {
            for a in 0..v {
                for b in 0..v {
                    t2new[[i, j, a, b]] /= e_o[i] + e_o[j] - e_v[a] - e_v[b];
                }
            }
        }
    }
    (t1new, t2new)
}
