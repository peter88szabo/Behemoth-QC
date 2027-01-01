//! Spin-orbital CCSD in the non-canonical Stanton–Gauss form, test-only.
//!
//! The independent reference for the unrestricted CCSD: explicit singles, no
//! T1 dressing, no spin blocking, antisymmetrised integrals `<pq||rs>` over
//! spin orbitals. Equations of Stanton and Gauss, JCP 94, 4334 (1991), in the
//! non-canonical form of QuAcK (`src/CC/form_{cF,cW,r1,r2,tau,taus}_nc.f90`,
//! `CCSD_Ec_nc.f90`), which keeps the full Fock matrix, so ROHF references
//! (`f_ov != 0`) are covered as well as UHF ones. Naive loops: small systems
//! only.

use anyhow::Result;
use ndarray::{concatenate, Array2, Array4, Axis};

use crate::integrals::mo_factors::MoFactors;
use crate::integrals::ao_to_mo::transform_ao_eri_block_with_memory;
use crate::integrals::cholesky_eri::CholeskyFactors;
use crate::molecule_integrals::PackedAoEri;

/// A correlated spin-orbital space: occupied orbitals first, then virtual.
pub(super) struct SpinOrbitalHamiltonian {
    pub nocc: usize,
    pub nvir: usize,
    /// `f_pq` over the correlated spin orbitals.
    pub fock: Array2<f64>,
    /// `<pq||rs>` over the correlated spin orbitals.
    pub eri: Array4<f64>,
}

/// The correlated spin orbitals of an open-shell determinant: (spin, column
/// of `[C_alpha | C_beta]`), occupied first; the lowest `frozen` orbitals of
/// each spin are left out (their effect stays in the Fock matrices).
fn spin_orbitals(nmo: usize, n_alpha: usize, n_beta: usize, frozen: usize) -> (Vec<(usize, usize)>, usize) {
    let mut orbitals: Vec<(usize, usize)> = Vec::new();
    orbitals.extend((frozen..n_alpha).map(|i| (0, i)));
    orbitals.extend((frozen..n_beta).map(|i| (1, nmo + i)));
    let nocc = orbitals.len();
    orbitals.extend((n_alpha..nmo).map(|a| (0, a)));
    orbitals.extend((n_beta..nmo).map(|a| (1, nmo + a)));
    (orbitals, nocc)
}

/// Builds `f_pq` and `<pq||rs>` from spatial `(pq|rs)` over the columns of
/// `[C_alpha | C_beta]` and the MO Fock matrices of both spins.
fn assemble(orbitals: &[(usize, usize)], nocc: usize, nmo: usize, spatial: &Array4<f64>, fock_mo: &[Array2<f64>; 2]) -> SpinOrbitalHamiltonian {
    let n = orbitals.len();
    let mut fock = Array2::<f64>::zeros((n, n));
    for (p, &(sp, cp)) in orbitals.iter().enumerate() {
        for (q, &(sq, cq)) in orbitals.iter().enumerate() {
            if sp == sq {
                fock[[p, q]] = fock_mo[sp][[cp % nmo, cq % nmo]];
            }
        }
    }
    // <pq|rs> = (pr|qs) when the spins of p, r and of q, s match.
    let physicist = |p: usize, q: usize, r: usize, s: usize| {
        let ((sp, cp), (sq, cq), (sr, cr), (ss, cs)) = (orbitals[p], orbitals[q], orbitals[r], orbitals[s]);
        if sp == sr && sq == ss {
            spatial[[cp, cr, cq, cs]]
        } else {
            0.0
        }
    };
    let mut eri = Array4::<f64>::zeros((n, n, n, n));
    for p in 0..n {
        for q in 0..n {
            for r in 0..n {
                for s in 0..n {
                    eri[[p, q, r, s]] = physicist(p, q, r, s) - physicist(p, q, s, r);
                }
            }
        }
    }
    SpinOrbitalHamiltonian { nocc, nvir: n - nocc, fock, eri }
}

/// The spin-orbital Hamiltonian from exact packed AO integrals: alpha and
/// beta MO coefficients (one set twice for ROHF) and their AO Fock matrices.
#[allow(clippy::too_many_arguments)]
pub(super) fn spin_orbital_hamiltonian(
    c_alpha: &Array2<f64>,
    c_beta: &Array2<f64>,
    fock_alpha_ao: &Array2<f64>,
    fock_beta_ao: &Array2<f64>,
    n_alpha: usize,
    n_beta: usize,
    frozen: usize,
    ao_eris: &PackedAoEri,
) -> Result<SpinOrbitalHamiltonian> {
    let nmo = c_alpha.ncols();
    let (orbitals, nocc) = spin_orbitals(nmo, n_alpha, n_beta, frozen);
    let combined = concatenate![Axis(1), c_alpha.view(), c_beta.view()];
    let all = 0..2 * nmo;
    let spatial = transform_ao_eri_block_with_memory(ao_eris, &combined, all.clone(), all.clone(), all.clone(), all, 8000)?;
    let fock_mo = [c_alpha.t().dot(fock_alpha_ao).dot(c_alpha), c_beta.t().dot(fock_beta_ao).dot(c_beta)];
    Ok(assemble(&orbitals, nocc, nmo, &spatial, &fock_mo))
}

/// The same Hamiltonian with `(pq|rs) = sum_Q B[Q,pq] B[Q,rs]` from
/// three-index factors (Cholesky or RI), so that a factor-based UCCSD can be
/// compared with it to round-off.
#[allow(clippy::too_many_arguments)]
pub(super) fn spin_orbital_hamiltonian_from_factors(
    c_alpha: &Array2<f64>,
    c_beta: &Array2<f64>,
    fock_alpha_ao: &Array2<f64>,
    fock_beta_ao: &Array2<f64>,
    n_alpha: usize,
    n_beta: usize,
    frozen: usize,
    factors: &CholeskyFactors,
) -> Result<SpinOrbitalHamiltonian> {
    let nmo = c_alpha.ncols();
    let (orbitals, nocc) = spin_orbitals(nmo, n_alpha, n_beta, frozen);
    let combined = concatenate![Axis(1), c_alpha.view(), c_beta.view()];
    let all: Vec<usize> = (0..2 * nmo).collect();
    let b = MoFactors::transform(factors, &combined, &all, &all)?.values; // [Q, (p,q)]
    let pairs = 4 * nmo * nmo;
    let gram = b.t().dot(&b); // [(p,q), (r,s)]
    let spatial = Array4::from_shape_vec((2 * nmo, 2 * nmo, 2 * nmo, 2 * nmo), gram.into_raw_vec()).expect("shape");
    debug_assert_eq!(spatial.len(), pairs * pairs);
    let fock_mo = [c_alpha.t().dot(fock_alpha_ao).dot(c_alpha), c_beta.t().dot(fock_beta_ao).dot(c_beta)];
    Ok(assemble(&orbitals, nocc, nmo, &spatial, &fock_mo))
}

/// Converged spin-orbital CCSD: correlation energy, `t1[i,a]`, `t2[i,j,a,b]`.
pub(super) fn reference_ccsd(h: &SpinOrbitalHamiltonian, max_iterations: usize, tolerance: f64) -> (f64, Array2<f64>, Array4<f64>) {
    let (o, v) = (h.nocc, h.nvir);
    let f = |p: usize, q: usize| h.fock[[p, q]];
    let (foo, fov, fvv) = (|i: usize, j: usize| f(i, j), |i: usize, a: usize| f(i, o + a), |a: usize, b: usize| f(o + a, o + b));
    let oovv = |m: usize, n: usize, e: usize, ff: usize| h.eri[[m, n, o + e, o + ff]];
    let d1 = |i: usize, a: usize| foo(i, i) - fvv(a, a);
    let d2 = |i: usize, j: usize, a: usize, b: usize| foo(i, i) + foo(j, j) - fvv(a, a) - fvv(b, b);

    let mut t1 = Array2::from_shape_fn((o, v), |(i, a)| fov(i, a) / d1(i, a));
    let mut t2 = Array4::from_shape_fn((o, o, v, v), |(i, j, a, b)| oovv(i, j, a, b) / d2(i, j, a, b));
    let energy_of = |t1: &Array2<f64>, t2: &Array4<f64>| {
        let mut e = 0.0;
        for i in 0..o {
            for a in 0..v {
                e += fov(i, a) * t1[[i, a]];
            }
        }
        for i in 0..o {
            for j in 0..o {
                for a in 0..v {
                    for b in 0..v {
                        e += oovv(i, j, a, b) * (0.5 * t1[[i, a]] * t1[[j, b]] + 0.25 * t2[[i, j, a, b]]);
                    }
                }
            }
        }
        e
    };
    let mut energy = energy_of(&t1, &t2);
    let mut history: Vec<(Vec<f64>, Vec<f64>)> = Vec::new();
    for _ in 0..max_iterations {
        let (r1, r2) = right_hand_sides(h, &t1, &t2);
        let new_t1 = Array2::from_shape_fn((o, v), |(i, a)| r1[[i, a]] / d1(i, a));
        let new_t2 = Array4::from_shape_fn((o, o, v, v), |(i, j, a, b)| r2[[i, j, a, b]] / d2(i, j, a, b));
        let change = new_t1.iter().zip(&t1).chain(new_t2.iter().zip(&t2)).map(|(x, y)| (x - y).abs()).fold(0.0, f64::max);
        // DIIS on [t1, t2] with the Jacobi step as the error vector.
        let vector: Vec<f64> = new_t1.iter().chain(new_t2.iter()).copied().collect();
        let error: Vec<f64> = vector.iter().zip(t1.iter().chain(t2.iter())).map(|(x, y)| x - y).collect();
        history.push((vector, error));
        if history.len() > 8 {
            history.remove(0);
        }
        let mixed = diis(&history);
        t1 = Array2::from_shape_vec((o, v), mixed[..o * v].to_vec()).unwrap();
        t2 = Array4::from_shape_vec((o, o, v, v), mixed[o * v..].to_vec()).unwrap();
        let new_energy = energy_of(&t1, &t2);
        let converged = (new_energy - energy).abs() < tolerance && change < tolerance.sqrt();
        energy = new_energy;
        if converged {
            return (energy, t1, t2);
        }
    }
    panic!("reference spin-orbital CCSD did not converge in {max_iterations} iterations");
}

/// `D1 t1` and `D2 t2` as the Stanton–Gauss equations give them for the
/// current amplitudes (the diagonal Fock terms excluded).
fn right_hand_sides(h: &SpinOrbitalHamiltonian, t1: &Array2<f64>, t2: &Array4<f64>) -> (Array2<f64>, Array4<f64>) {
    let (o, v) = (h.nocc, h.nvir);
    let g = |p: usize, q: usize, r: usize, s: usize| h.eri[[p, q, r, s]];
    let f = |p: usize, q: usize| h.fock[[p, q]];
    let (foo, fov, fvv) = (|i: usize, j: usize| f(i, j), |i: usize, a: usize| f(i, o + a), |a: usize, b: usize| f(o + a, o + b));
    let oooo = |m, n, i, j| g(m, n, i, j);
    let ooov = |m, n, i, e| g(m, n, i, o + e);
    let oovo = |m, n, e, j| g(m, n, o + e, j);
    let oovv = |m, n, e, ff| g(m, n, o + e, o + ff);
    let ovvo = |m, b, e, j| g(m, o + b, o + e, j);
    let ovvv = |m, a, e, ff| g(m, o + a, o + e, o + ff);
    let vovv = |a, m, e, ff| g(o + a, m, o + e, o + ff);
    let vvvv = |a, b, e, ff| g(o + a, o + b, o + e, o + ff);
    let ovov = |n, a, i, ff| g(n, o + a, i, o + ff);
    let ovoo = |m, b, i, j| g(m, o + b, i, j);
    let vvvo = |a, b, e, j| g(o + a, o + b, o + e, j);
        let tau = Array4::from_shape_fn((o, o, v, v), |(i, j, a, b)| {
            t2[[i, j, a, b]] + t1[[i, a]] * t1[[j, b]] - t1[[i, b]] * t1[[j, a]]
        });
        let taus = Array4::from_shape_fn((o, o, v, v), |(i, j, a, b)| {
            t2[[i, j, a, b]] + 0.5 * (t1[[i, a]] * t1[[j, b]] - t1[[i, b]] * t1[[j, a]])
        });
        // F intermediates (form_cF_nc).
        let cfoo = Array2::from_shape_fn((o, o), |(m, i)| {
            let mut x = if m == i { 0.0 } else { foo(m, i) };
            for e in 0..v {
                x += 0.5 * t1[[i, e]] * fov(m, e);
                for n in 0..o {
                    x += t1[[n, e]] * ooov(m, n, i, e);
                    for ff in 0..v {
                        x += 0.5 * taus[[i, n, e, ff]] * oovv(m, n, e, ff);
                    }
                }
            }
            x
        });
        let cfov = Array2::from_shape_fn((o, v), |(m, e)| {
            let mut x = fov(m, e);
            for n in 0..o {
                for ff in 0..v {
                    x += t1[[n, ff]] * oovv(m, n, e, ff);
                }
            }
            x
        });
        let cfvv = Array2::from_shape_fn((v, v), |(a, e)| {
            let mut x = if a == e { 0.0 } else { fvv(a, e) };
            for m in 0..o {
                x -= 0.5 * t1[[m, a]] * fov(m, e);
                for ff in 0..v {
                    x += t1[[m, ff]] * ovvv(m, a, ff, e);
                }
                for n in 0..o {
                    for ff in 0..v {
                        x -= 0.5 * taus[[m, n, a, ff]] * oovv(m, n, e, ff);
                    }
                }
            }
            x
        });
        // W intermediates (form_cW_nc).
        let cwoooo = Array4::from_shape_fn((o, o, o, o), |(m, n, i, j)| {
            let mut x = oooo(m, n, i, j);
            for e in 0..v {
                x += t1[[j, e]] * ooov(m, n, i, e) - t1[[i, e]] * ooov(m, n, j, e);
                for ff in 0..v {
                    x += 0.25 * tau[[i, j, e, ff]] * oovv(m, n, e, ff);
                }
            }
            x
        });
        let cwovvo = Array4::from_shape_fn((o, v, v, o), |(m, b, e, j)| {
            let mut x = ovvo(m, b, e, j);
            for ff in 0..v {
                x += t1[[j, ff]] * ovvv(m, b, e, ff);
            }
            for n in 0..o {
                x -= t1[[n, b]] * oovo(m, n, e, j);
                for ff in 0..v {
                    x -= (0.5 * t2[[j, n, ff, b]] + t1[[j, ff]] * t1[[n, b]]) * oovv(m, n, e, ff);
                }
            }
            x
        });
        let cwvvvv = Array4::from_shape_fn((v, v, v, v), |(a, b, e, ff)| {
            let mut x = vvvv(a, b, e, ff);
            for m in 0..o {
                x -= t1[[m, b]] * vovv(a, m, e, ff) - t1[[m, a]] * vovv(b, m, e, ff);
                for n in 0..o {
                    x += 0.25 * tau[[m, n, a, b]] * oovv(m, n, e, ff);
                }
            }
            x
        });
        // Singles (form_r1_nc), right-hand side of t1 D1 = r1.
        let r1 = Array2::from_shape_fn((o, v), |(i, a)| {
            let mut x = fov(i, a);
            for e in 0..v {
                x += t1[[i, e]] * cfvv[[a, e]];
            }
            for m in 0..o {
                x -= t1[[m, a]] * cfoo[[m, i]];
                for e in 0..v {
                    x += t2[[i, m, a, e]] * cfov[[m, e]];
                    for ff in 0..v {
                        x -= 0.5 * t2[[i, m, e, ff]] * ovvv(m, a, e, ff);
                    }
                    for n in 0..o {
                        x -= 0.5 * t2[[m, n, a, e]] * oovo(n, m, e, i);
                    }
                }
            }
            for n in 0..o {
                for ff in 0..v {
                    x -= t1[[n, ff]] * ovov(n, a, i, ff);
                }
            }
            x
        });
        // Doubles (form_r2_nc).
        let r2 = Array4::from_shape_fn((o, o, v, v), |(i, j, a, b)| {
            let mut x = oovv(i, j, a, b);
            for e in 0..v {
                x += t2[[i, j, a, e]] * cfvv[[b, e]] - t2[[i, j, b, e]] * cfvv[[a, e]];
                for m in 0..o {
                    x -= 0.5 * t2[[i, j, a, e]] * t1[[m, b]] * cfov[[m, e]];
                    x += 0.5 * t2[[i, j, b, e]] * t1[[m, a]] * cfov[[m, e]];
                }
            }
            for m in 0..o {
                x -= t2[[i, m, a, b]] * cfoo[[m, j]] - t2[[j, m, a, b]] * cfoo[[m, i]];
                for e in 0..v {
                    x -= 0.5 * t2[[i, m, a, b]] * t1[[j, e]] * cfov[[m, e]];
                    x += 0.5 * t2[[j, m, a, b]] * t1[[i, e]] * cfov[[m, e]];
                }
            }
            for m in 0..o {
                for n in 0..o {
                    x += 0.5 * tau[[m, n, a, b]] * cwoooo[[m, n, i, j]];
                }
            }
            for e in 0..v {
                for ff in 0..v {
                    x += 0.5 * tau[[i, j, e, ff]] * cwvvvv[[a, b, e, ff]];
                }
            }
            for m in 0..o {
                for e in 0..v {
                    x += t2[[i, m, a, e]] * cwovvo[[m, b, e, j]] - t1[[i, e]] * t1[[m, a]] * ovvo(m, b, e, j)
                        - t2[[j, m, a, e]] * cwovvo[[m, b, e, i]]
                        + t1[[j, e]] * t1[[m, a]] * ovvo(m, b, e, i)
                        - t2[[i, m, b, e]] * cwovvo[[m, a, e, j]]
                        + t1[[i, e]] * t1[[m, b]] * ovvo(m, a, e, j)
                        + t2[[j, m, b, e]] * cwovvo[[m, a, e, i]]
                        - t1[[j, e]] * t1[[m, b]] * ovvo(m, a, e, i);
                }
            }
            for e in 0..v {
                x += t1[[i, e]] * vvvo(a, b, e, j) - t1[[j, e]] * vvvo(a, b, e, i);
            }
            for m in 0..o {
                x -= t1[[m, a]] * ovoo(m, b, i, j) - t1[[m, b]] * ovoo(m, a, i, j);
            }
            x
        });
    (r1, r2)
}

/// The projected CCSD equations `<mu| exp(-T) H exp(T) |0>` for arbitrary
/// amplitudes: right-hand side minus the diagonal Fock part.
pub(super) fn reference_residual(h: &SpinOrbitalHamiltonian, t1: &Array2<f64>, t2: &Array4<f64>) -> (Array2<f64>, Array4<f64>) {
    let o = h.nocc;
    let (r1, r2) = right_hand_sides(h, t1, t2);
    let f = |p: usize, q: usize| h.fock[[p, q]];
    let omega1 = Array2::from_shape_fn(r1.dim(), |(i, a)| r1[[i, a]] - (f(i, i) - f(o + a, o + a)) * t1[[i, a]]);
    let omega2 = Array4::from_shape_fn(r2.dim(), |(i, j, a, b)| {
        r2[[i, j, a, b]] - (f(i, i) + f(j, j) - f(o + a, o + a) - f(o + b, o + b)) * t2[[i, j, a, b]]
    });
    (omega1, omega2)
}

/// Spin-orbital (T) by the textbook formula, naive loops:
/// `E = sum_(i<j<k, a<b<c) W (W + V) / D` with
/// `W = P(i/jk) P(a/bc) [sum_e t_jk^ae <ei||bc> - sum_m t_im^bc <ma||jk>]`,
/// `V = P(i/jk) P(a/bc) [t_i^a <jk||bc> + f_ia t_jk^bc]`, `D` from the Fock
/// diagonal and `P(i/jk) f(ijk) = f(ijk) - f(jik) - f(kji)`.
pub(super) fn reference_triples(h: &SpinOrbitalHamiltonian, t1: &Array2<f64>, t2: &Array4<f64>) -> f64 {
    let (o, v) = (h.nocc, h.nvir);
    let connected = |i: usize, j: usize, k: usize, a: usize, b: usize, c: usize| {
        let mut x = 0.0;
        for e in 0..v {
            x += t2[[j, k, a, e]] * h.eri[[o + e, i, o + b, o + c]];
        }
        for m in 0..o {
            x -= t2[[i, m, b, c]] * h.eri[[m, o + a, j, k]];
        }
        x
    };
    let disconnected =
        |i: usize, j: usize, k: usize, a: usize, b: usize, c: usize| t1[[i, a]] * h.eri[[j, k, o + b, o + c]] + h.fock[[i, o + a]] * t2[[j, k, b, c]];
    let antisymmetrised = |g: &dyn Fn(usize, usize, usize, usize, usize, usize) -> f64, i: usize, j: usize, k: usize, a: usize, b: usize, c: usize| {
        let mut x = 0.0;
        for (p, q, r, sign_o) in [(i, j, k, 1.0), (j, i, k, -1.0), (k, j, i, -1.0)] {
            for (x1, y1, z1, sign_v) in [(a, b, c, 1.0), (b, a, c, -1.0), (c, b, a, -1.0)] {
                x += sign_o * sign_v * g(p, q, r, x1, y1, z1);
            }
        }
        x
    };
    let e = |p: usize| h.fock[[p, p]];
    let mut energy = 0.0;
    for i in 0..o {
        for j in i + 1..o {
            for k in j + 1..o {
                for a in 0..v {
                    for b in a + 1..v {
                        for c in b + 1..v {
                            let w = antisymmetrised(&connected, i, j, k, a, b, c);
                            let d = antisymmetrised(&disconnected, i, j, k, a, b, c);
                            energy += w * (w + d) / (e(i) + e(j) + e(k) - e(o + a) - e(o + b) - e(o + c));
                        }
                    }
                }
            }
        }
    }
    energy
}

/// Pulay DIIS extrapolation over `(vector, error)` pairs.
fn diis(history: &[(Vec<f64>, Vec<f64>)]) -> Vec<f64> {
    let n = history.len();
    if n < 2 {
        return history[n - 1].0.clone();
    }
    let mut b = Array2::<f64>::zeros((n + 1, n + 1));
    for x in 0..n {
        for y in 0..n {
            b[[x, y]] = history[x].1.iter().zip(&history[y].1).map(|(p, q)| p * q).sum();
        }
        b[[x, n]] = -1.0;
        b[[n, x]] = -1.0;
    }
    let mut rhs = vec![0.0; n + 1];
    rhs[n] = -1.0;
    let coefficients = solve(b, rhs);
    let mut out = vec![0.0; history[0].0.len()];
    for (c, (vector, _)) in coefficients.iter().zip(history) {
        out.iter_mut().zip(vector).for_each(|(o, x)| *o += c * x);
    }
    out
}

/// Dense Gaussian elimination with partial pivoting (tiny DIIS systems).
fn solve(mut a: Array2<f64>, mut b: Vec<f64>) -> Vec<f64> {
    let n = b.len();
    for col in 0..n {
        let pivot = (col..n).max_by(|&x, &y| a[[x, col]].abs().total_cmp(&a[[y, col]].abs())).unwrap();
        if pivot != col {
            for k in 0..n {
                a.swap([col, k], [pivot, k]);
            }
            b.swap(col, pivot);
        }
        for row in col + 1..n {
            let factor = a[[row, col]] / a[[col, col]];
            for k in col..n {
                a[[row, k]] -= factor * a[[col, k]];
            }
            b[row] -= factor * b[col];
        }
    }
    let mut x = vec![0.0; n];
    for row in (0..n).rev() {
        let s: f64 = (row + 1..n).map(|k| a[[row, k]] * x[k]).sum();
        x[row] = (b[row] - s) / a[[row, row]];
    }
    x
}
