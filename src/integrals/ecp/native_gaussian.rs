//! Exact polynomial-Gaussian ECP integrals and on-centre projector reduction.
use super::native_angular::{self as angular, Polynomial, Term};

/// Project a homogeneous Cartesian polynomial on a coincident ECP centre
/// onto angular channel l. For each monomial x^p=r^L u^p, compute
/// P_l x^p = r^L Σ_m Y_lm(u) ∫Y_lm(u')u'^p dΩ'. Harmonic orthogonality
/// supplies exact zero selection rules. Expanding the remaining even powers
/// of r² converts this back to a Cartesian polynomial, with no angular grid.
pub(super) fn project(polynomial: &Polynomial, l: usize) -> Polynomial {
    let harmonics = angular::harmonics(l);
    let mut out = Vec::new();
    for t in polynomial {
        let degree = t.radial;
        if degree < l || (degree - l) % 2 != 0 {
            continue;
        }
        for harmonic in &harmonics {
            let overlap: f64 = harmonic
                .iter()
                .map(|h| {
                    h.coefficient
                        * angular::sphere_moment(std::array::from_fn(|q| t.powers[q] + h.powers[q]))
                })
                .sum();
            for h in harmonic {
                let d: usize = h.powers.iter().sum();
                // r^(L-d)=(x²+y²+z²)^((L-d)/2). Multiplying by r²
                // repeatedly avoids factorial overflow and keeps this finite.
                let mut terms = vec![Term {
                    powers: h.powers,
                    radial: d,
                    coefficient: t.coefficient * overlap * h.coefficient,
                }];
                for _ in 0..(degree - d) / 2 {
                    terms = angular::combine(
                        terms
                            .iter()
                            .flat_map(|term| {
                                (0..3).map(move |q| {
                                    let mut v = term.clone();
                                    v.powers[q] += 2;
                                    v.radial += 2;
                                    v
                                })
                            })
                            .collect(),
                    );
                }
                out.extend(terms);
            }
        }
    }
    angular::combine(out)
}

/// Gaussian-centre polynomial factors for every AO and requested derivative.
/// If projected, the centre is exactly the ECP centre: projecting these finite
/// homogeneous terms changes their angular polynomial but not their Gaussian.
fn factors(
    shell: &super::native::Shell<'_>,
    primitive: usize,
    order: usize,
    channel: Option<usize>,
) -> Vec<Vec<Polynomial>> {
    let alpha = shell.basis.exponents[primitive];
    shell
        .basis
        .lshells
        .iter()
        .map(|powers| {
            let normalization = shell.basis.coefficients[primitive]
                * crate::integrals::nuclear::normalize_prim_gau(alpha, powers);
            super::native_derivatives::factors(powers.map(|p| p as usize), alpha, order)
                .into_iter()
                .map(|terms| {
                    let poly = terms
                        .into_iter()
                        .map(|(powers, c)| Term {
                            powers,
                            radial: powers.iter().sum(),
                            coefficient: c * normalization,
                        })
                        .collect();
                    if let Some(l) = channel {
                        project(&poly, l)
                    } else {
                        poly
                    }
                })
                .collect()
        })
        .collect()
}

/// Stable one-dimensional overlap moments of (x-A)^i(x-B)^j about the
/// Gaussian product centre P. The recurrence uses P-A and P-B, avoiding the
/// catastrophic cancellation of expanded ECP-centred monomials for tight,
/// displaced Gaussians. The second returned table inserts (x-C)^2. Integration
/// by parts expresses its central moments through LOWER polynomial powers;
/// no subtraction of large translated second moments is required.
fn overlap_table(la: usize, lb: usize, pa: f64, pb: f64, pc: f64, p: f64) -> (Vec<f64>, Vec<f64>) {
    let width = lb + 1;
    let mut s = vec![0.0; (la + 1) * width];
    s[0] = (std::f64::consts::PI / p).sqrt();
    let get = |v: &[f64], i: usize, j: usize| v[i * width + j];
    for i in 1..=la {
        s[i * width] = pa * s[(i - 1) * width]
            + if i > 1 {
                (i - 1) as f64 / (2.0 * p) * s[(i - 2) * width]
            } else {
                0.0
            };
    }
    for j in 1..=lb {
        for i in 0..=la {
            s[i * width + j] = pb * get(&s, i, j - 1)
                + if i > 0 {
                    i as f64 / (2.0 * p) * get(&s, i - 1, j - 1)
                } else {
                    0.0
                }
                + if j > 1 {
                    (j - 1) as f64 / (2.0 * p) * get(&s, i, j - 2)
                } else {
                    0.0
                };
        }
    }
    let mut r2 = vec![0.0; s.len()];
    for i in 0..=la {
        for j in 0..=lb {
            let first = if i > 0 {
                i as f64 * get(&s, i - 1, j)
            } else {
                0.0
            } + if j > 0 {
                j as f64 * get(&s, i, j - 1)
            } else {
                0.0
            };
            let second = if i > 1 {
                (i * (i - 1)) as f64 * get(&s, i - 2, j)
            } else {
                0.0
            } + if i > 0 && j > 0 {
                (2 * i * j) as f64 * get(&s, i - 1, j - 1)
            } else {
                0.0
            } + if j > 1 {
                (j * (j - 1)) as f64 * get(&s, i, j - 2)
            } else {
                0.0
            };
            r2[i * width + j] =
                (pc * pc + 0.5 / p) * get(&s, i, j) + pc / p * first + second / (4.0 * p * p);
        }
    }
    (s, r2)
}

/// Exact n=2/n=4 local or on-centre-projected ECP integrals. Idempotency and
/// commutation with radial U give <A|P_l U P_l|B>=<P_l A|U|B> when A is
/// centred on the potential (or equivalently project B). Gaussian-centre
/// factors remain unexpanded until stable overlap recurrences evaluate them.
/// All derivative terms retain their original AO normalization.
pub(super) fn integrate(
    a: &super::native::Shell<'_>,
    b: &super::native::Shell<'_>,
    ia: usize,
    ib: usize,
    da: [f64; 3],
    db: [f64; 3],
    term: &super::EcpTerm,
    order: usize,
    projection: Option<(usize, bool)>,
) -> Vec<f64> {
    let aa = a.basis.exponents[ia];
    let bb = b.basis.exponents[ib];
    let z = term.exponent;
    let p = aa + bb + z;
    let center: [f64; 3] = std::array::from_fn(|q| (aa * da[q] + bb * db[q]) / p);
    // Pairwise squared separations give the completed-square constant without
    // subtracting nearly equal large exponent contributions.
    let constant = -(0..3)
        .map(|q| {
            (aa * bb * (da[q] - db[q]).powi(2) + z * (aa * da[q] * da[q] + bb * db[q] * db[q])) / p
        })
        .sum::<f64>();
    let prefactor = term.coefficient * constant.exp();
    let ap = factors(a, ia, order, projection.filter(|v| v.1).map(|v| v.0));
    let bp = factors(b, ib, order, projection.filter(|v| !v.1).map(|v| v.0));
    let la = a.l + order;
    let lb = b.l + order;
    let width = lb + 1;
    let tables: [(Vec<f64>, Vec<f64>); 3] = std::array::from_fn(|q| {
        overlap_table(la, lb, center[q] - da[q], center[q] - db[q], center[q], p)
    });
    let size = ap.len() * bp.len();
    let mut out = vec![0.0; size * super::native_derivatives::pairs(order).len()];
    for (plane, &(u, v)) in super::native_derivatives::pairs(order).iter().enumerate() {
        for (i, x) in ap.iter().enumerate() {
            for (j, y) in bp.iter().enumerate() {
                let mut sum = 0.0_f64;
                let mut correction = 0.0;
                for ta in &x[u] {
                    for tb in &y[v] {
                        let index: [usize; 3] =
                            std::array::from_fn(|q| ta.powers[q] * width + tb.powers[q]);
                        let value = ta.coefficient
                            * tb.coefficient
                            * if term.power == 2 {
                                (0..3).map(|q| tables[q].0[index[q]]).product::<f64>()
                            } else {
                                (0..3)
                                    .map(|r| {
                                        (0..3)
                                            .map(|q| {
                                                if q == r {
                                                    tables[q].1[index[q]]
                                                } else {
                                                    tables[q].0[index[q]]
                                                }
                                            })
                                            .product::<f64>()
                                    })
                                    .sum::<f64>()
                            };
                        let next = sum + value;
                        correction += if sum.abs() >= value.abs() {
                            (sum - next) + value
                        } else {
                            (value - next) + sum
                        };
                        sum = next;
                    }
                }
                out[plane * size + i * bp.len() + j] = prefactor * (sum + correction);
            }
        }
    }
    out
}
