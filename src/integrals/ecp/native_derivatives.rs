//! Exact Gaussian-centre differentiation, retaining ORIGINAL AO normalization.

/// Cartesian second-derivative order xx,xy,xz,yy,yz,zz.
pub(super) const SECOND: [(usize, usize); 6] = [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)];

/// Polynomial factors for value, three first derivatives and six second
/// derivatives of x^l exp(-αx²) with respect to the Gaussian centre. Applying
/// 2α raising - l lowering twice automatically includes the -2α δ_pq term.
/// Coefficients multiply the normalization of the original shell throughout.
pub(super) fn factors(powers: [usize; 3], alpha: f64, order: usize) -> Vec<Vec<([usize; 3], f64)>> {
    let base = vec![(powers, 1.0)];
    let mut out = vec![base.clone()];
    if order > 0 {
        for q in 0..3 {
            out.push(differentiate(&base, alpha, q));
        }
    }
    if order > 1 {
        for (q, t) in SECOND {
            out.push(differentiate(&out[1 + q], alpha, t));
        }
    }
    out
}

/// Differentiate one already differentiated primitive polynomial. Neither
/// division by coordinates nor renormalization is used, so zero coordinates
/// and vanishing angular powers remain well defined.
fn differentiate(terms: &[([usize; 3], f64)], alpha: f64, q: usize) -> Vec<([usize; 3], f64)> {
    let mut out = Vec::new();
    for &(p, c) in terms {
        let mut up = p;
        up[q] += 1;
        out.push((up, 2.0 * alpha * c));
        if p[q] > 0 {
            let mut low = p;
            low[q] -= 1;
            out.push((low, -(p[q] as f64) * c));
        }
    }
    out
}

/// Primitive-pair planes: V, Axyz, Bxyz, AA(6), AB(9), BB(6). Each tuple
/// indexes the corresponding per-Gaussian derivative returned by `factors`.
pub(super) fn pairs(order: usize) -> &'static [(usize, usize)] {
    const PAIRS: [(usize, usize); 28] = [
        (0, 0),
        (1, 0),
        (2, 0),
        (3, 0),
        (0, 1),
        (0, 2),
        (0, 3),
        (4, 0),
        (5, 0),
        (6, 0),
        (7, 0),
        (8, 0),
        (9, 0),
        (1, 1),
        (1, 2),
        (1, 3),
        (2, 1),
        (2, 2),
        (2, 3),
        (3, 1),
        (3, 2),
        (3, 3),
        (0, 4),
        (0, 5),
        (0, 6),
        (0, 7),
        (0, 8),
        (0, 9),
    ];
    &PAIRS[..match order {
        0 => 1,
        1 => 7,
        _ => 28,
    }]
}
