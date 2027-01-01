//! Assemble nuclear second derivatives from the three roles in <A|U_C|B>.
use super::native_derivatives::SECOND;

/// Apply D_I=(δ_IA-δ_IC)∂A+(δ_IB-δ_IC)∂B twice. Keeping all ownership
/// contributions includes coincident basis/ECP atoms correctly. AB and BA
/// both contribute, including a factor two when they land on one diagonal.
/// `add` writes an AO element in the dense nuclear-coordinate matrix plane.
pub(super) fn accumulate(
    add: &mut impl FnMut(usize, usize, usize, f64),
    block: &[f64],
    size: usize,
    i: usize,
    j: usize,
    nb: usize,
    a: usize,
    b: usize,
    c: usize,
    ncoord: usize,
) {
    let mut put = |owner1: usize, q: usize, owner2: usize, t: usize, value: f64, mirror: bool| {
        for (u, su) in [(owner1, 1.0), (c, -1.0)] {
            for (v, sv) in [(owner2, 1.0), (c, -1.0)] {
                let x = 3 * u + q;
                let y = 3 * v + t;
                add(x * ncoord + y, i, j, su * sv * value);
                if mirror {
                    add(y * ncoord + x, i, j, su * sv * value);
                }
            }
        }
    };
    for (p, (q, t)) in SECOND.into_iter().enumerate() {
        put(a, q, a, t, block[(7 + p) * size + i * nb + j], q != t);
        put(b, q, b, t, block[(22 + p) * size + i * nb + j], q != t);
    }
    for q in 0..3 {
        for t in 0..3 {
            put(
                a,
                q,
                b,
                t,
                block[(13 + 3 * q + t) * size + i * nb + j],
                true,
            );
        }
    }
}
