//! Contraction of one evaluated ERI shell block with density matrices.
//!
//! A direct Fock build adds, for every symmetry-unique integral (mn|ls),
//!
//!   J(mn) += 4 P(ls) (mn|ls) ,   J(ls) += 4 P(mn) (mn|ls)
//!   F(ml) -= x D(ns) (mn|ls)     and the three permutations of the exchange,
//!
//! and symmetrises the sums afterwards. When the two shells of each pair and
//! the two pairs differ, every integral has unit weight, so the innermost
//! index runs over contiguous parts of matrix rows and the update vectorises.
//! Blocks with coinciding shells need individual weights and are left to the
//! caller. The integrals are in Hartree and Cartesian AOs.

/// Largest number of Cartesian components accepted for the innermost shell.
const MAX_COMPONENTS: usize = 64;

/// One exchange density and the matrix it contributes to, both row-major.
pub(super) struct ExchangeChannel<'a> {
    pub(super) density: &'a [f64],
    pub(super) fock: &'a mut [f64],
    /// Factor x of the exchange update above.
    pub(super) factor: f64,
}

/// Position of an evaluated block (ab|cd) in the AO basis and in memory.
pub(super) struct BlockLayout {
    /// First AO of the shells a, b, c, d.
    pub(super) first: [usize; 4],
    /// Cartesian components of each shell.
    pub(super) components: [usize; 4],
    /// Distance in the block between successive components of each shell.
    pub(super) strides: [usize; 4],
}

#[inline(always)]
fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

#[inline(always)]
fn add_scaled(target: &mut [f64], factor: f64, values: &[f64]) {
    for (t, v) in target.iter_mut().zip(values) {
        *t += factor * v;
    }
}

/// Adds a block whose shells satisfy a != b, c != d and (ab) != (cd).
///
/// `n` is the AO dimension; `total` the spin-summed density and `coulomb` the
/// unsymmetrised J it generates. Returns `false`, having done nothing, if the
/// last shell has more than [`MAX_COMPONENTS`] components.
pub(super) fn digest_distinct_block(
    n: usize,
    layout: &BlockLayout,
    block: &[f64],
    total: &[f64],
    coulomb: &mut [f64],
    channels: &mut [ExchangeChannel<'_>],
) -> bool {
    let [na, nb, nc, nd] = layout.components;
    let [first_a, first_b, first_c, first_d] = layout.first;
    let [stride_a, stride_b, stride_c, stride_d] = layout.strides;
    if nd > MAX_COMPONENTS {
        return false;
    }
    let mut buffer = [0.0_f64; MAX_COMPONENTS];
    for a in 0..na {
        let row_mu = (first_a + a) * n;
        for b in 0..nb {
            let row_nu = (first_b + b) * n;
            let ab = row_mu + first_b + b;
            let p_ab = 4.0 * total[ab];
            let mut j_ab = 0.0;
            for c in 0..nc {
                let lambda = first_c + c;
                let start = a * stride_a + b * stride_b + c * stride_c;
                let values = if stride_d == 1 {
                    &block[start..start + nd]
                } else {
                    let source = block[start..].iter().step_by(stride_d);
                    for (value, &integral) in buffer[..nd].iter_mut().zip(source) {
                        *value = integral;
                    }
                    &buffer[..nd]
                };
                let cd = lambda * n + first_d;
                j_ab += dot(&total[cd..cd + nd], values);
                add_scaled(&mut coulomb[cd..cd + nd], p_ab, values);
                let mu_d = row_mu + first_d;
                let nu_d = row_nu + first_d;
                for channel in channels.iter_mut() {
                    let (d, x) = (channel.density, channel.factor);
                    channel.fock[row_mu + lambda] -= x * dot(&d[nu_d..nu_d + nd], values);
                    channel.fock[row_nu + lambda] -= x * dot(&d[mu_d..mu_d + nd], values);
                    add_scaled(
                        &mut channel.fock[nu_d..nu_d + nd],
                        -x * d[row_mu + lambda],
                        values,
                    );
                    add_scaled(
                        &mut channel.fock[mu_d..mu_d + nd],
                        -x * d[row_nu + lambda],
                        values,
                    );
                }
            }
            coulomb[ab] += 4.0 * j_ab;
        }
    }
    true
}
