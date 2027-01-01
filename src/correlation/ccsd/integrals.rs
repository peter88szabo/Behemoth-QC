//! The MO integral blocks a closed-shell CCSD iteration reads.
//!
//! Every backend (exact, Cholesky, RI) produces the same five raw blocks over
//! the active window plus the packed ladder; [`CcsdIntegrals::assemble`] then
//! stores the few permuted copies the residual's GEMMs want, once, so that no
//! integral is reshuffled inside the iterations. Chemists' notation
//! `(pq|rs)` throughout; `i, j, k, l` active occupied, `a, b, c, d` active
//! virtual.

use ndarray::{s, Array2, Array4};

use super::ladder::Ladder;
use super::tensor_ops::permuted;

/// Raw blocks as a backend produces them.
pub(super) struct RawBlocks {
    /// MO Fock matrix over the active window, `[o + v, o + v]`.
    pub fock: Array2<f64>,
    /// `(ij|kl)` as `[i, j, k, l]`.
    pub oooo: Array4<f64>,
    /// `(ia|jk)` as `[i, a, j, k]`.
    pub ovoo: Array4<f64>,
    /// `(ia|jb)` as `[i, a, j, b]`.
    pub ovov: Array4<f64>,
    /// `(ij|ab)` as `[i, j, a, b]`.
    pub oovv: Array4<f64>,
    /// `(kc|ab)` as `[c, k, a, b]`.
    pub vovv: Array4<f64>,
}

pub(super) struct CcsdIntegrals {
    pub nocc: usize,
    pub nvir: usize,
    pub foo: Array2<f64>,
    pub fov: Array2<f64>,
    pub fvv: Array2<f64>,
    /// Fock diagonal, the Jacobi denominators.
    pub e_occ: Vec<f64>,
    pub e_vir: Vec<f64>,
    /// `(ia|jb)` as `[i, a, j, b]`.
    pub ovov: Array4<f64>,
    /// `(ia|jb)` as `[i, j, a, b]`: the shape of `t2`.
    pub exchange: Array4<f64>,
    /// `(ij|ab)` as `[i, j, a, b]`.
    pub oovv: Array4<f64>,
    /// `(ia|jk)` as `[i, a, j, k]`.
    pub ovoo: Array4<f64>,
    /// `(ja|ik)` as `[a, j, i, k]`.
    pub vooo: Array4<f64>,
    /// `(jb|ki)` as `[k, j, b, i]`.
    pub ovoo_kjbi: Array4<f64>,
    /// `(ik|jl)` as `[i, j, k, l]`.
    pub oooo_ikjl: Array4<f64>,
    /// `(kc|ab)` as `[c, k, a, b]`.
    pub vovv: Array4<f64>,
    /// `(kc|bd)` as `[c, d, k, b]`.
    pub vvov: Array4<f64>,
    /// `(kb|ic)` as `[b, i, k, c]`, the first ring intermediate's integrals.
    pub ring_exchange: Array4<f64>,
    /// `(ai|kc) - (ak|ic)/2` as `[a, i, k, c]`, the second ring's integrals.
    pub ring_coulomb: Array4<f64>,
    pub ladder: Ladder,
}

impl CcsdIntegrals {
    /// Doubles held by the assembled blocks, the ladder excluded.
    pub(super) fn stored_doubles_without_ladder(nocc: usize, nvir: usize) -> usize {
        let (o, v) = (nocc, nvir);
        7 * o * o * v * v + 3 * o * o * o * v + 2 * o.pow(4) + 2 * o * v.pow(3)
    }

    /// Frees every block (T) does not read: the ladder, `vvov` and the
    /// `o^2 v^2` ring and exchange blocks. (T) reads only `exchange`, `vovv`,
    /// `vooo`, `ovoo`, `fov` and the orbital energies; for H2O2/aug-cc-pVQZ
    /// the stored ladder alone is about 7 GB.
    pub(super) fn release_for_triples(&mut self) {
        let empty = || Array4::<f64>::zeros((0, 0, 0, 0));
        self.ladder = Ladder::Released;
        self.vvov = empty();
        self.ovov = empty();
        self.oovv = empty();
        self.ovoo_kjbi = empty();
        self.oooo_ikjl = empty();
        self.ring_exchange = empty();
        self.ring_coulomb = empty();
    }

    /// Doubles still held by the blocks (T) reads, once the rest is released.
    pub(super) fn held_for_triples(nocc: usize, nvir: usize) -> usize {
        let (o, v) = (nocc, nvir);
        o * o * v * v + o * v.pow(3) + 2 * o.pow(3) * v + 3 * (o + v) * (o + v)
    }

    pub(super) fn assemble(raw: RawBlocks, nocc: usize, ladder: Ladder) -> Self {
        let n = raw.fock.nrows();
        let nvir = n - nocc;
        let foo = raw.fock.slice(s![..nocc, ..nocc]).to_owned();
        let fov = raw.fock.slice(s![..nocc, nocc..]).to_owned();
        let fvv = raw.fock.slice(s![nocc.., nocc..]).to_owned();
        let e_occ = foo.diag().to_vec();
        let e_vir = fvv.diag().to_vec();

        let exchange = permuted(&raw.ovov, axes("ijab", "iajb"));
        let vooo = permuted(&raw.ovoo, axes("ajik", "jaik"));
        let ovoo_kjbi = permuted(&raw.ovoo, axes("kjbi", "jbki"));
        let oooo_ikjl = permuted(&raw.oooo, axes("ijkl", "ikjl"));
        let vvov = permuted(&raw.vovv, axes("cdkb", "ckbd"));
        // (kb|ic) = exchange[k, i, b, c]
        let ring_exchange = permuted(&exchange, axes("bikc", "kibc"));
        // (ai|kc) = ovov[i, a, k, c], (ak|ic) = exchange[k, i, a, c]
        let mut ring_coulomb = permuted(&raw.ovov, axes("aikc", "iakc"));
        super::tensor_ops::add_permuted(&mut ring_coulomb, -0.5, &exchange, axes("aikc", "kiac"));

        Self {
            nocc,
            nvir,
            foo,
            fov,
            fvv,
            e_occ,
            e_vir,
            ovov: raw.ovov,
            exchange,
            oovv: raw.oovv,
            ovoo: raw.ovoo,
            vooo,
            ovoo_kjbi,
            oooo_ikjl,
            vovv: raw.vovv,
            vvov,
            ring_exchange,
            ring_coulomb,
            ladder,
        }
    }
}

/// ndarray `permuted_axes` argument that relabels `source` into `target`.
///
/// `axes("ijab", "iajb")` turns an `[i, a, j, b]` array into `[i, j, a, b]`;
/// writing the labels out is far harder to get wrong than inverse
/// permutations.
pub(crate) fn axes(target: &str, source: &str) -> [usize; 4] {
    let target = target.as_bytes();
    let source = source.as_bytes();
    assert!(target.len() == 4 && source.len() == 4);
    let mut result = [0; 4];
    for (slot, label) in result.iter_mut().zip(target) {
        *slot = source.iter().position(|c| c == label).expect("labels must match");
    }
    result
}
