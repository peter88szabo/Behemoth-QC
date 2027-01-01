//! The independent orbital-rotation parameters, and moving between their
//! packed vector and the antisymmetric generator.
//!
//! The line-search driver keeps private copies of the same three operations;
//! this is the shared form the second-order strategies use, so that a packed
//! gradient, a packed Hessian-vector product and a packed step always agree on
//! which entry means which rotation.
//!
//! # Convention
//!
//! Parameter `k` is the pair `(p, q)` with `p > q` and the two orbitals in
//! different classes. The generator is `kappa_pq = x_k`, `kappa_qp = -x_k`,
//! orbitals step as `C -> C exp(kappa)`, and the energy changes to first order
//! by `sum_k g_k x_k` with `g_k = gradient[(p, q)]`. The inner product on this
//! space is therefore the plain sum over pairs, which is half the Frobenius
//! product of the full antisymmetric matrices.

use ndarray::Array2;

/// Which orbital class an index belongs to.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum OrbitalClass {
    /// Doubly occupied and never rotated (CASSCF frozen core).
    Frozen,
    Inactive,
    Active,
    Virtual,
}

/// The non-redundant rotations for one inactive/active/virtual partition.
#[derive(Clone, Debug)]
pub struct RotationSpace {
    pub n_mo: usize,
    pub pairs: Vec<(usize, usize)>,
    pub classes: Vec<OrbitalClass>,
}

impl RotationSpace {
    pub fn new(n_mo: usize, inactive: &[usize], active: &[usize]) -> Self {
        Self::with_frozen(n_mo, &[], inactive, active)
    }

    /// As [`Self::new`], with `frozen` (a subset of `inactive`) excluded from
    /// every rotation. PySCF's `mc.frozen` and OpenMolcas's `FROZen`: the
    /// orbitals stay doubly occupied in the energy, they are just not optimised.
    pub fn with_frozen(n_mo: usize, frozen: &[usize], inactive: &[usize], active: &[usize]) -> Self {
        let mut classes = vec![OrbitalClass::Virtual; n_mo];
        for &i in inactive {
            classes[i] = OrbitalClass::Inactive;
        }
        for &f in frozen {
            classes[f] = OrbitalClass::Frozen;
        }
        for &u in active {
            classes[u] = OrbitalClass::Active;
        }
        // Same-class rotations leave the CASSCF energy invariant; see the
        // module documentation of the driver. Frozen-inactive rotations are
        // also invariant, and every other rotation of a frozen orbital is
        // removed by definition.
        let mut pairs = Vec::new();
        for p in 0..n_mo {
            for q in 0..p {
                let touches_frozen =
                    classes[p] == OrbitalClass::Frozen || classes[q] == OrbitalClass::Frozen;
                if classes[p] != classes[q] && !touches_frozen {
                    pairs.push((p, q));
                }
            }
        }
        Self {
            n_mo,
            pairs,
            classes,
        }
    }

    pub fn dimension(&self) -> usize {
        self.pairs.len()
    }

    /// Packed entries `matrix[(p, q)]` of a (typically antisymmetric) matrix.
    pub fn pack(&self, matrix: &Array2<f64>) -> Vec<f64> {
        self.pairs.iter().map(|&(p, q)| matrix[(p, q)]).collect()
    }

    /// The antisymmetric generator for a packed parameter vector.
    pub fn unpack(&self, values: &[f64]) -> Array2<f64> {
        let mut kappa = Array2::<f64>::zeros((self.n_mo, self.n_mo));
        for (&(p, q), &value) in self.pairs.iter().zip(values) {
            kappa[(p, q)] = value;
            kappa[(q, p)] = -value;
        }
        kappa
    }
}

pub fn dot(left: &[f64], right: &[f64]) -> f64 {
    left.iter().zip(right).map(|(a, b)| a * b).sum()
}

pub fn norm(values: &[f64]) -> f64 {
    dot(values, values).sqrt()
}

pub fn max_abs(values: &[f64]) -> f64 {
    values.iter().fold(0.0_f64, |worst, value| worst.max(value.abs()))
}
