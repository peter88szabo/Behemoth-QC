//! Exact storage of the occupied density channels on the ground-state
//! double-hybrid grid. A restricted GGA has four real inputs per point
//! (total density and its three Cartesian derivatives). Reserving the
//! ten-variable two-spin meta-GGA tensor here stores 84 unused kernel
//! entries per point. Keep both triangles and the integration order.
//! There is no screening, rounding or grid thinning in this module.

use super::{action, Change, Descriptor, Local};
use std::borrow::Cow;

type Kernel4 = [[f64; 4]; 4];

/// Leading restricted Cartesian block. Entries are local derivatives
/// of the energy density in atomic units, prior to quadrature weights.
#[derive(Clone)]
pub(super) struct Gga4 {
    energy: f64,
    v: [f64; 4],
    f: Kernel4,
}

/// Only remove inactive spin/tau directions. Never assume numerical
/// symmetry of off-diagonal entries in the XC library's result.
fn leading<const N: usize>(kernel: &[[f64; N]; N]) -> Kernel4 {
    std::array::from_fn(|i| std::array::from_fn(|j| kernel[i][j]))
}

/// Charge-only GGA cache or the general representation for spin- or
/// kinetic-energy-dependent kernels. This choice is made once per batch.
#[derive(Clone)]
pub(super) enum Fields {
    Restricted(Vec<Gga4>),
    General(Vec<Local>),
}
impl Fields {
    /// Size of the persistent cache item. The worker workspace includes
    /// the dense library output before reduction to the four variables.
    pub(super) fn item_bytes(restricted: bool) -> usize {
        if restricted {
            std::mem::size_of::<Gga4>()
        } else {
            std::mem::size_of::<Local>()
        }
    }

    /// Compact only the known restricted GGA. The full orbital reference
    /// and functional evaluation precede this projection.
    pub(super) fn new(local: Vec<Local>, restricted: bool) -> Self {
        if !restricted {
            return Self::General(local);
        }
        Self::Restricted(
            local
                .iter()
                .map(|x| Gga4 {
                    energy: x.energy,
                    v: std::array::from_fn(|i| x.v[i]),
                    f: leading(&x.f),
                })
                .collect(),
        )
    }

    /// Recover the uniform interface for a single small batch when a
    /// nuclear or orbital contraction needs the potential and the kernel.
    pub(super) fn full(&self) -> Cow<'_, [Local]> {
        match self {
            Self::General(v) => Cow::Borrowed(v),
            Self::Restricted(v) => Cow::Owned(
                v.iter()
                    .map(|r| {
                        let mut l = Local {
                            energy: r.energy,
                            ..Default::default()
                        };
                        l.v[..4].copy_from_slice(&r.v);
                        for (d, s) in l.f.iter_mut().zip(&r.f) {
                            d[..4].copy_from_slice(s);
                        }
                        l
                    })
                    .collect(),
            ),
        }
    }

    /// Apply f_xc directly in the persistent representation. This is
    /// the repeated matrix-free operation so it allocates no full batch.
    pub(super) fn apply(&self, point: usize, v: &Descriptor, n: usize) -> Descriptor {
        match self {
            Self::General(t) => action(&t[point].f, v, n),
            Self::Restricted(t) => {
                debug_assert_eq!(n, 4);
                action(&t[point].f, v, 4)
            }
        }
    }
}

/// The third derivative is already contracted with the PT2 density
/// response. Store its active Cartesian matrix until all orbital
/// displacements are known. Both spin blocks are kept for UKS.
pub(super) enum CubicFields {
    Restricted(Vec<Kernel4>),
    General(Vec<Change>),
}
impl CubicFields {
    /// Retained bytes per quadrature point for the contracted derivative.
    pub(super) fn item_bytes(restricted: bool) -> usize {
        if restricted {
            std::mem::size_of::<Kernel4>()
        } else {
            std::mem::size_of::<Change>()
        }
    }

    /// For an unpolarized GGA k[D] has only a charge-channel block.
    pub(super) fn new(c: Vec<Change>, spins: usize) -> Self {
        if spins == 1 {
            Self::Restricted(c.iter().map(leading).collect())
        } else {
            Self::General(c)
        }
    }

    /// Apply k[D] to a first derivative of the Cartesian density.
    pub(super) fn apply(&self, point: usize, v: &Descriptor, n: usize) -> Descriptor {
        match self {
            Self::General(t) => action(&t[point], v, n),
            Self::Restricted(t) => {
                debug_assert_eq!(n, 4);
                action(&t[point], v, 4)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    /// Non-symmetric entries catch accidental transposition. Sentinel
    /// values in the inactive part make any use of unused channels visible.
    #[test]
    fn restricted_gga_preserves_charge_block_exactly() {
        let x = Local {
            energy: 0.14,
            v: std::array::from_fn(|i| i as f64 / 7.),
            f: std::array::from_fn(|i| std::array::from_fn(|j| (i * 12 + j) as f64 / 33.)),
        };
        let v: [f64; 10] = std::array::from_fn(|i| 0.3 - i as f64 / 5.);
        let c: Change = std::array::from_fn(|i| std::array::from_fn(|j| x.f[i][j]));
        for small in [true, false] {
            let fields = Fields::new(vec![x.clone()], small);
            let third = CubicFields::new(vec![c], if small { 1 } else { 2 });
            let n = if small { 4 } else { 8 };
            let t = fields.full();
            assert_eq!(t[0].energy, x.energy);
            assert_eq!(t[0].v[..n], x.v[..n]);
            for i in 0..n {
                assert_eq!(t[0].f[i][..n], x.f[i][..n]);
            }
            assert_eq!(fields.apply(0, &v, n), action(&x.f, &v, n));
            assert_eq!(third.apply(0, &v, n), action(&c, &v, n));
        }
    }
}
