//! Directional derivative of the Cartesian GGA kernel for the relaxed
//! double-hybrid Lagrangian. LibXC differentiates e(rho,sigma) per volume.
//! The nuclear code instead uses z=(rho,grad rho) for each spin and a
//! signed density direction d from the post-SCF correction.
//!
//! Write y(z)=(rho,sigma), J=y_z, B=y_zz. Every sigma is quadratic, hence
//! B is constant. For k[d]=d/dt e_zz(z+t d) at zero, contract
//!
//!   J^t e_yyy[Jd] J + e_yy[Jd] B + (Bd)^t e_yy J + J^t e_yy (Bd).
//!
//! This includes all three terms from the second derivative of sigma,
//! also for the mixed alpha-beta invariant with coefficient one.
//! Only a small symmetric matrix per point survives the contraction.

mod quartic;

use super::{gga, Descriptor, Local, Raw};
use crate::correlation::dft::functionals::{
    GgaFunctional, GgaThirdDerivativeFunctional, LibxcGga, RestrictedGgaThirdDerivativeOutput,
    SpinGgaThirdDerivativeOutput,
};
use anyhow::{ensure, Result};

/// Exchange and semilocal correlation coefficients belong to the SCF
/// functional. In particular neither OS nor SS PT2 scales a GGA potential.
pub(crate) struct WeightedGga {
    pub(super) parts: Vec<(LibxcGga, f64)>,
}

/// Weighted Cartesian kernel change. Use only the leading four rows
/// and columns for an unpolarized calculation.
pub(crate) type Change = [[f64; 8]; 8];

/// The restricted handle uses indices 0 and 2, matching Raw::cartesian.
fn invariants(z: &[Descriptor], spins: usize) -> [Vec<f64>; 7] {
    let mut y = std::array::from_fn(|_| vec![0.; z.len()]);
    for (p, a) in z.iter().enumerate() {
        for s in 0..spins {
            y[s][p] = a[4 * s];
            for t in s..spins {
                y[2 + s + t][p] = (1..4).map(|k| a[4 * s + k] * a[4 * t + k]).sum();
            }
        }
    }
    y
}

/// Rows are LibXC coordinates, columns Cartesian coordinates. For the
/// directional Jacobian, density is linear and has zero second derivative.
fn jacobian(z: &Descriptor, spins: usize, variation: bool) -> [[f64; 8]; 5] {
    let mut j = [[0.; 8]; 5];
    for s in 0..spins {
        if !variation {
            j[s][4 * s] = 1.;
        }
        for t in s..spins {
            for k in 1..4 {
                j[2 + s + t][4 * s + k] += z[4 * t + k];
                j[2 + s + t][4 * t + k] += z[4 * s + k];
            }
        }
    }
    j
}

/// Retrieve a symmetric third derivative in invariant coordinates. The
/// accessors in gga.rs handle the LibXC triangular ordering within a block.
fn value(g: &SpinGgaThirdDerivativeOutput, mut indices: [usize; 3]) -> f64 {
    indices.sort_unstable();
    let [a, b, c] = indices;
    if c < 2 {
        g.rho_rho_rho(a, b, c)
    } else if b < 2 {
        g.rho_rho_sigma(a, b, c - 2)
    } else if a < 2 {
        g.rho_sigma_sigma(a, b - 2, c - 2)
    } else {
        g.sigma_sigma_sigma(a - 2, b - 2, c - 2)
    }
}

/// Differentiate the kernel in direction d, holding the spin convention
/// fixed. Use Raw::cartesian to include the invariant-curvature term.
fn directional(
    raw: &Raw,
    g: &SpinGgaThirdDerivativeOutput,
    z: &Descriptor,
    d: &Descriptor,
    spins: usize,
) -> Change {
    let n = 4 * spins;
    let j = jacobian(z, spins, false);
    let dj = jacobian(d, spins, true);
    let dy: [f64; 5] = std::array::from_fn(|i| (0..n).map(|k| j[i][k] * d[k]).sum());
    let mut derivative = Raw::default();
    let mut fj = [[0.; 8]; 5];
    for a in 0..5 {
        for b in 0..5 {
            derivative.v[a] += raw.f[a][b] * dy[b];
            for k in 0..n {
                fj[a][k] += raw.f[a][b] * j[b][k];
            }
        }
        for b in 0..=a {
            derivative.set(a, b, (0..5).map(|c| value(g, [a, b, c]) * dy[c]).sum());
        }
    }
    let base = derivative.cartesian(z, 4, spins);
    let mut change = [[0.; 8]; 8];
    for i in 0..n {
        for k in 0..=i {
            let mut element = base.f[i][k];
            for a in 0..5 {
                element += dj[a][i] * fj[a][k] + fj[a][i] * dj[a][k];
            }
            change[i][k] = element;
            change[k][i] = element;
        }
    }
    change
}

impl WeightedGga {
    /// Initialize precisely the two LibXC components of the named global
    /// GGA double hybrid. Gradients only require second derivatives.
    pub fn new(names: (&str, &str), weights: (f64, f64), hessian: bool) -> Result<Self> {
        Self::from_components(
            (LibxcGga::new(names.0)?, LibxcGga::new(names.1)?),
            weights,
            hessian,
        )
    }

    /// Use the same parameterization for every density derivative as
    /// in the reference, including the fixed omega of short-range B88.
    pub(crate) fn from_components(
        (x, c): (LibxcGga, LibxcGga),
        weights: (f64, f64),
        hessian: bool,
    ) -> Result<Self> {
        let parts = vec![(x, weights.0), (c, weights.1)];
        ensure!(
            !hessian || parts.iter().all(|(g, _)| g.supports_third_derivatives()),
            "analytical double-hybrid Hessian requires LibXC third derivatives of {} and {}",
            GgaFunctional::name(&parts[0].0),
            GgaFunctional::name(&parts[1].0)
        );
        Ok(Self { parts })
    }

    /// Check the capabilities of the installed library before selecting
    /// the analytical route. An error in a requested solve propagates.
    pub fn has_third(&self) -> bool {
        self.parts
            .iter()
            .all(|(g, _)| g.supports_third_derivatives())
    }

    /// Mix in the LibXC coordinates before applying the chain rule, so
    /// e, v, f and k all differentiate the same weighted energy density.
    pub(super) fn raw(&self, y: &[Vec<f64>; 7], spins: usize) -> Result<Vec<Raw>> {
        let mut sum: Vec<_> = (0..y[0].len()).map(|_| Raw::default()).collect();
        for (x, w) in &self.parts {
            let mut part: Vec<_> = (0..sum.len()).map(|_| Raw::default()).collect();
            gga(x, y, spins == 1, &mut part)?;
            for (s, p) in sum.iter_mut().zip(part) {
                s.energy += w * p.energy;
                for i in 0..5 {
                    s.v[i] += w * p.v[i];
                    for j in 0..5 {
                        s.f[i][j] += w * p.f[i][j];
                    }
                }
            }
        }
        Ok(sum)
    }

    /// Return energy, potential and kernel for a single point block.
    pub(in super::super) fn local(&self, z: &[Descriptor], spins: usize) -> Result<Vec<Local>> {
        let y = invariants(z, spins);
        self.raw(&y, spins)?
            .into_iter()
            .zip(z)
            .map(|(r, p)| {
                let l = r.cartesian(p, 4, spins);
                ensure!(
                    l.energy.is_finite()
                        && l.v
                            .iter()
                            .chain(l.f.iter().flatten())
                            .all(|x| x.is_finite()),
                    "non-finite GGA potential or kernel in double-hybrid derivatives"
                );
                Ok(l)
            })
            .collect()
    }

    /// Mix the third derivatives in polarized packing. In a restricted
    /// calculation store only (rho,rho,rho), (rho,rho,aa), (rho,aa,aa)
    /// and (aa,aa,aa) with aa denoting the total gradient invariant.
    pub fn cubic(&self, z: &[Descriptor], d: &[Descriptor], spins: usize) -> Result<Vec<Change>> {
        ensure!(
            z.len() == d.len(),
            "double-hybrid density directions have inconsistent lengths"
        );
        let y = invariants(z, spins);
        let mut g = vec![SpinGgaThirdDerivativeOutput::default(); z.len()];
        for (x, w) in &self.parts {
            if spins == 1 {
                let mut vals = vec![RestrictedGgaThirdDerivativeOutput::default(); z.len()];
                x.evaluate_restricted_third_derivative_batch(&y[0], &y[2], &mut vals)?;
                for (s, v) in g.iter_mut().zip(vals) {
                    s.rho3[0] += w * v.rrr;
                    s.rho2_sigma[0] += w * v.rrs;
                    s.rho_sigma2[0] += w * v.rss;
                    s.sigma3[0] += w * v.sss;
                }
            } else {
                let mut vals = vec![SpinGgaThirdDerivativeOutput::default(); z.len()];
                x.evaluate_spin_third_derivative_batch(
                    &y[0], &y[1], &y[2], &y[3], &y[4], &mut vals,
                )?;
                for (s, v) in g.iter_mut().zip(vals) {
                    *s = s.add(v.scale(*w));
                }
            }
        }
        self.raw(&y, spins)?
            .iter()
            .zip(g)
            .zip(z)
            .zip(d)
            .map(|(((r, g), a), b)| {
                let k = directional(r, &g, a, b, spins);
                ensure!(
                    k.iter().flatten().all(|x| x.is_finite()),
                    "non-finite contracted GGA third derivative"
                );
                Ok(k)
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    /// Compare all Cartesian entries in directions containing density and
    /// gradient variations of both spins. This catches missing sigma terms.
    #[test]
    fn double_hybrid_directional_kernel() -> Result<()> {
        for names in [
            ("gga_x_b88", "gga_c_lyp"),
            ("gga_x_mpw91", "gga_c_lyp"),
            ("gga_x_pbe", "gga_c_pbe"),
            ("gga_x_pbe", "gga_c_p86"),
        ] {
            let f = WeightedGga::new(names, (0.47, 0.73), true)?;
            for spins in 1..=2 {
                let z = [0.78, 0.09, 0.012, -0.23, 0.32, -0.02, 0.07, 0.13, 0., 0.];
                let d = [0.24, 0.21, 0.05, 0.01, -0.12, 0.03, -0.04, 0.13, 0., 0.];
                let h = 2e-5;
                let shifted = |a: f64| std::array::from_fn(|i| z[i] + a * d[i]);
                let v = f.local(&[shifted(-h), shifted(h)], spins)?;
                let k = f.cubic(&[z], &[d], spins)?[0];
                for i in 0..spins * 4 {
                    for j in 0..spins * 4 {
                        let fd = (v[1].f[i][j] - v[0].f[i][j]) / (2. * h);
                        assert!(
                            (fd - k[i][j]).abs() < 2e-8 * (1. + fd.abs()),
                            "{names:?} {spins} {i} {j} {fd} {}",
                            k[i][j]
                        );
                    }
                }
            }
        }
        Ok(())
    }
}
