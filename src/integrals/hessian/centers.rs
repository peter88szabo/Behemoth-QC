//! Compact, translation-invariant scalar derivatives for two to four centres.

use crate::integrals::cartesian_to_spherical::SphericalLinearValue;
use ndarray::Array2;

/// Value and nuclear derivatives for a two-centre operator such as S or T.
pub type PairDerivatives = IntegralDerivatives<3, 6>;
/// The independent centres in <A|V_C|B> are A and B. C moves the potential.
pub type AttractionDerivatives = IntegralDerivatives<6, 21>;
/// Derivatives of (AB|CD) in chemists' notation. D is restored by translation.
pub type EriDerivatives = IntegralDerivatives<9, 45>;

/// Only N Cartesian directions relative to the final centre are independent.
/// H = N(N+1)/2 stores their lower triangle. Centre indices are zero-based in
/// input order, axes 0,1,2 denote x,y,z. Derivatives divide the integral's
/// units by bohr or bohr squared. The angular normalization is fixed.
#[derive(Clone, Copy, Debug)]
pub struct IntegralDerivatives<const N: usize, const H: usize> {
    pub value: f64,
    pub(super) gradient: [f64; N],
    pub(super) curvature: [f64; H],
}

impl<const N: usize, const H: usize> Default for IntegralDerivatives<N, H> {
    fn default() -> Self {
        // H=0 is the internal first-derivative specialization. It shares
        // the radial kernel and angular transfers with the Hessian engine.
        assert!(matches!(N, 3 | 6 | 9) && (H == 0 || H == N * (N + 1) / 2));
        Self::ZERO
    }
}

/// Packed symmetric matrix offset for independent directions i and j.
#[inline]
pub(super) fn packed(i: usize, j: usize) -> usize {
    let (a, b) = if i >= j { (i, j) } else { (j, i) };
    a * (a + 1) / 2 + b
}

impl<const N: usize, const H: usize> IntegralDerivatives<N, H> {
    pub(super) const ZERO: Self = Self {
        value: 0.0,
        gradient: [0.0; N],
        curvature: [0.0; H],
    };

    /// First derivative including the last centre, whose displacement
    /// subtracts the same Cartesian displacement from every relative vector.
    pub fn derivative(&self, center: usize, axis: usize) -> f64 {
        assert!(center <= N / 3 && axis < 3);
        if center == N / 3 {
            -(axis..N).step_by(3).map(|i| self.gradient[i]).sum::<f64>()
        } else {
            self.gradient[3 * center + axis]
        }
    }

    /// Mixed derivative d²I / dR(a,i) dR(b,j). Only the complete coordinate
    /// pairs are interchangeable. An off-diagonal 3 by 3 block need not
    /// itself be symmetric. Applying the translation twice restores H(last,last).
    pub fn second_derivative(&self, a: usize, i: usize, b: usize, j: usize) -> f64 {
        assert!(H != 0, "no curvature in a first-order integral block");
        assert!(a <= N / 3 && b <= N / 3 && i < 3 && j < 3);
        if a == N / 3 {
            return -(0..N / 3)
                .map(|k| self.second_derivative(k, i, b, j))
                .sum::<f64>();
        }
        if b == N / 3 {
            return -(0..N / 3)
                .map(|k| self.second_derivative(a, i, k, j))
                .sum::<f64>();
        }
        self.curvature[packed(3 * a + i, 3 * b + j)]
    }

    /// Add another primitive or shell component with a geometry-independent
    /// coefficient. In particular, never attach the normalization of a
    /// raised Gaussian to a differentiated primitive.
    #[inline]
    pub(super) fn axpy(&mut self, scale: f64, other: &Self) {
        self.value += scale * other.value;
        for i in 0..N {
            self.gradient[i] += scale * other.gradient[i];
        }
        for i in 0..H {
            self.curvature[i] += scale * other.curvature[i];
        }
    }

    /// Add w B^T H B directly to a nuclear Cartesian matrix. Each row of
    /// B has +1 on the owning atom and -1 on the last atom. This also
    /// handles a shared atom in several roles. In particular AB and BA
    /// contribute twice when their coordinates map to one diagonal entry.
    pub(crate) fn scatter(&self, atoms: &[usize], w: f64, out: &mut Array2<f64>) {
        debug_assert_eq!(atoms.len(), N / 3 + 1);
        let last = 3 * atoms[N / 3];
        for i in 0..N {
            let a = 3 * atoms[i / 3];
            if a == last {
                continue;
            }
            let x = a + i % 3;
            let u = last + i % 3;
            for j in 0..N {
                let b = 3 * atoms[j / 3];
                if b == last {
                    continue;
                }
                let y = b + j % 3;
                let v = last + j % 3;
                let t = w * self.curvature[packed(i, j)];
                out[(x, y)] += t;
                out[(x, v)] -= t;
                out[(u, y)] -= t;
                out[(u, v)] += t;
            }
        }
    }
}

// Cartesian-to-spherical coefficients are constant under nuclear motion.
// Reuse the same shell ordering and transformation as the energy and force.
impl<const N: usize, const H: usize> SphericalLinearValue for IntegralDerivatives<N, H> {
    const COMPONENTS: usize = 1 + N + H;

    fn add_scaled(accumulator: &mut Self, value: Self, coefficient: f64) {
        accumulator.axpy(coefficient, &value);
    }
    fn component(self, k: usize) -> f64 {
        if k == 0 {
            self.value
        } else if k <= N {
            self.gradient[k - 1]
        } else {
            self.curvature[k - 1 - N]
        }
    }
    fn set_component(&mut self, k: usize, value: f64) {
        if k == 0 {
            self.value = value;
        } else if k <= N {
            self.gradient[k - 1] = value;
        } else {
            self.curvature[k - 1 - N] = value;
        }
    }
}
